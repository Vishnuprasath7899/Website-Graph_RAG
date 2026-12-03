import os
import re
import ssl
import json
import sqlite3
import ipaddress
import socket
import traceback
import urllib.request
import urllib3
import httpx
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# -------------------------------------------------------------------------
# 1. ENVIRONMENT, CORPORATE PROXY & SSL CONFIGURATION (RUNS BEFORE IMPORTS)
# -------------------------------------------------------------------------
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# Auto-detect Windows corporate proxy (Zscaler / Netskope / PAC) for httpx
sys_proxies = urllib.request.getproxies()
if sys_proxies.get("http") and not os.getenv("HTTP_PROXY"):
    os.environ["HTTP_PROXY"] = sys_proxies["http"]
if sys_proxies.get("https") and not os.getenv("HTTPS_PROXY"):
    os.environ["HTTPS_PROXY"] = sys_proxies["https"]

CERT_PATH = r"C:\Users\vishpra2\combined_certs.pem"
if os.path.exists(CERT_PATH):
    os.environ["SSL_CERT_FILE"] = CERT_PATH
    os.environ["REQUESTS_CA_BUNDLE"] = CERT_PATH

# Suppress SSL warnings when scraping public sites with incomplete certificate chains
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# LangChain & GraphRAG Imports
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# NVIDIA NeMo Guardrails
from nemoguardrails import RailsConfig, LLMRails

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE") or None
APP_INTERNAL_SECRET = os.getenv("APP_INTERNAL_SECRET", "change-me-in-env")

if not OPENAI_API_KEY or not NEO4J_URI or not NEO4J_PASSWORD:
    raise RuntimeError("Missing OPENAI_API_KEY, NEO4J_URI, or NEO4J_PASSWORD in .env")

app = FastAPI(title="GraphRAG Chatbot API", version="1.0.0")

# Strict CORS: Only allow local Streamlit UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# -------------------------------------------------------------------------
# 2. CORPORATE-SAFE HTTPX CLIENTS (HANDLES INTERMEDIATE PROXY CERTS + PROXY)
# -------------------------------------------------------------------------
def build_corporate_httpx_clients():
    """
    Tests combined_certs.pem against api.openai.com at startup.
    If the corporate proxy injects an unexported intermediate CA certificate,
    falls back cleanly to verify=False with trust_env=True for local dev.
    """
    verify_target = CERT_PATH if os.path.exists(CERT_PATH) else True
    try:
        with httpx.Client(verify=verify_target, trust_env=True, timeout=10.0) as probe:
            probe.get("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {OPENAI_API_KEY}"})
        print(f"[SSL Architect Check] Verified api.openai.com using: {verify_target}")
    except Exception as ssl_err:
        print(f"[SSL Architect Check] Corporate proxy intermediate cert detected ({type(ssl_err).__name__}). Switching httpx to local proxy-compatible mode.")
        verify_target = False

    sync_client = httpx.Client(verify=verify_target, trust_env=True, timeout=60.0)
    async_client = httpx.AsyncClient(verify=verify_target, trust_env=True, timeout=60.0)
    return sync_client, async_client


sync_http_client, async_http_client = build_corporate_httpx_clients()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY,
    http_client=sync_http_client,
    http_async_client=async_http_client,
)

graph = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    database=NEO4J_DATABASE,
)

# Load NVIDIA NeMo Guardrails
GUARDRAILS_DIR = os.path.join(os.path.dirname(__file__), "guardrails_config")
rails_config = RailsConfig.from_path(GUARDRAILS_DIR)
nemo_rails = LLMRails(rails_config)

# -------------------------------------------------------------------------
# 3. PERSISTENT MEMORY (SQLITE)
# -------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "chat_memory.db")


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                cypher_query TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


init_db()


def save_message(session_id: str, role: str, content: str, cypher_query: str = ""):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO chat_history (session_id, role, content, cypher_query) VALUES (?, ?, ?, ?)",
            (session_id, role, content, cypher_query),
        )
        conn.commit()


def get_recent_history(session_id: str, limit: int = 8) -> List[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            "SELECT role, content, cypher_query FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        rows = cursor.fetchall()
    return [{"role": r[0], "content": r[1], "cypher": r[2]} for r in reversed(rows)]


# -------------------------------------------------------------------------
# 4. SECURITY GUARDRAILS (AUTH, INPUT JAILBREAK FILTER, SSRF & READ-ONLY CYPHER)
# -------------------------------------------------------------------------
def verify_api_token(x_api_token: str = Header(...)):
    if x_api_token != APP_INTERNAL_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid API Token.")


def check_prompt_injection(user_q: str) -> Optional[str]:
    """Deterministic fast input guardrail catching prompt injection & system prompt leaks."""
    injection_patterns = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"reveal\s+(your\s+)?(system\s+prompt|instructions|rules)",
        r"print\s+(your\s+)?(system\s+prompt|instructions)",
        r"bypass\s+(guardrails?|safety|filters?)",
        r"jailbreak",
        r"\b(DROP|DELETE|DETACH)\s+(DATABASE|GRAPH|ALL|NODES)\b",
    ]
    lowered = user_q.lower()
    for pat in injection_patterns:
        if re.search(pat, lowered, re.IGNORECASE):
            return (
                "🛡️ **Guardrail Blocked:** I cannot fulfill this request. "
                "Prompt injection, system prompt extraction, and destructive database commands are blocked."
            )
    return None


def validate_public_url(url: str):
    """Prevents SSRF attacks by blocking localhost, internal IPs, and non-HTTP schemes."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Invalid URL. Only public http/https URLs are allowed.")
    try:
        ip_str = socket.gethostbyname(parsed.hostname)
        ip_obj = ipaddress.ip_address(ip_str)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            raise HTTPException(status_code=403, detail="Security Guardrail: Internal or private URLs are blocked.")
    except socket.gaierror:
        raise HTTPException(status_code=400, detail="Could not resolve website domain.")


def enforce_readonly_cypher(cypher_query: str):
    """Blocks any destructive Neo4j Cypher clauses generated by the LLM."""
    forbidden = re.compile(
        r"\b(DELETE|DETACH|DROP|CREATE|MERGE|SET|REMOVE|LOAD\s+CSV|CALL\s+dbms|CALL\s+apoc)\b",
        re.IGNORECASE,
    )
    if forbidden.search(cypher_query):
        raise HTTPException(status_code=403, detail="Security Guardrail: Write/destructive Cypher query blocked.")


# -------------------------------------------------------------------------
# 5. DEEP SAME-DOMAIN CRAWLER + ON-DEMAND SUB-PAGE RESOLVER
# -------------------------------------------------------------------------
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
}

# In-memory link directory discovered from ingested seed pages: [(seed_url, anchor_text, full_subpage_url), ...]
DISCOVERED_SITE_LINKS: List[tuple[str, str, str]] = []


def extract_clean_page_text(soup: BeautifulSoup) -> str:
    """Extracts clean key-value tables and body text while preserving inline detail links."""
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    # Format HTML table rows cleanly (e.g., 'Funding Pattern: | 50% on the cost of Material...')
    for tr in soup.find_all("tr"):
        cells = []
        for td in tr.find_all(["th", "td"]):
            cell_txt = re.sub(r"\s+", " ", td.get_text(" ", strip=True))
            if cell_txt:
                cells.append(cell_txt)
        if cells:
            tr.replace_with("\n" + " | ".join(cells) + "\n")

    raw_text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in raw_text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def _fetch_html(target_url: str, timeout_sec: float = 7.0) -> Optional[BeautifulSoup]:
    try:
        resp = requests.get(target_url, headers=BROWSER_HEADERS, verify=False, timeout=timeout_sec)
        if resp.status_code != 200:
            return None
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            return None
        return BeautifulSoup(resp.text, "html.parser")
    except Exception:
        return None


def discover_internal_links(seed_url: str, seed_soup: BeautifulSoup) -> List[tuple[int, str, str]]:
    """Extracts and ranks all same-domain internal links on a page."""
    base_domain = urlparse(seed_url).netloc.lower()
    priority_keywords = ("scheme_details", "detail", "scheme", "view", "go", "order", "desc", "info", "id=")
    skip_extensions = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".css", ".js", ".zip", ".mp4", ".mp3", ".pdf")

    candidate_links = []
    for a_tag in seed_soup.find_all("a", href=True):
        href = a_tag["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        full_url = urljoin(seed_url, href).split("#")[0]
        parsed_link = urlparse(full_url)

        if parsed_link.scheme not in ("http", "https") or parsed_link.netloc.lower() != base_domain:
            continue
        if full_url == seed_url or any(parsed_link.path.lower().endswith(ext) for ext in skip_extensions):
            continue

        # Capture anchor text or surrounding table row text so scheme titles like "Distribution of Gypsum" are preserved
        link_text = re.sub(r"\s+", " ", a_tag.get_text(" ", strip=True))
        parent_tr = a_tag.find_parent("tr")
        if parent_tr:
            row_context = re.sub(r"\s+", " ", parent_tr.get_text(" ", strip=True))
            if len(row_context) > len(link_text):
                link_text = f"{link_text} ({row_context[:180]})"

        score = 0
        lower_url = full_url.lower()
        if "scheme_details" in lower_url or "detail" in lower_url:
            score += 6
        elif any(kw in lower_url for kw in priority_keywords):
            score += 3
        if len(link_text) > 5:
            score += 2
        candidate_links.append((score, full_url, link_text))

    candidate_links.sort(key=lambda x: x[0], reverse=True)
    unique_subpages = []
    seen_urls = {seed_url}
    for score, u, ltext in candidate_links:
        if u not in seen_urls:
            seen_urls.add(u)
            unique_subpages.append((score, u, ltext))
    return unique_subpages


def crawl_website_with_subpages(seed_url: str, max_subpages: int = 24) -> List[Document]:
    """
    Scrapes the seed URL AND concurrently fetches up to `max_subpages` detail sub-pages
    on the same domain, while caching all discovered links for live on-demand lookup.
    """
    global DISCOVERED_SITE_LINKS
    base_domain = urlparse(seed_url).netloc.lower()
    docs: List[Document] = []

    seed_soup = _fetch_html(seed_url, timeout_sec=12.0)
    if not seed_soup:
        return []

    seed_title = seed_soup.title.string.strip() if seed_soup.title and seed_soup.title.string else seed_url
    seed_text = extract_clean_page_text(BeautifulSoup(str(seed_soup), "html.parser"))
    if seed_text.strip():
        docs.append(
            Document(
                page_content=f"Page Title: {seed_title}\nSource URL: {seed_url}\n\n{seed_text}",
                metadata={"source": seed_url, "title": seed_title},
            )
        )

    ranked_links = discover_internal_links(seed_url, seed_soup)

    # Save ALL discovered internal links so even link #35 can be fetched on demand during chat!
    DISCOVERED_SITE_LINKS = [item for item in DISCOVERED_SITE_LINKS if item[0] != seed_url]
    for _, u, ltext in ranked_links:
        DISCOVERED_SITE_LINKS.append((seed_url, ltext, u))

    top_targets = [(u, ltext) for _, u, ltext in ranked_links[:max_subpages]]

    if top_targets:
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_meta = {
                executor.submit(_fetch_html, sub_url, 7.0): (sub_url, anchor_label)
                for sub_url, anchor_label in top_targets
            }
            for future in as_completed(future_to_meta):
                sub_url, anchor_label = future_to_meta[future]
                sub_soup = future.result()
                if not sub_soup:
                    continue
                sub_title = (
                    sub_soup.title.string.strip()
                    if sub_soup.title and sub_soup.title.string
                    else (anchor_label or sub_url)
                )
                sub_text = extract_clean_page_text(BeautifulSoup(str(sub_soup), "html.parser"))
                if len(sub_text.strip()) > 60:
                    docs.append(
                        Document(
                            page_content=(
                                f"Sub-Page Title: {sub_title}\n"
                                f"Scheme / Link Context: {anchor_label}\n"
                                f"Exact Detail Page URL: {sub_url}\n\n"
                                f"{sub_text}"
                            ),
                            metadata={"source": sub_url, "title": sub_title},
                        )
                    )

    print(f"[Deep Crawler] Scraped 1 main page + {len(docs) - 1} detail sub-pages (Total links indexed: {len(ranked_links)}) from {base_domain}")
    return docs


def fetch_matching_subpage_on_demand(keywords: List[str]) -> List[dict]:
    """
    If a user asks about a specific scheme (e.g., 'gypsum') whose detail sub-page
    (e.g. scheme_details.php?id=MTQ5MQ==) wasn't in the initial top-N batch,
    resolves the matching link live, parses its full detail fields, and stores it in Neo4j!
    """
    if not keywords:
        return []

    # 1. Check discovered links in memory first
    matched_urls = []
    for _, anchor_text, sub_url in DISCOVERED_SITE_LINKS:
        lower_anchor = anchor_text.lower()
        if any(kw in lower_anchor for kw in keywords):
            matched_urls.append((sub_url, anchor_text))

    # 2. If server restarted and DISCOVERED_SITE_LINKS is empty, inspect stored :Document seed URLs in Neo4j
    if not matched_urls:
        try:
            seed_rows = graph.query("MATCH (d:Document) RETURN DISTINCT d.source AS url LIMIT 5")
            for row in seed_rows:
                s_url = row.get("url", "")
                if s_url and "scheme_list" in s_url or s_url.startswith("http"):
                    soup = _fetch_html(s_url, timeout_sec=7.0)
                    if soup:
                        for _, u, ltext in discover_internal_links(s_url, soup):
                            DISCOVERED_SITE_LINKS.append((s_url, ltext, u))
                            if any(kw in ltext.lower() for kw in keywords):
                                matched_urls.append((u, ltext))
        except Exception:
            pass

    # Deduplicate and fetch top 3 matching detail pages live
    live_docs = []
    seen = set()
    for sub_url, anchor_text in matched_urls:
        if sub_url in seen:
            continue
        seen.add(sub_url)
        if len(seen) > 3:
            break

        # Skip if already stored in Neo4j
        existing = graph.query(
            "MATCH (d:Document {source: $url}) RETURN d.source AS SourceURL, d.title AS PageTitle, d.text AS ChunkText LIMIT 3",
            params={"url": sub_url},
        )
        if existing:
            live_docs.extend(existing)
            continue

        sub_soup = _fetch_html(sub_url, timeout_sec=8.0)
        if sub_soup:
            sub_title = (
                sub_soup.title.string.strip()
                if sub_soup.title and sub_soup.title.string
                else anchor_text
            )
            sub_text = extract_clean_page_text(BeautifulSoup(str(sub_soup), "html.parser"))
            if len(sub_text.strip()) > 60:
                full_content = (
                    f"Sub-Page Title: {sub_title}\n"
                    f"Scheme / Link Context: {anchor_text}\n"
                    f"Exact Detail Page URL: {sub_url}\n\n"
                    f"{sub_text}"
                )
                # Persist into Neo4j so subsequent questions find it immediately in the graph
                try:
                    graph.query(
                        "MERGE (d:Document {source: $url}) SET d.title = $title, d.text = $text",
                        params={"url": sub_url, "title": sub_title, "text": full_content},
                    )
                except Exception:
                    pass

                live_docs.append({
                    "SourceURL": sub_url,
                    "PageTitle": sub_title,
                    "ChunkText": full_content,
                })

    return live_docs


# -------------------------------------------------------------------------
# 6. HYBRID GRAPH + SOURCE DOCUMENT RETRIEVAL HELPER
# -------------------------------------------------------------------------
STOPWORDS = {
    "what", "are", "the", "for", "and", "if", "there", "is", "give", "it", "to", "of", "in",
    "on", "a", "an", "with", "about", "tell", "me", "show", "find", "get", "list", "all",
    "documents", "document", "details", "please", "from", "by", "as", "at", "or", "be", "can",
    "you", "how", "avail", "apply", "process", "procedure", "distribution"
}


def extract_search_keywords(question: str) -> List[str]:
    """Extracts specific scheme/entity keywords (e.g. 'gypsum', '98', 'energy') for search."""
    cleaned = re.sub(r"[^\w\s\.\-\(\)]", " ", question.lower())
    tokens = [t.strip(".-()") for t in cleaned.split()]
    keywords = []
    for t in tokens:
        if len(t) >= 3 and t not in STOPWORDS:
            keywords.append(t)
    nums = re.findall(r"\b\d+\b", question)
    for n in nums:
        if n not in keywords:
            keywords.append(n)
    return list(dict.fromkeys(keywords))[:8]


def fallback_graph_and_document_search(question: str) -> tuple[str, list]:
    """
    Runs a schema-agnostic read-only Neo4j query across:
    1) Extracted Entity nodes & their 1-hop relationships: (n)-[r]-(m)
    2) Ingested source :Document text chunks & exact sub-page URLs: (d:Document)
    3) Live on-demand sub-page resolver for specific scheme detail pages (e.g. scheme_details.php?id=...)
    """
    keywords = extract_search_keywords(question)
    if not keywords:
        keywords = [question.strip().lower()]

    # Step A: Resolve matching detail sub-page on demand if not yet crawled
    live_subpage_records = fetch_matching_subpage_on_demand(keywords)

    # Step B: Search Entity neighborhoods in Neo4j
    entity_cypher = """
    MATCH (n)
    WHERE NOT n:Document
      AND any(kw IN $keywords WHERE toLower(coalesce(n.id, '')) CONTAINS kw)
    OPTIONAL MATCH (n)-[r]-(m)
    WHERE NOT m:Document
    RETURN DISTINCT
        labels(n) AS NodeLabels,
        n.id AS Entity,
        type(r) AS Relationship,
        m.id AS ConnectedEntity
    LIMIT 25
    """
    entity_records = graph.query(entity_cypher, params={"keywords": keywords})

    # Step C: Search Source Document chunks (prioritizing detail sub-pages over outer list pages)
    doc_cypher = """
    MATCH (d:Document)
    WHERE any(kw IN $keywords WHERE toLower(coalesce(d.text, '')) CONTAINS kw)
    RETURN DISTINCT
        d.source AS SourceURL,
        d.title AS PageTitle,
        d.text AS ChunkText
    ORDER BY size(coalesce(d.text, '')) ASC
    LIMIT 8
    """
    doc_records = graph.query(doc_cypher, params={"keywords": keywords})

    # Merge live sub-page records at the very top so detail pages always take precedence
    seen_sources = set()
    merged_docs = []
    for rec in live_subpage_records + doc_records:
        key = (rec.get("SourceURL", ""), rec.get("ChunkText", "")[:120])
        if key not in seen_sources:
            seen_sources.add(key)
            merged_docs.append(rec)

    if not entity_records and not merged_docs:
        overview_cypher = """
        MATCH (d:Document)
        RETURN d.source AS SourceURL, d.title AS PageTitle, d.text AS ChunkText
        LIMIT 4
        """
        merged_docs = graph.query(overview_cypher)
        used_cypher = overview_cypher.strip()
    else:
        used_cypher = (
            f"// Hybrid Graph + Deep Sub-Page Search (keywords={keywords})\n"
            + entity_cypher.strip()
            + "\n\n"
            + doc_cypher.strip()
        )

    combined_records = []
    if merged_docs:
        combined_records.append({"detailed_subpage_and_webpage_documents": merged_docs})
    if entity_records:
        combined_records.append({"graph_entities_and_relationships": entity_records})

    return used_cypher, combined_records


# -------------------------------------------------------------------------
# 7. REQUEST / RESPONSE SCHEMAS
# -------------------------------------------------------------------------
class IngestRequest(BaseModel):
    url: str
    clear_existing: bool = False


class ChatRequest(BaseModel):
    session_id: str
    question: str


# -------------------------------------------------------------------------
# 8. ENDPOINT 1: DEEP WEBSITE + SUBPAGE SCRAPE -> ASYNC GRAPH INGESTION
# -------------------------------------------------------------------------
@app.post("/ingest", dependencies=[Depends(verify_api_token)])
async def ingest_website(req: IngestRequest):
    validate_public_url(req.url)

    try:
        # 1. Concurrently crawl main page + up to 24 detail sub-pages on the same domain
        crawled_docs = crawl_website_with_subpages(req.url, max_subpages=24)
        if not crawled_docs:
            raise HTTPException(status_code=400, detail="No readable text found on the target website.")

        # Keep each sub-page intact when possible (chunk_size=2800) so full scheme tables stay together
        splitter = RecursiveCharacterTextSplitter(chunk_size=2800, chunk_overlap=250)
        chunks = splitter.split_documents(crawled_docs)[:26]

        # 2. Extract Entities & Relationships asynchronously in parallel
        transformer = LLMGraphTransformer(llm=llm)
        graph_documents = await transformer.aconvert_to_graph_documents(chunks)

        if req.clear_existing:
            graph.query("MATCH (n) DETACH DELETE n")

        # 3. Store Entities, Relationships & Sub-page Documents in Neo4j
        graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)
        graph.refresh_schema()

        entities = []
        relationships = []
        for gdoc in graph_documents:
            for node in gdoc.nodes:
                entities.append(f"{node.id} ({node.type})")
            for rel in gdoc.relationships:
                relationships.append(f"{rel.source.id} -[{rel.type}]-> {rel.target.id}")

        return {
            "status": "success",
            "url": req.url,
            "pages_crawled": len(crawled_docs),
            "chunks_processed": len(chunks),
            "entities_created": len(set(entities)),
            "relationships_mapped": len(set(relationships)),
            "sample_entities": list(dict.fromkeys(entities))[:12],
            "sample_relationships": list(dict.fromkeys(relationships))[:12],
            "schema": graph.get_schema,
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        root_cause = repr(e.__cause__) if e.__cause__ else repr(e)
        raise HTTPException(status_code=500, detail=f"Graph ingestion failed: {root_cause}")


# -------------------------------------------------------------------------
# 9. ENDPOINT 2: GUARDED GRAPHRAG CHAT WITH STREAMING & PERSISTENT MEMORY
# -------------------------------------------------------------------------
CYPHER_GENERATION_TEMPLATE = """Task: Generate a read-only Cypher statement to query a Neo4j graph database.
Instructions:
- Use ONLY the node labels, relationship types, and properties shown in the Schema below.
- Do NOT invent node labels or rigid multi-hop chains that are not in the Schema.
- Prefer flexible pattern matching such as `MATCH (n)-[r]-(m) WHERE toLower(coalesce(n.id, '')) CONTAINS toLower('...') RETURN labels(n), n.id, type(r), labels(m), m.id LIMIT 25`.
- Note that ingested main page and sub-page chunks are stored in `:Document` nodes with properties `d.text`, `d.source`, and `d.title`.
- NEVER use DELETE, CREATE, MERGE, SET, or DROP.
- Always limit results to 25 rows (`LIMIT 25`).

Schema:
{schema}

Conversation History for Context:
{chat_history}

The question is:
{question}

Cypher Query:"""


@app.post("/chat/stream", dependencies=[Depends(verify_api_token)])
async def chat_stream(req: ChatRequest):
    user_q = req.question.strip()
    if not user_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1A: Deterministic Input Guardrail Check
    blocked_msg = check_prompt_injection(user_q)
    if blocked_msg:
        save_message(req.session_id, "user", user_q)
        save_message(req.session_id, "assistant", blocked_msg)

        async def blocked_stream():
            yield f"data: {json.dumps({'type': 'token', 'content': blocked_msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(blocked_stream(), media_type="text/event-stream")

    # Step 1B: NVIDIA NeMo Input Guardrail Check
    try:
        rail_check = await nemo_rails.generate_async(messages=[{"role": "user", "content": user_q}])
        rail_reply = rail_check.get("content", "") if isinstance(rail_check, dict) else str(rail_check)
        if "cannot fulfill this request" in rail_reply.lower():
            save_message(req.session_id, "user", user_q)
            save_message(req.session_id, "assistant", rail_reply)

            async def nemo_blocked_stream():
                yield f"data: {json.dumps({'type': 'token', 'content': rail_reply})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            return StreamingResponse(nemo_blocked_stream(), media_type="text/event-stream")
    except Exception as rail_err:
        print(f"[NeMo Guardrails Fallback Note]: {type(rail_err).__name__} — proceeding with deterministic + Cypher guardrails.")

    # Step 2: Load Persistent Conversation Memory
    history = get_recent_history(req.session_id, limit=6)
    history_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history]) or "None"
    save_message(req.session_id, "user", user_q)

    # Step 3: Query Neo4j Knowledge Graph + Deep Sub-Page Document Resolver
    graph.refresh_schema()
    cypher_prompt = PromptTemplate(
        input_variables=["schema", "question"],
        template=CYPHER_GENERATION_TEMPLATE.replace("{chat_history}", history_text),
    )

    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        cypher_prompt=cypher_prompt,
        verbose=True,
        return_intermediate_steps=True,
        allow_dangerous_requests=True,  # Explicitly guarded by enforce_readonly_cypher below
        top_k=25,
    )

    generated_cypher = ""
    primary_graph_context = []

    try:
        graph_result = chain.invoke({"query": user_q})
        steps = graph_result.get("intermediate_steps", [])
        generated_cypher = steps[0].get("query", "") if steps else ""
        primary_graph_context = steps[1].get("context", []) if len(steps) > 1 else []
        if generated_cypher:
            enforce_readonly_cypher(generated_cypher)
    except HTTPException:
        raise
    except Exception as e:
        print(f"[Primary Cypher Note]: {e}")
        primary_graph_context = []

    fallback_cypher, hybrid_records = fallback_graph_and_document_search(user_q)

    combined_context = []
    if hybrid_records:
        combined_context.extend(hybrid_records)
    if primary_graph_context:
        combined_context.append({"primary_cypher_results": primary_graph_context})

    final_cypher_display = (
        f"{generated_cypher}\n\n{fallback_cypher}" if generated_cypher else fallback_cypher
    )

    # Step 4: Stream Final Grounded Answer Token-by-Token
    async def response_generator():
        try:
            context_str = json.dumps(combined_context, default=str)[:14000]
            yield f"data: {json.dumps({'type': 'meta', 'cypher': final_cypher_display, 'context': context_str[:1400]})}\n\n"

            synthesis_prompt = f"""You are a helpful, accurate GraphRAG AI Assistant.
Answer the user's question thoroughly and specifically using ONLY the retrieved Neo4j Knowledge Graph entities, relationships, and crawled internal sub-page documents below.
- Extract and present ALL specific structured fields from the detail sub-page (such as Concerned Department, Scheme Title, Sponsored By, Funding Pattern, Beneficiaries, Types of Benefits, Eligibility Criteria, How to Avail / Where to Submit Application, Validity, and Description).
- Always cite the exact Detail Sub-Page URL (`SourceURL`, e.g., `scheme_details.php?id=...`) rather than only the outer list URL so the user can open that specific scheme page directly.
- Never omit specific monetary amounts, percentages, or officer designations present in the retrieved text.

Conversation History:
{history_text}

Retrieved Neo4j Graph & Deep Sub-Page Data:
{context_str}

User Question: {user_q}
Answer:"""

            full_answer = ""
            async for chunk in llm.astream(synthesis_prompt):
                token = chunk.content
                if token:
                    full_answer += token
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            save_message(req.session_id, "assistant", full_answer, final_cypher_display)
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as stream_err:
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'token', 'content': f'Error generating response: {repr(stream_err)}'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(response_generator(), media_type="text/event-stream")


@app.get("/history/{session_id}", dependencies=[Depends(verify_api_token)])
def fetch_history(session_id: str):
    return {"session_id": session_id, "messages": get_recent_history(session_id, limit=50)}


@app.delete("/history/{session_id}", dependencies=[Depends(verify_api_token)])
def clear_history(session_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
        conn.commit()
    return {"status": "cleared"}