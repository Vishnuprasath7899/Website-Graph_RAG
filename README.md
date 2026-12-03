🌐 Website GraphRAG Chatbot (Website-Graph_RAG)
An end-to-end Graph Retrieval-Augmented Generation (GraphRAG) web application that crawls public websites (including internal detail sub-pages), extracts entities and relationships into a Neo4j Knowledge Graph, and provides a guarded, streaming Streamlit + FastAPI conversational assistant with persistent session memory.

🏗️ Architecture Overview
Deep Same-Domain Web Crawler (BeautifulSoup + ThreadPoolExecutor):

Scrapes a seed URL and concurrently crawls same-domain internal detail sub-pages (such as scheme detail pages and Government Order pages), normalizing HTML tables into clean text chunks tagged with exact sub-page SourceURL metadata.

Includes an On-Demand Sub-Page Resolver during chat that dynamically fetches, parses, and persists unindexed detail links matching user queries.

Knowledge Graph Construction (LangChain + OpenAI + Neo4j):

Uses LLMGraphTransformer (gpt-4o-mini) to extract structured entities and relationships and stores them alongside :Document source chunks in Neo4j.

Hybrid Graph + Document Retrieval Engine:

Combines GraphCypherQAChain (schema-aware read-only Cypher generation) with a schema-agnostic keyword fallback across Neo4j entity neighborhoods (n)-[r]-(m) and :Document chunks so queries return exact field-level details and sub-page citations.

Multi-Layer Security & Guardrails:

SSRF Prevention: Blocks private, loopback, and non-HTTP(S) URLs during ingestion.

Input Guardrails: Combines deterministic prompt-injection/jailbreak filtering with NVIDIA NeMo Guardrails.

Read-Only Cypher Enforcement: Blocks destructive or write Cypher clauses (DELETE, DETACH, DROP, CREATE, MERGE, SET).

API Token Authentication & Strict CORS: Secures FastAPI endpoints via X-API-Token headers.

Streaming UI & Persistent Memory (Streamlit + FastAPI + SQLite):

Streams responses token-by-token via Server-Sent Events (SSE), displays generated Cypher queries and graph context, and persists multi-turn conversation history in SQLite.

🛠️ Tech Stack
Frontend: Streamlit

Backend API: FastAPI, Uvicorn, HTTPX

LLM & Orchestration: LangChain (langchain-openai, langchain-experimental, langchain-neo4j), OpenAI (gpt-4o-mini)

Graph Database: Neo4j

Guardrails & Evaluation: NVIDIA NeMo Guardrails, DeepEval

Storage & Scraping: SQLite, BeautifulSoup4, Requests