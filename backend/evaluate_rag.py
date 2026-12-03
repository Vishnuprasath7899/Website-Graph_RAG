import os
from dotenv import load_dotenv
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_openai import ChatOpenAI

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

def evaluate_graph_rag(question: str):
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        return_intermediate_steps=True,
        allow_dangerous_requests=True,
    )

    res = chain.invoke({"query": question})
    actual_output = res["result"]
    steps = res.get("intermediate_steps", [])
    retrieved_context = [str(steps[1].get("context", ""))] if len(steps) > 1 else ["No context"]

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=retrieved_context,
    )

    faithfulness = FaithfulnessMetric(threshold=0.7, model="gpt-4o-mini")
    relevancy = AnswerRelevancyMetric(threshold=0.7, model="gpt-4o-mini")

    faithfulness.measure(test_case)
    relevancy.measure(test_case)

    print(f"Question: {question}")
    print(f"Answer: {actual_output}")
    print(f"Faithfulness Score: {faithfulness.score:.2f} | Reason: {faithfulness.reason}")
    print(f"Relevancy Score:    {relevancy.score:.2f} | Reason: {relevancy.reason}")

    assert_test(test_case, [faithfulness, relevancy])

if __name__ == "__main__":
    evaluate_graph_rag("What are the main products, services, or entities mentioned on this website?")