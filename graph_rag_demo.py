"""
Graph RAG Demonstration using LangChain

This demo shows how Graph RAG combines:
1. Vector similarity search - find semantically similar documents
2. Graph traversal - explore connected documents via metadata (habitat, origin)
3. RAG generation - use retrieved context to answer questions

Unlike traditional RAG that only uses similarity, Graph RAG leverages structural
relationships in your data for better retrieval quality.
"""

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Graph RAG components
from langchain_graph_retriever import GraphRetriever
from graph_retriever.strategies import Eager


def create_sample_documents() -> list[Document]:
    """
    Create sample documents about animals with metadata for graph traversal.
    Documents are linked by shared 'habitat' and 'origin' metadata.
    """
    animals_data = [
        {
            "id": "capybara",
            "text": "Capybaras are the largest rodents in the world and are highly social animals. "
            "They live in groups near water bodies throughout South America.",
            "metadata": {"habitat": "wetlands", "origin": "south america", "type": "mammal"},
        },
        {
            "id": "heron",
            "text": "Herons are wading birds known for their long legs and necks, often seen "
            "near water. They hunt fish and amphibians in wetland habitats.",
            "metadata": {"habitat": "wetlands", "origin": "global", "type": "bird"},
        },
        {
            "id": "crocodile",
            "text": "Crocodiles are large reptiles with powerful jaws and a long lifespan, "
            "often living over 70 years. They inhabit rivers and wetlands in tropical regions.",
            "metadata": {"habitat": "wetlands", "origin": "tropical", "type": "reptile"},
        },
        {
            "id": "frog",
            "text": "Frogs are amphibians known for their jumping ability and croaking sounds. "
            "They thrive in ponds, marshes, and rainforest wetlands.",
            "metadata": {"habitat": "wetlands", "origin": "global", "type": "amphibian"},
        },
        {
            "id": "duck",
            "text": "Ducks are waterfowl birds known for their webbed feet and quacking sounds. "
            "They are common in lakes, ponds, and wetland areas worldwide.",
            "metadata": {"habitat": "wetlands", "origin": "global", "type": "bird"},
        },
        {
            "id": "iguana",
            "text": "Iguanas are large herbivorous lizards often found basking in trees near "
            "water in Central and South America.",
            "metadata": {"habitat": "rainforest", "origin": "south america", "type": "reptile"},
        },
        {
            "id": "jaguar",
            "text": "Jaguars are the largest big cats in the Americas, known for their powerful "
            "build and distinctive rosette patterns. They inhabit rainforests and wetlands.",
            "metadata": {"habitat": "rainforest", "origin": "south america", "type": "mammal"},
        },
        {
            "id": "parrot",
            "text": "Parrots are colorful, intelligent birds found in tropical rainforests. "
            "Many species are native to South America and are known for their ability to mimic speech.",
            "metadata": {"habitat": "rainforest", "origin": "south america", "type": "bird"},
        },
        {
            "id": "koala",
            "text": "Koalas are arboreal marsupials native to Australia. They sleep up to 22 hours "
            "a day and feed exclusively on eucalyptus leaves.",
            "metadata": {"habitat": "forest", "origin": "australia", "type": "mammal"},
        },
        {
            "id": "kangaroo",
            "text": "Kangaroos are iconic Australian marsupials with powerful hind legs for hopping. "
            "They inhabit grasslands and open woodlands.",
            "metadata": {"habitat": "grassland", "origin": "australia", "type": "mammal"},
        },
    ]

    documents = []
    for item in animals_data:
        metadata = {**item["metadata"], "id": item["id"]}
        doc = Document(
            page_content=item["text"],
            metadata=metadata,
        )
        documents.append(doc)

    return documents


def build_graph_rag_chain():
    """Build the Graph RAG retrieval and generation chain."""

    # Load documents
    documents = create_sample_documents()

    # Initialize embeddings and vector store
    embeddings = OpenAIEmbeddings()
    vector_store = InMemoryVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    # Graph Retriever: starts with best-matching doc, traverses to connected docs
    # via shared habitat/origin metadata
    graph_retriever = GraphRetriever(
        store=vector_store,
        edges=[
            ("habitat", "habitat"),  # Connect animals in same habitat
            ("origin", "origin"),     # Connect animals from same region
        ],
        strategy=Eager(k=6, start_k=1, max_depth=2),
    )

    # RAG prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful wildlife expert. Answer the question based only on "
                "the following context. If you cannot answer from the context, say so.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    def format_docs(docs):
        return "\n\n".join(
            f"**{getattr(doc, 'id', doc.metadata.get('id', 'doc'))}**: {doc.page_content}"
            for doc in docs
        )

    # LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # RAG chain
    chain = (
        {"context": graph_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, graph_retriever, documents


def main():
    """Run the Graph RAG demonstration."""
    # Load API key from .env
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        from dotenv import load_dotenv
        load_dotenv(env_path)

    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found. Set it in .env or environment.")
        return

    print("=" * 60)
    print("Graph RAG Demonstration with LangChain")
    print("=" * 60)

    chain, graph_retriever, documents = build_graph_rag_chain()

    # Demo: Graph traversal vs standard retrieval
    print("\n--- Sample Query: 'What animals could be found near a capybara?' ---\n")

    print("1. Graph RAG Retrieval (traverses via habitat/origin):")
    graph_results = graph_retriever.invoke("what animals could be found near a capybara?")
    for doc in graph_results:
        doc_id = getattr(doc, "id", doc.metadata.get("id", "?"))
        print(f"   - {doc_id}: {doc.metadata.get('habitat', '?')} / {doc.metadata.get('origin', '?')}")

    print("\n2. Generated Answer:")
    answer = chain.invoke("What animals could be found near a capybara?")
    print(f"   {answer}")

    # Interactive loop
    print("\n" + "=" * 60)
    print("Ask questions about the animals (type 'quit' to exit)")
    print("=" * 60)

    while True:
        try:
            question = input("\nQuestion: ").strip()
            if not question or question.lower() in ("quit", "exit", "q"):
                break
            answer = chain.invoke(question)
            print(f"\nAnswer: {answer}")
        except KeyboardInterrupt:
            break

    print("\nDemo complete.")


if __name__ == "__main__":
    main()
