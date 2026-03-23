# Graph RAG Demonstration with LangChain

A comprehensive demonstration of **Graph RAG** (Retrieval-Augmented Generation) using LangChain and the `langchain-graph-retriever` package. This project shows how combining vector similarity search with graph-based metadata traversal produces higher-quality retrieval and more accurate answers than traditional RAG systems.

---

## Table of Contents

- [Overview](#overview)
- [What is Graph RAG?](#what-is-graph-rag)
- [Traditional RAG vs. Graph RAG](#traditional-rag-vs-graph-rag)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Component Deep Dive](#component-deep-dive)
- [Sample Queries & Expected Output](#sample-queries--expected-output)
- [Customization Guide](#customization-guide)
- [Production Considerations](#production-considerations)
- [Troubleshooting](#troubleshooting)
- [References](#references)

---

## Overview

This demo implements a Graph RAG pipeline that:

1. **Indexes** documents (animal facts) with structured metadata (`habitat`, `origin`, `type`)
2. **Retrieves** context via a two-phase process: vector similarity + graph traversal
3. **Generates** answers using an LLM grounded in the retrieved context

The sample corpus contains 10 animal documents. Documents are implicitly connected in a graph where edges represent shared metadata values—for example, capybara and heron are linked because both have `habitat=wetlands`.

---

## What is Graph RAG?

Graph RAG extends traditional RAG by treating your document store as a graph:

- **Nodes**: Documents (or chunks)
- **Edges**: Shared metadata values that connect documents

When answering a question:

1. **Seed retrieval**: Find the document(s) most semantically similar to the query (vector search)
2. **Graph traversal**: From those seeds, traverse to documents that share relevant metadata
3. **Context assembly**: Combine retrieved documents into a context window for the LLM

This approach leverages **structural relationships** in your data, not just semantic similarity, leading to more relevant context and better answers for relationship-focused questions.

---

## Traditional RAG vs. Graph RAG

| Aspect | Traditional RAG | Graph RAG |
|--------|------------------|-----------|
| **Retrieval** | Vector similarity only | Vector search + graph traversal |
| **Structure** | Flat document store | Documents linked by metadata |
| **Relationship handling** | Weak (similar text only) | Strong (explicit metadata links) |
| **Explainability** | "Similar embeddings" | "Same habitat/origin" |
| **Best for** | General Q&A | Relationship- and context-heavy questions |

### Example: "What animals could be found near a capybara?"

**Traditional RAG** might return:
- Guinea pig (similar: rodent, social)
- Iguana (similar: South American reptile)
- Hippopotamus (similar: semi-aquatic, large)

These are semantically similar but may not share the capybara's actual habitat (South American wetlands).

**Graph RAG** returns:
- Heron, crocodile, frog, duck (same `habitat=wetlands`)
- Iguana, jaguar, parrot (same `origin=south america`)

These are animals that genuinely coexist with capybaras in the same ecosystems.

---

## Prerequisites

- **Python**: 3.10 or higher
- **OpenAI API key**: Required for embeddings and chat model
- **Network**: Internet access for OpenAI API calls

---

## Installation

### 1. Clone or navigate to the project

```bash
cd c:\Users\18623\Desktop\PhiAi\GraphRAG
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Dependencies installed

| Package | Purpose |
|---------|---------|
| `langchain` | Core LangChain framework |
| `langchain-openai` | OpenAI embeddings and chat models |
| `langchain-core` | Base abstractions (documents, prompts, runnables) |
| `langchain-graph-retriever` | Graph RAG retriever and traversal strategies |
| `python-dotenv` | Load environment variables from `.env` |

---

## Configuration

### Environment variables

Create a `.env` file in the project root (or set variables in your environment):

```env
# Required
OPENAI_API_KEY=sk-your-openai-api-key-here

# Optional (defaults used if not set)
# OPENAI_MODEL=gpt-4o-mini
# OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### API key setup

1. Obtain an API key from [OpenAI Platform](https://platform.openai.com/api-keys)
2. Add it to `.env` as shown above
3. Ensure `.env` is in `.gitignore` and never committed

---

## Usage

### Run the demo

```bash
python graph_rag_demo.py
```

### What happens

1. **Startup**: Loads 10 animal documents, builds the vector store and graph retriever
2. **Sample query**: Runs "What animals could be found near a capybara?" and prints:
   - Documents retrieved via graph traversal (with metadata)
   - Generated LLM answer
3. **Interactive mode**: Prompts for more questions; type `quit`, `exit`, or `q` to stop

### Example session

```
============================================================
Graph RAG Demonstration with LangChain
============================================================

--- Sample Query: 'What animals could be found near a capybara?' ---

1. Graph RAG Retrieval (traverses via habitat/origin):
   - capybara: wetlands / south america
   - heron: wetlands / global
   - crocodile: wetlands / tropical
   - frog: wetlands / global
   - duck: wetlands / global
   - iguana: rainforest / south america

2. Generated Answer:
   Based on the context, animals that could be found near a capybara include...

============================================================
Ask questions about the animals (type 'quit' to exit)
============================================================

Question: What Australian animals are in the dataset?
Answer: The dataset includes koalas and kangaroos...
```

---

## Project Structure

```
GraphRAG/
├── graph_rag_demo.py    # Main demo script
├── requirements.txt    # Python dependencies
├── README.md            # This file
└── .env                 # API keys (create locally, do not commit)
```

### `graph_rag_demo.py` — key functions

| Function | Description |
|----------|-------------|
| `create_sample_documents()` | Builds 10 `Document` objects with `habitat`, `origin`, `type` metadata |
| `build_graph_rag_chain()` | Creates vector store, graph retriever, prompt, and RAG chain |
| `main()` | Runs demo query, prints results, and starts interactive loop |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         User Question                                    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      GraphRetriever.invoke(query)                        │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Step 1: Vector similarity search (start_k=1)                     │   │
│  │         → Find best-matching document (e.g., capybara)            │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                     │
│                                    ▼                                     │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Step 2: Graph traversal (max_depth=2)                            │   │
│  │         edges: [("habitat","habitat"), ("origin","origin")]      │   │
│  │         → Traverse to docs sharing habitat or origin             │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                     │
│                                    ▼                                     │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Step 3: Select up to k=6 documents                               │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      format_docs(documents)                              │
│                      → Concatenate as context string                     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      ChatPromptTemplate                                  │
│                      System: "Answer based on context..."                │
│                      Human: "{question}"                                 │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      ChatOpenAI (gpt-4o-mini)                            │
│                      → Generate answer                                   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      StrOutputParser → Final Answer                      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Component Deep Dive

### 1. Document structure

Each document has:

- **`page_content`**: Text description of the animal
- **`metadata`**: `habitat`, `origin`, `type`, `id`

Example:

```python
Document(
    page_content="Capybaras are the largest rodents...",
    metadata={"habitat": "wetlands", "origin": "south america", "type": "mammal", "id": "capybara"}
)
```

### 2. InMemoryVectorStore

- Stores documents and their embeddings in memory
- Uses cosine similarity for retrieval
- No persistence; data is lost when the process exits
- Suitable for demos; use AstraDB, Chroma, or OpenSearch for production

### 3. GraphRetriever parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `store` | `InMemoryVectorStore` | Vector store to search and traverse |
| `edges` | `[("habitat","habitat"), ("origin","origin")]` | Pairs of metadata keys that form edges between documents with matching values |
| `strategy` | `Eager(...)` | Traversal strategy |

### 4. Eager strategy parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `k` | `6` | Maximum number of documents to return |
| `start_k` | `1` | Number of seed documents from vector search |
| `max_depth` | `2` | Maximum graph traversal depth from seeds |

### 5. RAG chain flow

```python
question → graph_retriever → format_docs → prompt → llm → answer
```

The chain uses LangChain's LCEL (`|` operator) to compose: retriever → formatter → prompt → model → parser.

---

## Sample Queries & Expected Output

| Query | Expected retrieval behavior | Answer focus |
|-------|-----------------------------|--------------|
| "What animals could be found near a capybara?" | Seeds on capybara; traverses via wetlands + south america | Heron, crocodile, frog, duck, iguana, jaguar, parrot |
| "What Australian animals are in the dataset?" | Seeds on australia-related docs; traverses via origin | Koala, kangaroo |
| "Tell me about rainforest animals" | Seeds on rainforest; traverses via habitat | Iguana, jaguar, parrot |

---

## Customization Guide

### Add new documents

Extend `animals_data` in `create_sample_documents()`:

```python
{
    "id": "sloth",
    "text": "Sloths are slow-moving mammals...",
    "metadata": {"habitat": "rainforest", "origin": "south america", "type": "mammal"},
}
```

### Change graph edges

Add or modify edges in `GraphRetriever`:

```python
edges=[
    ("habitat", "habitat"),
    ("origin", "origin"),
    ("type", "type"),   # Link documents of same animal type
]
```

### Adjust retrieval behavior

- **More documents**: Increase `k` (e.g., `k=10`)
- **Deeper traversal**: Increase `max_depth` (e.g., `max_depth=3`)
- **Multiple seeds**: Increase `start_k` (e.g., `start_k=3`)

### Use a different vector store

For Chroma (persistent, local):

```bash
pip install "langchain-graph-retriever[chroma]"
```

```python
from langchain_chroma import Chroma
from langchain_graph_retriever.transformers import ShreddingTransformer

shredder = ShreddingTransformer()
vector_store = Chroma.from_documents(
    documents=list(shredder.transform_documents(documents)),
    embedding=embeddings,
    collection_name="animals",
)
# Use ChromaAdapter with GraphRetriever (see DataStax docs)
```

---

## Production Considerations

| Aspect | Demo | Production |
|--------|------|------------|
| **Vector store** | InMemoryVectorStore | AstraDB, Chroma, OpenSearch |
| **Persistence** | None | Persistent indexes |
| **Scalability** | Single process | Distributed, sharded |
| **Metadata** | Simple key-value | Indexed for traversal |
| **Embeddings** | OpenAI text-embedding-3-small | Consider caching, batching |
| **Error handling** | Minimal | Retries, fallbacks, logging |

---

## Troubleshooting

### `OPENAI_API_KEY` not found

- Ensure `.env` exists in the project root
- Or set `OPENAI_API_KEY` in your environment
- Check that `python-dotenv` is installed

### Import errors for `graph_retriever` or `langchain_graph_retriever`

```bash
pip install -U langchain-graph-retriever
```

### No documents retrieved / empty context

- Verify documents have metadata matching your `edges`
- Ensure `habitat` and `origin` are present and consistent (e.g., lowercase)
- Check `start_k` and `max_depth` are sufficient

### Slow first query

- First run embeds the query and may take a few seconds
- Subsequent queries reuse the loaded vector store

### Rate limits

- OpenAI enforces rate limits; add retries or use a higher tier if needed

---

## References

- [LangChain Graph RAG Integration](https://python.langchain.com/docs/integrations/retrievers/graph_rag) — Official LangChain docs
- [DataStax Graph RAG Guide](https://datastax.github.io/graph-rag/) — Detailed API reference, adapters, strategies
- [From Local to Global: A Graph RAG Approach](https://arxiv.org/pdf/2404.16130) — Microsoft research paper on Graph RAG concepts

---

## License

This demonstration is provided as-is for educational purposes.
