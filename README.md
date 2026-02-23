# RAG Pipeline

A ZeroCourse project for Course 16.2: Large Language Models and AI Engineering.

## What You'll Build

Implement a retrieval-augmented generation (RAG) pipeline from scratch in plain Python. No LangChain, no ChromaDB, no vector databases. You'll learn the core concepts: document chunking, embedding, vector storage/search, prompt augmentation, and retrieval evaluation -- all built by hand.

### Classes and Methods

| Class | Method | Description |
|-------|--------|-------------|
| `DocumentChunker` | `fixed_size_chunks(text, chunk_size, overlap)` | Split text into fixed-size character chunks with overlap |
| `DocumentChunker` | `sentence_chunks(text, max_chunk_size)` | Split text into sentence-based chunks |
| `DocumentChunker` | `paragraph_chunks(text)` | Split text on double newlines |
| `SimpleEmbedder` | `embed(text)` | Create a hash-based embedding vector for text |
| `SimpleEmbedder` | `embed_batch(texts)` | Embed multiple texts at once |
| `VectorStore` | `add(doc_id, text, metadata)` | Add a document with its embedding |
| `VectorStore` | `add_batch(documents)` | Add multiple documents at once |
| `VectorStore` | `cosine_similarity(vec_a, vec_b)` | Compute cosine similarity between two vectors |
| `VectorStore` | `search(query, top_k)` | Find most similar documents to a query |
| `VectorStore` | `count()` | Return number of stored documents |
| `PromptBuilder` | `build(question, context_chunks)` | Build a system/user prompt from question and context |
| `PromptBuilder` | `format_context(chunks)` | Format chunks into numbered context string |
| `RAGPipeline` | `ingest(documents, chunk_method)` | Chunk and store documents |
| `RAGPipeline` | `retrieve(query, top_k)` | Retrieve relevant chunks |
| `RAGPipeline` | `build_prompt(query, top_k)` | Retrieve context and build prompt |
| `RAGPipeline` | `query(question, top_k)` | Full RAG query: retrieve + build prompt |
| `RetrievalEvaluator` | `recall_at_k(retrieved_ids, relevant_ids, k)` | Compute recall@k |
| `RetrievalEvaluator` | `precision_at_k(retrieved_ids, relevant_ids, k)` | Compute precision@k |
| `RetrievalEvaluator` | `average_precision(retrieved_ids, relevant_ids)` | Compute average precision |
| `RetrievalEvaluator` | `mean_average_precision(queries_results)` | Compute MAP across queries |
| `RetrievalEvaluator` | `reciprocal_rank(retrieved_ids, relevant_ids)` | Compute reciprocal rank |

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the tests (they will all fail initially):
   ```bash
   python -m pytest tests/ -v
   ```

3. Open `lib/rag_pipeline.py` and implement each class.

4. Run the tests again to check your progress.

## Tips

- Start with `DocumentChunker` -- it's pure string manipulation and the simplest class.
- Then implement `SimpleEmbedder` -- you just need `hash()`, basic arithmetic, and L2 normalization.
- `VectorStore` depends on `SimpleEmbedder`, so do that next.
- `PromptBuilder` is standalone string formatting -- quick win.
- `RAGPipeline` ties everything together, so save it for after the components work.
- `RetrievalEvaluator` is pure math -- implement it whenever you want a break from the pipeline.
- For `cosine_similarity`, remember: `dot(a,b) / (norm(a) * norm(b))`. Handle zero vectors.
- For `sentence_chunks`, split on `. `, `! `, `? ` (sentence-ending punctuation followed by space).

## Running Tests

```bash
python -m pytest tests/ -v                              # Run all tests
python -m pytest tests/ -v -k "TestDocumentChunker"     # Run one test class
python -m pytest tests/ -v -k "test_embed_normalized"   # Run one specific test
```
