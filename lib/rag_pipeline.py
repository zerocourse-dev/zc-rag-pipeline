"""
RAG Pipeline — Retrieval-Augmented Generation from Scratch

Implement the classes below. Each method has a description of what it should do.
Run `python -m pytest tests/ -v` to check your solutions.

Hint: Implement in this order:
  1. DocumentChunker (pure string manipulation)
  2. SimpleEmbedder (hashing + normalization)
  3. VectorStore (uses SimpleEmbedder)
  4. PromptBuilder (string formatting)
  5. RAGPipeline (ties everything together)
  6. RetrievalEvaluator (pure math, independent)
"""

import math


class DocumentChunker:
    """Splits documents into smaller chunks using various strategies."""

    def fixed_size_chunks(self, text, chunk_size=200, overlap=50):
        """Split text into fixed-size character chunks with overlap.

        Slides a window of `chunk_size` characters across the text,
        advancing by `chunk_size - overlap` each step.

        Example:
            >>> chunker = DocumentChunker()
            >>> chunks = chunker.fixed_size_chunks("a" * 500, chunk_size=200, overlap=50)
            >>> len(chunks)  # 3 chunks (or more depending on rounding)

        Args:
            text: The text to split.
            chunk_size: Number of characters per chunk.
            overlap: Number of overlapping characters between consecutive chunks.

        Returns:
            List of strings, each at most chunk_size characters.
        """
        raise NotImplementedError("Implement fixed_size_chunks")

    def sentence_chunks(self, text, max_chunk_size=500):
        """Split text into sentence-based chunks.

        Sentences are split on '. ', '! ', '? ' boundaries (keeping the
        punctuation with the preceding sentence). Greedily groups sentences
        into chunks until adding another sentence would exceed max_chunk_size.

        Example:
            >>> chunker = DocumentChunker()
            >>> text = "First sentence. Second sentence. Third sentence."
            >>> chunks = chunker.sentence_chunks(text, max_chunk_size=40)
            >>> len(chunks) >= 2
            True

        Args:
            text: The text to split into sentence-based chunks.
            max_chunk_size: Maximum number of characters per chunk.

        Returns:
            List of strings, each at most max_chunk_size characters.
        """
        raise NotImplementedError("Implement sentence_chunks")

    def paragraph_chunks(self, text):
        """Split text on double newlines and filter out empty chunks.

        Example:
            >>> chunker = DocumentChunker()
            >>> text = "Para one.\\n\\nPara two.\\n\\n\\n\\nPara three."
            >>> chunks = chunker.paragraph_chunks(text)
            >>> len(chunks)
            3

        Args:
            text: The text to split into paragraph chunks.

        Returns:
            List of non-empty stripped strings.
        """
        raise NotImplementedError("Implement paragraph_chunks")


class SimpleEmbedder:
    """Creates deterministic hash-based embedding vectors (no neural network)."""

    def __init__(self, dim=64):
        """Initialize with embedding dimension.

        Args:
            dim: The dimensionality of the output vectors.
        """
        raise NotImplementedError("Implement __init__")

    def embed(self, text):
        """Create a hash-based embedding vector for text.

        Steps:
          1. Tokenize: lowercase the text, split on whitespace.
          2. For each token, compute hash(token) % dim to get a dimension index.
          3. Increment that dimension by 1.
          4. L2-normalize the resulting vector (divide by its Euclidean length).

        Example:
            >>> embedder = SimpleEmbedder(dim=64)
            >>> vec = embedder.embed("hello world")
            >>> len(vec)
            64
            >>> abs(sum(x**2 for x in vec) - 1.0) < 1e-6  # unit vector
            True

        Args:
            text: The text to embed.

        Returns:
            List of floats of length `dim`, L2-normalized.
        """
        raise NotImplementedError("Implement embed")

    def embed_batch(self, texts):
        """Embed multiple texts.

        Example:
            >>> embedder = SimpleEmbedder(dim=64)
            >>> vecs = embedder.embed_batch(["hello", "world", "foo"])
            >>> len(vecs)
            3

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (list of list of floats).
        """
        raise NotImplementedError("Implement embed_batch")


class VectorStore:
    """In-memory vector store for document embeddings with cosine similarity search."""

    def __init__(self, embedder=None):
        """Initialize the vector store.

        Args:
            embedder: A SimpleEmbedder instance. Creates a default one if not provided.
        """
        raise NotImplementedError("Implement __init__")

    def add(self, doc_id, text, metadata=None):
        """Add a document to the store.

        Stores the document text, computes its embedding, and optionally
        stores metadata.

        Example:
            >>> store = VectorStore()
            >>> store.add("doc1", "Hello world", metadata={"source": "test"})
            >>> store.count()
            1

        Args:
            doc_id: Unique identifier for the document.
            text: The document text.
            metadata: Optional dict of metadata.
        """
        raise NotImplementedError("Implement add")

    def add_batch(self, documents):
        """Add multiple documents at once.

        Each document is a dict with 'id', 'text', and optional 'metadata'.

        Example:
            >>> store = VectorStore()
            >>> docs = [
            ...     {"id": "d1", "text": "Hello"},
            ...     {"id": "d2", "text": "World"},
            ... ]
            >>> store.add_batch(docs)
            >>> store.count()
            2

        Args:
            documents: List of dicts with 'id', 'text', and optional 'metadata'.
        """
        raise NotImplementedError("Implement add_batch")

    def cosine_similarity(self, vec_a, vec_b):
        """Compute cosine similarity between two vectors.

        cosine_sim = dot(a, b) / (||a|| * ||b||)

        Returns 0.0 if either vector has zero length.

        Example:
            >>> store = VectorStore()
            >>> store.cosine_similarity([1, 0], [1, 0])
            1.0
            >>> store.cosine_similarity([1, 0], [0, 1])
            0.0

        Args:
            vec_a: First vector (list of floats).
            vec_b: Second vector (list of floats).

        Returns:
            Float between -1.0 and 1.0.
        """
        raise NotImplementedError("Implement cosine_similarity")

    def search(self, query, top_k=5):
        """Search for the most similar documents to the query text.

        Embeds the query, computes cosine similarity against all stored
        documents, and returns the top-k most similar.

        Example:
            >>> store = VectorStore()
            >>> store.add("d1", "machine learning is great")
            >>> store.add("d2", "cooking recipes for dinner")
            >>> results = store.search("deep learning models", top_k=1)
            >>> results[0]["id"]
            'd1'

        Args:
            query: The query text to search for.
            top_k: Maximum number of results to return.

        Returns:
            List of dicts with 'id', 'text', 'score', 'metadata',
            sorted by score descending.
        """
        raise NotImplementedError("Implement search")

    def count(self):
        """Return the number of stored documents.

        Returns:
            Integer count of documents.
        """
        raise NotImplementedError("Implement count")


class PromptBuilder:
    """Builds structured prompts from retrieved context and user questions."""

    DEFAULT_SYSTEM_TEMPLATE = (
        "You are a helpful assistant. Use the following context to answer "
        "the user's question. If the context doesn't contain relevant "
        "information, say so.\n\nContext:\n{context}"
    )

    DEFAULT_USER_TEMPLATE = "{question}"

    def __init__(self, system_template=None, user_template=None):
        """Initialize with optional custom templates.

        Templates use Python string formatting with named placeholders:
        - system_template: must contain {context}
        - user_template: must contain {question}

        Example:
            >>> pb = PromptBuilder()
            >>> pb = PromptBuilder(system_template="Context: {context}")

        Args:
            system_template: Template for the system message. Uses default if None.
            user_template: Template for the user message. Uses default if None.
        """
        raise NotImplementedError("Implement __init__")

    def build(self, question, context_chunks):
        """Build a prompt dict from a question and context chunks.

        Example:
            >>> pb = PromptBuilder()
            >>> prompt = pb.build("What is RAG?", ["RAG is retrieval..."])
            >>> "system" in prompt and "user" in prompt
            True

        Args:
            question: The user's question string.
            context_chunks: List of chunk text strings.

        Returns:
            Dict with 'system' and 'user' keys containing the formatted prompts.
        """
        raise NotImplementedError("Implement build")

    def format_context(self, chunks):
        """Format a list of chunk texts into a numbered context string.

        Example:
            >>> pb = PromptBuilder()
            >>> pb.format_context(["First chunk", "Second chunk"])
            '[1] First chunk\\n[2] Second chunk'

        Args:
            chunks: List of chunk text strings.

        Returns:
            A single string with numbered chunks.
        """
        raise NotImplementedError("Implement format_context")


class RAGPipeline:
    """End-to-end retrieval-augmented generation pipeline.

    Ties together DocumentChunker, SimpleEmbedder, VectorStore, and PromptBuilder.
    """

    def __init__(self, chunker=None, embedder=None, vector_store=None, prompt_builder=None):
        """Initialize the pipeline with optional custom components.

        Creates default instances for any component not provided.

        Args:
            chunker: A DocumentChunker instance.
            embedder: A SimpleEmbedder instance.
            vector_store: A VectorStore instance.
            prompt_builder: A PromptBuilder instance.
        """
        raise NotImplementedError("Implement __init__")

    def ingest(self, documents, chunk_method="paragraph"):
        """Ingest documents: chunk each document and add chunks to the vector store.

        Supported chunk_method values: "paragraph", "sentence", "fixed".

        Example:
            >>> pipe = RAGPipeline()
            >>> docs = [{"id": "doc1", "text": "Para one.\\n\\nPara two."}]
            >>> pipe.ingest(docs, chunk_method="paragraph")
            2

        Args:
            documents: List of dicts with 'id' and 'text' keys.
            chunk_method: One of "paragraph", "sentence", "fixed".

        Returns:
            Integer count of total chunks added to the vector store.
        """
        raise NotImplementedError("Implement ingest")

    def retrieve(self, query, top_k=5):
        """Retrieve the top-k most relevant chunks for a query.

        Example:
            >>> pipe = RAGPipeline()
            >>> pipe.ingest([{"id": "d1", "text": "Python is great.\\n\\nJava is verbose."}])
            2
            >>> results = pipe.retrieve("Python programming", top_k=1)
            >>> len(results) == 1
            True

        Args:
            query: The query text.
            top_k: Maximum number of results.

        Returns:
            List of dicts with 'id', 'text', 'score'.
        """
        raise NotImplementedError("Implement retrieve")

    def build_prompt(self, query, top_k=3):
        """Retrieve context and build a structured prompt.

        Example:
            >>> pipe = RAGPipeline()
            >>> pipe.ingest([{"id": "d1", "text": "RAG combines retrieval and generation."}])
            1
            >>> result = pipe.build_prompt("What is RAG?")
            >>> "system" in result and "user" in result
            True

        Args:
            query: The query text.
            top_k: Number of context chunks to retrieve.

        Returns:
            Dict with 'system', 'user', and 'context_chunks' keys.
        """
        raise NotImplementedError("Implement build_prompt")

    def query(self, question, top_k=3):
        """Full RAG query: retrieve context and build prompt.

        Example:
            >>> pipe = RAGPipeline()
            >>> pipe.ingest([{"id": "d1", "text": "The sky is blue."}])
            1
            >>> result = pipe.query("What color is the sky?")
            >>> "question" in result and "context" in result and "prompt" in result
            True

        Args:
            question: The user's question.
            top_k: Number of context chunks to retrieve.

        Returns:
            Dict with 'question', 'context' (list of retrieved chunks),
            and 'prompt' (dict with 'system' and 'user').
        """
        raise NotImplementedError("Implement query")


class RetrievalEvaluator:
    """Evaluates retrieval quality using standard IR metrics."""

    def recall_at_k(self, retrieved_ids, relevant_ids, k=None):
        """Compute recall@k: fraction of relevant docs that were retrieved.

        recall@k = |retrieved[:k] intersection relevant| / |relevant|

        Example:
            >>> ev = RetrievalEvaluator()
            >>> ev.recall_at_k(["a", "b", "c"], ["a", "c"], k=2)
            0.5
            >>> ev.recall_at_k(["a", "b", "c"], ["a", "c"])
            1.0

        Args:
            retrieved_ids: Ordered list of retrieved document IDs.
            relevant_ids: Set/list of relevant document IDs.
            k: Consider only the first k retrieved. Uses all if None.

        Returns:
            Float between 0.0 and 1.0. Returns 0.0 if no relevant docs.
        """
        raise NotImplementedError("Implement recall_at_k")

    def precision_at_k(self, retrieved_ids, relevant_ids, k=None):
        """Compute precision@k: fraction of retrieved[:k] that are relevant.

        precision@k = |retrieved[:k] intersection relevant| / k

        Example:
            >>> ev = RetrievalEvaluator()
            >>> ev.precision_at_k(["a", "b", "c"], ["a", "c"], k=3)  # 2/3
            0.6666666666666666

        Args:
            retrieved_ids: Ordered list of retrieved document IDs.
            relevant_ids: Set/list of relevant document IDs.
            k: Consider only the first k retrieved. Uses len(retrieved) if None.

        Returns:
            Float between 0.0 and 1.0.
        """
        raise NotImplementedError("Implement precision_at_k")

    def average_precision(self, retrieved_ids, relevant_ids):
        """Compute average precision (AP).

        AP = (1/|relevant|) * sum over k of (precision@k * rel(k))
        where rel(k) = 1 if retrieved[k] is relevant, 0 otherwise.

        Example:
            >>> ev = RetrievalEvaluator()
            >>> ev.average_precision(["a", "b", "c"], ["a", "c"])
            0.8333333333333333

        Args:
            retrieved_ids: Ordered list of retrieved document IDs.
            relevant_ids: Set/list of relevant document IDs.

        Returns:
            Float between 0.0 and 1.0. Returns 0.0 if no relevant docs.
        """
        raise NotImplementedError("Implement average_precision")

    def mean_average_precision(self, queries_results):
        """Compute mean average precision (MAP) across multiple queries.

        MAP = mean of AP for each query.

        Example:
            >>> ev = RetrievalEvaluator()
            >>> queries = [
            ...     (["a", "b"], ["a"]),
            ...     (["c", "d"], ["d"]),
            ... ]
            >>> ev.mean_average_precision(queries)
            0.75

        Args:
            queries_results: List of (retrieved_ids, relevant_ids) tuples.

        Returns:
            Float between 0.0 and 1.0.
        """
        raise NotImplementedError("Implement mean_average_precision")

    def reciprocal_rank(self, retrieved_ids, relevant_ids):
        """Compute reciprocal rank: 1 / rank of first relevant document.

        Example:
            >>> ev = RetrievalEvaluator()
            >>> ev.reciprocal_rank(["a", "b", "c"], ["b"])
            0.5
            >>> ev.reciprocal_rank(["a", "b", "c"], ["x"])
            0.0

        Args:
            retrieved_ids: Ordered list of retrieved document IDs.
            relevant_ids: Set/list of relevant document IDs.

        Returns:
            Float. 0.0 if no relevant document found.
        """
        raise NotImplementedError("Implement reciprocal_rank")
