from typing import List, Dict, Any, Optional, Tuple
from utils.token_utils import TokenCostManager
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pipeline.components.exceptions import (
    RAGPipelineInitializationError,
    RAGPipelineExecutionError,
    RAGPipelineEvaluationError
)
from pipeline.models.metrics import PipelineMetrics
from pipeline.components.document_types import DocumentInfo, ChunkMetadata, RetrievedChunk

# Constants
DEFAULT_TOP_K = 3
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
RERANKING_TOP_K = 5
CONTEXT_SEPARATOR = "\n\n"

@dataclass
class PipelineConfiguration:
    """Configuration parameters for RAG Pipeline."""
    embedding_model: Any
    vector_store: Any
    llm: Any
    reranker: Optional[Any] = None
    top_k: int = DEFAULT_TOP_K
    chunking_strategy: Optional[Any] = None
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    evaluation_mode: bool = False
    precomputed_chunks: Optional[List[str]] = None

class TimingLogger:
    """Utility class for consistent timing and logging."""

    @staticmethod
    def log_operation_time(operation_name: str, start_time: float) -> float:
        """Log the time taken for an operation and return the duration."""
        duration = time.time() - start_time
        logging.info(f"{operation_name} took {duration:.2f} seconds")
        return duration

class DocumentIndexer:
    """Handles document indexing operations."""

    def __init__(self, config: PipelineConfiguration):
        self._config = config

    def index_file(self, file_path: str, chunk_size: int, chunk_overlap: int) -> DocumentInfo:
        """Index documents from a file."""
        total_start_time = time.time()

        pages, file_type = self._read_file(file_path)

        doc_id = self._build_doc_id(file_path)
        doc_name = os.path.basename(file_path)
        added_at = datetime.utcnow().isoformat() + "Z"
        text_chars = sum(len(p or "") for p in pages)

        chunks: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        # If precomputed chunks are provided in config, use them once for all permutations
        if getattr(self._config, 'precomputed_chunks', None):
            precomputed_chunks = self._config.precomputed_chunks
            logging.info(f"Using precomputed chunks: {len(precomputed_chunks)} chunks provided.")
            for i, chunk in enumerate(precomputed_chunks):
                cleaned = chunk.strip() if isinstance(chunk, str) else ""
                if not cleaned:
                    continue
                chunk_id = f"{doc_id}-c{i}"
                metadata = ChunkMetadata(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page=None,
                    chunk_index=i
                )
                chunks.append(cleaned)
                metadatas.append(metadata.to_dict())
        else:
            for page_num, page_text in enumerate(pages, start=1):
                if not page_text or not page_text.strip():
                    continue
                page_chunks = self._chunk_document(page_text, chunk_size, chunk_overlap)
                for i, chunk in enumerate(page_chunks):
                    cleaned = chunk.strip() if isinstance(chunk, str) else ""
                    if not cleaned:
                        continue
                    chunk_id = f"{doc_id}-p{page_num}-c{i}"
                    metadata = ChunkMetadata(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page=page_num,
                        chunk_index=i
                    )
                    chunks.append(cleaned)
                    metadatas.append(metadata.to_dict())

        if not chunks:
            raise RAGPipelineExecutionError("No valid chunks to embed after filtering.")

        embeddings = self._generate_embeddings(chunks)
        self._store_embeddings(chunks, embeddings, metadatas)

        TimingLogger.log_operation_time("Total document indexing", total_start_time)
        return DocumentInfo(
            doc_id=doc_id,
            name=doc_name,
            path=file_path,
            file_type=file_type,
            size_bytes=os.path.getsize(file_path),
            num_pages=len(pages),
            num_chunks=len(chunks),
            added_at=added_at,
            text_chars=text_chars
        )

    def _read_file(self, file_path: str) -> Tuple[List[str], str]:
        """Read text from file (txt or pdf) with timing."""
        start_time = time.time()
        extension = os.path.splitext(file_path)[1].lower()

        if extension == '.pdf':
            import PyPDF2
            pages = []
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    page_text = page.extract_text() or ""
                    pages.append(page_text)
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            pages = [text]
                
        TimingLogger.log_operation_time("File reading", start_time)
        return pages, extension.lstrip(".")

    def _chunk_document(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Chunk document with timing."""
        start_time = time.time()
        chunks = self._config.chunking_strategy.chunk_text(text, chunk_size, chunk_overlap)
        TimingLogger.log_operation_time("Document chunking", start_time)
        return chunks

    def _generate_embeddings(self, chunks: List[str]) -> Any:
        """Generate embeddings with timing."""
        start_time = time.time()
        embeddings = self._config.embedding_model.embed_documents(chunks)
        TimingLogger.log_operation_time("Embedding generation", start_time)
        return embeddings

    def _store_embeddings(self, chunks: List[str], embeddings: Any, metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        """Store embeddings with timing."""
        start_time = time.time()
        self._config.vector_store.add_documents(chunks, embeddings, metadatas=metadatas)
        TimingLogger.log_operation_time("Vector storage", start_time)

    def _build_doc_id(self, file_path: str) -> str:
        """Generate a stable document id based on file path and mtime."""
        import hashlib
        try:
            stat = os.stat(file_path)
            token = f"{file_path}|{stat.st_mtime_ns}|{stat.st_size}"
        except Exception:
            token = f"{file_path}|{time.time()}"
        return hashlib.sha1(token.encode("utf-8")).hexdigest()

class ContextRetriever:
    """Handles context retrieval operations."""

    def __init__(self, config: PipelineConfiguration):
        self._config = config

    def retrieve_contexts(self, query: str) -> List[RetrievedChunk]:
        """Retrieve relevant contexts for a query."""
        query_embedding = self._config.embedding_model.embed_query(query)
        retrieved_docs = self._search_vector_store(query_embedding, query)
        retrieved_chunks: List[RetrievedChunk] = []
        for item in retrieved_docs:
            if len(item) >= 3:
                text, score, metadata = item[0], item[1], item[2] or {}
            else:
                text, score, metadata = item[0], item[1], {}
            retrieved_chunks.append(RetrievedChunk(text=text, score=float(score), metadata=metadata))

        return self._apply_reranking(query, retrieved_chunks)

    def _search_vector_store(self, query_embedding: Any, query: str) -> List[Any]:
        """Search vector store with appropriate method."""
        if self._supports_hybrid_search():
            return self._config.vector_store.search(
                query_embedding, self._config.top_k, query=query
            )
        else:
            return self._config.vector_store.search(query_embedding, self._config.top_k)

    def _supports_hybrid_search(self) -> bool:
        """Check if vector store supports hybrid search."""
        return (hasattr(self._config.vector_store, 'search') and
                'query' in self._config.vector_store.search.__code__.co_varnames)

    def _apply_reranking(self, query: str, retrieved_chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Apply reranking if available."""
        if not self._config.reranker or not retrieved_chunks:
            return retrieved_chunks

        retrieved_texts = [chunk.text for chunk in retrieved_chunks]
        reranked_docs = self._config.reranker.rerank(query, retrieved_texts)
        reranked_docs = reranked_docs[:RERANKING_TOP_K]
        reranked_chunks: List[RetrievedChunk] = []
        lookup: Dict[str, List[RetrievedChunk]] = {}
        for chunk in retrieved_chunks:
            lookup.setdefault(chunk.text, []).append(chunk)

        for doc_text, score in reranked_docs:
            if lookup.get(doc_text):
                base = lookup[doc_text].pop(0)
                reranked_chunks.append(RetrievedChunk(text=base.text, score=float(score), metadata=base.metadata))
            else:
                reranked_chunks.append(RetrievedChunk(text=doc_text, score=float(score), metadata={}))

        return reranked_chunks

class ResponseGenerator:
    """Handles response generation operations."""

    def __init__(self, config: PipelineConfiguration):
        self._config = config

    def generate_response(self, query: str, contexts: List[str],
                          system_prompt_override: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """Generate response from query and contexts."""
        start_time = time.time()
        context_str = self._combine_contexts(contexts)

        response_text, usage_info = self._config.llm.generate(
            prompt=query,
            context=context_str,
            evaluation_mode=self._config.evaluation_mode,
            system_prompt_override=system_prompt_override
        )

        TimingLogger.log_operation_time("Response generation", start_time)
        return response_text, usage_info

    def stream_response(self, query: str, contexts: List[str],
                        system_prompt_override: Optional[str] = None):
        """Stream response generation."""
        context_str = self._combine_contexts(contexts)

        for chunk in self._config.llm.stream_generate(
                prompt=query,
                context=context_str,
                evaluation_mode=self._config.evaluation_mode,
                system_prompt_override=system_prompt_override
        ):
            if chunk is not None:
                yield chunk
            else:
                logging.warning("LLM returned None chunk, skipping")

    def _combine_contexts(self, contexts: List[str]) -> str:
        """Combine contexts with timing."""
        start_time = time.time()
        context_str = CONTEXT_SEPARATOR.join(contexts)
        TimingLogger.log_operation_time("Context combination", start_time)
        return context_str

class PipelineEvaluator:
    """Handles pipeline evaluation operations."""

    def __init__(self, metrics: PipelineMetrics):
        self._metrics = metrics

    def evaluate_response(self, query: str, response: str, contexts: List[str],
                          ground_truth: str) -> Dict[str, float]:
        """Evaluate response using RAGAS metrics."""
        from models.evaluator import EvaluatorFactory
        from utils.enums import EvaluationBackendType, EvaluationMetricType

        evaluator = EvaluatorFactory.create_evaluator(
            EvaluationBackendType.RAGAS_V2,
            EvaluationMetricType.get_metrics_for_backend(EvaluationBackendType.RAGAS_V2)
        )

        scores = evaluator.evaluate(
            query=query,
            response=response,
            contexts=contexts,
            ground_truth=ground_truth,
            cost=self._metrics.llm_cost
        )

        self._metrics.evaluation_scores = scores
        return self._metrics.to_dict()

class RAGPipeline:
    """RAG Pipeline that combines all components with streaming support"""

    def __init__(self, embedding_model, vector_store,
                 llm, reranker=None, top_k=3,
                 chunking_strategy=None, chunk_size=1000,
                 chunk_overlap=200, evaluation_mode=False,
                 precomputed_chunks: Optional[List[str]] = None,
                 file_paths: Optional[List[str]] = None):
        """
        Initialize the RAG pipeline with the selected components.

        Args:
            embedding_model: Model for generating embeddings
            vector_store: Vector store for document storage and retrieval
            llm: Language model for response generation
            reranker: Optional reranker for improving retrieval quality
            top_k: Number of documents to retrieve
            chunking_strategy: Strategy for document chunking
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
            evaluation_mode: Whether to run in evaluation mode

        Raises:
            RAGPipelineInitializationError: If initialization fails
        """
        try:
            self._config = PipelineConfiguration(
                embedding_model=embedding_model,
                vector_store=vector_store,
                llm=llm,
                reranker=reranker,
                top_k=top_k,
                chunking_strategy=chunking_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                evaluation_mode=evaluation_mode,
                precomputed_chunks=precomputed_chunks
            )

            # Maintain backward compatibility with direct property access
            self.embedding_model = embedding_model
            self.vector_store = vector_store
            self.reranker = reranker
            self.llm = llm
            self.top_k = top_k
            self.documents = []
            self.chunking_strategy = chunking_strategy
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
            self.evaluation_mode = evaluation_mode
            self.precomputed_chunks = precomputed_chunks
            self._file_paths = list(file_paths) if file_paths else []
            self._document_registry: Dict[str, DocumentInfo] = {}
            self._last_contexts: List[RetrievedChunk] = []

            self._metrics = PipelineMetrics(0.0, 0, 0, 0, 0.0)
            self._indexer = DocumentIndexer(self._config)
            self._retriever = ContextRetriever(self._config)
            self._generator = ResponseGenerator(self._config)
            # self._evaluator = PipelineEvaluator(self._metrics)

        except Exception as e:
            raise RAGPipelineInitializationError(f"Failed to initialize pipeline: {str(e)}")

    def index_documents(self, file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> DocumentInfo:
        """
        Index documents from a file using the configured chunking strategy.

        Args:
            file_path: Path to the document file
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks

        Raises:
            RAGPipelineExecutionError: If indexing fails
        """
        try:
            doc_info = self._indexer.index_file(file_path, chunk_size, chunk_overlap)
            self._document_registry[doc_info.doc_id] = doc_info
            if file_path not in self._file_paths:
                self._file_paths.append(file_path)
            return doc_info
        except Exception as e:
            raise RAGPipelineExecutionError(f"Failed to index documents: {str(e)}")

    def add_document(self, file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> DocumentInfo:
        """
        Add a new document to the pipeline.

        Args:
            file_path: Path to the document file
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks

        Raises:
            RAGPipelineExecutionError: If indexing fails
        """
        try:
            return self.index_documents(file_path, chunk_size, chunk_overlap)
        except Exception as e:
            raise RAGPipelineExecutionError(f"Failed to add document: {str(e)}")

    def retrieve_context(self, query: str) -> List[str]:
        """
        Retrieve relevant contexts for a given query.

        Args:
            query: The query to retrieve contexts for

        Returns:
            List[str]: Retrieved context texts

        Raises:
            RAGPipelineExecutionError: If retrieval fails
        """
        try:
            retrieved_chunks = self._retriever.retrieve_contexts(query)
            deduped = []
            seen = set()
            for chunk in retrieved_chunks:
                chunk_id = chunk.metadata.get("chunk_id")
                key = chunk_id or chunk.text[:200]
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(chunk)
            self._last_contexts = deduped
            return [self._format_context(chunk) for chunk in deduped]
        except Exception as e:
            raise RAGPipelineExecutionError(f"Failed to retrieve context: {str(e)}")

    def _calculate_metrics(self, start_time: float, usage_info: Optional[Dict[str, Any]]) -> PipelineMetrics:
        """Calculate pipeline metrics from execution data"""
        total_time = time.time() - start_time

        usage_data: Dict[str, Any] = usage_info or {}

        prompt_tokens = usage_data.get('prompt_tokens', 0)
        completion_tokens = usage_data.get('completion_tokens', 0)
        total_tokens = usage_data.get('total_tokens', 0)

        model_name = self.llm.get_model_name()
        calculated_cost = TokenCostManager.calculate_cost(model_name, prompt_tokens, completion_tokens)

        return PipelineMetrics(
            total_time=total_time,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            total_tokens=total_tokens,
            llm_cost=calculated_cost if calculated_cost is not None else 0.0
        )

    def run(self, query: str, system_prompt_override: Optional[str] = None) -> Tuple[str, List[str], Dict[str, Any]]:
        """
        Process a query and return the response, contexts, and metrics (non-streaming).

        Args:
            query: The query to process
            system_prompt_override: Optional system prompt to override the default

        Returns:
            Tuple[str, List[str], Dict[str, Any]]: Response text, contexts, and metrics

        Raises:
            RAGPipelineExecutionError: If execution fails
        """
        try:
            total_start_time = time.time()

            retrieved_texts = self._execute_retrieval_phase(query)
            response_text, usage_info = self._execute_generation_phase(
                query, retrieved_texts, system_prompt_override
            )
            self._execute_metrics_phase(total_start_time, usage_info)

            TimingLogger.log_operation_time("Total pipeline execution", total_start_time)
            return response_text, retrieved_texts, self._metrics.to_dict()

        except Exception as e:
            raise RAGPipelineExecutionError(f"Failed to run pipeline: {str(e)}")

    def _execute_retrieval_phase(self, query: str) -> List[str]:
        """Execute the context retrieval phase."""
        start_time = time.time()
        retrieved_texts = self.retrieve_context(query)
        TimingLogger.log_operation_time("Context retrieval", start_time)
        return retrieved_texts

    def _execute_generation_phase(self, query: str, contexts: List[str],
                                  system_prompt_override: Optional[str]) -> Tuple[str, Dict[str, Any]]:
        """Execute the response generation phase."""
        return self._generator.generate_response(query, contexts, system_prompt_override)

    def _execute_metrics_phase(self, start_time: float, usage_info: Dict[str, Any]) -> None:
        """Execute the metrics calculation phase."""
        metrics_start_time = time.time()
        self._metrics = self._calculate_metrics(start_time, usage_info)
        TimingLogger.log_operation_time("Metrics calculation", metrics_start_time)

    def stream_run(self, query: str, system_prompt_override: Optional[str] = None):
        """
        Process a query and stream the response.

        Args:
            query: The query to process
            system_prompt_override: Optional system prompt to override the default

        Yields:
            str: Response chunks

        Raises:
            RAGPipelineExecutionError: If execution fails
        """
        try:
            if self.evaluation_mode:
                response_text, _, _ = self.run(query, system_prompt_override=system_prompt_override)
                yield response_text
                return

            retrieved_texts = self.retrieve_context(query)

            for chunk in self._generator.stream_response(query, retrieved_texts, system_prompt_override):
                yield chunk

        except Exception as e:
            raise RAGPipelineExecutionError(f"Failed to stream response: {str(e)}")

    def evaluate_response(self, query: str, response: str, contexts: List[str], ground_truth: str) -> Dict[str, float]:
        """
        Evaluate the response using RAGAS metrics.
        """
        logging.info("Evaluation is currently disabled.")
        return {}
        # try:
        #     return self._evaluator.evaluate_response(query, response, contexts, ground_truth)
        # except Exception as e:
        #     raise RAGPipelineEvaluationError(f"Failed to evaluate response: {str(e)}")

    def get_metrics(self) -> PipelineMetrics:
        """Get the current pipeline metrics"""
        return self._metrics

    def get_config(self) -> Dict[str, Any]:
        """
        Get the current pipeline configuration.

        Returns:
            Dict[str, Any]: Dictionary containing the current configuration
        """
        return {
            'embedding_model': self._get_class_name(self.embedding_model),
            'vector_store': self._get_class_name(self.vector_store),
            'reranker': self._get_class_name(self.reranker) if self.reranker else None,
            'llm_model': self._get_class_name(self.llm),
            'chunking_strategy': self._get_class_name(self.chunking_strategy) if self.chunking_strategy else None,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'top_k': self.top_k
        }

    def _get_class_name(self, obj: Any) -> str:
        """Get class name safely."""
        return obj.__class__.__name__

    def list_documents(self) -> List[DocumentInfo]:
        """List all indexed documents."""
        return sorted(self._document_registry.values(), key=lambda d: d.name.lower())

    def get_index_stats(self) -> Dict[str, Any]:
        """Get high-level index stats."""
        doc_count = len(self._document_registry)
        chunk_count = sum(info.num_chunks for info in self._document_registry.values())
        total_chars = sum(info.text_chars for info in self._document_registry.values())
        return {
            "documents": doc_count,
            "chunks": chunk_count,
            "total_chars": total_chars,
            "vector_store": self._get_class_name(self.vector_store),
            "embedding_model": self._get_class_name(self.embedding_model),
            "reranker": self._get_class_name(self.reranker) if self.reranker else None,
            "chunking_strategy": self._get_class_name(self.chunking_strategy) if self.chunking_strategy else None,
            "top_k": self.top_k
        }

    def get_last_sources(self) -> List[str]:
        """Get formatted source labels from last retrieval."""
        sources = []
        seen = set()
        for chunk in self._last_contexts:
            label = self._format_source_label(chunk.metadata)
            if label and label not in seen:
                seen.add(label)
                sources.append(label)
        return sources

    def _format_source_label(self, metadata: Dict[str, Any]) -> str:
        """Format a display label for a source."""
        doc_name = metadata.get("doc_name")
        page = metadata.get("page")
        if not doc_name:
            return ""
        if page:
            return f"{doc_name} p.{page}"
        return doc_name

    def _format_context(self, chunk: RetrievedChunk) -> str:
        """Format a chunk for LLM consumption with source label."""
        label = self._format_source_label(chunk.metadata)
        if label:
            return f"[source: {label}]\n{chunk.text}"
        return chunk.text
