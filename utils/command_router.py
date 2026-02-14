import re
from typing import Optional, List
from pipeline.rag_pipeline import RAGPipeline


def try_handle_command(query: str, pipeline: RAGPipeline) -> Optional[str]:
    """Handle command-style or doc-list queries. Returns response text or None."""
    if not query:
        return None

    normalized = query.strip().lower()

    if normalized in {"/help", "!help", "help", "commands"}:
        return _format_help()

    if normalized in {"/docs", "!docs", "docs", "documents"} or _looks_like_doc_list_query(normalized):
        return _format_docs(pipeline.list_documents())

    if normalized in {"/stats", "!stats", "stats", "index stats", "pipeline stats"}:
        return _format_stats(pipeline.get_index_stats())

    if normalized in {"/sources", "!sources", "sources", "citations"}:
        return _format_sources(pipeline.get_last_sources())

    return None


def _looks_like_doc_list_query(text: str) -> bool:
    return bool(re.search(r"\b(list|show|which|what|all)\b.*\b(docs|documents|files)\b", text)) or \
        bool(re.search(r"\b(uploaded|available|you have)\b.*\b(docs|documents|files)\b", text))


def _format_docs(docs) -> str:
    if not docs:
        return "No documents are indexed yet. Upload a document to get started."
    lines = ["Indexed documents:"]
    for doc in docs:
        page_info = f"{doc.num_pages} pages" if doc.num_pages else "n/a pages"
        low_text = " - low text extraction" if doc.text_chars < 200 else ""
        lines.append(f"- {doc.name} ({page_info}, {doc.num_chunks} chunks){low_text}")
    return "\n".join(lines)


def _format_stats(stats) -> str:
    return (
        "Index stats:\n"
        f"- documents: {stats.get('documents', 0)}\n"
        f"- chunks: {stats.get('chunks', 0)}\n"
        f"- total_chars: {stats.get('total_chars', 0)}\n"
        f"- vector_store: {stats.get('vector_store')}\n"
        f"- embedding_model: {stats.get('embedding_model')}\n"
        f"- reranker: {stats.get('reranker')}\n"
        f"- chunking_strategy: {stats.get('chunking_strategy')}\n"
        f"- top_k: {stats.get('top_k')}"
    )


def _format_sources(sources: List[str]) -> str:
    if not sources:
        return "No sources available yet. Ask a question first."
    lines = ["Sources from the last answer:"]
    for source in sources:
        lines.append(f"- {source}")
    return "\n".join(lines)


def _format_help() -> str:
    return (
        "Commands:\n"
        "- /docs: list indexed documents\n"
        "- /stats: show index stats\n"
        "- /sources: show sources from the last answer\n"
        "- /help: show this help"
    )
