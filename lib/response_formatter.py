FALLBACK_MESSAGE = (
    "The approved customer success documents do not contain enough information "
    "to answer that question. Review the relevant policy or contact a supervisor "
    "before acting on this request."
)


def format_sources(context_chunks):
    """Return source metadata for retrieved context chunks."""
    sources = []
    seen_ids = set()

    for chunk in context_chunks or []:
        if not isinstance(chunk, dict):
            continue
        source_id = chunk.get("source_id") or chunk.get("id")
        if not source_id or source_id in seen_ids:
            continue

        seen_ids.add(source_id)
        sources.append({
            "id": source_id,
            "title": chunk.get("title"),
            "category": chunk.get("category"),
            "section": chunk.get("section"),
            "chunk_id": chunk.get("id"),
        })

    return sources


def format_success_response(answer, sources):
    """Return the successful RAG API response body."""
    cleaned_answer = answer.strip() if isinstance(answer, str) else ""
    return {
        "answer": cleaned_answer,
        "sources": list(sources or []),
    }


def format_fallback_response(question=None):
    """Return a safe response when there is not enough approved context."""
    return {
        "answer": FALLBACK_MESSAGE,
        "sources": [],
    }


def format_error_response(error, message):
    """Return a standard error response body."""
    return {"error": error, "message": message}