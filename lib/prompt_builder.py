def format_context_chunk(chunk):
    """Format one retrieved chunk for the prompt context block."""
    if not isinstance(chunk, dict):
        return ""

    source_id = str(chunk.get("source_id") or "").strip()
    title = str(chunk.get("title") or "").strip()
    category = str(chunk.get("category") or "").strip()
    section = str(chunk.get("section") or "").strip()
    text = str(chunk.get("text") or "").strip()
    if not text:
        return ""

    metadata = " | ".join(
        value
        for value in (source_id, title, category, section)
        if value
    )
    if metadata:
        return f"[{metadata}] {text}"
    return text


def build_rag_prompt(question, context_chunks):
    """Build a structured RAG prompt from a question and retrieved context."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    formatted_chunks = [
        formatted
        for chunk in (context_chunks or [])
        if (formatted := format_context_chunk(chunk))
    ]
    if not formatted_chunks:
        raise ValueError("At least one context chunk with text is required.")

    context = "\n".join(formatted_chunks)
    return (
        "Instructions:\n"
        "Use only the approved context below to answer the question. "
        "Do not invent unsupported details. Identify missing information "
        "when the context is incomplete.\n\n"
        "Context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question.strip()}\n\n"
        "Response Requirements:\n"
        "Answer concisely. Use source IDs when helpful."
    )