CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "customer_success_knowledge"
DEFAULT_TOP_K = 3


def get_chroma_collection(path=CHROMA_PATH, collection_name=COLLECTION_NAME):
    """Return a persistent Chroma collection for manual local testing."""
    import chromadb

    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(collection_name)


def format_chroma_results(results):
    """Normalize Chroma query results into context chunk dictionaries.

    Chroma query results often look like:
        {
            "ids": [["chunk-1"]],
            "documents": [["Text"]],
            "metadatas": [[{"source_id": "SRC-1"}]],
            "distances": [[0.12]]
        }
    """
    if not isinstance(results, dict):
        return []

    ids = results.get("ids") or []
    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []
    distances = results.get("distances") or []

    if ids and isinstance(ids[0], list):
        ids = ids[0]
    if documents and isinstance(documents[0], list):
        documents = documents[0]
    if metadatas and isinstance(metadatas[0], list):
        metadatas = metadatas[0]
    if distances and isinstance(distances[0], list):
        distances = distances[0]

    chunks = []
    for index, document in enumerate(documents):
        if not isinstance(document, str) or not document.strip():
            continue

        metadata = metadatas[index] if index < len(metadatas) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        chunk_id = ids[index] if index < len(ids) else None
        distance = distances[index] if index < len(distances) else None

        chunks.append({
            "id": chunk_id,
            "text": document.strip(),
            "source_id": metadata.get("source_id"),
            "title": metadata.get("title"),
            "category": metadata.get("category"),
            "section": metadata.get("section"),
            "distance": distance,
        })

    return chunks


def retrieve_context(question, collection=None, top_k=DEFAULT_TOP_K):
    """Retrieve context chunks for a user question.

    Tests may pass a fake collection. Manual use should call Chroma.
    """
    if not isinstance(question, str) or not question.strip():
        return []

    selected_collection = collection or get_chroma_collection()
    results = selected_collection.query(
        query_texts=[question.strip()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return format_chroma_results(results)