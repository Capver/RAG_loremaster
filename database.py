"""ChromaDB operations and local file-based ledger for ingestion progress tracking."""

import os
import chromadb


def get_chroma_client(host: str = "localhost", port: int = 8000) -> chromadb.HttpClient:
    """Returns an HTTP client connected to the ChromaDB container."""
    return chromadb.HttpClient(host=host, port=port)


def get_active_collection(client: chromadb.HttpClient, collection_name: str) -> chromadb.Collection:
    """Get an existing collection or create it if it doesn't exist yet."""
    return client.get_or_create_collection(name=collection_name)


def load_processed_ledger(state_file_path: str) -> set:
    """Load the set of already processed page titles from the ledger file.

    The ledger is a simple text file with one title per line, used to resume
    ingestion across restarts without re-processing pages.
    """
    if not os.path.exists(state_file_path):
        return set()
    with open(state_file_path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def save_to_ledger(state_file_path: str, title: str) -> None:
    """Append a processed page title to the ledger file."""
    with open(state_file_path, "a", encoding="utf-8") as f:
        f.write(title + "\n")


def purge_collection(client: chromadb.HttpClient, collection_name: str, state_file_path: str) -> bool:
    """Delete a ChromaDB collection and its corresponding ledger file.

    Returns True on successful deletion, False if the collection didn't exist.
    """
    try:
        client.delete_collection(name=collection_name)
        if os.path.exists(state_file_path):
            os.remove(state_file_path)
        return True
    except Exception:
        return False


def query_collection(active_collection: chromadb.Collection, query_vector: list, n_results: int) -> list:
    """Retrieve the top matching parent context chunks for a query vector.

    Child chunks are what get embedded and matched; this function extracts
    their parent contexts (the larger text passages used for LLM grounding)
    and removes duplicates of them.
    """
    results = active_collection.query(query_embeddings=[query_vector], n_results=n_results)

    parent_fragments = []
    if results and results.get("metadatas") and results["metadatas"]:
        for metadata in results["metadatas"][0]:
            parent = metadata.get("parent_context") if metadata else None
            if parent:
                parent_fragments.append(parent)

    # Removes duplicates while discarding ordering (order is arbitrary from the set)
    return list(set(parent_fragments))
