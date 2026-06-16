"""Loremaster — A RAG chatbot that answers lore questions about game/fiction universes.

This is the application entry point. It drives three phases:
  1. Environment selection (local Ollama or cloud Gemini)
  2. Wiki crawling and vector ingestion (with resumable progress tracking)
  3. Interactive chat loop with retrieval-augmented generation
"""

import os
import sys

from config import WIKI_REGISTRY, SLICE_LIMIT
from inference import get_embedding, get_embeddings_batch, stream_llm_response, get_gemini_client
from parser import fetch_all_wiki_article_titles, fetch_parent_child_page_data
from database import (
    get_chroma_client,
    get_active_collection,
    load_processed_ledger,
    save_to_ledger,
    purge_collection,
    query_collection,
)

SYSTEM_PROMPT = """You are Loremaster, an expert AI assistant specialized in lore analysis.
Synthesize an accurate, fluid narrative response using the context fragments provided below.

⚠️ OPERATIONAL DIRECTIVES:
1. Base your statements directly on the historical entries in the context. 
2. If details are sparse but related facts exist, synthesize a logical historical inference and explicitly state that you are making an inference based on partial records.
3. Every factual sentence MUST conclude with an inline citation mapping the source text format: [Source: Page Name - Section Name]. Remove any underscores ("_") from your citations."""


def select_environment() -> str:
    """Prompt the user to choose between local and cloud execution."""
    print("\nSelect Execution Environment:")
    print("[1] Local (Ollama Compute)")
    print("[2] Cloud (Google Gemini API)")
    choice = input("Enter 1 or 2: ").strip()
    return "cloud" if choice == "2" else "local"


def ingest_wiki(config: dict, choice: str, exec_mode: str, chroma_client, active_collection) -> None:
    """Crawl wiki pages, embed them, and store vectors in ChromaDB.

    Resumes from where a previous run left off using the ledger file.
    Pages are processed in the order returned by the wiki's allpages API.
    """
    state_file = f"processed_ledger_{exec_mode}_{choice}.txt"
    processed_pages = load_processed_ledger(state_file)

    all_titles = fetch_all_wiki_article_titles(config["api_url"])

    if SLICE_LIMIT and len(all_titles) > SLICE_LIMIT:
        print(f"✂ Slicing manifest ledger down to the first {SLICE_LIMIT} titles.")
        all_titles = all_titles[:SLICE_LIMIT]

    total = len(all_titles)
    remaining = [t for t in all_titles if t not in processed_pages]

    if not remaining:
        print(f"💾 All {total} pages already ingested ({active_collection.count()} vectors in collection). Skipping crawler.")
        return

    print(f"Ledger configured. Total: {total} | Done: {total - len(remaining)} | Remaining: {len(remaining)}")
    print("Processing data streams into active collection...")

    chunk_counter = active_collection.count()

    for i, title in enumerate(all_titles):
        if title in processed_pages:
            continue

        percent = (i + 1) / total * 100
        sys.stdout.write(f"\r⚡ Ingestion Pipeline: [{i+1}/{total}] ({percent:.1f}%) | Processing: '{title[:22]}...' " + (" " * 25))
        sys.stdout.flush()

        parent_child_list = fetch_parent_child_page_data(config["api_url"], title)

        if not parent_child_list:
            save_to_ledger(state_file, title)
            processed_pages.add(title)
            continue

        # Try batch embedding first; fall back to individual calls on mismatch.
        docs, embeds, ids, metas = [], [], [], []
        texts = [item["child_text"] for item in parent_child_list]
        vectors = get_embeddings_batch(texts, exec_mode)

        if len(vectors) == len(parent_child_list):
            for item, vector in zip(parent_child_list, vectors):
                if vector:
                    embeds.append(vector)
                    docs.append(item["child_text"])
                    ids.append(f"child_{choice}_{chunk_counter}")
                    metas.append({"parent_context": item["parent_context"]})
                    chunk_counter += 1
        else:
            for item in parent_child_list:
                try:
                    vector = get_embedding(item["child_text"], exec_mode)
                    if vector:
                        embeds.append(vector)
                        docs.append(item["child_text"])
                        ids.append(f"child_{choice}_{chunk_counter}")
                        metas.append({"parent_context": item["parent_context"]})
                        chunk_counter += 1
                except Exception as e:
                    print(f"\n⚠️ Chunk embedding failed: {e}")
                    continue

        if docs:
            active_collection.add(embeddings=embeds, documents=docs, ids=ids, metadatas=metas)

        save_to_ledger(state_file, title)
        processed_pages.add(title)

    print(f"\n🎉 Ingestion complete. Total vectors: {active_collection.count()}")


def chat_loop(config: dict, choice: str, exec_mode: str, active_collection) -> bool:
    """Run the interactive Q&A loop for a single knowledge base.

    Returns True if the user wants to switch databases, False to exit entirely.
    """
    print(f"\nConnection established with {config['display_name']} ({exec_mode.capitalize()} Engine).")
    print("Type '/change' to switch databases, or '/exit' to quit.")

    while True:
        user_query = input(f"\n({choice}) 🧝 Ask Loremaster: ").strip()

        if user_query.lower() == "/exit":
            print("\n👋 Shutting down Loremaster.")
            return False
        if user_query.lower() == "/change":
            print("\n🔄 Returning to database selection...")
            return True
        if not user_query:
            continue

        try:
            query_vector = get_embedding(user_query, exec_mode)
        except Exception as e:
            print(f"❌ Embedding error: {e}")
            continue

        unique_parents = query_collection(active_collection, query_vector, n_results=10)
        context_text = "\n\n".join(unique_parents)

        prompt = f"""{SYSTEM_PROMPT}
---
CONTEXT FRAGMENTS:
{context_text}
---

USER QUESTION: {user_query}
LOREMASTER ANSWER:"""

        print(f"\n🔮 Loremaster ({exec_mode.capitalize()}) is channeling records...\n" + "-" * 40)
        try:
            stream_llm_response(prompt, exec_mode)
        except Exception as e:
            print(f"\n❌ LLM streaming failed: {e}")
        print("\n" + "-" * 40)


def main():
    """Application entry point: environment setup → database selection → ingest → chat."""
    print("\n🤖 INITIALIZING LOREMASTER FRAMEWORK...")

    exec_mode = select_environment()

    if exec_mode == "cloud":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("API_KEY")
        if not api_key:
            print("❌ No API key found (GEMINI_API_KEY / API_KEY). Defaulting to local.")
            exec_mode = "local"
        else:
            get_gemini_client()
            print("☁️  Gemini Cloud Compute activated.")

    if exec_mode == "local":
        print("🖥️  Local Compute activated.")

    chroma_client = get_chroma_client()

    while True:
        print("\n📋 Available Knowledge Bases:")
        for key, info in WIKI_REGISTRY.items():
            print(f"  [{key}]    {info['display_name']}")
        print("  [/purge]  Delete a collection")
        print("  [/exit]   Quit")

        choice = input("\nSelect a database key or command: ").strip().lower()

        if choice == "/exit":
            print("\n👋 Loremaster offline.")
            break

        if choice == "/purge":
            target = input("Enter the key of the collection to delete: ").strip().lower()
            if target in WIKI_REGISTRY:
                coll_name = f"{WIKI_REGISTRY[target]['collection_name']}_{exec_mode}"
                state_file = f"processed_ledger_{exec_mode}_{target}.txt"
                if purge_collection(chroma_client, coll_name, state_file):
                    print("🔥 Collection and ledger purged.")
                else:
                    print("❌ Collection was already empty or didn't exist.")
            else:
                print("❌ Key not found in registry.")
            continue

        if choice not in WIKI_REGISTRY:
            print("❌ Unknown key. Please select from the list above.")
            continue

        config = WIKI_REGISTRY[choice]

        # Separate collections per execution mode to avoid embedding dimension conflicts.
        collection_name = f"{config['collection_name']}_{exec_mode}"
        print(f"\nLoading: {config['display_name']} ({exec_mode.capitalize()} Mode)...")
        active_collection = get_active_collection(chroma_client, collection_name)

        ingest_wiki(config, choice, exec_mode, chroma_client, active_collection)

        if not chat_loop(config, choice, exec_mode, active_collection):
            break


if __name__ == "__main__":
    main()
