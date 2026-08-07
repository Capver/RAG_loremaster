# 🧝 Loremaster

A Retrieval Augmented Generation (RAG) chatbot that crawls MediaWiki-based game and fiction wikis, ingests their content into a vector database, and answers lore questions with cited sources.

Built from scratch (without LangChain or similar orchestration frameworks) as a personal project to learn RAG architecture, vector databases, and LLM integration by implementing every pipeline stage directly. The goal was to understand what actually happens under the hood, not to just use a library call.

## Demo

```
(reddead) 🧝 Ask Loremaster: Who is Arthur Morgan and what happens to him?

🔮 Loremaster (Local) is channeling records...
────────────────────────────────────────
Arthur Morgan is the primary protagonist and a central character in
*Red Dead Redemption 2* [Source: Characters in Redemption 2 - Protagonists].
As the lead enforcer for the Van der Linde gang, he entered the outlaw life
at the age of fourteen as a "damaged and angry" youth after losing his parents
[Source: Characters in Redemption 2 - Protagonists]. He is characterized as a
sharp, cool-headed, and stoic man who possesses a personal sense of honor
despite being a ruthless killer [Source: Arthur Morgan - Personality (Part 3)].

The narrative follows Arthur as the gang is forced to flee across the American
heartland in 1899 following a botched robbery in Blackwater that drew the
attention of federal agents and bounty hunters
[Source: Red Dead Redemption 2 - Synopsis]. A significant turning point in
Arthur's life occurs when he contracts tuberculosis from a man named Thomas
Downes [Source: Thomas Downes - Quick Answers (Part 1)]. In response to his
deteriorating health and the gang's decline, Arthur focuses on securing a
future for those he cares about, even though it is a future he will not live
to see himself [Source: Arthur Morgan - Personality (Part 3)].
────────────────────────────────────────
```

> Tested against the Red Dead Redemption wiki (4,701 pages, 86,784 vectors). Running locally on a Tesla T4 with Ollama.

## How It Works

Loremaster uses a parent-child chunking strategy, a retrieval approach where small chunks are searched but larger passages are returned to the LLM:

1. **Crawl**: Every article is fetched from a MediaWiki API and converted from HTML to clean markdown.
2. **Chunk**: Each article is split into parent passages (max 2,000 chars) for context, then each parent is further split into child chunks (max 300 chars) for embedding precision.
3. **Embed & Store**: Child chunks are embedded and stored in ChromaDB. Each child retains a reference to its parent passage.
4. **Retrieve**: At query time, the user's question is embedded and matched against child vectors. The corresponding parent passages are returned, giving the LLM complete context.
5. **Generate**: The retrieved parent passages are injected into a prompt, and the LLM streams a cited answer.

```
┌──────────────────────────────────────────────────────┐
│  MediaWiki API                                       │
│  (Zelda Wiki, RDR Wiki, LOTR Wiki, ...)              │
└──────────────┬───────────────────────────────────────┘
               │ HTML pages
               ▼
┌──────────────────────────────────────────────────────┐
│  Parser (parser.py)                                  │
│  HTML → Markdown → Clean text → Section splitting    │
│  → Parent chunks (≤2000 chars)                       │
│  → Child chunks (≤300 chars)                         │
└──────────────┬───────────────────────────────────────┘
               │ child text + parent context
               ▼
┌──────────────────────────────────────────────────────┐
│  Inference (inference.py)                            │
│  Ollama (bge-large) OR Gemini (gemini-embedding-001) │
└──────────────┬───────────────────────────────────────┘
               │ embedding vectors
               ▼
┌──────────────────────────────────────────────────────┐
│  ChromaDB (database.py)                              │
│  Vector storage + metadata (parent context)          │
└──────────────────────────────────────────────────────┘
               │
               │ query: embed question → find children → return parents
               ▼
┌──────────────────────────────────────────────────────┐
│  LLM Generation (inference.py)                       │
│  Ollama (gemma4:12b) OR Gemini (gemini-3.1-flash)    │
│  Streams cited answer to terminal                    │
└──────────────────────────────────────────────────────┘
```

## Design Decisions

- **No orchestration frameworks**:
The entire pipeline (crawling, chunking, embedding, storage, retrieval, generation) is implemented directly in Python. Libraries like LangChain abstract away the internals, so building from scratch forced a deeper understanding of every stage.
- **Parent-child chunking**:
 Small chunks embed well for search precision, but they lack context for answer generation. Returning the parent passage gives the LLM enough surrounding text to produce coherent, grounded answers. Parent size is capped at 2,000 characters to prevent any single passage from dominating the context window with noise.
- **K=10 retrieval limit**:
 Only the top 10 child matches are retrieved per query. Larger values risk the "lost in the middle" problem, in which LLMs disproportionately attend to the first and last context passages and ignore what sits between them.
- **Dual-mode inference**:
 The system supports both local (Ollama on a GPU) and cloud (Google Gemini API) backends. Even though the cloud backend currently uses Gemini, it can be adapted to any API with minimal changes. Collections are kept separate per mode since the embedding models produce different vector dimensions. Cloud mode uses `gemini-embedding-001` instead of the newer `gemini-embedding-2` to keep API costs low, since the older model is significantly cheaper and performs well enough for this use case.
- **Resumable ingestion**:
 A file-based ledger tracks which pages have been embedded. Crawling large wikis (thousands of pages) can take hours, so the ledger allows stopping and resuming without re-processing.
- **Section-aware parsing**:
 The HTML-to-markdown pipeline strips navigational sections (Gallery, References, See Also, etc.) that would pollute search results with non-relevant content. Purely numeric page titles (year/date disambiguation pages) are also filtered out during crawling.
- **Batch embedding with fallback**:
  Embeddings are requested in batches for throughput, with automatic per-chunk retry if the batch call fails.
- **Configurable scope**: A `SLICE_LIMIT` parameter in [`config.py`](config.py) caps the number of pages to process, useful for rapid testing on large wikis without waiting for a full crawl.
- **Source-grounded generation**: The system prompt enforces inline citations on every factual statement, linking answers back to specific wiki pages and sections.

## Tech Stack

| Component       | Technology                                  |
| --------------- | ------------------------------------------- |
| Vector Database | ChromaDB (Docker container)                 |
| Local Inference | Ollama — `bge-large` (embed) + `gemma4:12b` (LLM) |
| Cloud Inference | Google Gemini API — `gemini-embedding-001` + `gemini-3.1-flash-lite` (swappable) |
| Data Source     | MediaWiki API (any wiki that exposes this standard API) |
| Language        | Python 3.10+                                |

## Deployment Environment

Developed and tested on a Dell PowerEdge T430 server (128 GB RAM, NVIDIA Tesla T4 with 16 GB VRAM) running Ubuntu Server 26.04 LTS. The server was set up from scratch: OS installed on bare metal, NVIDIA drivers compiled, and services (Ollama, ChromaDB, Docker) configured to start automatically on boot so the system runs without manual intervention.

The local inference pipeline runs entirely on this hardware: the T4 handles both embedding generation (bge-large) and LLM inference (gemma4:12b at 4-bit quantization fits within the 16 GB VRAM budget).

## Supported Wikis

| Key        | Wiki                      |
| ---------- | ------------------------- |
| `zelda`    | The Legend of Zelda       |
| `reddead`  | Red Dead Redemption       |
| `goose`    | Untitled Goose Game       |
| `lotr`     | The Lord of the Rings     |

New wikis can be added by appending an entry to `WIKI_REGISTRY` in [`config.py`](config.py).

## Setup

### Prerequisites

- **Python 3.10+**
- **Docker** (for ChromaDB)
- **Ollama** (only for local mode). Install with: `curl -fsSL https://ollama.com/install.sh | sh`
- **Google Gemini API key** (only for cloud mode). Get one at [aistudio.google.com](https://aistudio.google.com)

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/capver/RAG_loremaster.git
cd RAG_loremaster

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Cloud mode only) Set up your API key
cp .env.example .env
# Edit .env and paste your Gemini API key

# 5. Start ChromaDB
docker compose up -d

# 6. (Local mode only) Pull the required Ollama models
ollama pull bge-large
ollama pull gemma4:12b

# 7. Run
python main.py
```

Or use the provided all in one script after cloning:

```bash
chmod +x start.sh
./start.sh
```

## Usage

1. **Select environment**: Local (Ollama) or Cloud (Gemini API).
2. **Select a wiki**: Pick from the configured knowledge bases.
3. **Wait for ingestion**: On first run, Loremaster crawls the entire wiki and embeds all pages. Progress is saved to a ledger file, so subsequent runs resume where they left off.
4. **Ask questions**: Type natural language questions and receive LLM-generated answers with inline source citations.

### Commands

| Command    | Description                          |
| ---------- | ------------------------------------ |
| `/change`  | Switch to a different knowledge base |
| `/purge`   | Delete a collection and its ledger   |
| `/exit`    | Quit the application                 |

## Project Structure

```
RAG_loremaster/
├── main.py             # Entry point — environment setup, ingestion, chat loop
├── config.py           # Wiki registry and chunking parameters
├── database.py         # ChromaDB operations and ledger file I/O
├── inference.py        # Embedding and LLM generation (Ollama / Gemini)
├── parser.py           # Wiki crawling, HTML→Markdown, parent-child chunking
├── docker-compose.yaml # ChromaDB container definition
├── start.sh            # One-command setup and launch script
├── requirements.txt    # Python dependencies
├── .env.example        # Template for API key configuration
└── LICENSE             # MIT License
```

## Evaluation

Conducted a manual accuracy test: 21 questions against the Red Dead Redemption wiki (4,701 pages, 86,784 embedded vectors). **17 out of 21 answers (81%) were accurate and well-sourced.** Failures were mainly on questions requiring synthesis across many pages.

## Known Limitations

- **Multi-entity questions**: Questions like _"Who are characters A, B, and C and what are their roles?"_ often produce incomplete answers because retrieval concentrates on one entity's pages, starving the others of context.
- The above could be improved by setting up a system that separates multi-entity questions into several queries, thus focusing retrieval and leading to better results.
- **Size and amount of parent-child chunks**: Although the current size and amount of chunks seem to work well, the exact numbers that give the most accurate and consistent output has not been thoroughly tested. The chunking cutoffs could be improved as well.
- **Parent-child retrieval tradeoffs**: The parent-child split optimizes for contextual richness, but a single parent passage can contain information irrelevant to the matched child chunk. This occasionally introduces noise into the LLM's context window.
- **Static embeddings**: The knowledge base reflects the wiki content at crawl time. There is no automatic re-crawl or incremental update mechanism yet.

## Lessons Learned

- **Chunk size matters more than model choice**: Early iterations used flat 500-char chunks for both embedding and retrieval. Answers were fragmented and lacked context. The parent-child split was the single biggest precision and recall improvement.
- **Wiki HTML is messy**: MediaWiki pages contain nested tables, citation brackets, invisible formatting, and navigational boilerplate. Getting clean text required multiple regex passes and section-level filtering (not just a call to `html2text`).
- **Resumability is not optional for data pipelines**: The Legend of Zelda wiki has 18,000+ pages. Without the ledger system, any network failure would mean starting over from scratch.
- **Separate collections per inference mode**: Ollama's `bge-large` and Gemini's `gemini-embedding-001` produce vectors with different dimensionalities, so mixing them in one collection corrupts search results. And even if two models share the same dimensionality, their vector spaces are not aligned (the same coordinates mean different things to different models), so queries would return nonsensical matches.
