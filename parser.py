"""MediaWiki page crawling and parent-child text chunking for RAG ingestion.

Implements a two-level chunking strategy:
  - **Parent chunks**: Large passage-sized fragments (~2000 chars) that preserve
    readable context, used as LLM grounding material at query time.
  - **Child chunks**: Smaller fragments (~300 chars) derived from parents, used as
    the unit of embedding and vector search.

Each child stores a reference back to its parent so that retrieval can return
the richer parent text for the LLM prompt.
"""

import sys
import re
import requests
import html2text
from config import CHILD_CHAR_LIMIT

# Sections that contain navigational/meta content rather than lore.
_BANNED_SECTIONS = frozenset([
    "contents", "references", "gallery", "see also", "video gallery",
    "nomenclature", "external links", "trivia", "credits", "navigation", "trailers",
])

_HEADERS = {"User-Agent": "LoremasterPipeline/1.0 (https://github.com/capver/RAG_loremaster)"}


def fetch_all_wiki_article_titles(api_url: str) -> list[str]:
    """Paginate through the MediaWiki allpages API and return every article title.

    Skips redirect pages and titles that are purely numeric (date/year pages
    that rarely contain useful lore content).

    Args:
        api_url: The MediaWiki api.php endpoint URL.

    Returns:
        A list of article title strings in the order returned by the API.
    """
    titles = []
    params = {
        "action": "query",
        "list": "allpages",
        "apnamespace": "0",
        "apfilterredir": "nonredirects",
        "aplimit": "500",
        "format": "json",
    }
    print("\n🛰️  Opening discovery stream to wiki database...")

    while True:
        try:
            response = requests.get(api_url, params=params, headers=_HEADERS).json()
            for page in response["query"]["allpages"]:
                title = page["title"].strip()
                if title.isdigit():
                    continue
                titles.append(title)

            sys.stdout.write(f"\r🔍 Cataloged {len(titles)} distinct main pages...")
            sys.stdout.flush()

            # The API returns a continuation token when more pages exist.
            continuation = response.get("continue", {})
            if "apcontinue" in continuation:
                params["apcontinue"] = continuation["apcontinue"]
            else:
                print("\n🏁 Discovery mapping sequence complete.")
                break
        except Exception as e:
            print(f"\n❌ Wiki API request failed during page discovery: {e}")
            break

    return titles


def fetch_parent_child_page_data(api_url: str, page_title: str) -> list[dict]:
    """Fetch a wiki page, convert to markdown, and split into parent-child chunk pairs.

    Pipeline: HTML → Markdown → clean text → section splitting → parent
    chunking (≤2000 chars) → child chunking (≤CHILD_CHAR_LIMIT chars).

    Args:
        api_url: The MediaWiki api.php endpoint URL.
        page_title: The exact title of the page to fetch.

    Returns:
        A list of dicts, each with keys:
        - "child_text": The small chunk text used for embedding.
        - "parent_context": The larger passage text used as LLM context.
        Returns an empty list if the page can't be fetched or parsed.
    """
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
    }
    try:
        res = requests.get(api_url, params=params, headers=_HEADERS).json()
        if "parse" not in res or "text" not in res["parse"]:
            return []
        raw_html = res["parse"]["text"]["*"]

        # Convert HTML to plain-ish markdown, stripping links and images.
        converter = html2text.HTML2Text()
        converter.ignore_links = True
        converter.ignore_images = True
        converter.body_width = 0
        converter.unicode_snob = True
        raw_markdown = converter.handle(raw_html)

        # Clean wiki-specific artifacts: internal link markup, citation brackets.
        clean_text = re.sub(r'\([^)]*\|[^)]*\)', '', raw_markdown)
        clean_text = re.sub(r'\(\s*\*\*.*?\*\*\s*\)', '', clean_text)
        clean_text = re.sub(r'\[\s*\d*\s*\]', '', clean_text)
        clean_text = clean_text.replace(" ,", ",").replace(" .", ".")

        sections = _split_into_sections(clean_text)
        return _build_parent_child_mappings(page_title, sections)

    except Exception:
        return []


def _split_into_sections(clean_text: str) -> list[tuple[str, str]]:
    """Split cleaned markdown into (section_title, body_text) pairs.

    Filters out sections whose titles match _BANNED_SECTIONS (navigational
    content like "References", "Gallery", etc.).
    """
    lines = clean_text.split("\n")
    sections = []
    current_title = "General"
    is_banned = False
    accumulator = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        
        # Check if line is a header
        if re.match(r'^#{1,6}\s+', stripped):
            # Save the previous section before starting a new one.
            if accumulator and not is_banned:
                sections.append((current_title, "\n".join(accumulator)))

            accumulator = []
            current_title = stripped.lstrip("#").replace("[edit]", "").replace("_", "").replace("*", "").strip()
            is_banned = current_title.lower() in _BANNED_SECTIONS
            continue

        if not is_banned:
            accumulator.append(stripped)

    # Don't forget the final section.
    if accumulator and not is_banned:
        sections.append((current_title, "\n".join(accumulator)))

    return sections


def _build_parent_child_mappings(page_title: str, sections: list[tuple[str, str]]) -> list[dict]:
    """Convert sections into parent chunks, then split each parent into child chunks.

    Parent chunks are capped at ~2000 characters and split on word boundaries.
    Child chunks are capped at CHILD_CHAR_LIMIT characters.
    """
    MAX_PARENT_CHARS = 2000
    mappings = []

    for section_name, section_body in sections:
        parent_fragments = _split_text_on_boundary(section_body, MAX_PARENT_CHARS)

        for i, fragment in enumerate(parent_fragments):
            suffix = f" (Part {i + 1})" if len(parent_fragments) > 1 else ""
            parent_block = f"PAGE: {page_title} - SECTION: {section_name}{suffix}\n{fragment}"

            # Split parent into smaller child chunks for embedding.
            words = parent_block.split()
            child_words = []
            current_len = 0

            for word in words:
                if current_len + len(word) + 1 > CHILD_CHAR_LIMIT:
                    mappings.append({
                        "child_text": " ".join(child_words),
                        "parent_context": parent_block,
                    })
                    child_words = [word]
                    current_len = len(word)
                else:
                    child_words.append(word)
                    current_len += len(word) + 1

            if child_words:
                mappings.append({
                    "child_text": " ".join(child_words),
                    "parent_context": parent_block,
                })

    return mappings


def _split_text_on_boundary(text: str, max_chars: int) -> list[str]:
    """Split text into fragments of at most max_chars, breaking on whitespace."""
    fragments = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        fragments.append(text[start:end].strip())
        start = end
    return fragments
