"""Application-wide configuration: wiki data sources and chunking parameters."""

import os
from dotenv import load_dotenv

load_dotenv()

# Each entry maps a short key to a MediaWiki-compatible API endpoint.
# Users select a key at runtime to target that wiki for crawling and chat.
WIKI_REGISTRY = {
    "zelda": {
        "api_url": "https://zeldawiki.wiki/w/api.php",
        "collection_name": "loremaster_zelda",
        "display_name": "The Legend of Zelda",
    },
    "reddead": {
        "api_url": "https://reddead.fandom.com/api.php",
        "collection_name": "loremaster_reddead",
        "display_name": "Red Dead Redemption",
    },
    "goose": {
        "api_url": "https://untitled-goose-game.fandom.com/api.php",
        "collection_name": "loremaster_goose",
        "display_name": "Untitled Goose Game",
    },
    "lotr": {
        "api_url": "https://lotr.fandom.com/api.php",
        "collection_name": "loremaster_lotr",
        "display_name": "The Lord of the Rings",
    },
}

# Maximum character count for each child chunk produced during text splitting.
CHILD_CHAR_LIMIT = 300

# When set to an integer, only the first N wiki pages are processed (useful for testing).
SLICE_LIMIT = None
