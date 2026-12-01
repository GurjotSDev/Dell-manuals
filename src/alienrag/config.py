"""Central configuration: paths and model names."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANUALS_DIR = ROOT / "Manuals"
# Index output: parsed/ (Docling JSON), images/ (exported pictures), chunks/ (JSONL),
# manifest.json (PDF hashes for incremental indexing).
DATA_DIR = ROOT / "data"
# Hand-editable device nicknames, merged into the device registry at index time:
# {"<model code>": ["alias", ...]}.
ALIASES_FILE = ROOT / "aliases.json"
# Golden eval set run by `eval`: one question per line with expected devices, pages,
# status and answer.
GOLDEN_FILE = ROOT / "eval" / "golden.jsonl"

# Models can be swapped for a run by setting ALIENRAG_GEN_MODEL, ALIENRAG_EMBED_MODEL and
# ALIENRAG_EMBED_TOKENIZER. A different embedder needs its own index: with the variables
# set, build one with `index --data-dir` and measure it with `eval --data-dir`.
# REFUSE_BELOW was measured with the default embedder.

# Embedding: Ollama model + matching HF tokenizer (used to size chunks).
EMBED_MODEL = os.environ.get("ALIENRAG_EMBED_MODEL") or "qwen3-embedding:0.6b"
EMBED_TOKENIZER = os.environ.get("ALIENRAG_EMBED_TOKENIZER") or "Qwen/Qwen3-Embedding-0.6B"
CHUNK_MAX_TOKENS = 512

GEN_MODEL = os.environ.get("ALIENRAG_GEN_MODEL") or "frob/qwen3.5-instruct:9b"
GEN_NUM_CTX = 16384

RETRIEVE_K = 6  # chunks retrieved per question (hybrid search, product-filtered)
# Refuse without generating when no retrieved chunk's cosine similarity to the query
# reaches this: a safety floor below every answerable question measured. Off-topic and
# answerable questions overlap above it, so the prompt-level refusal does the rest.
# See eval/baseline.md.
REFUSE_BELOW = 0.40
# A retrieved chunk brings the rest of its section (a procedure or spec table split
# over chunks) when the section has at most SECTION_MAX_CHUNKS chunks, up to
# CONTEXT_MAX_CHUNKS chunks shown to the generator in all.
SECTION_MAX_CHUNKS = 4
CONTEXT_MAX_CHUNKS = 12
# A comparison retrieves RETRIEVE_K chunks per device and shares this budget between
# the devices for completing sections (at least RETRIEVE_K each). Chunks average ~400
# tokens, so 20 stays well inside GEN_NUM_CTX.
CONTEXT_MAX_CHUNKS_COMPARISON = 20

SESSION_TURNS = 4  # earlier turns a chat session keeps for rewriting follow-ups

IMAGES_SCALE = 2.0  # render scale for exported pictures

# Image captions (#10): at index time a vision model describes each procedure image and
# the description is added to its chunk's embed text. Off by default (`index --captions`
# turns it on). Measured in eval/baseline.md: page-hit@5 unchanged (already 16/16), so
# it stays off.
CAPTIONS = False
CAPTION_MODEL = "gemma4:12b"
# Pictures whose longer side (at IMAGES_SCALE) is shorter than this are note and warning
# icons, not procedure illustrations, and are not captioned.
CAPTION_MIN_PIXELS = 200
