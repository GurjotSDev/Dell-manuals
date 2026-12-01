"""Which models the pipeline runs on and how they are loaded, seen through `answer`.

Runs against the real manuals and real Ollama models, sharing data/test-index with the
other test files; indexing is a no-op when nothing changed.
"""

import os
import subprocess
import sys
from pathlib import Path

import ollama
import pytest

from alienrag.answer import Session, answer
from alienrag.indexing import index

ROOT = Path(__file__).resolve().parents[1]
MANUALS = ROOT / "Manuals"
TEST_DATA = ROOT / "data" / "test-index"
ALIASES = ROOT / "tests" / "aliases.json"

pytestmark = pytest.mark.skipif(
    not any(MANUALS.glob("*.pdf")), reason="no manual PDFs in Manuals/"
)


@pytest.fixture(scope="module")
def indexed():
    index(MANUALS, TEST_DATA, aliases_file=ALIASES, log=lambda *_: None)


def test_a_conversation_loads_the_generator_once(indexed, monkeypatch):
    # Ollama reloads a model (~4 s) whenever a call's context size differs from the
    # loaded one, so every call of a conversation has to ask for the same size.
    real_chat = ollama.chat
    loads: list[float] = []

    def timing_chat(*args, **kwargs):
        resp = real_chat(*args, **kwargs)
        loads.append((resp.load_duration or 0) / 1e9)
        return resp

    monkeypatch.setattr(ollama, "chat", timing_chat)
    session = Session()
    # Names the device in a form no alias matches, so the resolver asks the model too.
    answer("What memory type does the Aurora R sixteen use?", session, data_dir=TEST_DATA)
    answer("and how many slots are there?", session, data_dir=TEST_DATA)
    assert len(loads) >= 4, "expected the resolver, the reader and two generations"
    assert max(loads[1:]) < 2, loads


def _answer_with_env(**env: str) -> subprocess.CompletedProcess[str]:
    """Ask a question in a fresh process, as the CLI would, with `env` set."""
    code = (
        "import sys; from pathlib import Path; from alienrag.answer import Session, answer;"
        "answer('What memory type does the R16 use?', Session(devices=['r16']),"
        " data_dir=Path(sys.argv[1]))"
    )
    return subprocess.run(
        [sys.executable, "-c", code, str(TEST_DATA)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )


def test_the_generator_is_chosen_by_environment_variable(indexed):
    r = _answer_with_env(ALIENRAG_GEN_MODEL="no-such-generator")
    assert r.returncode != 0
    assert "no-such-generator" in r.stderr and "not found" in r.stderr, r.stderr


def test_asking_with_another_embedder_than_the_index_was_built_with_says_to_re_index(indexed):
    r = _answer_with_env(ALIENRAG_EMBED_MODEL="other-embedder")
    assert r.returncode != 0
    message = r.stderr.strip().splitlines()[-1]
    assert "other-embedder" in message, message
    assert "qwen3-embedding:0.6b" in message, message  # what the index has
    assert "run `index`" in message, message
