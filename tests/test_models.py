"""Which models the pipeline runs on, how they are loaded and what happens when the
generator returns nothing, seen through `answer`.

Runs against the real manuals and real Ollama models, sharing data/test-index with the
other test files; indexing is a no-op when nothing changed.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import ollama
import pytest

from alienrag.answer import SYSTEM_PROMPT, EmptyGeneration, Session, answer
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
    # (Asserted on the sizes: load times also depend on what else is using the GPU.)
    real_chat = ollama.chat
    sizes: list[int | None] = []

    def recording_chat(*args, **kwargs):
        sizes.append((kwargs.get("options") or {}).get("num_ctx"))
        return real_chat(*args, **kwargs)

    monkeypatch.setattr(ollama, "chat", recording_chat)
    session = Session()
    # Names the device in a form no alias matches, so the resolver asks the model too.
    answer("What memory type does the Aurora R sixteen use?", session, data_dir=TEST_DATA)
    answer("and how many slots are there?", session, data_dir=TEST_DATA)
    assert len(sizes) > 2, "expected more calls than the two generations"
    assert len(set(sizes)) == 1, sizes


def _answer_with_env(**env: str) -> subprocess.CompletedProcess[str]:
    """Ask a question in a fresh process, as the CLI would, with `env` set."""
    code = (
        "import sys; from pathlib import Path; from alienrag.answer import Session, answer;"
        "answer('What memory type does the R16 use?', Session(devices=['r16']),"
        " data_dir=Path(sys.argv[1]))"
    )
    return subprocess.run(
        [sys.executable, "-c", code, str(TEST_DATA)],
        env={k: v for k, v in os.environ.items() if not k.startswith("ALIENRAG_")} | env,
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


def test_asking_an_index_whose_embedding_was_interrupted_says_to_re_index(indexed, tmp_path):
    # `index` records a manual's embedder only once its chunks are embedded.
    shutil.copy(TEST_DATA / "devices.json", tmp_path)
    shutil.copytree(TEST_DATA / "lancedb", tmp_path / "lancedb")
    manifest = json.loads((TEST_DATA / "manifest.json").read_text(encoding="utf-8"))
    del manifest["alienware-aurora-r16-owners-manual-en-us.pdf"]["embedder"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="run `index`"):
        answer("What memory type does it use?", Session(devices=["r16"]), data_dir=tmp_path)


@pytest.mark.parametrize(
    "reply",
    [
        "",  # e.g. a thinking model that spent its whole reply thinking
        " \n\n",
        "CLARIFY: [R16 p.24]",  # a configuration question with nothing left to ask
    ],
)
def test_an_empty_generation_is_a_failure_that_can_be_retried(indexed, monkeypatch, reply):
    real_chat = ollama.chat

    def empty_generation(*args, **kwargs):
        resp = real_chat(*args, **kwargs)
        if kwargs["messages"][0]["content"] == SYSTEM_PROMPT:
            resp.message.content = reply
        return resp

    session = Session()
    assert answer("What memory type does it use?", session, data_dir=TEST_DATA).status == "needs-device"
    with monkeypatch.context() as m:
        m.setattr(ollama, "chat", empty_generation)
        with pytest.raises(EmptyGeneration, match="empty"):
            answer("Alienware Aurora R16", session, data_dir=TEST_DATA)
    # Repeating the reply to "Which device?" still means the question that was waiting.
    a = answer("Alienware Aurora R16", session, data_dir=TEST_DATA)
    assert a.status == "answered"
    assert "DDR5" in a.text, a.text
    assert [t.question for t in session.turns] == ["What memory type does it use?", "Alienware Aurora R16"]
