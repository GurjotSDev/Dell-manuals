"""Multi-turn behaviour: `answer` called repeatedly with the same session.

Runs against the real manuals and real Ollama models, sharing data/test-index with the
other test files; indexing is a no-op when nothing changed.
"""

import re
from pathlib import Path

import pytest

from alienrag.answer import Answer, Session, answer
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


@pytest.fixture
def chat(indexed):
    """A fresh session, and a function asking a question in it."""
    session = Session()
    return lambda question: answer(question, session, data_dir=TEST_DATA)


def test_follow_up_naming_no_device_inherits_the_previous_turns_devices(chat):
    chat("How do I remove the memory module from the Aurora ACT1250?")
    a = chat("and how do I put it back in?")
    assert a.status == "answered"
    assert [d.id for d in a.devices] == ["act1250"]
    assert {c.product for c in a.chunks} == {"act1250"}


def test_stating_a_configuration_mid_chat_keeps_the_active_device(chat):
    chat("How do I remove the memory module from the Aurora ACT1250?")
    a = chat("Mine has liquid cooling.")
    assert [d.id for d in a.devices] == ["act1250"]


def test_follow_up_is_rewritten_into_a_standalone_query_used_for_retrieval(chat):
    chat("How do I remove the memory module from the Aurora ACT1250?")
    a = chat("and how do I put it back in?")
    assert "memory" in a.query.lower(), a.query
    assert any("Installing the memory module" in c.headings for c in a.chunks), a.query


def test_follow_up_naming_another_device_switches_to_it(chat):
    chat("How do I remove the memory module from the Aurora ACT1250?")
    a = chat("what about on the R16?")
    assert [d.id for d in a.devices] == ["r16"]
    assert "memory" in a.query.lower(), a.query
    assert {c.product for c in a.chunks} == {"r16"}


def test_naming_the_device_after_being_asked_which_answers_the_original_question(chat):
    assert chat("How do I remove the memory module?").status == "needs-device"
    a = chat("The Aurora R16")
    assert a.status == "answered"
    assert [d.id for d in a.devices] == ["r16"]
    assert any("Removing the memory module" in c.headings for c in a.chunks), a.query


def test_stated_configuration_is_stored_and_tailors_later_answers(indexed):
    session = Session()
    noted = answer("Mine is an Aurora ACT1250 with liquid cooling.", session, data_dir=TEST_DATA)
    assert any("liquid" in c.lower() for c in session.configuration), session.configuration
    assert noted.chunks == [], noted.query  # a statement asks nothing, so nothing is retrieved
    # The ACT1250 ships air-cooled (fan and heat-sink, p.81-82) or liquid-cooled
    # (240 mm liquid-cooling assembly, p.83-84); only the latter applies here.
    a = answer("How do I remove the processor cooler?", session, data_dir=TEST_DATA)
    assert a.status == "answered"
    assert any("Removing the processor liquid-cooling assembly (240 mm)" in c.headings for c in a.chunks), a.query
    assert {83, 84} & {c.page for c in a.citations}, a.text


def test_configuration_stated_alongside_a_question_is_remembered(indexed):
    session = Session()
    a = answer("My ACT1250 has an RTX 5080. How many fans does it have?", session, data_dir=TEST_DATA)
    assert any("5080" in c for c in session.configuration), session.configuration
    assert a.status == "answered" and a.chunks, a.query


def test_a_new_session_remembers_nothing_from_an_earlier_one(chat):
    chat("How do I remove the memory module from the Aurora ACT1250?")
    a = answer("and how do I put it back in?", Session(), data_dir=TEST_DATA)
    assert a.status == "needs-device"


# Replying to "Which device?" with the full marketing name, as the UI's buttons do.


def test_an_identity_question_is_answered_once_the_device_is_named(indexed):
    session = Session()
    assert answer("What is my motherboard", session, data_dir=TEST_DATA).status == "needs-device"
    a = answer("Alienware Aurora ACT1250", session, data_dir=TEST_DATA)
    assert a.status == "answered" and a.chunks, a.text
    assert [d.id for d in a.devices] == ["act1250"]
    assert "motherboard" in a.query.lower() or "system board" in a.query.lower(), a.query
    assert not a.text.startswith("Noted"), a.text
    assert session.configuration == []


def test_a_procedure_question_is_answered_once_the_device_is_named(indexed):
    session = Session()
    assert answer("How do I remove the memory module?", session, data_dir=TEST_DATA).status == "needs-device"
    a = answer("Alienware Aurora R16", session, data_dir=TEST_DATA)
    assert a.status == "answered"
    assert [d.id for d in a.devices] == ["r16"]
    assert any("Removing the memory module" in c.headings for c in a.chunks), a.query
    assert session.configuration == []


def test_naming_the_device_with_a_configuration_still_answers_the_waiting_question(indexed):
    session = Session()
    assert answer("What is my motherboard", session, data_dir=TEST_DATA).status == "needs-device"
    a = answer("Alienware Aurora R16, and mine has liquid cooling", session, data_dir=TEST_DATA)
    assert a.status == "answered" and a.chunks, a.text
    assert [d.id for d in a.devices] == ["r16"]
    assert any("liquid" in c.lower() for c in session.configuration), session.configuration
    assert not any("R16" in c for c in session.configuration), session.configuration


# "Which part do I have" questions: the manual lists what the device ships with, not what
# is installed, so the answer is the documented options rather than a refusal (#27).

# R16 p.24-25 and ACT1250 p.23-24, the "Video" tables. The ACT1250 lists the same cards
# again by graphics-card bracket (p.27 and p.61).
DOCUMENTED_GPUS = {
    "r16": {
        "RTX 3050", "RTX 4060", "RTX 4060 TI", "RTX 4070", "RTX 4070 TI", "RTX 4070 SUPER",
        "RTX 4070 TI SUPER", "RTX 4080", "RTX 4080 SUPER", "RTX 4090", "RTX 4090D",
    },
    "act1250": {
        "RTX 4060", "RTX 4060 TI", "RTX 4070 SUPER", "RTX 4070 TI SUPER", "RTX 4080 SUPER",
        "RTX 4090", "RTX 5060", "RTX 5060 TI", "RTX 5070", "RTX 5070 TI", "RTX 5080",
    },
}  # fmt: skip
GPU_PAGES = {"r16": {24, 25}, "act1250": {23, 24, 27, 61}}
NAMES = {"r16": "Alienware Aurora R16", "act1250": "Alienware Aurora ACT1250"}


def _assert_lists_the_gpus(a: Answer, device: str) -> None:
    assert a.status == "answered", a.text
    assert [d.id for d in a.devices] == [device]
    found = re.findall(r"RTX\s*\d{4}D?\b(?:\s*Ti\b)?(?:\s*SUPER\b)?", a.text, re.IGNORECASE)
    listed = {" ".join(f.upper().split()) for f in found}
    assert DOCUMENTED_GPUS[device] <= listed, a.text
    assert GPU_PAGES[device] & {c.page for c in a.citations}, a.text


def test_which_gpu_do_i_have_is_answered_from_a_stated_configuration(indexed):
    session = Session(devices=["r16"], configuration=["RTX 4080 GPU"])
    a = answer("What GPU do I have?", session, data_dir=TEST_DATA)
    assert a.status == "answered"
    assert "4080" in a.text and "4090" not in a.text, a.text


WHICH_GPU = ["What GPU do I have?", "what graphics card does my computer have"]


@pytest.mark.parametrize("device", ["r16", "act1250"])
@pytest.mark.parametrize("question", WHICH_GPU)
def test_which_gpu_do_i_have_as_a_follow_up_lists_the_documented_options(chat, question, device):
    chat(f"How do I remove the memory module from the {NAMES[device]}?")
    _assert_lists_the_gpus(chat(question), device)


@pytest.mark.parametrize("device", ["r16", "act1250"])
@pytest.mark.parametrize("question", WHICH_GPU)
def test_which_gpu_do_i_have_is_answered_with_the_options_once_the_device_is_named(
    chat, question, device
):
    assert chat(question).status == "needs-device"
    _assert_lists_the_gpus(chat(NAMES[device]), device)


# "What is my motherboard": neither manual names a board model; the nearest identifying
# fact is the Chipset table of the specifications (#24).

# ACT1250 p.19 and R16 p.20, the "Chipset" tables: (page, chipset).
CHIPSETS = {"act1250": (19, "Z890"), "r16": (20, "Z690")}
_NO_MODEL = re.compile(
    r"\b(names no|no model|(doesn't|does not) (name|give|specify|identify)|not (named|given|specified))\b",
    re.IGNORECASE,
)


@pytest.mark.parametrize("device", ["act1250", "r16"])
def test_what_is_my_motherboard_as_a_follow_up_gives_the_chipset(chat, device):
    chat(f"How do I remove the memory module from the {NAMES[device]}?")
    a = chat("What is my motherboard")
    assert a.status == "answered", a.text
    page, chipset = CHIPSETS[device]
    assert any(c.headings[-1] == "Chipset" for c in a.chunks[:5]), [c.headings for c in a.chunks]
    assert chipset in a.text, a.text
    assert page in {c.page for c in a.citations}, a.text
    assert _NO_MODEL.search(a.text), a.text


def test_a_message_that_is_only_a_device_name_is_searched(chat):
    # Nothing is left to search for once the name is taken out.
    a = chat("R16?")
    assert [d.id for d in a.devices] == ["r16"]
    assert a.chunks and a.status in {"answered", "refused"}, a.text


def test_a_nickname_shared_by_several_devices_still_finds_the_devices_specs(indexed):
    # tests/aliases.json gives "aurora" to both devices.
    session = Session(devices=["r16"])
    a = answer("What motherboard is in the aurora?", session, data_dir=TEST_DATA)
    assert any(c.headings[-1] == "Chipset" for c in a.chunks[:5]), [c.headings for c in a.chunks]
    assert "Z690" in a.text, a.text


def test_what_a_part_is_for_is_still_explained(chat):
    a = chat("What is the CR2032 battery used for in the Aurora R16?")
    assert a.status == "answered", a.text
    assert not _NO_MODEL.search(a.text), a.text
