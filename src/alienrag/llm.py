"""The generator model: every call goes through `chat`, so all load it the same way."""

import ollama

from alienrag import config


def chat(system: str, user: str, schema: dict | None = None) -> str:
    """The generator's reply, as JSON matching `schema` when given.

    Ollama reloads a model (~4 s or more) when a call's context size differs from the
    loaded one, so short calls ask for the same context as answer generation.
    """
    resp = ollama.chat(
        model=config.GEN_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        format=schema,
        options={"num_ctx": config.GEN_NUM_CTX, "temperature": 0},
    )
    return resp.message.content or ""
