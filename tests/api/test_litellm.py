"""The server through LiteLLM, which reaches it as an OpenAI-compatible provider."""

import litellm
import pytest
from conftest import MODEL, Server

HELLO = [{"role": "user", "content": "hello"}]


def options(server: Server) -> dict:
    return {
        "model": f"openai/{MODEL}",
        "api_base": server.api,
        "api_key": "unused",
        "num_retries": 0,
    }


def test_completion(server: Server) -> None:
    reply = litellm.completion(
        messages=HELLO, max_tokens=16, temperature=0, **options(server)
    )
    assert reply.choices[0].message.content
    assert reply.choices[0].finish_reason == "length"
    assert reply.usage.completion_tokens == 16
    assert reply.usage.total_tokens == reply.usage.prompt_tokens + 16


def test_streaming(server: Server) -> None:
    whole = litellm.completion(
        messages=HELLO, max_tokens=16, temperature=0, **options(server)
    )
    stream = litellm.completion(
        messages=HELLO, max_tokens=16, temperature=0, stream=True, **options(server)
    )
    chunks = list(stream)
    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert text == whole.choices[0].message.content
    assert chunks[-1].choices[0].finish_reason == "length"


def test_errors_are_mapped(server: Server) -> None:
    with pytest.raises(litellm.BadRequestError) as bad:
        litellm.completion(messages=HELLO, temperature=5, **options(server))
    assert "temperature" in str(bad.value)

    wrong = {**options(server), "model": "openai/gpt-4o"}
    with pytest.raises(litellm.NotFoundError):
        litellm.completion(messages=HELLO, **wrong)
