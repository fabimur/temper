"""The server through the official OpenAI Python client."""

import threading
import time

import openai
import pytest
from conftest import MODEL, Server

HELLO = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hello"},
]


def client(server: Server, key: str = "unused") -> openai.OpenAI:
    return openai.OpenAI(base_url=server.api, api_key=key, max_retries=0)


def wait_until(condition, what: str, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def test_lists_the_model(server: Server) -> None:
    models = client(server).models.list()
    assert [model.id for model in models.data] == [MODEL]
    assert client(server).models.retrieve(MODEL).id == MODEL


def test_chat_completion(server: Server) -> None:
    reply = client(server).chat.completions.create(
        model=MODEL, messages=HELLO, max_tokens=16, temperature=0
    )
    assert reply.object == "chat.completion"
    assert reply.model == MODEL
    assert len(reply.choices) == 1
    choice = reply.choices[0]
    assert choice.message.role == "assistant"
    assert choice.message.content
    assert choice.finish_reason == "length"
    usage = reply.usage
    assert usage is not None
    assert usage.completion_tokens == 16
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens


def test_streaming_gives_the_same_text(server: Server) -> None:
    api = client(server)
    whole = api.chat.completions.create(
        model=MODEL, messages=HELLO, max_tokens=24, temperature=0
    )
    stream = api.chat.completions.create(
        model=MODEL,
        messages=HELLO,
        max_tokens=24,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)
    assert all(chunk.object == "chat.completion.chunk" for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == 1

    # The last chunk only carries the usage; the one before it ends the choice.
    *content, last, usage = chunks
    assert usage.choices == []
    assert usage.usage is not None and usage.usage.completion_tokens == 24
    assert last.choices[0].finish_reason == "length"
    assert content[0].choices[0].delta.role == "assistant"
    text = "".join(chunk.choices[0].delta.content or "" for chunk in content)
    assert text == whole.choices[0].message.content


def test_stop_seed_and_sampling_options(server: Server) -> None:
    api = client(server)

    def sample(seed: int) -> str:
        reply = api.chat.completions.create(
            model=MODEL,
            messages=HELLO,
            max_tokens=24,
            temperature=1.5,
            top_p=0.9,
            presence_penalty=0.5,
            frequency_penalty=0.5,
            seed=seed,
            extra_body={"top_k": 50, "min_p": 0.01, "repetition_penalty": 1.1},
        )
        return reply.choices[0].message.content or ""

    assert sample(1) == sample(1)
    assert sample(1) != sample(2)

    free = api.chat.completions.create(
        model=MODEL, messages=HELLO, max_tokens=40, temperature=0
    )
    text = free.choices[0].message.content or ""
    stop = text[len(text) // 2 : len(text) // 2 + 3]
    stopped = api.chat.completions.create(
        model=MODEL, messages=HELLO, max_tokens=40, temperature=0, stop=[stop]
    )
    assert stopped.choices[0].finish_reason == "stop"
    assert stopped.choices[0].message.content == text.split(stop)[0]


def test_text_completion(server: Server) -> None:
    api = client(server)
    whole = api.completions.create(
        model=MODEL, prompt="Once upon a time", max_tokens=12, temperature=0
    )
    assert whole.object == "text_completion"
    assert whole.choices[0].text
    assert whole.choices[0].finish_reason == "length"
    assert whole.usage is not None and whole.usage.completion_tokens == 12

    stream = api.completions.create(
        model=MODEL,
        prompt="Once upon a time",
        max_tokens=12,
        temperature=0,
        stream=True,
    )
    assert "".join(chunk.choices[0].text for chunk in stream) == whole.choices[0].text


def test_errors_arrive_as_the_exceptions_of_the_client(server: Server) -> None:
    api = client(server)
    with pytest.raises(openai.NotFoundError) as not_found:
        api.chat.completions.create(model="gpt-4o", messages=HELLO)
    assert not_found.value.code == "model_not_found"

    with pytest.raises(openai.BadRequestError) as bad:
        api.chat.completions.create(model=MODEL, messages=HELLO, temperature=5)
    assert "temperature" in str(bad.value)

    # More than the 2048 tokens of context, with and without streaming.
    long = [{"role": "user", "content": "word " * 3000}]
    for stream in (False, True):
        with pytest.raises(openai.BadRequestError) as too_long:
            api.chat.completions.create(model=MODEL, messages=long, stream=stream)
        assert "context" in str(too_long.value)


def test_api_key(locked_server: Server) -> None:
    with pytest.raises(openai.AuthenticationError):
        client(locked_server, key="sk-wrong-key").models.list()
    api = client(locked_server, key="sk-test-key")
    assert [model.id for model in api.models.list().data] == [MODEL]
    reply = api.chat.completions.create(model=MODEL, messages=HELLO, max_tokens=4)
    assert reply.usage is not None and reply.usage.completion_tokens == 4


def test_a_full_queue_is_a_rate_limit_error(small_queue_server: Server) -> None:
    server = small_queue_server
    api = client(server)

    def long_stream():
        # No max_tokens: generation runs until the context is full.
        return api.chat.completions.create(
            model=MODEL, messages=HELLO, temperature=0, stream=True
        )

    serving = long_stream()
    # The second request waits in the queue. The client only returns once the
    # response starts, so the waiting happens on another thread.
    waiting = threading.Thread(target=lambda: long_stream().close(), daemon=True)
    waiting.start()
    wait_until(lambda: server.metric("temper_requests_in_flight") == 2, "the queue")

    with pytest.raises(openai.RateLimitError) as full:
        long_stream()
    assert full.value.code == "queue_full"
    serving.close()
    waiting.join(timeout=20)


def test_closing_a_stream_cancels_the_generation(server: Server) -> None:
    cancelled = 'temper_requests_total{outcome="cancelled"}'
    before = server.metric(cancelled)
    generated = server.metric("temper_completion_tokens_total")

    stream = client(server).chat.completions.create(
        model=MODEL, messages=HELLO, temperature=0, stream=True
    )
    for received, _ in enumerate(stream):
        if received == 5:
            break
    stream.close()

    wait_until(lambda: server.metric(cancelled) == before + 1, "the cancellation")
    # Far from the ~2000 tokens the context has room for.
    assert server.metric("temper_completion_tokens_total") - generated < 1900
    assert server.metric("temper_requests_in_flight") == 0
