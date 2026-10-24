"""Starts `temper serve` on the tiny chat fixture for the API tests.

The model is random, so what it says means nothing. What is tested is that real
clients can talk to the server: the official OpenAI Python client and LiteLLM.

    cargo build -p temper-cli
    uv run --with openai --with litellm --with pytest pytest tests/api
"""

import os
import re
import subprocess
import threading
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tiny-chat/tiny-chat.gguf"
MODEL = "tiny-chat"


@dataclass
class Server:
    url: str
    """Base URL of the server, without /v1."""

    @property
    def api(self) -> str:
        return f"{self.url}/v1"

    def metric(self, name: str) -> float:
        """The current value of one sample of /metrics."""
        with urllib.request.urlopen(f"{self.url}/metrics") as response:
            text = response.read().decode()
        match = re.search(rf"^{re.escape(name)} (\S+)$", text, flags=re.MULTILINE)
        assert match, f"{name} is not in /metrics"
        return float(match.group(1))


def binary() -> Path:
    path = Path(os.environ.get("TEMPER_BIN", ROOT / "target/debug/temper"))
    if not path.exists():
        pytest.exit(f"{path} does not exist, run `cargo build -p temper-cli` first")
    return path


def serve(*args: str) -> Iterator[Server]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TEMPER_")}
    command = [binary(), "serve", FIXTURE, "--backend", "cpu", "--port", "0", *args]
    process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True, env=env)
    assert process.stderr is not None
    try:
        for line in process.stderr:
            if match := re.search(r"on (http://\S+)", line):
                break
        else:
            pytest.fail("the server exited before it was listening")
        # Keep reading the log so the server never blocks on a full pipe.
        threading.Thread(target=process.stderr.read, daemon=True).start()
        yield Server(match.group(1))
    finally:
        process.kill()
        process.wait()


@pytest.fixture(scope="session")
def server() -> Iterator[Server]:
    yield from serve()


@pytest.fixture
def locked_server() -> Iterator[Server]:
    """A server that wants an API key."""
    yield from serve("--api-key", "sk-test-key")


@pytest.fixture
def small_queue_server() -> Iterator[Server]:
    """A server where only one request may wait."""
    yield from serve("--queue-depth", "1")
