# temper

[![CI](https://github.com/FabiMur/temper/actions/workflows/ci.yml/badge.svg)](https://github.com/FabiMur/temper/actions/workflows/ci.yml)

LLM inference engine written from scratch in Rust, with hand-written Metal kernels
for Apple Silicon. It loads a Llama-family model from a GGUF file, runs it on the
GPU or the CPU, and serves it through an OpenAI-compatible API, with every layer
checked against a reference implementation.

No candle, no burn, no ndarray, no MLX bindings: tensors, kernels, the GGUF parser,
the KV cache and the sampler are all written here.

## Status

- [x] GGUF v3 parser: metadata, tensor infos, mmap-backed tensor data
- [x] Golden fixtures generated from Hugging Face `transformers`
- [x] CPU reference backend, matching `transformers` to 1e-4 after every layer
- [x] Tokenizer, chat templates, sampler, streaming output
- [x] Metal backend: f16 kernels, one command buffer per token, pooled buffers,
      weights used straight from the mapped file
- [x] Q8_0 / Q4_0 weights, decoded inside the matmul kernels; decoding checked bit
      for bit against ggml, perplexity against llama.cpp
- [x] OpenAI-compatible server: chat and text completions, streaming, a request
      queue, cancellation when the client goes away, metrics
- [x] `temper run`, `serve`, `pull`, `bench`, `perplexity`, `inspect`

What it does not do: more than one model per server, batching of concurrent
requests (they are served one after another), tool calls, logprobs, embeddings, and
any quantization other than Q8_0 and Q4_0.

## Usage

Fetch a model from the Hugging Face Hub and chat with it:

```bash
cargo build --release
./target/release/temper pull Qwen/Qwen2.5-0.5B-Instruct-GGUF
./target/release/temper run Qwen/Qwen2.5-0.5B-Instruct-GGUF
```

```text
qwen2.5-0.5b-instruct on metal: 24 layers, context 32768 tokens, loaded in 0.18s
/clear starts a new conversation, /exit or ctrl-d quits

>>> My name is Fabian. Reply with a short greeting.
Hello, Fabian! How can I assist you today?
[prompt 41 tokens (0 cached) at 1102.3 tok/s, generated 12 at 230.0 tok/s, stop]
>>> What is my name?
Your name is Fabian.
[prompt 68 tokens (53 cached) at 773.9 tok/s, generated 6 at 235.4 tok/s, stop]
```

`pull` takes `<repo>` or `<repo>:<file>`, picks the Q4_0 file when a repository has
several, also fetches the `tokenizer.json` (GGUF repositories rarely have one, so it
looks in the repository the name points at), and checks size and hash of everything
before keeping it. Models land in `~/.cache/temper/models`. A path to a `.gguf` file
works everywhere a pulled name does; the `tokenizer.json` is expected next to it.

`run` uses the GPU by default; `--backend cpu` selects the reference implementation.
`-p "..."` answers one message and exits. Sampling is controlled with `--temperature`,
`--top-k`, `--top-p`, `--min-p`, `--repeat-penalty` and `--seed`.

### Server

```bash
./target/release/temper serve Qwen/Qwen2.5-0.5B-Instruct-GGUF --port 8080
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
stream = client.chat.completions.create(
    model="qwen2.5-0.5b-instruct-q4_0",
    messages=[{"role": "user", "content": "Name three colors."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

| endpoint | |
| --- | --- |
| `POST /v1/chat/completions` | messages through the model's chat template |
| `POST /v1/completions` | raw text, continued as it is |
| `GET /v1/models` | the one model, under its file name or `--alias` |
| `GET /health` | answers while the server is up, loaded model or not |
| `GET /metrics` | Prometheus counters: requests by outcome, tokens, seconds |

Both completion endpoints take `stream` (server-sent events ending in `[DONE]`, with a
usage chunk if `stream_options.include_usage` is set), `max_tokens`, `temperature`,
`top_p`, `stop`, `seed`, `frequency_penalty` and `presence_penalty`, plus `top_k`, `min_p`
and `repetition_penalty`. Errors come in OpenAI's JSON shape: 400 for a bad request or
a prompt longer than the context, 401 for a bad key, 404 for another model, 429 when
the queue is full and 503 when the model cannot be loaded.

One request runs at a time and the rest wait in a queue, in order. A request whose
client disconnects is dropped, whether it was waiting or generating. The prompt
shared with the previous request is not processed again, so each turn of a chat
only pays for what is new.

Settings come from flags, then environment variables, then
`~/.config/temper/config.toml` (or `--config`):

| flag | variable / key | default | |
| --- | --- | --- | --- |
| `<model>` | `TEMPER_MODEL` / `model` | | file or pulled name |
| `--backend` | `TEMPER_BACKEND` / `backend` | `metal` on macOS | `metal` or `cpu` |
| `--host` | `TEMPER_HOST` / `host` | `127.0.0.1` | |
| `--port` | `TEMPER_PORT` / `port` | `8080` | |
| `--kv-memory` | `TEMPER_KV_MEMORY` / `kv_memory` | `512` | MiB of key/value cache; decides the context length |
| `--preload` | `TEMPER_PRELOAD` / `preload` | off | load at startup instead of on the first request |
| `--idle-unload` | `TEMPER_IDLE_UNLOAD` / `idle_unload` | never | seconds without requests before the model is freed |
| `--queue-depth` | `TEMPER_QUEUE_DEPTH` / `queue_depth` | `16` | requests that may wait |
| `--api-key` | `TEMPER_API_KEY` / `api_key` | none | required as a bearer token on `/v1` |
| `--alias` | `TEMPER_ALIAS` / `alias` | file name | the model id clients use |
| `--tokenizer` | `TEMPER_TOKENIZER` / `tokenizer` | next to the model | |

## Performance

Qwen2.5-7B-Instruct Q4_0 on an Apple M6 with 32 GB, macOS 27.3. Median of five runs
after a warm-up, with the lowest and highest run in parentheses; every run starts
with an empty cache.

| case | engine | first token (ms) | prompt (tok/s) | generation (tok/s) |
| --- | --- | ---: | ---: | ---: |
| 128 in, 128 out (137 + 128) | temper | 534 (530-537) | 257 (255-258) | 30.6 (30.4-30.8) |
|  | llama.cpp | 264 (263-265) | 593 (590-595) | 30.4 (28.8-31.5) |
|  | mlx | 188 (187-190) | 857 (850-862) | 35.2 (33.7-35.4) |
| 4k in, 128 out (4083 + 128) | temper | 16837 (16519-17711) | 242 (231-247) | 25.1 (22.6-25.8) |
|  | llama.cpp | 4718 (4714-4728) | 872 (870-872) | 29.3 (26.4-29.5) |
|  | mlx | 4628 (4597-4729) | 889 (870-895) | 29.2 (28.2-29.7) |
| 128 in, 1k out (137 + 1024) | temper | 545 (537-558) | 251 (245-255) | 29.3 (28.3-29.8) |
|  | llama.cpp | 281 (279-285) | 561 (554-567) | 26.9 (26.8-28.1) |
|  | mlx | 213 (209-214) | 766 (759-784) | 29.5 (29.2-31.3) |

Generation is level with llama.cpp on short contexts and at 86% of it with 4k tokens
of context; MLX is up to 15% faster. At this size a token is limited by how fast the
weights can be read, and all three read them once.

Prompt processing is the weak spot: 2.3 times slower than llama.cpp on a short prompt
and 3.6 times on a long one, which is also what the time to the first token shows.
The matrix-matrix kernel here gets about half of what the other two get out of the
GPU.

How this was measured: `python bench/compare.py <model.gguf> --mlx-model <repo>` runs
`temper bench` on the prompts in `bench/`, then `llama-bench` (llama.cpp 1579b0254, on
the same file) and `mlx_lm.benchmark` (mlx-lm 0.32.2, on
`mlx-community/Qwen2.5-7B-Instruct-4bit`) with the same token counts. Those two tools
do not report the time to the first token; for them it is the prompt time plus one
generated token. llama-bench only times generation after a prompt together with the
prompt, so its generation speed is what remains after taking the prompt time out.
The raw results are in `bench/results/`.

Quantization does not change the answers: perplexity on the first 40 windows of the
WikiText-2 test set (`temper perplexity` against `llama-perplexity`, both with windows
of 512 tokens):

| model | temper | llama.cpp |
| --- | ---: | ---: |
| Qwen2.5-7B-Instruct Q4_0 (20 windows) | 7.8100 | 7.8102 |
| Qwen2.5-0.5B-Instruct Q4_0 | 15.8792 | 15.8804 |
| Qwen2.5-0.5B-Instruct Q8_0 | 14.2014 | 14.2089 |
| Qwen2.5-0.5B-Instruct f16 | 14.1687 | 14.1762 |

### Which files work

GGUF files whose tensors are all F32, F16, Q8_0 or Q4_0. Anything else is refused
when the model is loaded, with the name of the tensor. Note that recent Q4_0 files
are not always pure: the official Qwen2.5-7B Q4_0 stores `output.weight` as Q6_K (and
comes split in two files). The numbers above use that file, merged and with the one
tensor re-encoded:

```bash
llama-gguf-split --merge qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf merged.gguf
llama-quantize --allow-requantize --output-tensor-type q8_0 merged.gguf out.gguf Q4_0
```

The CPU backend is the reference the GPU kernels are tested against. It is written
to be obviously correct, not fast.

## Inspecting a file

```bash
cargo run --release -- inspect path/to/model.gguf
```

```text
file         qwen2.5-0.5b-instruct-q4_0.gguf
size         408.87 MiB
version      3
alignment    32
data offset  5947744
parameters   630.2M
tensor data  403.20 MiB

metadata (26)
  general.architecture                    str  "qwen2"
  qwen2.block_count                       u32  24
  qwen2.context_length                    u32  32768
  ...

tensors (291)
  output.weight              [896, 151936]          Q8_0   137.94 MiB
  token_embd.weight          [896, 151936]          Q4_0    73.03 MiB
  blk.0.attn_norm.weight     [896]                  F32      3.50 KiB
  ...
```

Shapes are printed in GGUF order, innermost dimension first.

## Layout

- `crates/loader` — GGUF parser and a small safetensors reader. Model files are
  untrusted input: every length, count and offset is checked against the file size
  before anything is read or allocated, and the tensor data is memory-mapped rather
  than copied.
- `crates/core` — the `Backend` trait, tensor handles, the KV cache.
- `crates/backend-cpu` — scalar f32 implementation of every op.
- `crates/backend-metal` — the same ops as Metal compute kernels
  (`shaders/kernels.metal`), compared against the CPU backend with property tests.
  `cargo run --release -p temper-backend-metal --example kernels` times each kernel.
- `crates/models` — the Llama decoder, written once against the `Backend` trait.
  Handles the two RoPE layouts found in GGUF files (interleaved pairs for `llama`,
  split halves for `qwen2`), grouped-query attention and tied embeddings.
- `crates/engine` — sampler, streaming detokenizer, stop strings, the generation
  loop, and the thread that owns the model and serves a queue of requests.
- `crates/server` — the HTTP API, on axum.
- `crates/cli` — the `temper` binary.
- `bench` — the benchmark prompts, the comparison script and its results.
- `tools/golden` — Python scripts that build tiny random models (Llama and Qwen2,
  plain and quantized), write them as GGUF and save what `transformers` computes for
  a fixed input: the hidden state after every layer and the logits.
- `tests/fixtures` — the output of those scripts.
- `tests/api` — the server tested through the OpenAI Python client and LiteLLM.
- `fuzz` — `cargo fuzz` target for the parser.

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# the API through real clients (needs uv)
cargo build -p temper-cli
uv run --with openai --with litellm --with pytest pytest tests/api

# regenerate the fixtures (needs uv)
uv run tools/golden/make_golden.py

# fuzz the parser (needs nightly and cargo-fuzz)
cd fuzz && cargo +nightly fuzz run gguf_parse
```

## License

MIT
