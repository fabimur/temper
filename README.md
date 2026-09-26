# temper

[![CI](https://github.com/FabiMur/temper/actions/workflows/ci.yml/badge.svg)](https://github.com/FabiMur/temper/actions/workflows/ci.yml)

LLM inference engine written from scratch in Rust, with hand-written Metal kernels
for Apple Silicon. The goal is to load a Llama-family model from a GGUF file, run it
on the CPU or the GPU, and serve it through an OpenAI-compatible API, with every
layer checked against a reference implementation.

No candle, no burn, no ndarray, no MLX bindings: tensors, kernels, the GGUF parser,
the KV cache and the sampler are all written here.

## Status

Work in progress. It can chat on the GPU or the CPU with f32, f16, Q8_0 and Q4_0
models:

- [x] GGUF v3 parser: metadata, tensor infos, mmap-backed tensor data
- [x] `temper inspect`
- [x] Golden fixtures generated from Hugging Face `transformers`
- [x] CPU reference backend, matching `transformers` to 1e-4 after every layer
- [x] Tokenizer, chat templates, sampler, streaming output
- [x] `temper run`
- [x] Metal backend: f16 kernels, one command buffer per token, pooled buffers,
      weights used straight from the mapped file
- [x] Q8_0 / Q4_0 weights, decoded inside the matmul kernel; decoding checked bit
      for bit against ggml, perplexity against llama.cpp
- [ ] OpenAI-compatible server

## Usage

Chat with a model. It needs the GGUF file and the model's
`tokenizer.json` next to it:

```bash
cargo run --release -- run path/to/model.gguf
```

```text
qwen2.5-0.5b-instruct on cpu: 24 layers, context 8192 tokens, loaded in 0.45s
/clear starts a new conversation, /exit or ctrl-d quits

>>> My name is Fabian. Reply with a short greeting.
Hello! How can I assist you today?
[prompt 41 tokens (0 cached) at 157.5 tok/s, generated 9 at 49.4 tok/s, stop]
>>> What is my name?
Your name is Fabian.
[prompt 65 tokens (50 cached) at 160.1 tok/s, generated 6 at 48.8 tok/s, stop]
```

It runs on the GPU by default; `--backend cpu` selects the reference implementation.
`-p "..."` answers one message and exits. Sampling is controlled with `--temperature`,
`--top-k`, `--top-p`, `--min-p`, `--repeat-penalty` and `--seed`; see `temper run --help`.

## Performance

Apple M6 with 32 GB, macOS 27.3. A 137 token prompt, 128 generated tokens, greedy
sampling, median of five runs after a warm-up. llama.cpp is `llama-bench -p 128 -n 128`
on the same file, with its Metal backend.

| model | | prompt (tok/s) | generation (tok/s) |
| --- | --- | ---: | ---: |
| Qwen2.5-7B-Instruct Q4_0 | temper | 199 | 31.1 |
| | llama.cpp | 984 | 31.9 |
| Qwen2.5-0.5B-Instruct Q4_0 | temper | 2451 | 267 |
| | llama.cpp | 9512 | 313 |
| Qwen2.5-0.5B-Instruct Q8_0 | temper | 2260 | 202 |
| | llama.cpp | 8890 | 231 |
| Qwen2.5-0.5B-Instruct f16 | temper | 2254 | 119 |
| | llama.cpp | 7612 | 138 |

Generation on the 7B model is at 98% of llama.cpp: at that size a token is
limited by how fast the weights can be read, and both read them once. On the small
model the fixed cost per token shows and temper is at 85%. Prompt processing is the
weak spot, four to five times slower than llama.cpp, whose matrix-matrix kernel is
far better than the one here.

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
are not always pure: the official Qwen2.5-7B Q4_0 stores `output.weight` as Q6_K. The
numbers above use that file with the one tensor re-encoded:

```bash
llama-quantize --allow-requantize --output-tensor-type q8_0 in.gguf out.gguf Q4_0
```

The CPU backend is the reference the GPU kernels are tested against. It is written
to be obviously correct, not fast.

Look inside a GGUF file:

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
- `crates/engine` — sampler, streaming detokenizer, stop strings, generation loop.
- `crates/cli` — the `temper` binary.
- `tools/golden` — Python script that builds two tiny random models (one Llama, one
  Qwen2), writes them as GGUF and saves what `transformers` computes for a fixed
  input: the hidden state after every layer and the logits.
- `tests/fixtures` — the output of that script.
- `fuzz` — `cargo fuzz` target for the parser.

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# regenerate the fixtures (needs uv)
uv run tools/golden/make_golden.py

# fuzz the parser (needs nightly and cargo-fuzz)
cd fuzz && cargo +nightly fuzz run gguf_parse
```

## License

MIT
