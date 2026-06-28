# temper

[![CI](https://github.com/FabiMur/temper/actions/workflows/ci.yml/badge.svg)](https://github.com/FabiMur/temper/actions/workflows/ci.yml)

LLM inference engine written from scratch in Rust, with hand-written Metal kernels
for Apple Silicon. The goal is to load a Llama-family model from a GGUF file, run it
on the CPU or the GPU, and serve it through an OpenAI-compatible API, with every
layer checked against a reference implementation.

No candle, no burn, no ndarray, no MLX bindings: tensors, kernels, the GGUF parser,
the KV cache and the sampler are all written here.

## Status

Work in progress. So far there is only the foundation:

- [x] GGUF v3 parser: metadata, tensor infos, mmap-backed tensor data
- [x] `temper inspect`
- [x] Golden fixtures generated from Hugging Face `transformers`
- [ ] CPU forward pass
- [ ] Metal backend
- [ ] Q8_0 / Q4_0 quantization
- [ ] OpenAI-compatible server

## Usage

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
