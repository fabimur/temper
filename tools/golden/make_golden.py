# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "gguf>=0.10",
#     "numpy",
#     "safetensors",
#     "torch",
#     "transformers>=5",
# ]
# ///
"""Generate the golden fixtures used by the Rust tests.

For each tiny model this writes two files into tests/fixtures:

  <name>.gguf         the weights, laid out the way llama.cpp's converter would
  <name>.safetensors  input ids plus what transformers computes for them: the
                      hidden state after every layer, the final norm and the logits

The quantized variants (<name>-q8_0, <name>-q4_0) store every matrix in a ggml block
format. Their reference comes from transformers running on the weights decoded by
the gguf package, so it checks our decoding and nothing else.

tiny-chat/ is a model directory like the ones temper is pointed at: a GGUF with a
chat template and the tokenizer.json next to it. Its vocabulary matches the tiny
tokenizer fixture (made by make_tokenizer.py, which has to run first), so the whole
path from a chat request to streamed text can be tested without a real model.

quant-blocks.safetensors holds raw Q8_0 and Q4_0 blocks next to what the gguf
package decodes them to, for a bit-for-bit comparison.

The Rust side loads the GGUF, runs the same ids and compares layer by layer, so a
mistake in RoPE, the weight layout or the attention mask shows up at the first layer
that goes wrong instead of as slightly-off logits.

Usage: uv run tools/golden/make_golden.py [--out tests/fixtures]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

SEED = 0
SEQ_LEN = 12

# Small enough to commit, awkward enough to catch bugs: grouped-query attention
# (4 heads sharing 2 kv heads) and a head size that is not a power of two times the width.
COMMON = {
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 160,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
}


def tiny_llama() -> LlamaForCausalLM:
    config = LlamaConfig(
        **COMMON, rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False
    )
    return LlamaForCausalLM(config)


def tiny_qwen2() -> Qwen2ForCausalLM:
    # Qwen2 differs from Llama where it matters for us: biases on q/k/v, tied
    # embeddings, and (in GGUF) the non-interleaved RoPE layout.
    config = Qwen2Config(
        **COMMON, rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True
    )
    return Qwen2ForCausalLM(config)


def randomize(model: torch.nn.Module) -> None:
    """The default init (std 0.02) gives activations so small that everything looks
    correct. Use a scale where a wrong op actually moves the numbers."""
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                std = 1.0 if "embed_tokens" in name else param.shape[1] ** -0.5
                param.copy_(torch.randn(param.shape, generator=gen) * std)
            elif name.endswith("bias"):
                param.copy_(torch.randn(param.shape, generator=gen) * 0.1)
            else:  # norm weights
                param.copy_(1.0 + torch.randn(param.shape, generator=gen) * 0.1)


def hf_permute(weight: np.ndarray, n_head: int) -> np.ndarray:
    """The inverse of reverse_hf_permute: from the GGUF layout back to transformers'."""
    return (
        weight.reshape(n_head, weight.shape[0] // n_head // 2, 2, *weight.shape[1:])
        .swapaxes(1, 2)
        .reshape(weight.shape)
    )


def reverse_hf_permute(weight: np.ndarray, n_head: int) -> np.ndarray:
    """Undo the permutation transformers applies to q/k so that its rotate-half RoPE
    matches the original interleaved one. Same as convert_hf_to_gguf.py in llama.cpp:
    GGUF files with the "llama" architecture store q/k in the interleaved layout."""
    return (
        weight.reshape(n_head, 2, weight.shape[0] // n_head // 2, *weight.shape[1:])
        .swapaxes(1, 2)
        .reshape(weight.shape)
    )


def gguf_name(name: str) -> str | None:
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    if name == "lm_head.weight":
        return "output.weight"
    _, _, layer, *rest = name.split(".")
    table = {
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down",
        "input_layernorm": "attn_norm",
        "post_attention_layernorm": "ffn_norm",
    }
    module, kind = ".".join(rest[:-1]), rest[-1]
    return f"blk.{layer}.{table[module]}.{kind}"


QUANT_TYPES = {
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "q4_0": gguf.GGMLQuantizationType.Q4_0,
}


def write_gguf(
    path: Path,
    arch: str,
    model: torch.nn.Module,
    qtype: gguf.GGMLQuantizationType | None = None,
    chat: dict[str, int] | None = None,
) -> None:
    """With a qtype, matrices are stored quantized and the model is left holding
    the decoded values, so that what it computes next is the reference for them."""
    config = model.config
    writer = gguf.GGUFWriter(path, arch)
    writer.add_name(path.stem)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_rope_freq_base(config.rope_parameters["rope_theta"])
    writer.add_vocab_size(config.vocab_size)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    if chat is not None:
        writer.add_bos_token_id(chat["endoftext"])
        writer.add_eos_token_id(chat["im_end"])
        writer.add_add_bos_token(False)
        writer.add_chat_template(CHATML)

    for name, param in model.state_dict().items():
        if name == "lm_head.weight" and config.tie_word_embeddings:
            continue
        data = param.numpy().astype(np.float32)
        if arch == "llama":
            if name.endswith("q_proj.weight"):
                data = reverse_hf_permute(data, config.num_attention_heads)
            elif name.endswith("k_proj.weight"):
                data = reverse_hf_permute(data, config.num_key_value_heads)
        data = np.ascontiguousarray(data)
        if qtype is None or data.ndim < 2:
            writer.add_tensor(gguf_name(name), data)
            continue

        blocks = gguf.quants.quantize(data, qtype)
        writer.add_tensor(gguf_name(name), blocks, raw_dtype=qtype)
        decoded = gguf.quants.dequantize(blocks, qtype).astype(np.float32)
        if arch == "llama":
            if name.endswith("q_proj.weight"):
                decoded = hf_permute(decoded, config.num_attention_heads)
            elif name.endswith("k_proj.weight"):
                decoded = hf_permute(decoded, config.num_key_value_heads)
        with torch.no_grad():
            param.copy_(torch.from_numpy(np.ascontiguousarray(decoded)))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def write_golden(path: Path, model: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(SEED + 1)
    input_ids = torch.randint(0, model.config.vocab_size, (1, SEQ_LEN), generator=gen)

    # output_hidden_states is not enough: its last entry has already been through
    # the final norm. Hooks give the raw output of every layer.
    layer_outputs: list[torch.Tensor] = []

    def keep(_module, _inputs, output) -> None:
        layer_outputs.append(output[0] if isinstance(output, tuple) else output)

    hooks = [layer.register_forward_hook(keep) for layer in model.model.layers]
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True)
    for hook in hooks:
        hook.remove()

    tensors = {"input_ids": input_ids[0].numpy().astype(np.int32)}
    # hidden.0 is the embedding output, hidden.N the output of layer N-1.
    tensors["hidden.0"] = out.hidden_states[0][0].numpy()
    for i, hidden in enumerate(layer_outputs):
        tensors[f"hidden.{i + 1}"] = hidden[0].numpy()
    tensors["final_norm"] = out.hidden_states[-1][0].numpy()
    tensors["logits"] = out.logits[0].numpy()
    save_file(tensors, path)


CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def write_chat_model(out: Path) -> None:
    """A random Qwen2 as large as the tiny tokenizer's vocabulary, with what a chat
    needs in the metadata. The context is long so that a generation can be made to
    last long enough to cancel it."""
    tokenizer = out / "tiny-tokenizer.json"
    vocab = json.loads(tokenizer.read_text())
    special = {token["content"]: token["id"] for token in vocab["added_tokens"]}
    size = len(vocab["model"]["vocab"])

    config = Qwen2Config(
        **{**COMMON, "vocab_size": size, "max_position_embeddings": 2048},
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(config).eval().to(torch.float32)
    randomize(model)

    directory = out / "tiny-chat"
    directory.mkdir(exist_ok=True)
    chat = {"endoftext": special["<|endoftext|>"], "im_end": special["<|im_end|>"]}
    write_gguf(directory / "tiny-chat.gguf", "qwen2", model, chat=chat)
    shutil.copyfile(tokenizer, directory / "tokenizer.json")


def write_quant_blocks(path: Path) -> None:
    """Rows with very different ranges, an all-zero row and a few extreme values,
    quantized and decoded by the gguf package."""
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((12, 96)).astype(np.float32)
    values *= np.logspace(-3, 2, 12, dtype=np.float32)[:, None]
    values[3] = 0.0
    values[5, ::7] = 250.0
    values[6, 40] = -1e-6

    tensors = {"values": values}
    for name, qtype in QUANT_TYPES.items():
        blocks = gguf.quants.quantize(values, qtype)
        tensors[name] = np.ascontiguousarray(blocks).view(np.uint8)
        tensors[f"{name}.decoded"] = gguf.quants.dequantize(blocks, qtype).astype(
            np.float32
        )
    save_file(tensors, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    for name, arch, build in [
        ("tiny-llama", "llama", tiny_llama),
        ("tiny-qwen2", "qwen2", tiny_qwen2),
    ]:
        model = build().eval().to(torch.float32)
        randomize(model)
        write_gguf(args.out / f"{name}.gguf", arch, model)
        write_golden(args.out / f"{name}.safetensors", model)
        print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters")

        for suffix, qtype in QUANT_TYPES.items():
            # Each variant quantizes the original weights, not the previous variant's.
            quantized = build().eval().to(torch.float32)
            quantized.load_state_dict(model.state_dict())
            write_gguf(args.out / f"{name}-{suffix}.gguf", arch, quantized, qtype)
            write_golden(args.out / f"{name}-{suffix}.safetensors", quantized)

    write_chat_model(args.out)
    write_quant_blocks(args.out / "quant-blocks.safetensors")


if __name__ == "__main__":
    main()
