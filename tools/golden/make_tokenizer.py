# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "tokenizers>=0.21,<1",
# ]
# ///
"""Train a tiny byte-level BPE tokenizer and record what it does to a few texts.

Writes into tests/fixtures:

  tiny-tokenizer.json    a 600-token ChatML-style tokenizer, small enough to commit
  tokenizer-golden.json  ids for a handful of texts, as the Python library encodes them

The Rust tests load the same tokenizer.json and must produce the same ids, and
must be able to stream every text back without ever cutting a character in half.

Usage: uv run tools/golden/make_tokenizer.py [--out tests/fixtures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

# Enough scripts to make the byte-level merges interesting: accents, CJK, Cyrillic,
# Arabic, emoji with modifiers and joiners.
CORPUS = [
    "The quick brown fox jumps over the lazy dog. " * 4,
    "El veloz murciélago hindú comía feliz cardillo y kiwi. La cigüeña tocaba el saxofón. "
    * 4,
    "Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich. " * 3,
    "Portez ce vieux whisky au juge blond qui fume. Où est l'œuf ? " * 3,
    "いろはにほへと ちりぬるを わかよたれそ つねならむ。日本語のテキスト。" * 3,
    "天地玄黄，宇宙洪荒。日月盈昃，辰宿列张。" * 3,
    "Съешь же ещё этих мягких французских булок, да выпей чаю. " * 3,
    "نص حكيم له سر قاطع وذو شأن عظيم مكتوب على ثوب أخضر. " * 2,
    'Emoji: 🙂 👍🏽 👩‍💻 🇪🇸 ✨ and math: ∑ x² ≤ ∞, code: fn main() { println!("hi"); }\n'
    * 3,
    "user\nassistant\nsystem\nYou are a helpful assistant.\n" * 3,
]

CASES = [
    "Hello, world!",
    "El veloz murciélago hindú comía feliz cardillo y kiwi.",
    "日本語のテキストと English mixed, with ümlauts and ñ.",
    "Съешь ещё этих булок 🙂👍🏽",
    "👩‍💻 writes code 🇪🇸",
    "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n",
    "  leading spaces, trailing spaces  ",
    "tabs\tand\nnewlines\r\n",
    "",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(CORPUS, trainer)
    tokenizer.save(str(args.out / "tiny-tokenizer.json"))

    cases = []
    for text in CASES:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        assert tokenizer.decode(ids, skip_special_tokens=False) == text, text
        cases.append({"text": text, "ids": ids})
    golden = {"vocab_size": tokenizer.get_vocab_size(), "cases": cases}
    (args.out / "tokenizer-golden.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"vocab: {tokenizer.get_vocab_size()}, cases: {len(cases)}")


if __name__ == "__main__":
    main()
