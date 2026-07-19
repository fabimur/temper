//! Tokenizer behaviour against the Python library, on the tiny fixture tokenizer.
//! Regenerate with `uv run tools/golden/make_tokenizer.py`.

use std::path::PathBuf;

use serde::Deserialize;
use temper_loader::tokenizer::{Tokenizer, TokenizerError};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

#[derive(Deserialize)]
struct Golden {
    vocab_size: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn golden() -> Golden {
    serde_json::from_str(&std::fs::read_to_string(fixture("tokenizer-golden.json")).unwrap()).unwrap()
}

#[test]
fn ids_match_the_python_library() {
    let tokenizer = Tokenizer::from_file(fixture("tiny-tokenizer.json")).unwrap();
    let golden = golden();
    assert_eq!(tokenizer.vocab_size(), golden.vocab_size);
    for case in &golden.cases {
        assert_eq!(
            tokenizer.encode(&case.text, false).unwrap(),
            case.ids,
            "{:?}",
            case.text
        );
    }
}

#[test]
fn decoding_round_trips_multilingual_text() {
    let tokenizer = Tokenizer::from_file(fixture("tiny-tokenizer.json")).unwrap();
    for case in &golden().cases {
        assert_eq!(tokenizer.decode(&case.ids, false).unwrap(), case.text);
    }
}

#[test]
fn special_tokens_in_the_text_become_single_ids() {
    let tokenizer = Tokenizer::from_file(fixture("tiny-tokenizer.json")).unwrap();
    let start = tokenizer.token_to_id("<|im_start|>").unwrap();
    let end = tokenizer.token_to_id("<|im_end|>").unwrap();

    let ids = tokenizer.encode("<|im_start|>user\nhi<|im_end|>", false).unwrap();
    assert_eq!((ids[0], *ids.last().unwrap()), (start, end));
    assert_eq!(tokenizer.id_to_token(end).as_deref(), Some("<|im_end|>"));

    // Decoding can keep them or drop them.
    assert_eq!(tokenizer.decode(&ids, false).unwrap(), "<|im_start|>user\nhi<|im_end|>");
    assert_eq!(tokenizer.decode(&ids, true).unwrap(), "user\nhi");
}

#[test]
fn for_model_looks_next_to_the_model_file() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    assert!(matches!(Tokenizer::for_model(&model), Err(TokenizerError::NotFound(_))));

    std::fs::copy(fixture("tiny-tokenizer.json"), dir.path().join("tokenizer.json")).unwrap();
    assert_eq!(Tokenizer::for_model(&model).unwrap().vocab_size(), 600);

    std::fs::write(dir.path().join("tokenizer.json"), "{ not a tokenizer").unwrap();
    assert!(matches!(Tokenizer::for_model(&model), Err(TokenizerError::Load { .. })));
}
