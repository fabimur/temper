//! The golden fixtures have to stay loadable: every later test builds on them.
//! Regenerate with `uv run tools/golden/make_golden.py`.

use std::path::PathBuf;

use temper_loader::gguf::{GgmlType, GgufFile};
use temper_loader::safetensors::SafeTensors;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

const VOCAB: usize = 256;
const WIDTH: usize = 64;
const LAYERS: usize = 2;
const SEQ_LEN: usize = 12;

#[test]
fn tiny_llama_gguf_has_the_expected_layout() {
    let file = GgufFile::open(fixture("tiny-llama.gguf")).unwrap();
    assert_eq!(
        file.metadata.get("general.architecture").unwrap().as_str(),
        Some("llama")
    );
    assert_eq!(
        file.metadata.get("llama.block_count").unwrap().as_u64(),
        Some(LAYERS as u64)
    );
    assert_eq!(
        file.metadata.get("llama.attention.head_count_kv").unwrap().as_u64(),
        Some(2)
    );

    // 9 tensors per block, plus embedding, final norm and the untied output head.
    assert_eq!(file.tensors.len(), 9 * LAYERS + 3);
    assert!(file.tensors.iter().all(|t| t.dtype == GgmlType::F32));

    // GGUF order is innermost first: [in, out].
    let k = file.tensor("blk.0.attn_k.weight").unwrap();
    assert_eq!(k.dims, [WIDTH as u64, 32]);
    assert_eq!(file.tensor_data("token_embd.weight").unwrap().len(), VOCAB * WIDTH * 4);
}

#[test]
fn tiny_qwen2_gguf_has_biases_and_tied_embeddings() {
    let file = GgufFile::open(fixture("tiny-qwen2.gguf")).unwrap();
    assert_eq!(
        file.metadata.get("general.architecture").unwrap().as_str(),
        Some("qwen2")
    );
    assert!(file.tensor("blk.1.attn_q.bias").is_some());
    assert!(file.tensor("blk.1.attn_output.bias").is_none());
    assert!(file.tensor("output.weight").is_none());
}

#[test]
fn golden_tensors_have_the_expected_shapes() {
    for name in ["tiny-llama.safetensors", "tiny-qwen2.safetensors"] {
        let golden = SafeTensors::open(fixture(name)).unwrap();

        let ids = golden.tensor("input_ids").unwrap().to_i64().unwrap();
        assert_eq!(ids.len(), SEQ_LEN);
        assert!(ids.iter().all(|&id| (0..VOCAB as i64).contains(&id)));

        for layer in 0..=LAYERS {
            let hidden = golden.tensor(&format!("hidden.{layer}")).unwrap();
            assert_eq!(hidden.shape, [SEQ_LEN, WIDTH], "{name} hidden.{layer}");
            assert!(hidden.to_f32().unwrap().iter().all(|v| v.is_finite()));
        }
        assert_eq!(golden.tensor("final_norm").unwrap().shape, [SEQ_LEN, WIDTH]);
        assert_eq!(golden.tensor("logits").unwrap().shape, [SEQ_LEN, VOCAB]);
    }
}

#[test]
fn embedding_row_matches_the_first_hidden_state() {
    // hidden.0 is just the embedding lookup, so this ties the two files together
    // without any model code.
    let file = GgufFile::open(fixture("tiny-llama.gguf")).unwrap();
    let golden = SafeTensors::open(fixture("tiny-llama.safetensors")).unwrap();

    let table = file.tensor_data("token_embd.weight").unwrap();
    let ids = golden.tensor("input_ids").unwrap().to_i64().unwrap();
    let hidden = golden.tensor("hidden.0").unwrap().to_f32().unwrap();

    for (pos, &id) in ids.iter().enumerate() {
        let row = &table[id as usize * WIDTH * 4..(id as usize + 1) * WIDTH * 4];
        let row: Vec<f32> = row
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(row, hidden[pos * WIDTH..(pos + 1) * WIDTH], "token {pos}");
    }
}
