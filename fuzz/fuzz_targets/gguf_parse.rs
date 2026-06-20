#![no_main]

use libfuzzer_sys::fuzz_target;
use temper_loader::gguf::Gguf;

// The parser must reject garbage with an error, never with a panic, an overflow or an
// allocation the size of whatever number the file claims.
fuzz_target!(|data: &[u8]| {
    if let Ok(gguf) = Gguf::parse(data) {
        // Whatever parses has to be self-consistent: every tensor inside the file.
        let data_len = (data.len() as u64).saturating_sub(gguf.data_offset);
        for tensor in &gguf.tensors {
            let end = tensor.offset + tensor.n_bytes.unwrap_or(0);
            assert!(end <= data_len, "{} ends at {end}, data section is {data_len}", tensor.name);
        }
        // Formatting walks every value.
        for (_, value) in gguf.metadata.iter() {
            let _ = value.to_string();
        }
    }
});
