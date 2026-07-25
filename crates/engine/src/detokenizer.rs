//! Streaming detokenization.

use temper_loader::tokenizer::{Tokenizer, TokenizerError};

/// Anything that can turn token ids back into text.
pub trait Detokenize {
    fn detokenize(&self, ids: &[u32]) -> Result<String, TokenizerError>;
}

impl Detokenize for Tokenizer {
    fn detokenize(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode(ids, true)
    }
}

/// Turns tokens into text one at a time without ever emitting part of a character.
///
/// Decoding token by token does not work: a byte-level tokenizer can split one
/// character over several tokens, and some decoders change how a token is written
/// depending on its neighbours (a leading space, for instance). So every step decodes
/// a short window of recent tokens twice, with and without the new ones, and emits the
/// difference. A decode that ends in U+FFFD is a character still missing bytes; its
/// text is held until the tokens that complete it arrive.
pub struct StreamDecoder<D> {
    detokenizer: D,
    ids: Vec<u32>,
    /// Start of the window: everything before it has been emitted and is not needed
    /// as context any more.
    prefix: usize,
    /// End of the tokens whose text has been emitted.
    read: usize,
}

impl<D: Detokenize> StreamDecoder<D> {
    pub fn new(detokenizer: D) -> Self {
        Self {
            detokenizer,
            ids: Vec::new(),
            prefix: 0,
            read: 0,
        }
    }

    /// Adds a token. Returns the text it completes, which is empty while a
    /// character is still incomplete.
    pub fn push(&mut self, id: u32) -> Result<String, TokenizerError> {
        self.ids.push(id);
        let emitted = self.detokenizer.detokenize(&self.ids[self.prefix..self.read])?;
        let all = self.detokenizer.detokenize(&self.ids[self.prefix..])?;

        if all.ends_with('\u{fffd}') || all.len() <= emitted.len() {
            return Ok(String::new());
        }
        // The new decode normally just extends the old one. If it does not (a decoder
        // that rewrites earlier text), emit nothing now rather than something wrong.
        let Some(new) = all.strip_prefix(emitted.as_str()) else {
            return Ok(String::new());
        };
        let new = new.to_owned();
        self.prefix = self.read;
        self.read = self.ids.len();
        Ok(new)
    }

    /// Whatever is still held back at the end of generation. If the model stopped in
    /// the middle of a character the incomplete bytes show up as U+FFFD.
    pub fn finish(&mut self) -> Result<String, TokenizerError> {
        let emitted = self.detokenizer.detokenize(&self.ids[self.prefix..self.read])?;
        let all = self.detokenizer.detokenize(&self.ids[self.prefix..])?;
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        Ok(all.strip_prefix(emitted.as_str()).unwrap_or_default().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// Each token is one raw byte, so every multi-byte character spans several tokens.
    struct Bytes;

    impl Detokenize for Bytes {
        fn detokenize(&self, ids: &[u32]) -> Result<String, TokenizerError> {
            let bytes: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
    }

    fn stream<D: Detokenize>(detokenizer: D, ids: &[u32]) -> Vec<String> {
        let mut decoder = StreamDecoder::new(detokenizer);
        let mut pieces: Vec<String> = ids.iter().map(|&id| decoder.push(id).unwrap()).collect();
        pieces.push(decoder.finish().unwrap());
        pieces
    }

    #[test]
    fn holds_back_incomplete_characters() {
        let text = "aé日🙂b";
        let ids: Vec<u32> = text.bytes().map(u32::from).collect();
        let pieces = stream(Bytes, &ids);

        assert_eq!(pieces.concat(), text);
        assert!(pieces.iter().all(|piece| !piece.contains('\u{fffd}')), "{pieces:?}");
        // One piece per character, at the token that completes it.
        let non_empty: Vec<&str> = pieces.iter().map(String::as_str).filter(|p| !p.is_empty()).collect();
        assert_eq!(non_empty, ["a", "é", "日", "🙂", "b"]);
    }

    #[test]
    fn finish_flushes_a_character_that_never_completed() {
        // The first two bytes of a three byte character, then the end.
        let pieces = stream(Bytes, &[u32::from(b'x'), 0xe6, 0x97]);
        assert_eq!(pieces, ["x", "", "", "\u{fffd}"]);
    }

    #[test]
    fn streams_multilingual_text_through_a_real_tokenizer() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let tokenizer = Tokenizer::from_file(fixtures.join("tiny-tokenizer.json")).unwrap();
        let texts = [
            "Hello, world!",
            "El veloz murciélago hindú comía feliz cardillo y kiwi.",
            "日本語のテキストと English mixed, with ümlauts and ñ.",
            "Съешь ещё этих булок 🙂👍🏽",
            "👩‍💻 writes code 🇪🇸",
            "  leading spaces, trailing spaces  ",
        ];
        for text in texts {
            let ids = tokenizer.encode(text, false).unwrap();
            let pieces = stream(tokenizer.clone(), &ids);
            assert_eq!(pieces.concat(), text);
            assert!(
                pieces.iter().all(|piece| !piece.contains('\u{fffd}')),
                "{text:?}: {pieces:?}"
            );
        }
    }
}
