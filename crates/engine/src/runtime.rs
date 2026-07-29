//! A model together with the tokenizer and chat template it needs to be useful.

use std::path::Path;

use temper_core::Backend;
use temper_loader::chat::{ChatTemplate, Message};
use temper_loader::gguf::{GgufFile, Value};
use temper_loader::tokenizer::Tokenizer;
use temper_models::Llama;

use crate::error::{EngineError, Result};

pub struct LoadedModel<B: Backend> {
    pub model: Llama<B>,
    pub tokenizer: Tokenizer,
    pub template: ChatTemplate,
    /// `general.name` from the file, or the file name.
    pub name: String,
}

impl<B: Backend> LoadedModel<B> {
    /// Loads a GGUF model. The tokenizer comes from `tokenizer` if given, otherwise
    /// from the `tokenizer.json` next to the model.
    pub fn load(backend: &B, model: &Path, tokenizer: Option<&Path>) -> Result<Self> {
        let file = GgufFile::open(model)?;
        let name = match file.metadata.get("general.name").and_then(Value::as_str) {
            Some(name) => name.to_owned(),
            None => model
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default(),
        };
        let tokenizer = match tokenizer {
            Some(path) => Tokenizer::from_file(path)?,
            None => Tokenizer::for_model(model)?,
        };
        let model = Llama::load(backend, &file)?;

        let config = model.config();
        // A tokenizer that can produce ids the embedding table does not have belongs
        // to a different model.
        if tokenizer.vocab_size() > config.vocab_size {
            return Err(EngineError::VocabMismatch {
                tokenizer: tokenizer.vocab_size(),
                model: config.vocab_size,
            });
        }
        let token = |id: Option<u32>| id.and_then(|id| tokenizer.id_to_token(id)).unwrap_or_default();
        let template = match &config.chat_template {
            Some(source) => ChatTemplate::new(source, &token(config.bos_id), &token(config.eos_id))?,
            None => ChatTemplate::chatml(),
        };
        Ok(Self {
            model,
            tokenizer,
            template,
            name,
        })
    }

    /// Tokens for a conversation, ending where the assistant's reply starts.
    pub fn chat_prompt(&self, messages: &[Message]) -> Result<Vec<u32>> {
        let text = self.template.render(messages, true)?;
        // The template writes BOS itself when the model wants one.
        Ok(self.tokenizer.encode(&text, false)?)
    }

    /// Tokens for raw text, with BOS in front if the model expects it.
    pub fn text_prompt(&self, text: &str) -> Result<Vec<u32>> {
        let mut tokens = self.tokenizer.encode(text, false)?;
        let config = self.model.config();
        if let Some(bos) = config
            .bos_id
            .filter(|bos| config.add_bos && tokens.first() != Some(bos))
        {
            tokens.insert(0, bos);
        }
        Ok(tokens)
    }
}
