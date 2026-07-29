use temper_loader::chat::ChatTemplateError;
use temper_loader::gguf::GgufError;
use temper_loader::tokenizer::TokenizerError;
use temper_models::ModelError;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error(transparent)]
    Gguf(#[from] GgufError),

    #[error(transparent)]
    Model(#[from] ModelError),

    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),

    #[error(transparent)]
    ChatTemplate(#[from] ChatTemplateError),

    #[error(transparent)]
    Backend(#[from] temper_core::Error),

    #[error("the tokenizer has {tokenizer} tokens but the model only has {model}; is this the right tokenizer.json?")]
    VocabMismatch { tokenizer: usize, model: usize },

    #[error("the prompt is empty")]
    EmptyPrompt,

    #[error("the prompt is {tokens} tokens long, the context holds {capacity}")]
    PromptTooLong { tokens: usize, capacity: usize },
}
