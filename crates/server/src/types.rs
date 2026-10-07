//! The parts of OpenAI's request bodies this server understands. Fields it does
//! not know are ignored, so clients that send more keep working.

use serde::Deserialize;
use temper_engine::generate::GenerateParams;
use temper_engine::sampler::SamplerConfig;
use temper_loader::chat::Message;

use crate::error::ApiError;

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(flatten)]
    pub options: Options,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: OneOrMany,
    #[serde(flatten)]
    pub options: Options,
}

impl OneOrMany {
    /// The API allows a batch of prompts. One is all this server does at a time.
    pub fn single(self) -> Result<String, ApiError> {
        match self {
            OneOrMany::One(prompt) => Ok(prompt),
            OneOrMany::Many(mut prompts) if prompts.len() == 1 => Ok(prompts.remove(0)),
            OneOrMany::Many(prompts) => Err(ApiError::invalid(format!(
                "`prompt` must be a single string, got {} of them",
                prompts.len()
            ))),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Content,
}

/// Message content: plain text, or the list-of-parts form with only text parts.
#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
    #[default]
    Empty,
}

#[derive(Debug, Deserialize)]
pub struct Part {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(one) => vec![one],
            Self::Many(many) => many,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// What chat and text completions have in common.
#[derive(Debug, Default, Deserialize)]
pub struct Options {
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<u64>,
    /// The newer name for `max_tokens`. Wins if both are given.
    pub max_completion_tokens: Option<u64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub stop: Option<OneOrMany>,
    pub n: Option<u32>,
    // Not part of OpenAI's API, but what every local server calls them.
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

impl Options {
    pub fn streaming(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage)
    }

    /// Checks the values and turns them into what the engine takes. The defaults
    /// are OpenAI's: temperature 1 and nothing else filtering the distribution.
    pub fn params(self) -> Result<GenerateParams, ApiError> {
        let range = |name: &str, value: Option<f32>, low: f32, high: f32, default: f32| match value {
            Some(v) if !(low..=high).contains(&v) => Err(ApiError::invalid(format!(
                "`{name}` must be between {low} and {high}, got {v}"
            ))),
            other => Ok(other.unwrap_or(default)),
        };
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::invalid(
                "`n` must be 1: only one choice is generated per request",
            ));
        }
        let max_tokens = match self.max_completion_tokens.or(self.max_tokens) {
            Some(0) => return Err(ApiError::invalid("`max_tokens` must be at least 1")),
            Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
            // Until the model stops or the context is full.
            None => usize::MAX,
        };
        let stop = self.stop.map(OneOrMany::into_vec).unwrap_or_default();
        if stop.len() > 4 || stop.iter().any(String::is_empty) {
            return Err(ApiError::invalid("`stop` takes up to 4 strings, none of them empty"));
        }
        let top_p = range("top_p", self.top_p, 0.0, 1.0, 1.0)?;
        if top_p == 0.0 {
            return Err(ApiError::invalid("`top_p` must be greater than 0"));
        }
        let sampler = SamplerConfig {
            temperature: range("temperature", self.temperature, 0.0, 2.0, 1.0)?,
            top_k: self.top_k.unwrap_or(0),
            top_p,
            min_p: range("min_p", self.min_p, 0.0, 1.0, 0.0)?,
            repetition_penalty: range("repetition_penalty", self.repetition_penalty, 0.1, 10.0, 1.0)?,
            frequency_penalty: range("frequency_penalty", self.frequency_penalty, -2.0, 2.0, 0.0)?,
            presence_penalty: range("presence_penalty", self.presence_penalty, -2.0, 2.0, 0.0)?,
            seed: self.seed.map(|seed| seed as u64),
            ..SamplerConfig::default()
        };
        Ok(GenerateParams {
            max_tokens,
            sampler,
            stop,
            ..GenerateParams::default()
        })
    }
}

impl ChatRequest {
    /// The conversation as the chat template wants it.
    pub fn messages(&self) -> Result<Vec<Message>, ApiError> {
        if self.messages.is_empty() {
            return Err(ApiError::invalid("`messages` must not be empty"));
        }
        self.messages.iter().map(ChatMessage::to_message).collect()
    }
}

impl ChatMessage {
    fn to_message(&self) -> Result<Message, ApiError> {
        let role = match self.role.as_str() {
            "system" | "user" | "assistant" => self.role.as_str(),
            // What OpenAI calls the system prompt for its newer models.
            "developer" => "system",
            other => return Err(ApiError::invalid(format!("unsupported message role `{other}`"))),
        };
        let content = match &self.content {
            Content::Text(text) => text.clone(),
            Content::Empty => String::new(),
            Content::Parts(parts) => {
                let mut text = String::new();
                for part in parts {
                    match (&part.kind[..], &part.text) {
                        ("text", Some(piece)) => text.push_str(piece),
                        (kind, _) => {
                            return Err(ApiError::invalid(format!(
                                "unsupported content part `{kind}`: only text works"
                            )));
                        }
                    }
                }
                text
            }
        };
        Ok(Message::new(role, &content))
    }
}

/// Parses a request body, with serde's explanation as the error message.
pub fn parse<'a, T: Deserialize<'a>>(body: &'a [u8]) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|err| ApiError::invalid(format!("invalid request body: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(json: &str) -> Result<GenerateParams, ApiError> {
        parse::<Options>(json.as_bytes())?.params()
    }

    #[test]
    fn defaults_are_the_ones_openai_documents() {
        let params = options("{}").unwrap();
        assert_eq!(params.max_tokens, usize::MAX);
        assert!(params.stop.is_empty());
        let s = params.sampler;
        assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p), (1.0, 1.0, 0, 0.0));
        assert_eq!(
            (s.repetition_penalty, s.frequency_penalty, s.presence_penalty, s.seed),
            (1.0, 0.0, 0.0, None)
        );
    }

    #[test]
    fn reads_every_option() {
        let params = options(
            r#"{"max_tokens": 5, "max_completion_tokens": 7, "temperature": 0, "top_p": 0.5, "top_k": 3,
                "min_p": 0.1, "seed": 42, "stop": "END", "frequency_penalty": 0.5, "presence_penalty": -0.5,
                "repetition_penalty": 1.1, "n": 1, "stream": null, "user": "someone", "logit_bias": {}}"#,
        )
        .unwrap();
        assert_eq!(params.max_tokens, 7);
        assert_eq!(params.stop, ["END"]);
        let s = params.sampler;
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.min_p, s.seed),
            (0.0, 0.5, 3, 0.1, Some(42))
        );
        assert_eq!(
            (s.repetition_penalty, s.frequency_penalty, s.presence_penalty),
            (1.1, 0.5, -0.5)
        );

        assert_eq!(options(r#"{"stop": ["a", "b"]}"#).unwrap().stop, ["a", "b"]);
    }

    #[test]
    fn refuses_values_that_make_no_sense() {
        for bad in [
            r#"{"temperature": 2.5}"#,
            r#"{"temperature": -1}"#,
            r#"{"top_p": 0}"#,
            r#"{"top_p": 1.5}"#,
            r#"{"max_tokens": 0}"#,
            r#"{"n": 2}"#,
            r#"{"stop": ["a", "b", "c", "d", "e"]}"#,
            r#"{"stop": ""}"#,
            r#"{"presence_penalty": 3}"#,
            r#"{"max_tokens": "many"}"#,
        ] {
            let error = options(bad).unwrap_err();
            assert_eq!(error.status, 400, "{bad}");
        }
    }

    #[test]
    fn messages_accept_text_and_text_parts() {
        let request: ChatRequest = parse(
            br#"{"messages": [
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "one "}, {"type": "text", "text": "two"}]},
                {"role": "assistant", "content": null}
            ]}"#,
        )
        .unwrap();
        let expected = [
            Message::new("system", "be brief"),
            Message::new("user", "one two"),
            Message::new("assistant", ""),
        ];
        assert_eq!(request.messages().unwrap(), expected);

        for bad in [
            r#"{"messages": []}"#,
            r#"{"messages": [{"role": "robot", "content": "hi"}]}"#,
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}"#,
        ] {
            assert!(
                parse::<ChatRequest>(bad.as_bytes()).unwrap().messages().is_err(),
                "{bad}"
            );
        }
        assert!(parse::<ChatRequest>(b"{}").is_err(), "messages are required");
    }

    #[test]
    fn a_completion_takes_exactly_one_prompt() {
        let prompt = |json: &str| parse::<CompletionRequest>(json.as_bytes())?.prompt.single();
        assert_eq!(prompt(r#"{"prompt": "once"}"#).unwrap(), "once");
        assert_eq!(prompt(r#"{"prompt": ["once"], "max_tokens": 3}"#).unwrap(), "once");
        assert!(prompt(r#"{"prompt": ["one", "two"]}"#).is_err());
        assert!(prompt(r#"{"prompt": []}"#).is_err());
        assert!(
            prompt(r#"{"prompt": [1, 2, 3]}"#).is_err(),
            "token ids are not supported"
        );
        assert!(prompt("{}").is_err());
    }
}
