//! Chat templates: the Jinja snippet a model ships to turn a list of messages into
//! the exact prompt format it was trained on.

use std::time::{SystemTime, UNIX_EPOCH};

use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, Error, ErrorKind, Value, context};
use serde::{Deserialize, Serialize};
use thiserror::Error as ThisError;

const TEMPLATE_NAME: &str = "chat";

/// ChatML, for files that do not carry a template.
const CHATML: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n\
                      {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

#[derive(Debug, ThisError)]
pub enum ChatTemplateError {
    #[error("the chat template does not parse: {0}")]
    Parse(String),

    #[error("the chat template failed to render: {0}")]
    Render(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_owned(),
            content: content.to_owned(),
        }
    }

    fn to_value(&self) -> Value {
        Value::from_pairs([("role", self.role.as_str()), ("content", self.content.as_str())])
    }
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplate {
    /// Compiles a template. `bos_token` and `eos_token` are the strings the template
    /// can refer to by those names; pass empty strings for models without them.
    pub fn new(source: &str, bos_token: &str, eos_token: &str) -> Result<Self, ChatTemplateError> {
        let mut env = Environment::new();
        // The settings transformers renders chat templates with.
        let syntax = SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build();
        env.set_syntax(syntax.map_err(|err| ChatTemplateError::Parse(describe(&err)))?);
        // Templates are written for Python's Jinja and call str methods like .strip().
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_template_owned(TEMPLATE_NAME, source.to_owned())
            .map_err(|err| ChatTemplateError::Parse(describe(&err)))?;
        Ok(Self {
            env,
            bos_token: bos_token.to_owned(),
            eos_token: eos_token.to_owned(),
        })
    }

    pub fn chatml() -> Self {
        Self::new(CHATML, "", "").expect("the built-in template is valid")
    }

    /// Renders the prompt for a conversation. With `add_generation_prompt` the result
    /// ends with the header of the assistant's next turn, ready to be continued.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String, ChatTemplateError> {
        let template = self
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|err| ChatTemplateError::Render(describe(&err)))?;
        template
            .render(context! {
                messages => Value::from(messages.iter().map(Message::to_value).collect::<Vec<_>>()),
                add_generation_prompt => add_generation_prompt,
                bos_token => self.bos_token.as_str(),
                eos_token => self.eos_token.as_str(),
            })
            .map_err(|err| ChatTemplateError::Render(describe(&err)))
    }
}

/// minijinja keeps the interesting part of an error (the message passed to
/// `raise_exception`, say) in its detail rather than in `Display`.
fn describe(err: &Error) -> String {
    match err.detail() {
        Some(detail) => format!("{} ({detail})", err.kind()),
        None => err.to_string(),
    }
}

/// Templates use this to reject conversations they cannot format, such as two user
/// messages in a row.
fn raise_exception(message: String) -> Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// The current date, formatted. Llama 3.1 puts today's date in the system prompt.
fn strftime_now(format: String) -> String {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    strftime(&format, seconds)
}

/// The subset of strftime that chat templates use, in UTC.
fn strftime(format: &str, unix_seconds: u64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let (year, month, day) = civil_from_days((unix_seconds / 86_400) as i64);
    let seconds_of_day = unix_seconds % 86_400;
    let month_name = MONTHS[month as usize - 1];

    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('B') => out.push_str(month_name),
            Some('b') => out.push_str(&month_name[..3]),
            Some('H') => out.push_str(&format!("{:02}", seconds_of_day / 3600)),
            Some('M') => out.push_str(&format!("{:02}", seconds_of_day % 3600 / 60)),
            Some('S') => out.push_str(&format!("{:02}", seconds_of_day % 60)),
            Some('%') => out.push('%'),
            // Anything else is left as written rather than guessed at.
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Days since 1970-01-01 to `(year, month, day)` in the proleptic Gregorian calendar.
/// Howard Hinnant's algorithm.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversation() -> Vec<Message> {
        vec![
            Message::new("system", "Be brief."),
            Message::new("user", "Hi"),
            Message::new("assistant", "Hello."),
            Message::new("user", "What is 2+2?"),
        ]
    }

    #[test]
    fn renders_the_qwen_template_like_transformers() {
        let source = include_str!("../../../tests/fixtures/templates/qwen2.5.jinja");
        let template = ChatTemplate::new(source, "", "<|im_end|>").unwrap();

        // Expected strings come from transformers' apply_chat_template.
        assert_eq!(
            template.render(&[Message::new("user", "Hello!")], true).unwrap(),
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            template.render(&conversation(), true).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(
            template
                .render(&[Message::new("user", "Hello!")], false)
                .unwrap()
                .ends_with("Hello!<|im_end|>\n")
        );
    }

    #[test]
    fn renders_a_llama3_style_template() {
        // Same shape as the Llama 3 template: bos once, headers per message, content
        // trimmed, and Python string methods.
        let source = "{{- bos_token }}\n\
            {%- for message in messages %}\n\
            {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'].strip() + '<|eot_id|>' }}\n\
            {%- endfor %}\n\
            {%- if add_generation_prompt %}\n\
            {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n\
            {%- endif %}";
        let template = ChatTemplate::new(source, "<|begin_of_text|>", "<|eot_id|>").unwrap();
        assert_eq!(
            template.render(&[Message::new("user", "  Hi there \n")], true).unwrap(),
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi there<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn chatml_fallback() {
        let rendered = ChatTemplate::chatml()
            .render(&[Message::new("user", "Hi")], true)
            .unwrap();
        assert_eq!(rendered, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn template_errors_are_reported_not_swallowed() {
        assert!(matches!(
            ChatTemplate::new("{% for %}", "", ""),
            Err(ChatTemplateError::Parse(_))
        ));

        let source = "{% if messages[0].role != 'user' %}{{ raise_exception('first message must be from the user') }}{% endif %}ok";
        let template = ChatTemplate::new(source, "", "").unwrap();
        assert_eq!(template.render(&[Message::new("user", "x")], false).unwrap(), "ok");
        let err = template.render(&[Message::new("system", "x")], false).unwrap_err();
        assert!(err.to_string().contains("first message must be from the user"), "{err}");
    }

    #[test]
    fn strftime_formats_utc_dates() {
        // 2024-02-29 13:05:09 UTC, a leap day.
        let t = 1_709_211_909;
        assert_eq!(strftime("%d %b %Y", t), "29 Feb 2024");
        assert_eq!(strftime("%Y-%m-%d %H:%M:%S", t), "2024-02-29 13:05:09");
        assert_eq!(strftime("%B %y, 100%% %q", t), "February 24, 100% %q");
        assert_eq!(strftime("%d %b %Y", 0), "01 Jan 1970");
        assert_eq!(strftime("%d %b %Y", 951_782_400), "29 Feb 2000");
        assert_eq!(strftime("%d %b %Y", 4_102_444_800), "01 Jan 2100");
    }

    #[test]
    fn strftime_now_is_available_to_templates() {
        let template = ChatTemplate::new("{{ strftime_now('%Y') }}", "", "").unwrap();
        let year: i64 = template.render(&[], false).unwrap().parse().unwrap();
        assert!(year >= 2026);
    }
}
