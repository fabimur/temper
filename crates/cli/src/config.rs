//! Settings for `temper serve`, from three places. The command line wins over
//! the environment, and the environment over the configuration file.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::backend::BackendKind;

/// The settings one source gave. Anything it left out is `None`.
#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub model: Option<String>,
    pub tokenizer: Option<PathBuf>,
    pub alias: Option<String>,
    pub backend: Option<BackendKind>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub kv_memory: Option<u64>,
    pub queue_depth: Option<usize>,
    pub preload: Option<bool>,
    pub idle_unload: Option<u64>,
    pub api_key: Option<String>,
}

impl Layer {
    pub fn from_toml(text: &str) -> Result<Self> {
        Ok(toml::from_str(text)?)
    }

    /// Reads the configuration file: `explicit` if given, which then has to exist,
    /// otherwise `~/.config/temper/config.toml` if there is one.
    pub fn from_file(explicit: Option<&Path>) -> Result<Self> {
        let path = match explicit {
            Some(path) => path.to_owned(),
            None => {
                let Some(home) = std::env::var_os("HOME") else {
                    return Ok(Self::default());
                };
                let path = PathBuf::from(home).join(".config/temper/config.toml");
                if !path.is_file() {
                    return Ok(Self::default());
                }
                path
            }
        };
        let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::from_toml(&text).with_context(|| format!("invalid configuration in {}", path.display()))
    }

    /// Reads the `TEMPER_*` variables through `var`.
    pub fn from_env(var: impl Fn(&str) -> Option<String>) -> Result<Self> {
        fn parsed<T: std::str::FromStr>(name: &str, value: Option<String>) -> Result<Option<T>> {
            match value {
                Some(value) => match value.parse() {
                    Ok(parsed) => Ok(Some(parsed)),
                    Err(_) => bail!("{name} has an invalid value: {value:?}"),
                },
                None => Ok(None),
            }
        }
        // An empty variable is the same as none.
        let var = |name: &str| var(name).filter(|value| !value.is_empty());

        let backend = match var("TEMPER_BACKEND").as_deref() {
            Some("cpu") => Some(BackendKind::Cpu),
            Some("metal") => Some(BackendKind::Metal),
            Some(other) => bail!("TEMPER_BACKEND has an invalid value: {other:?} (cpu or metal)"),
            None => None,
        };
        let preload = match var("TEMPER_PRELOAD").as_deref() {
            Some("1" | "true" | "yes") => Some(true),
            Some("0" | "false" | "no") => Some(false),
            Some(other) => bail!("TEMPER_PRELOAD has an invalid value: {other:?} (true or false)"),
            None => None,
        };
        Ok(Self {
            model: var("TEMPER_MODEL"),
            tokenizer: var("TEMPER_TOKENIZER").map(PathBuf::from),
            alias: var("TEMPER_ALIAS"),
            backend,
            host: var("TEMPER_HOST"),
            port: parsed("TEMPER_PORT", var("TEMPER_PORT"))?,
            kv_memory: parsed("TEMPER_KV_MEMORY", var("TEMPER_KV_MEMORY"))?,
            queue_depth: parsed("TEMPER_QUEUE_DEPTH", var("TEMPER_QUEUE_DEPTH"))?,
            preload,
            idle_unload: parsed("TEMPER_IDLE_UNLOAD", var("TEMPER_IDLE_UNLOAD"))?,
            api_key: var("TEMPER_API_KEY"),
        })
    }

    /// This layer, with `lower` filling in whatever it does not say.
    pub fn or(self, lower: Self) -> Self {
        Self {
            model: self.model.or(lower.model),
            tokenizer: self.tokenizer.or(lower.tokenizer),
            alias: self.alias.or(lower.alias),
            backend: self.backend.or(lower.backend),
            host: self.host.or(lower.host),
            port: self.port.or(lower.port),
            kv_memory: self.kv_memory.or(lower.kv_memory),
            queue_depth: self.queue_depth.or(lower.queue_depth),
            preload: self.preload.or(lower.preload),
            idle_unload: self.idle_unload.or(lower.idle_unload),
            api_key: self.api_key.or(lower.api_key),
        }
    }
}

/// What the server runs with, every value decided.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub model: String,
    pub tokenizer: Option<PathBuf>,
    pub alias: Option<String>,
    pub backend: BackendKind,
    pub host: String,
    pub port: u16,
    /// MiB.
    pub kv_memory: u64,
    pub queue_depth: usize,
    pub preload: bool,
    pub idle_unload: Option<Duration>,
    pub api_key: Option<String>,
}

impl Settings {
    pub fn resolve(cli: Layer, env: Layer, file: Layer) -> Result<Self> {
        let merged = cli.or(env).or(file);
        let Some(model) = merged.model else {
            bail!("no model to serve: name one on the command line, in TEMPER_MODEL or in the configuration file");
        };
        Ok(Self {
            model,
            tokenizer: merged.tokenizer,
            alias: merged.alias,
            backend: merged.backend.unwrap_or(BackendKind::DEFAULT),
            host: merged.host.unwrap_or_else(|| "127.0.0.1".to_owned()),
            port: merged.port.unwrap_or(8080),
            kv_memory: merged.kv_memory.unwrap_or(512),
            queue_depth: merged.queue_depth.unwrap_or(16),
            preload: merged.preload.unwrap_or(false),
            // 0 keeps the model in memory forever.
            idle_unload: merged
                .idle_unload
                .filter(|&seconds| seconds > 0)
                .map(Duration::from_secs),
            api_key: merged.api_key.filter(|key| !key.is_empty()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(vars: &[(&str, &str)]) -> Result<Layer> {
        Layer::from_env(|name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
    }

    #[test]
    fn defaults() {
        let cli = Layer {
            model: Some("m.gguf".to_owned()),
            ..Layer::default()
        };
        let settings = Settings::resolve(cli, Layer::default(), Layer::default()).unwrap();
        assert_eq!((settings.host.as_str(), settings.port), ("127.0.0.1", 8080));
        assert_eq!(
            (settings.kv_memory, settings.queue_depth, settings.preload),
            (512, 16, false)
        );
        assert_eq!(
            (settings.idle_unload, settings.api_key, settings.alias),
            (None, None, None)
        );
        assert_eq!(settings.backend, BackendKind::DEFAULT);

        let error = Settings::resolve(Layer::default(), Layer::default(), Layer::default()).unwrap_err();
        assert!(error.to_string().contains("no model"));
    }

    #[test]
    fn the_command_line_beats_the_environment_beats_the_file() {
        let file = Layer::from_toml(
            r#"
            model = "from-file.gguf"
            backend = "cpu"
            host = "0.0.0.0"
            port = 1111
            kv_memory = 100
            queue_depth = 3
            preload = true
            idle_unload = 60
            api_key = "file-key"
            "#,
        )
        .unwrap();
        let env = env(&[
            ("TEMPER_PORT", "2222"),
            ("TEMPER_KV_MEMORY", "200"),
            ("TEMPER_API_KEY", "env-key"),
        ])
        .unwrap();
        let cli = Layer {
            port: Some(3333),
            ..Layer::default()
        };

        let settings = Settings::resolve(cli, env, file).unwrap();
        assert_eq!(settings.port, 3333, "command line");
        assert_eq!(settings.kv_memory, 200, "environment");
        assert_eq!(settings.api_key.as_deref(), Some("env-key"), "environment");
        assert_eq!(settings.model, "from-file.gguf", "file");
        assert_eq!(
            (settings.host.as_str(), settings.queue_depth, settings.preload),
            ("0.0.0.0", 3, true),
            "file"
        );
        assert_eq!(settings.idle_unload, Some(Duration::from_secs(60)));
        assert_eq!(settings.backend, BackendKind::Cpu);
    }

    #[test]
    fn reads_the_environment() {
        let layer = env(&[
            ("TEMPER_MODEL", "org/repo"),
            ("TEMPER_TOKENIZER", "/tmp/tokenizer.json"),
            ("TEMPER_ALIAS", "local"),
            ("TEMPER_BACKEND", "metal"),
            ("TEMPER_HOST", "::1"),
            ("TEMPER_PORT", "9000"),
            ("TEMPER_KV_MEMORY", "2048"),
            ("TEMPER_QUEUE_DEPTH", "4"),
            ("TEMPER_PRELOAD", "true"),
            ("TEMPER_IDLE_UNLOAD", "300"),
            ("TEMPER_API_KEY", "sk-local"),
        ])
        .unwrap();
        let expected = Layer {
            model: Some("org/repo".to_owned()),
            tokenizer: Some(PathBuf::from("/tmp/tokenizer.json")),
            alias: Some("local".to_owned()),
            backend: Some(BackendKind::Metal),
            host: Some("::1".to_owned()),
            port: Some(9000),
            kv_memory: Some(2048),
            queue_depth: Some(4),
            preload: Some(true),
            idle_unload: Some(300),
            api_key: Some("sk-local".to_owned()),
        };
        assert_eq!(layer, expected);

        // Empty variables count as unset, and nonsense is an error that names the variable.
        assert_eq!(
            env(&[("TEMPER_PORT", ""), ("TEMPER_MODEL", "")]).unwrap(),
            Layer::default()
        );
        for (name, value) in [
            ("TEMPER_PORT", "eighty"),
            ("TEMPER_PORT", "70000"),
            ("TEMPER_BACKEND", "cuda"),
            ("TEMPER_PRELOAD", "maybe"),
        ] {
            let error = env(&[(name, value)]).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn the_file_refuses_what_it_does_not_know() {
        assert!(Layer::from_toml("prot = 8080").is_err(), "a typo should not be ignored");
        assert!(Layer::from_toml("port = \"8080\"").is_err());
        assert!(Layer::from_toml("backend = \"cuda\"").is_err());
        assert_eq!(Layer::from_toml("").unwrap(), Layer::default());
        // An idle time of 0 and an empty key both mean "off".
        let file = Layer::from_toml("model = \"m\"\nidle_unload = 0\napi_key = \"\"").unwrap();
        let settings = Settings::resolve(Layer::default(), Layer::default(), file).unwrap();
        assert_eq!((settings.idle_unload, settings.api_key), (None, None));
    }
}
