//! Where pulled models live, and turning what the user typed into a model file.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

/// `$TEMPER_CACHE`, or `~/.cache/temper`.
pub fn cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TEMPER_CACHE").filter(|dir| !dir.is_empty()) {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join(".cache").join("temper")
}

pub fn models_dir() -> PathBuf {
    cache_dir().join("models")
}

/// `repo` or `repo:file`, the way `temper pull` takes it.
pub fn split_reference(reference: &str) -> (&str, Option<&str>) {
    match reference.split_once(':') {
        Some((repo, file)) if !file.is_empty() => (repo, Some(file)),
        Some((repo, _)) => (repo, None),
        None => (reference, None),
    }
}

/// The model file a command line argument means: a path to a .gguf, or the name
/// of something that was pulled.
pub fn resolve_model(reference: &str) -> Result<PathBuf> {
    resolve_model_in(&models_dir(), reference)
}

fn resolve_model_in(models: &Path, reference: &str) -> Result<PathBuf> {
    let path = Path::new(reference);
    if path.is_file() {
        return Ok(path.to_owned());
    }
    let (repo, file) = split_reference(reference);
    let dir = models.join(repo);
    if let Some(file) = file {
        let path = dir.join(file);
        if path.is_file() {
            return Ok(path);
        }
        bail!("{reference} is not a file and has not been pulled (try `temper pull {reference}`)");
    }
    if !dir.is_dir() {
        bail!("{reference} is not a file and has not been pulled (try `temper pull {reference}`)");
    }

    let mut found: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension == "gguf"))
        .collect();
    found.sort();
    match found.len() {
        0 => bail!("there is no .gguf file in {}", dir.display()),
        1 => Ok(found.remove(0)),
        _ => {
            let names: Vec<_> = found.iter().filter_map(|path| path.file_name()?.to_str()).collect();
            bail!(
                "{repo} has several models, pick one with `{repo}:<file>`: {}",
                names.join(", ")
            )
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A fresh directory under the system's temporary one, removed on drop.
    pub struct TempDir(pub PathBuf);

    impl TempDir {
        pub fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("temper-test-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn splits_references() {
        assert_eq!(split_reference("org/repo"), ("org/repo", None));
        assert_eq!(
            split_reference("org/repo:model-q4_0.gguf"),
            ("org/repo", Some("model-q4_0.gguf"))
        );
        assert_eq!(split_reference("org/repo:"), ("org/repo", None));
    }

    #[test]
    fn finds_paths_and_pulled_models() {
        let temp = TempDir::new("resolve");
        let models = temp.0.join("models");
        let repo = models.join("org/repo");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::write(repo.join("a-q4_0.gguf"), b"").unwrap();
        std::fs::write(repo.join("tokenizer.json"), b"").unwrap();

        // A path wins over everything.
        let direct = temp.0.join("direct.gguf");
        std::fs::write(&direct, b"").unwrap();
        assert_eq!(resolve_model_in(&models, direct.to_str().unwrap()).unwrap(), direct);

        // The only model of a repo does not have to be named.
        assert_eq!(resolve_model_in(&models, "org/repo").unwrap(), repo.join("a-q4_0.gguf"));
        assert_eq!(
            resolve_model_in(&models, "org/repo:a-q4_0.gguf").unwrap(),
            repo.join("a-q4_0.gguf")
        );

        std::fs::write(repo.join("b-q8_0.gguf"), b"").unwrap();
        let error = resolve_model_in(&models, "org/repo").unwrap_err().to_string();
        assert!(error.contains("a-q4_0.gguf, b-q8_0.gguf"), "{error}");
        assert_eq!(
            resolve_model_in(&models, "org/repo:b-q8_0.gguf").unwrap(),
            repo.join("b-q8_0.gguf")
        );

        for missing in ["org/other", "org/repo:c.gguf", "nothing.gguf"] {
            let error = resolve_model_in(&models, missing).unwrap_err().to_string();
            assert!(error.contains("temper pull"), "{error}");
        }
    }
}
