//! `temper pull`: fetch a model from the Hugging Face Hub into the cache.

use std::fs::File;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use sha1::Sha1;
use sha2::{Digest, Sha256};

use crate::cache;

#[derive(clap::Args)]
pub struct Args {
    /// What to fetch: <repo> or <repo>:<file>, as in Qwen/Qwen2.5-7B-Instruct-GGUF:qwen2.5-7b-instruct-q8_0.gguf
    reference: String,

    /// Repository to take tokenizer.json from [default: the same one, then the one it was converted from]
    #[arg(long)]
    tokenizer_repo: Option<String>,

    /// Download again what is already there
    #[arg(long)]
    force: bool,
}

/// A file as the Hub lists it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct RemoteFile {
    path: String,
    size: u64,
    /// The git blob id: SHA-1 over a short header and the content. For files kept
    /// in LFS it is the id of the pointer instead, and `lfs` has the real hash.
    oid: String,
    lfs: Option<Lfs>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Lfs {
    /// SHA-256 of the content.
    oid: String,
}

/// The hash the Hub publishes for a file, computed while it is written.
enum Hasher {
    Sha256(Sha256),
    GitBlob(Sha1),
}

impl Hasher {
    fn for_file(file: &RemoteFile) -> (Self, &str) {
        match &file.lfs {
            Some(lfs) => (Self::Sha256(Sha256::new()), &lfs.oid),
            None => {
                let mut hasher = Sha1::new();
                hasher.update(format!("blob {}\0", file.size));
                (Self::GitBlob(hasher), &file.oid)
            }
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        match self {
            Self::Sha256(hasher) => hasher.update(bytes),
            Self::GitBlob(hasher) => hasher.update(bytes),
        }
    }

    fn finish(self) -> String {
        let hex = |bytes: &[u8]| bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        match self {
            Self::Sha256(hasher) => hex(&hasher.finalize()),
            Self::GitBlob(hasher) => hex(&hasher.finalize()),
        }
    }
}

struct Hub {
    agent: ureq::Agent,
    endpoint: String,
    token: Option<String>,
}

impl Hub {
    fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let endpoint = var("HF_ENDPOINT").unwrap_or_else(|| "https://huggingface.co".to_owned());
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .user_agent(concat!("temper/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        Self {
            agent,
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            token: var("HF_TOKEN"),
        }
    }

    fn get(&self, url: &str, what: &str) -> Result<ureq::http::Response<ureq::Body>> {
        let mut request = self.agent.get(url);
        if let Some(token) = &self.token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        match request.call() {
            Ok(response) => Ok(response),
            // The Hub answers 401 for repositories that do not exist, too.
            Err(ureq::Error::StatusCode(401 | 403 | 404)) if self.token.is_none() => {
                bail!("{what} was not found, or it is private or gated (set HF_TOKEN to use your account)")
            }
            Err(ureq::Error::StatusCode(401 | 403 | 404)) => bail!("{what} was not found or HF_TOKEN may not read it"),
            Err(err) => Err(err).with_context(|| format!("failed to fetch {url}")),
        }
    }

    /// The files at the top level of a repository.
    fn files(&self, repo: &str) -> Result<Vec<RemoteFile>> {
        let url = format!("{}/api/models/{repo}/tree/main", self.endpoint);
        let listing = self.get(&url, repo)?.body_mut().read_to_string()?;
        #[derive(Deserialize)]
        struct Entry {
            #[serde(rename = "type")]
            kind: String,
            #[serde(flatten)]
            file: Option<RemoteFile>,
        }
        let entries: Vec<Entry> =
            serde_json::from_str(&listing).with_context(|| format!("unexpected file listing for {repo}"))?;
        Ok(entries
            .into_iter()
            .filter(|entry| entry.kind == "file")
            .filter_map(|entry| entry.file)
            .collect())
    }

    /// Downloads a file next to `destination` and moves it there once its size and
    /// hash are what the Hub says. A failed download leaves nothing behind.
    fn download(&self, repo: &str, file: &RemoteFile, destination: &Path, progress: &mut Progress) -> Result<()> {
        let url = format!("{}/{repo}/resolve/main/{}", self.endpoint, file.path);
        let mut response = self.get(&url, &format!("{repo}:{}", file.path))?;
        let mut body = response.body_mut().as_reader();

        let partial = destination.with_extension("part");
        let result = (|| -> Result<()> {
            let mut out = File::create(&partial).with_context(|| format!("failed to create {}", partial.display()))?;
            let (mut hasher, expected) = Hasher::for_file(file);
            let mut buffer = vec![0u8; 1 << 20];
            let mut written = 0u64;
            loop {
                let n = body
                    .read(&mut buffer)
                    .with_context(|| format!("the download of {} broke off", file.path))?;
                if n == 0 {
                    break;
                }
                written += n as u64;
                if written > file.size {
                    bail!("{} is larger than the {} bytes the Hub announced", file.path, file.size);
                }
                hasher.update(&buffer[..n]);
                out.write_all(&buffer[..n])?;
                progress.report(&file.path, written, file.size);
            }
            progress.done();
            if written != file.size {
                bail!("{} is {written} bytes, the Hub announced {}", file.path, file.size);
            }
            let hash = hasher.finish();
            if hash != expected {
                bail!("{} is corrupt: its hash is {hash}, the Hub says {expected}", file.path);
            }
            out.sync_all()?;
            Ok(())
        })();
        match result {
            Ok(()) => std::fs::rename(&partial, destination)
                .with_context(|| format!("failed to move the download to {}", destination.display())),
            Err(err) => {
                let _ = std::fs::remove_file(&partial);
                Err(err)
            }
        }
    }
}

/// A progress line on stderr, when someone is there to watch it.
struct Progress {
    visible: bool,
    started: Instant,
    last: Instant,
}

impl Progress {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            visible: std::io::stderr().is_terminal(),
            started: now,
            last: now,
        }
    }

    fn report(&mut self, name: &str, done: u64, total: u64) {
        if !self.visible || self.last.elapsed() < Duration::from_millis(200) {
            return;
        }
        self.last = Instant::now();
        let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        let speed = mib(done) / self.started.elapsed().as_secs_f64().max(1e-3);
        let percent = 100.0 * done as f64 / total.max(1) as f64;
        eprint!(
            "\r{name}: {percent:5.1}%  {:.0} / {:.0} MiB  {speed:.1} MiB/s   ",
            mib(done),
            mib(total)
        );
    }

    fn done(&mut self) {
        if self.visible {
            eprintln!();
        }
        self.started = Instant::now();
    }
}

/// Split files (`name-00001-of-00003.gguf`) are not something the loader reads.
fn is_split_part(name: &str) -> bool {
    let Some((_, tail)) = name.trim_end_matches(".gguf").rsplit_once("-of-") else {
        return false;
    };
    !tail.is_empty() && tail.bytes().all(|byte| byte.is_ascii_digit())
}

/// Picks the model file: the one asked for, the only one there is, or the Q4_0
/// one if the repository has it in several quantizations.
fn choose_model<'a>(repo: &str, files: &'a [RemoteFile], wanted: Option<&str>) -> Result<&'a RemoteFile> {
    let models: Vec<&RemoteFile> = files
        .iter()
        .filter(|file| file.path.ends_with(".gguf") && !is_split_part(&file.path))
        .collect();
    let list = || {
        let lines: Vec<String> = models
            .iter()
            .map(|file| {
                format!(
                    "  {repo}:{}  ({:.1} GiB)",
                    file.path,
                    file.size as f64 / f64::from(1 << 30)
                )
            })
            .collect();
        lines.join("\n")
    };
    if let Some(wanted) = wanted {
        if is_split_part(wanted) {
            bail!("{wanted} is one part of a split model; merge the parts with llama-gguf-split first");
        }
        return match files.iter().find(|file| file.path == wanted) {
            Some(file) => Ok(file),
            None => bail!("{repo} has no file {wanted}. It has:\n{}", list()),
        };
    }
    match models[..] {
        [] => bail!("{repo} has no single-file .gguf model"),
        [only] => Ok(only),
        _ => {
            let q4_0: Vec<_> = models
                .iter()
                .filter(|file| file.path.to_lowercase().contains("q4_0"))
                .collect();
            match q4_0[..] {
                [only] => Ok(only),
                _ => bail!("{repo} has several models, pick one:\n{}", list()),
            }
        }
    }
}

/// Repositories to look for a tokenizer.json in, in order.
fn tokenizer_repos(repo: &str, explicit: Option<&str>) -> Vec<String> {
    if let Some(explicit) = explicit {
        return vec![explicit.to_owned()];
    }
    let mut repos = vec![repo.to_owned()];
    // GGUF conversions are usually named after the model they come from.
    for suffix in ["-GGUF", "-gguf"] {
        if let Some(original) = repo.strip_suffix(suffix) {
            repos.push(original.to_owned());
        }
    }
    repos
}

pub fn run(args: &Args) -> Result<()> {
    let model = pull(&Hub::from_env(), &cache::models_dir(), args)?;
    let (repo, _) = cache::split_reference(&args.reference);
    let name = model.file_name().unwrap_or_default().to_string_lossy();
    println!("{}", model.display());
    eprintln!("ready: temper run {repo}:{name}");
    Ok(())
}

fn pull(hub: &Hub, models: &Path, args: &Args) -> Result<PathBuf> {
    let (repo, wanted) = cache::split_reference(&args.reference);
    if repo.split('/').count() != 2 || repo.split('/').any(|part| part.is_empty() || part.starts_with('.')) {
        bail!("{repo:?} is not a repository name; it looks like Qwen/Qwen2.5-7B-Instruct-GGUF");
    }
    let files = hub.files(repo)?;
    let model = choose_model(repo, &files, wanted)?;
    let directory = models.join(repo);
    std::fs::create_dir_all(&directory).with_context(|| format!("failed to create {}", directory.display()))?;
    let mut progress = Progress::new();

    let fetch = |hub_repo: &str, file: &RemoteFile, progress: &mut Progress| -> Result<PathBuf> {
        let destination = directory.join(&file.path);
        let present = destination.metadata().is_ok_and(|metadata| metadata.len() == file.size);
        if present && !args.force {
            eprintln!("{} is already there", file.path);
        } else {
            hub.download(hub_repo, file, &destination, progress)?;
        }
        Ok(destination)
    };
    let model = fetch(repo, model, &mut progress)?;

    for candidate in tokenizer_repos(repo, args.tokenizer_repo.as_deref()) {
        let listing = if candidate == repo {
            files.clone()
        } else {
            hub.files(&candidate).unwrap_or_default()
        };
        if let Some(tokenizer) = listing.iter().find(|file| file.path == "tokenizer.json") {
            fetch(&candidate, tokenizer, &mut progress)?;
            return Ok(model);
        }
    }
    eprintln!(
        "warning: found no tokenizer.json for {repo}. Fetch it with --tokenizer-repo <repo>, or pass --tokenizer when running"
    );
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: u64) -> RemoteFile {
        RemoteFile {
            path: path.to_owned(),
            size,
            oid: String::new(),
            lfs: None,
        }
    }

    #[test]
    fn picks_the_model_file() {
        let one = [file("README.md", 10), file("model-q8_0.gguf", 100)];
        assert_eq!(choose_model("o/r", &one, None).unwrap().path, "model-q8_0.gguf");

        let many = [
            file("m-fp16.gguf", 300),
            file("m-Q4_0.gguf", 100),
            file("m-q4_k_m.gguf", 110),
            file("m-q8_0-00001-of-00002.gguf", 90),
            file("m-q8_0-00002-of-00002.gguf", 90),
        ];
        assert_eq!(
            choose_model("o/r", &many, None).unwrap().path,
            "m-Q4_0.gguf",
            "Q4_0 by default"
        );
        assert_eq!(
            choose_model("o/r", &many, Some("m-fp16.gguf")).unwrap().path,
            "m-fp16.gguf"
        );

        let error = choose_model("o/r", &many, Some("m-q2.gguf")).unwrap_err().to_string();
        assert!(error.contains("o/r:m-fp16.gguf") && !error.contains("00001"), "{error}");
        let error = choose_model("o/r", &many, Some("m-q8_0-00001-of-00002.gguf"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("split"), "{error}");

        let no_q4 = [file("a-q8_0.gguf", 1), file("a-fp16.gguf", 2)];
        assert!(
            choose_model("o/r", &no_q4, None)
                .unwrap_err()
                .to_string()
                .contains("pick one")
        );
        assert!(choose_model("o/r", &[file("config.json", 1)], None).is_err());
    }

    #[test]
    fn knows_split_files() {
        assert!(is_split_part("qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf"));
        assert!(!is_split_part("qwen2.5-7b-instruct-q4_0.gguf"));
        assert!(!is_split_part("best-of-breed.gguf"));
    }

    #[test]
    fn looks_for_the_tokenizer_where_the_model_came_from() {
        assert_eq!(
            tokenizer_repos("Qwen/Qwen2.5-7B-Instruct-GGUF", None),
            ["Qwen/Qwen2.5-7B-Instruct-GGUF", "Qwen/Qwen2.5-7B-Instruct"]
        );
        assert_eq!(tokenizer_repos("someone/model", None), ["someone/model"]);
        assert_eq!(tokenizer_repos("a/b-GGUF", Some("c/d")), ["c/d"]);
    }

    #[test]
    fn hashes_the_way_the_hub_does() {
        // printf 'hello\n' | git hash-object --stdin
        let small = RemoteFile {
            path: "f".to_owned(),
            size: 6,
            oid: "ce013625030ba8dba906f756967f9e9ca394464a".to_owned(),
            lfs: None,
        };
        let (mut hasher, expected) = Hasher::for_file(&small);
        hasher.update(b"hello\n");
        assert_eq!(hasher.finish(), expected);

        // printf 'hello\n' | shasum -a 256
        let sha256 = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";
        let large = RemoteFile {
            lfs: Some(Lfs { oid: sha256.to_owned() }),
            ..small
        };
        let (mut hasher, expected) = Hasher::for_file(&large);
        hasher.update(b"he");
        hasher.update(b"llo\n");
        assert_eq!(hasher.finish(), expected);
    }
}
