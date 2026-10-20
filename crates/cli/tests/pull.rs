//! `temper pull` against a stand-in for the Hugging Face Hub that serves the tiny
//! chat fixture.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sha2::{Digest, Sha256};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/tiny-chat");

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Serves two repositories the way the Hub does: `acme/tiny-GGUF` with the model
/// (in two quantizations, by name) and `acme/tiny` with the tokenizer.
/// `acme/broken-GGUF` lists a hash its file does not have.
fn hub() -> String {
    let model = std::fs::read(Path::new(FIXTURE).join("tiny-chat.gguf")).unwrap();
    let tokenizer = std::fs::read(Path::new(FIXTURE).join("tokenizer.json")).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());

    std::thread::spawn(move || {
        let lfs = |path: &str, bytes: &[u8], hash: &str| {
            format!(
                r#"{{"type":"file","oid":"0000","size":{},"lfs":{{"oid":"{hash}","size":{0}}},"path":"{path}"}}"#,
                bytes.len()
            )
        };
        let good = sha256(&model);
        let listing = format!(
            r#"[{{"type":"directory","oid":"1","size":0,"path":"onnx"}},{},{}]"#,
            lfs("tiny-q4_0.gguf", &model, &good),
            lfs("tiny-q8_0.gguf", &model, &good)
        );
        let broken = format!("[{}]", lfs("tiny-q4_0.gguf", &model, &"0".repeat(64)));
        // Not in LFS, so the id that gets checked is its git blob hash.
        let blob = sha1_of_blob(&tokenizer);
        let plain = format!(
            r#"[{{"type":"file","oid":"{blob}","size":{},"path":"tokenizer.json"}}]"#,
            tokenizer.len()
        );

        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request = String::new();
            reader.read_line(&mut request).unwrap();
            let mut header = String::new();
            while reader.read_line(&mut header).unwrap() > 2 {
                header.clear();
            }
            let path = request.split(' ').nth(1).unwrap_or_default();
            let body: Option<&[u8]> = match path {
                "/api/models/acme/tiny-GGUF/tree/main" => Some(listing.as_bytes()),
                "/api/models/acme/broken-GGUF/tree/main" => Some(broken.as_bytes()),
                "/api/models/acme/tiny/tree/main" => Some(plain.as_bytes()),
                "/acme/tiny-GGUF/resolve/main/tiny-q4_0.gguf"
                | "/acme/tiny-GGUF/resolve/main/tiny-q8_0.gguf"
                | "/acme/broken-GGUF/resolve/main/tiny-q4_0.gguf" => Some(&model),
                "/acme/tiny/resolve/main/tokenizer.json" => Some(&tokenizer),
                _ => None,
            };
            let _ = match body {
                Some(body) => write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .and_then(|()| stream.write_all(body)),
                None => write!(
                    stream,
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                ),
            };
        }
    });
    endpoint
}

/// The id git gives a file: SHA-1 over `blob <size>\0` and the content.
fn sha1_of_blob(content: &[u8]) -> String {
    use sha1::Sha1;
    let mut hasher = Sha1::new();
    hasher.update(format!("blob {}\0", content.len()));
    hasher.update(content);
    hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}

struct Cache(PathBuf);

impl Cache {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("temper-pull-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }

    fn temper(&self, endpoint: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_temper"))
            .args(args)
            .env("HF_ENDPOINT", endpoint)
            .env("TEMPER_CACHE", &self.0)
            .env_remove("HF_TOKEN")
            .output()
            .unwrap()
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pulls_a_model_with_its_tokenizer_and_runs_it() {
    let (endpoint, cache) = (hub(), Cache::new("ok"));
    let output = cache.temper(&endpoint, &["pull", "acme/tiny-GGUF"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");

    // Q4_0 was picked out of the two, and the tokenizer came from the repository
    // the name points at.
    let directory = cache.0.join("models/acme/tiny-GGUF");
    let model = directory.join("tiny-q4_0.gguf");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), model.to_str().unwrap());
    let fixture = Path::new(FIXTURE);
    assert_eq!(
        std::fs::read(&model).unwrap(),
        std::fs::read(fixture.join("tiny-chat.gguf")).unwrap()
    );
    assert_eq!(
        std::fs::read(directory.join("tokenizer.json")).unwrap(),
        std::fs::read(fixture.join("tokenizer.json")).unwrap()
    );
    assert!(!directory.join("tiny-q8_0.gguf").exists());
    assert!(stderr.contains("temper run acme/tiny-GGUF:tiny-q4_0.gguf"), "{stderr}");

    // Again: nothing to do. A named file: only that one is added.
    let again = cache.temper(&endpoint, &["pull", "acme/tiny-GGUF"]);
    assert!(String::from_utf8_lossy(&again.stderr).contains("tiny-q4_0.gguf is already there"));
    assert!(
        cache
            .temper(&endpoint, &["pull", "acme/tiny-GGUF:tiny-q8_0.gguf"])
            .status
            .success()
    );
    assert!(directory.join("tiny-q8_0.gguf").exists());

    // What was pulled can be used by name.
    let run = cache.temper(
        &endpoint,
        &[
            "run",
            "acme/tiny-GGUF:tiny-q4_0.gguf",
            "-b",
            "cpu",
            "-p",
            "hello",
            "-n",
            "4",
        ],
    );
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let ambiguous = cache.temper(&endpoint, &["run", "acme/tiny-GGUF", "-b", "cpu", "-p", "hello"]);
    assert!(String::from_utf8_lossy(&ambiguous.stderr).contains("several models"));
}

#[test]
fn a_download_with_the_wrong_hash_is_thrown_away() {
    let (endpoint, cache) = (hub(), Cache::new("corrupt"));
    let output = cache.temper(&endpoint, &["pull", "acme/broken-GGUF"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("is corrupt"), "{stderr}");
    let left: Vec<_> = std::fs::read_dir(cache.0.join("models/acme/broken-GGUF"))
        .unwrap()
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn explains_what_it_cannot_find() {
    let (endpoint, cache) = (hub(), Cache::new("missing"));
    let failure = |args: &[&str]| {
        let output = cache.temper(&endpoint, args);
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    assert!(failure(&["pull", "acme/nothing"]).contains("was not found, or it is private"));
    assert!(failure(&["pull", "acme/tiny-GGUF:tiny-q2.gguf"]).contains("acme/tiny-GGUF:tiny-q8_0.gguf"));
    assert!(failure(&["pull", "not-a-repo"]).contains("not a repository name"));
    assert!(failure(&["pull", "../../etc"]).contains("not a repository name"));
}
