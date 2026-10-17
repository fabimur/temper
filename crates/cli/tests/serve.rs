//! `temper serve` as a process: it starts, answers over a real socket and takes
//! its settings from the command line, the environment and a file, in that order.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/tiny-chat/tiny-chat.gguf"
);

struct Server {
    child: Child,
    address: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Starts the server on a free port and waits until it says where it listens.
fn serve(args: &[&str], env: &[(&str, &str)]) -> Server {
    let mut command = Command::new(env!("CARGO_BIN_EXE_temper"));
    command.arg("serve").args(args).args(["--backend", "cpu"]);
    // Nothing from the machine running the tests should leak in.
    for (name, _) in std::env::vars().filter(|(name, _)| name.starts_with("TEMPER_")) {
        command.env_remove(name);
    }
    command
        .env("HOME", "/nonexistent")
        .env("TEMPER_PORT", "0")
        .envs(env.iter().copied());
    let mut child = command.stderr(Stdio::piped()).spawn().unwrap();

    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let address = loop {
        line.clear();
        assert!(
            stderr.read_line(&mut line).unwrap() > 0,
            "the server exited before listening"
        );
        if let Some((_, address)) = line.trim().split_once("on http://") {
            break address.to_owned();
        }
    };
    // Keep draining the log so the server never blocks on a full pipe.
    std::thread::spawn(move || std::io::copy(&mut stderr, &mut std::io::sink()));
    Server { child, address }
}

/// One request on its own connection: the status code and the body.
fn request(server: &Server, method: &str, path: &str, key: Option<&str>, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(&server.address).unwrap();
    let authorization = key
        .map(|key| format!("Authorization: Bearer {key}\r\n"))
        .unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\n{authorization}Content-Length: {}\r\n\r\n{body}",
        server.address,
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status = response.split(' ').nth(1).unwrap().parse().unwrap();
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
        .unwrap_or_default();
    (status, body)
}

const CHAT: &str = r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0}"#;

#[test]
fn serves_the_api() {
    let server = serve(&[FIXTURE], &[]);
    let (status, health) = request(&server, "GET", "/health", None, "");
    assert_eq!(status, 200);
    assert!(
        health.contains(r#""model":"tiny-chat""#) && health.contains(r#""loaded":false"#),
        "{health}"
    );

    let (status, body) = request(&server, "POST", "/v1/chat/completions", None, CHAT);
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains(r#""object":"chat.completion""#) && body.contains(r#""completion_tokens":8"#),
        "{body}"
    );

    let (status, metrics) = request(&server, "GET", "/metrics", None, "");
    assert_eq!(status, 200);
    assert!(
        metrics.contains("temper_requests_total{outcome=\"completed\"} 1"),
        "{metrics}"
    );
}

#[test]
fn settings_come_from_the_command_line_then_the_environment_then_the_file() {
    let directory = std::env::temp_dir().join(format!("temper-serve-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let config = directory.join("config.toml");
    let toml = format!("model = {FIXTURE:?}\nalias = \"from-file\"\napi_key = \"file-key\"\npreload = true\n");
    std::fs::write(&config, toml).unwrap();
    let config = config.to_str().unwrap();

    // Everything from the file. The model is preloaded, so health may already say so.
    let server = serve(&["--config", config], &[]);
    assert_eq!(request(&server, "POST", "/v1/chat/completions", None, CHAT).0, 401);
    assert_eq!(
        request(&server, "POST", "/v1/chat/completions", Some("file-key"), CHAT).0,
        200
    );
    let (_, models) = request(&server, "GET", "/v1/models", Some("file-key"), "");
    assert!(models.contains(r#""id":"from-file""#), "{models}");
    drop(server);

    // The environment replaces the file's key and name, the command line the environment's name.
    let env = [
        ("TEMPER_CONFIG", config),
        ("TEMPER_API_KEY", "env-key"),
        ("TEMPER_ALIAS", "from-env"),
    ];
    let server = serve(&["--alias", "from-cli"], &env);
    assert_eq!(request(&server, "GET", "/v1/models", Some("file-key"), "").0, 401);
    let (status, models) = request(&server, "GET", "/v1/models", Some("env-key"), "");
    assert_eq!(status, 200);
    assert!(models.contains(r#""id":"from-cli""#), "{models}");
    drop(server);

    let _ = std::fs::remove_dir_all(PathBuf::from(config).parent().unwrap());
}

#[test]
fn refuses_to_start_without_a_usable_model() {
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_temper"))
            .arg("serve")
            .args(args)
            .env("HOME", "/nonexistent")
            .env_remove("TEMPER_MODEL")
            .env_remove("TEMPER_CONFIG")
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    assert!(run(&[]).contains("no model to serve"));
    assert!(run(&["/nonexistent/model.gguf"]).contains("temper pull"));
    assert!(run(&[FIXTURE, "--host", "localhost"]).contains("not an IP address"));
    assert!(run(&["--config", "/nonexistent/config.toml"]).contains("failed to read"));
}
