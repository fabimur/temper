//! A client that goes away takes its generation with it. This needs a real
//! connection: the server only learns about it from the socket.

mod common;

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use common::{config, state_with};
use serde_json::json;
use temper_engine::service::Stats;
use temper_server::AppState;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn start() -> (AppState, SocketAddr) {
    let state = state_with(config());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(temper_server::serve(listener, state.clone()));
    (state, address)
}

/// Opens a connection and sends a chat request that would fill the context
/// (2000 tokens) if nobody stopped it.
async fn ask(address: SocketAddr, stream: bool) -> TcpStream {
    let body = json!({ "messages": [{ "role": "user", "content": "hello" }], "temperature": 0, "stream": stream });
    let body = body.to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut socket = TcpStream::connect(address).await.unwrap();
    socket.write_all(request.as_bytes()).await.unwrap();
    socket
}

async fn wait_for(what: &str, condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_a_stream_cancels_the_generation() {
    let (state, address) = start().await;
    let stats = state.engine().stats();

    let mut socket = ask(address, true).await;
    // Read until a few chunks have arrived, then hang up in the middle of it.
    let mut received = Vec::new();
    let mut buffer = [0u8; 1024];
    while received.windows(6).filter(|window| window == b"data: ").count() < 4 {
        let n = socket.read(&mut buffer).await.unwrap();
        assert!(n > 0, "the server closed the stream early");
        received.extend_from_slice(&buffer[..n]);
    }
    assert!(received.starts_with(b"HTTP/1.1 200 OK"));
    drop(socket);

    wait_for("the cancellation", || Stats::get(&stats.cancelled) == 1).await;
    let generated = Stats::get(&stats.completion_tokens);
    assert!(generated < 2000, "all {generated} tokens were generated for nobody");
    assert_eq!((Stats::get(&stats.completed), Stats::get(&stats.in_flight)), (0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_a_plain_request_cancels_it_too() {
    let (state, address) = start().await;
    let stats = state.engine().stats();

    let socket = ask(address, false).await;
    wait_for("the request to start", || Stats::get(&stats.loaded) == 1).await;
    drop(socket);

    wait_for("the cancellation", || Stats::get(&stats.cancelled) == 1).await;
    assert!(Stats::get(&stats.completion_tokens) < 2000);
    assert_eq!(Stats::get(&stats.completed), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_queued_request_whose_client_left_is_skipped() {
    let (state, address) = start().await;
    let stats = state.engine().stats();

    let first = ask(address, true).await;
    wait_for("the first request to be served", || Stats::get(&stats.loaded) == 1).await;
    let second = ask(address, true).await;
    wait_for("the second request to be queued", || Stats::get(&stats.in_flight) == 2).await;

    // The second one leaves while it waits; then the first one too.
    drop(second);
    tokio::time::sleep(Duration::from_millis(20)).await;
    drop(first);
    wait_for("both to be cancelled", || Stats::get(&stats.cancelled) == 2).await;
    // Only one prompt was ever processed.
    assert!(
        Stats::get(&stats.prompt_tokens) < 40,
        "{}",
        Stats::get(&stats.prompt_tokens)
    );
}
