//! Compiles the kernels to a .metallib when the Metal toolchain is installed.
//!
//! Without it the build still works: the kernels are then compiled from source when
//! the backend starts, which is also what debug builds do.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADER: &str = "shaders/kernels.metal";
/// `xcrun` only finds the Metal compiler inside a full Xcode. When the command line
/// tools are the selected developer directory, try the default Xcode location too.
const XCODE: &str = "/Applications/Xcode.app/Contents/Developer";

fn main() {
    println!("cargo::rustc-check-cfg=cfg(temper_metallib)");
    println!("cargo::rerun-if-changed={SHADER}");
    println!("cargo::rerun-if-env-changed=DEVELOPER_DIR");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));

    let mut developer_dirs = vec![None];
    if env::var_os("DEVELOPER_DIR").is_none() && Path::new(XCODE).exists() {
        developer_dirs.push(Some(XCODE));
    }
    let mut error = String::new();
    for developer_dir in developer_dirs {
        match compile(&out, developer_dir) {
            Ok(()) => {
                println!("cargo::rustc-cfg=temper_metallib");
                return;
            }
            Err(err) => error = err,
        }
    }
    println!("cargo::warning=could not precompile the Metal kernels, they will be compiled at startup: {error}");
}

fn compile(out: &Path, developer_dir: Option<&str>) -> Result<(), String> {
    let air = out.join("kernels.air");
    let xcrun = || {
        let mut command = Command::new("xcrun");
        command.args(["-sdk", "macosx"]);
        if let Some(dir) = developer_dir {
            command.env("DEVELOPER_DIR", dir);
        }
        command
    };
    run(xcrun().args(["metal", "-c", SHADER, "-o"]).arg(&air))?;
    run(xcrun()
        .arg("metallib")
        .arg(&air)
        .arg("-o")
        .arg(out.join("kernels.metallib")))
}

fn run(command: &mut Command) -> Result<(), String> {
    let output = command.output().map_err(|err| err.to_string())?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(stderr.lines().next().unwrap_or("the compiler failed").to_owned())
}
