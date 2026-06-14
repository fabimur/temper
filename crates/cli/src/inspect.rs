//! `temper inspect`: dump what is inside a GGUF file.

use std::io::{self, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use temper_loader::gguf::GgufFile;

pub fn run(path: &Path, show_tensors: bool) -> Result<()> {
    let file = GgufFile::open(path).with_context(|| format!("failed to read {}", path.display()))?;

    let mut out = BufWriter::new(io::stdout().lock());
    match print(&mut out, path, &file, show_tensors).and_then(|()| out.flush()) {
        // `temper inspect model.gguf | head` is not an error.
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        other => Ok(other?),
    }
}

fn print(out: &mut impl Write, path: &Path, file: &GgufFile, show_tensors: bool) -> io::Result<()> {
    let n_params: u64 = file.tensors.iter().map(|t| t.n_elements).sum();
    let n_bytes: u64 = file.tensors.iter().filter_map(|t| t.n_bytes).sum();

    writeln!(out, "file         {}", path.display())?;
    writeln!(out, "size         {}", human_bytes(file.len() as u64))?;
    writeln!(out, "version      {}", file.version)?;
    writeln!(out, "alignment    {}", file.alignment)?;
    writeln!(out, "data offset  {}", file.data_offset)?;
    writeln!(out, "parameters   {}", human_count(n_params))?;
    writeln!(out, "tensor data  {}", human_bytes(n_bytes))?;

    writeln!(out, "\nmetadata ({})", file.metadata.len())?;
    let key_width = file.metadata.iter().map(|(key, _)| key.len()).max().unwrap_or(0);
    for (key, value) in file.metadata.iter() {
        writeln!(out, "  {key:<key_width$}  {:<4} {value}", value.value_type().name())?;
    }

    if show_tensors {
        writeln!(out, "\ntensors ({})", file.tensors.len())?;
        let name_width = file.tensors.iter().map(|t| t.name.len()).max().unwrap_or(0);
        for tensor in &file.tensors {
            let shape = format!("{:?}", tensor.dims);
            let size = tensor.n_bytes.map_or_else(|| "?".to_owned(), human_bytes);
            writeln!(
                out,
                "  {:<name_width$}  {shape:<22} {:<6} {size:>10}",
                tensor.name,
                tensor.dtype.name()
            )?;
        }
    }
    Ok(())
}

fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut value = n as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.2} {}", UNITS[unit])
}

fn human_count(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}K", n as f64 / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1}M", n as f64 / 1e6),
        _ => format!("{:.2}B", n as f64 / 1e9),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_sizes() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.50 KiB");
        assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.00 GiB");
        assert_eq!(human_count(999), "999");
        assert_eq!(human_count(494_032_768), "494.0M");
        assert_eq!(human_count(7_615_616_512), "7.62B");
    }
}
