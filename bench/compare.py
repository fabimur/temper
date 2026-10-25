"""Runs the benchmark cases on temper, llama.cpp and MLX and prints one table.

    cargo build --release
    python bench/compare.py MODEL.gguf --mlx-model mlx-community/SOME-MODEL-4bit

temper is timed by `temper bench` on the prompts in cases.toml. The other two
are timed by their own benchmark tools (`llama-bench`, `mlx_lm.benchmark`) with
the same number of prompt and generated tokens; both feed made-up tokens, which
costs the same as real ones. Every engine gets a warm-up before the timed runs.

Two numbers are derived instead of measured. Neither tool reports the time to
the first token, so for them it is the prompt time plus one generated token.
And llama-bench only times generation after a prompt together with that prompt,
so its generation speed is what is left after taking the prompt time out.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(command: list, **kwargs) -> str:
    print("$", " ".join(str(part) for part in command), file=sys.stderr)
    done = subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)
    return done.stdout + done.stderr


def spread(values: list[float]) -> dict:
    return {
        "median": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def temper(args: argparse.Namespace) -> dict:
    command = [args.temper, "bench", args.model, "--runs", str(args.runs)]
    command += ["--cases", args.cases, "--kv-memory", str(args.kv_memory)]
    done = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(done.stdout)


def llama_cpp(args: argparse.Namespace, prompt: int, generated: int) -> dict:
    command = ["llama-bench", "-m", args.model, "-r", str(args.runs), "-o", "json"]
    command += ["-p", str(prompt), "-n", "0", "-pg", f"{prompt},{generated}"]
    out = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
    rows = json.loads(out[out.index("[") :])
    prompt_only = next(row for row in rows if row["n_gen"] == 0)
    both = next(row for row in rows if row["n_gen"] == generated)
    prompt_speed = prompt_only["samples_ts"]
    prompt_seconds = prompt / statistics.median(prompt_speed)
    # Tokens per second over prompt and generation together, per run.
    generation_speed = [
        generated / ((prompt + generated) / total - prompt_seconds)
        for total in both["samples_ts"]
    ]
    first_token = [
        1e3 * (prompt / speed + 1 / statistics.median(generation_speed))
        for speed in prompt_speed
    ]
    return {
        "build": prompt_only["build_commit"],
        "ttft_ms": spread(first_token),
        "prompt_tokens_per_second": spread(prompt_speed),
        "generation_tokens_per_second": spread(generation_speed),
    }


def mlx(args: argparse.Namespace, prompt: int, generated: int) -> dict:
    command = ["mlx_lm.benchmark", "--model", args.mlx_model, "-n", str(args.runs)]
    command += ["-p", str(prompt), "-g", str(generated)]
    out = run(command)
    trials = re.findall(
        r"Trial \d+:\s+prompt_tps=([\d.]+), generation_tps=([\d.]+)", out
    )
    if len(trials) != args.runs:
        sys.exit(f"could not read the output of mlx_lm.benchmark:\n{out}")
    prompt_speed = [float(trial[0]) for trial in trials]
    generation_speed = [float(trial[1]) for trial in trials]
    first_token = [
        1e3 * (prompt / speed + 1 / statistics.median(generation_speed))
        for speed in prompt_speed
    ]
    return {
        "ttft_ms": spread(first_token),
        "prompt_tokens_per_second": spread(prompt_speed),
        "generation_tokens_per_second": spread(generation_speed),
    }


def table(report: dict) -> str:
    def cell(value: dict, digits: int) -> str:
        return f"{value['median']:.{digits}f} ({value['min']:.{digits}f}-{value['max']:.{digits}f})"

    lines = [
        "| case | engine | first token (ms) | prompt (tok/s) | generation (tok/s) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for case in report["cases"]:
        name = f"{case['name']} ({case['prompt_tokens']} + {case['generated_tokens']})"
        for engine in ("temper", "llama.cpp", "mlx"):
            if engine not in case:
                continue
            numbers = case[engine]
            lines.append(
                f"| {name} | {engine} | {cell(numbers['ttft_ms'], 0)} "
                f"| {cell(numbers['prompt_tokens_per_second'], 0)} "
                f"| {cell(numbers['generation_tokens_per_second'], 1)} |"
            )
            name = ""
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", help="the .gguf file temper and llama.cpp run")
    parser.add_argument("--mlx-model", help="the same model converted for MLX")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--kv-memory", type=int, default=1024, help="MiB")
    parser.add_argument("--cases", default=str(ROOT / "bench/cases.toml"))
    parser.add_argument("--temper", default=str(ROOT / "target/release/temper"))
    parser.add_argument("--skip-llama-cpp", action="store_true")
    parser.add_argument("-o", "--output", help="also write everything as JSON")
    args = parser.parse_args()
    tomllib.loads(Path(args.cases).read_text())  # fail early on a bad file

    ours = temper(args)
    report = {key: ours[key] for key in ("model", "file", "system", "warmup", "runs")}
    report["temper"] = {"version": ours["temper"], "backend": ours["backend"]}
    if args.mlx_model:
        report["mlx"] = {"model": args.mlx_model}
    report["cases"] = []
    for case in ours["cases"]:
        prompt, generated = case["prompt_tokens"], case["generated_tokens"]
        keys = ("ttft_ms", "prompt_tokens_per_second", "generation_tokens_per_second")
        row = {
            "name": case["name"],
            "prompt_tokens": prompt,
            "generated_tokens": generated,
            "temper": {key: case[key] for key in keys},
        }
        if not args.skip_llama_cpp:
            theirs = llama_cpp(args, prompt, generated)
            report.setdefault("llama.cpp", {"build": theirs.pop("build")})
            row["llama.cpp"] = theirs
        if args.mlx_model:
            row["mlx"] = mlx(args, prompt, generated)
        report["cases"].append(row)

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(table(report))


if __name__ == "__main__":
    main()
