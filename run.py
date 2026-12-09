#!/usr/bin/env python3
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


FLAG_MAP = {
    "table": "--table",
    "test": "--test",
    "lookup": "--lookup",
    "insert": "--insert",
    "delete": "--delete",
    "cap": "--cap",
    "ops": "--ops",
    "load": "--load",
    "threads": "--threads",
    "hotop": "--hotop",
    "hotkey": "--hotkey",
}


def fail(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
    )


def resolve_binary(project_root: Path, cfg: dict, cli_exe: str | None) -> Path:
    if cli_exe:
        p = Path(cli_exe)
        if not p.is_absolute():
            p = project_root / p
        if p.is_file():
            return p
        fail(f"Executable not found: {p}")

    build_cfg = cfg.get("build", {}) if isinstance(cfg, dict) else {}
    if "binary" in build_cfg:
        p = project_root / build_cfg["binary"]
        if p.is_file():
            return p

    exe_name = "hashbench.exe" if os.name == "nt" else "hashbench"
    build_dir = project_root / build_cfg.get("build_dir", "out/build/x64-release")
    candidates = [
        build_dir / exe_name,
        build_dir / "Release" / exe_name,
        project_root / exe_name,
        shutil.which(exe_name) or "",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return Path(cand)

    fail(f"Could not find prebuilt executable '{exe_name}'. Pass --exe <path> or set build.binary in JSON.")


def print_system_info(exe_path: Path, test_time_str: str, info_args: list[str]) -> None:
    print("=" * 60)
    print(f"Time   : {test_time_str}")
    print(f"OS     : {platform.platform()}")
    print(f"CPU    : {platform.processor() or os.cpu_count()} (cores={os.cpu_count()})")
    print(f"Python : {sys.version.split()[0]}")
    print(f"Binary : {exe_path}")
    if info_args:
        res = run_cmd([str(exe_path), *[str(a) for a in info_args]])
        if res.stdout.strip():
            print("-" * 60)
            print(res.stdout.strip())
    print("=" * 60)


def build_test_cmd(exe_path: Path, case: dict) -> list[str]:
    cmd = [str(exe_path)]
    for key, flag in FLAG_MAP.items():
        if key in case and case[key] is not None:
            cmd.extend([flag, str(case[key])])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JSON test suite against prebuilt binary.")
    parser.add_argument("input_json", nargs="?", default="tests.json")
    parser.add_argument("--exe", default=None, help="Path to prebuilt executable")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    input_path = Path(args.input_json)
    if not input_path.is_absolute():
        input_path = project_root / input_path

    # 1. Check for input file
    if not input_path.is_file():
        fail(f"Input file not found: {input_path}")

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON in '{input_path}': {exc}")

    tests = payload.get("tests") if isinstance(payload, dict) else None
    if not isinstance(tests, list) or not tests:
        fail("Input JSON must contain a non-empty 'tests' list.")

    exe_path = resolve_binary(project_root, payload, args.exe)
    info_args = payload.get("build", {}).get("info_args", [])

    # 2. Save time and create folder in /tests
    now = datetime.now()
    test_time_str = now.strftime("%Y-%m-%d %H:%M:%S")
    test_dir = project_root / "tests" / now.strftime("run_%Y%m%d_%H%M%S")
    test_dir.mkdir(parents=True, exist_ok=True)

    # 3. Save input file in test folder
    shutil.copy2(input_path, test_dir / input_path.name)

    # 4. Show system info and test time
    # print_system_info(exe_path, test_time_str, info_args)

    # 5. Loop through each test case, show command, run, append output to results.csv, and print
    results_csv = test_dir / "results.csv"
    with results_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        for idx, case in enumerate(tests, start=1):
            label = case.get("name", f"case_{idx}")
            cmd = build_test_cmd(exe_path, case)
            cmd_str = subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd)

            print(f"\n[{idx}/{len(test_cases)}] {label}" if False else f"\n[{idx}/{len(tests)}] {label}")
            print(f"CMD: {cmd_str}")

            res = run_cmd(cmd, cwd=project_root)
            if res.stderr.strip():
                print(res.stderr.strip(), file=sys.stderr)

            for line in res.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                print(line)
                writer.writerow([p.strip() for p in line.split(",")])
            f.flush()

    print(f"\nSaved to {results_csv}")


if __name__ == "__main__":
    main()