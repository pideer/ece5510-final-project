#!/usr/bin/env python3
import itertools
import json
from pathlib import Path

TABLES = [
    "cpu_lockfree",
    "gpu_slablock",
    "gpu_slablockfree",
    "gpu_cuckoo",
    "gpu_bght"
]

CAPACITIES = [16384, 262144, 1048576]
LOAD_FACTORS = [0.1, 0.5, 0.75, 0.9]
MIXES = [
    (90, 9, 1),   # textbook default: 90% contains, 9% add, 1% remove
    (98, 1, 1),   # read-heavy
    (50, 40, 10), # write/delete heavy
    (20, 70, 10), # insert-heavy
]
THREADS = [1, 8, 12, 20]
HOT_KEYS = [1, 16, 256]
HOT_OP_PCTS = [50, 90, 99]


def main() -> None:
    tests = []

    # 1. Exhaustive throughput sweep
    for table, cap, load, (lkp, ins, dels), threads in itertools.product(
        TABLES, CAPACITIES, LOAD_FACTORS, MIXES, THREADS
    ):
        ops = max(100_000, cap)
        tests.append({
            "name": f"tp_{table}_c{cap}_l{load}_{lkp}_{ins}_{dels}_t{threads}",
            "table": table,
            "test": "throughput",
            "cap": cap,
            "ops": ops,
            "load": load,
            "lookup": lkp,
            "insert": ins,
            "delete": dels,
            "threads": threads,
        })

    # 2. Exhaustive contention sweep
    for table, cap, load, (lkp, ins, dels), hk, hop, threads in itertools.product(
        TABLES, [65536, 262144], [0.5, 0.8], [(90, 9, 1), (50, 40, 10)], HOT_KEYS, HOT_OP_PCTS, THREADS
    ):
        ops = max(100_000, cap)
        tests.append({
            "name": f"cont_{table}_c{cap}_l{load}_{lkp}_{ins}_{dels}_hk{hk}_hp{hop}_t{threads}",
            "table": table,
            "test": "contention",
            "cap": cap,
            "ops": ops,
            "load": load,
            "lookup": lkp,
            "insert": ins,
            "delete": dels,
            "hotkey": hk,
            "hotop": hop,
            "threads": threads,
        })

    payload = {
        "build": {
            "build_dir": "out/build/x64-release",
            "preset": "x64-release",
            "target": "hashbench",
            "info_args": ["--info", "0"],
        },
        "tests": tests,
    }

    out_path = Path("tests.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(tests)} test cases to {out_path}")


if __name__ == "__main__":
    main()