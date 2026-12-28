"""Contains a parallel launcher and consolidated reporter for all Python benchmark scripts."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent

# Standard self-contained benchmark scripts (ordered from focused to comprehensive).
# Heavy cross-ecosystem / docs-JSON snapshot generators (`bench_ecosystem.py`,
# `bench_proximity.py`, `bench_other_suites.py`) can still be run directly by passing
# their script path to `just bench <path>`.
DEFAULT_BENCHMARKS: tuple[str, ...] = (
    "bench_kdtree.py",
    "bench_covertree.py",
    "bench_greedy_veb.py",
    "bench_quadtree.py",
    "bench_mst.py",
    "bench_wspd.py",
    "bench_ordered.py",
    "bench_suite.py",
    "bench_baseline.py",
)


@dataclass(frozen=True)
class BenchOutcome:
    """Captured execution outcome for one benchmark subprocess."""

    name: str
    path: Path
    returncode: int
    elapsed_s: float
    stdout: str
    stderr: str


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    # Pin per-process threading to 1 so parallel benchmark processes do not oversubscribe cores.
    env.setdefault("RAYON_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    return env


def _run_one(path: Path, env: dict[str, str]) -> BenchOutcome:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return BenchOutcome(
        name=path.name,
        path=path,
        returncode=proc.returncode,
        elapsed_s=time.perf_counter() - t0,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def _resolve_scripts(filters: list[str]) -> list[Path]:
    default_paths = [BENCH_DIR / name for name in DEFAULT_BENCHMARKS if (BENCH_DIR / name).exists()]
    if not filters:
        return default_paths

    matched: list[Path] = []
    seen: set[Path] = set()
    for token in filters:
        direct = Path(token)
        if direct.is_file():
            resolved = direct.resolve()
            if resolved not in seen:
                matched.append(resolved)
                seen.add(resolved)
            continue
        needle = token.lower()
        for cand in default_paths:
            if needle in cand.stem.lower() and cand not in seen:
                matched.append(cand)
                seen.add(cand)
    return matched


def _print_report(outcomes: list[BenchOutcome], wall_s: float) -> None:
    total = len(outcomes)
    bar = "=" * 88
    for idx, res in enumerate(outcomes, start=1):
        status = "OK" if res.returncode == 0 else f"FAILED (exit {res.returncode})"
        print(f"\n{bar}")
        print(f"[{idx}/{total}] {res.name}  ({res.elapsed_s:.2f}s, {status})")
        print(bar)
        if res.stdout.strip():
            print(res.stdout.rstrip())
        if res.stderr.strip():
            print("\n--- stderr ---")
            print(res.stderr.rstrip())

    passed = sum(1 for r in outcomes if r.returncode == 0)
    sum_s = sum(r.elapsed_s for r in outcomes)
    speedup = sum_s / wall_s if wall_s > 0.0 else 1.0

    print(f"\n{bar}")
    print(
        f"BENCHMARK SUMMARY: {passed}/{total} passed | "
        f"wall={wall_s:.2f}s | sum={sum_s:.2f}s | parallel speedup={speedup:.2f}x"
    )
    print(bar)
    print(f"{'Benchmark':26s} {'Status':10s} {'Wall (s)':>10s}")
    print("-" * 48)
    for res in outcomes:
        st = "OK" if res.returncode == 0 else f"FAIL({res.returncode})"
        print(f"{res.name:26s} {st:10s} {res.elapsed_s:10.2f}")


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # Backwards-compatible single-script passthrough:
    # `just bench benchmarks/bench_kdtree.py --n 20000 --d 3`
    if raw_args and raw_args[0].endswith(".py") and Path(raw_args[0]).is_file():
        proc = subprocess.run([sys.executable, *raw_args], check=False)
        return proc.returncode

    parser = argparse.ArgumentParser(
        description="Launch all spatial-trees Python benchmarks in parallel and report all results."
    )
    parser.add_argument(
        "filters",
        nargs="*",
        help="Optional benchmark names/substrings or script paths (default: all standard scripts).",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=0,
        help="Maximum concurrent benchmark processes (default: min(scripts, cpu_count // 2)).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List benchmark scripts that would be launched and exit.",
    )
    args = parser.parse_args(raw_args)

    scripts = _resolve_scripts(args.filters)
    if not scripts:
        print(f"No benchmark scripts matched filters: {args.filters}", file=sys.stderr)
        return 2

    if args.list:
        for p in scripts:
            print(p.relative_to(BENCH_DIR.parent))
        return 0

    cpu_half = max(1, (os.cpu_count() or 4) // 2)
    max_workers = args.jobs if args.jobs > 0 else min(len(scripts), cpu_half)
    env = _worker_env()

    print(
        f"Launching {len(scripts)} benchmarks in parallel (workers={max_workers}, "
        f"threads/worker={env['RAYON_NUM_THREADS']})...",
        flush=True,
    )
    t0 = time.perf_counter()
    results_by_path: dict[Path, BenchOutcome] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_one, p, env): p for p in scripts}
        for fut in as_completed(future_map):
            outcome = fut.result()
            results_by_path[outcome.path] = outcome
            tag = "OK" if outcome.returncode == 0 else f"FAIL({outcome.returncode})"
            print(f"  finished {outcome.name:24s} ({outcome.elapsed_s:5.2f}s, {tag})", flush=True)
    wall_s = time.perf_counter() - t0

    ordered_outcomes = [results_by_path[p] for p in scripts]
    _print_report(ordered_outcomes, wall_s)
    return 0 if all(r.returncode == 0 for r in ordered_outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
