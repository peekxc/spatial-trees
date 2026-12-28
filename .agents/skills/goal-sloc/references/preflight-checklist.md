# goal-sloc preflight checklist

Run before cutting a single line. Don't proceed past a ❓ you can't answer.

## Metric
- [ ] Read the measuring tool/script (`tokei`, `scc`, `radon raw`, or `just size`). Exactly which paths/files does it count? Tracked-only? Rust crates (`core`/`py`/`wasm`)? Python `src/`? `.pyi` stubs? Generated/lockfiles/tests included? Confirm comments & docstrings are excluded (code-only / LLoC).
- [ ] Recorded baseline total + per-area breakdown (Rust core, FFI/WASM glue, Python API, stubs, tests/benchmarks).
- [ ] Know the **floor**: lockfiles, generated `wasm-bindgen` glue, required FFI/stub signatures, and protected comments/docstrings.
- [ ] Did the arithmetic: is the target even reachable above the floor + genuine feature minimum? If not, flag it now.

## Feedback loops (build the missing ones FIRST)
- [ ] Test suites run green at baseline (Rust unit tests across default + optional features like `--features parallel`, plus `pytest` oracle/invariant tests). Coverage on touched areas is adequate (else augment first).
- [ ] Static analysis / type check / lint clean at baseline (`cargo fmt --check`, `cargo clippy -- -D warnings`, `wasm32` target check, `ruff`, `pyrefly`, `import-linter`, `complexipy` — via `just check` when present).
- [ ] I can **rebuild and import the native extension** (`just develop` / `maturin develop --release`) and compile WASM targets if present.
- [ ] I can **exercise the real Rust → Python/NumPy path end-to-end** (oracle checks, adversarial NumPy inputs, benchmarks). If not → top risk; build a harness or escalate.
- [ ] I have actually rebuilt and run it once and seen it work (not just stale wheels or isolated unit tests).

## Code map (semantic tools, not grep)
- [ ] Dead-code / unused-export / unused-file report from semantic tools (`rustc`/`clippy` with `pub(crate)` & `-W unreachable-pub`, `rust-analyzer`, `ruff`, `vulture`, `cargo-machete`).
- [ ] Dependency graph + fan-in/fan-out + complexity hotspots (`import-linter`, `complexipy`, `radon cc`, `cargo-bloat`/`twiggy`).
- [ ] Categorized: shipping code (Rust core, FFI glue, Python API) vs test/benchmark/dev scaffolding vs generated/lockfile floor.

## Guardrails set
- [ ] Working on a branch (not main); changes are small and verifiable (commit per milestone when committing is requested).
- [ ] Formatting pinned (`rustfmt` + `ruff format`); won't let ad-hoc reformat or line-width changes inflate/muddy deltas.
- [ ] Anti-gaming rules understood (SKILL §2): no editing the ruler, no cosmetic packing, no deleting comments/docstrings, no silent feature deletion.
- [ ] A place to log milestones (a `goal-sloc.md` retrospective) including the structural-vs-cheap split and benchmark deltas.

## During-work loop (repeat)
1. Make one focused change (prefer the SKILL §1 order: dead → placeholder → relocate → dedup → idiom/vectorize → rewrite → architecture).
2. Static analysis + relevant Rust/Python tests green (rebuild extension via `just develop` whenever Rust/PyO3 changes).
3. At milestones: run full suite (`just check`, including feature flags + `wasm32`), adversarially exercise NumPy edge cases (empty, singleton, coincident, non-contiguous/Fortran views, mixed dtypes), run benchmark sanity checks, re-measure, and checkpoint.
4. When only feature/scope/target cuts remain → stop and escalate to the human with the floor math.
