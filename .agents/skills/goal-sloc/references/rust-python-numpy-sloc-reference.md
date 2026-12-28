# Rust / Python / NumPy SLOC reference

Concrete, reusable levers and gotchas for simplifying a Rust + PyO3/WASM + Python/NumPy codebase. Pair with `SKILL.md` (honesty, comment/docstring preservation, and preflight rules apply).

## Structural levers — Rust core

### Trait-based generic algorithms over per-type duplication
Duplicating an algorithm (e.g., k-NN, radius search, MST, traversal) across concrete structs or metrics is classic structural bloat. Factor the orthogonal axes into traits (`Metric`, `MetricTree`, `DualTreeRule`, `RangeAggregate`) and write the algorithm once over generics:
- **Zero-cost monomorphization:** prefer static dispatch (`impl Trait` / `<T: Trait>`) in hot loops; reserve `Box<dyn Trait>` / enum dispatch for the outer API boundary so reducing SLOC never regresses throughput.
- **Caveat:** trait definitions + impl boilerplate can be ~LOC-neutral for 2 types, then pay off steeply at 3+ types and prevent bug drift.

### Enum dispatch & sum types over boolean flags / parallel `Option`s
Parallel `Option<T>` fields or combinations of boolean flags (`use_foo: bool, exact: bool, approx: bool`) spawn defensive `if`/`unwrap` branches everywhere. Collapse them into an `enum` carrying only the valid data per variant:
- Exhaustive `match` eliminates unreachable fallback arms and makes invalid states unrepresentable.
- For closed metric/split/kernel families, a small `enum` avoids generic-parameter viral explosion across PyO3/WASM boundaries.

### Focused `macro_rules!` for repetitive dispatch (sparingly)
When 3+ arms share identical structure (e.g., dispatching a metric enum to generic kernels, implementing arithmetic/bound ops, or binding identical PyO3/WASM methods across tree types), a small local `macro_rules!` removes copy-paste drift.
- **Trap:** clever recursive macros that obscure control flow or break `rust-analyzer` navigation trade comprehension for lines. If a generic function or trait method works, prefer it over a macro.

### Idiomatic iterators, slices, and `Option`/`Result` combinators
Replace manual index loops, temporary `Vec` accumulation, and nested `match`/`if let` pyramids with:
- Slice idioms: `.chunks_exact()`, `.windows()`, `.split_at_mut()`, `.partition_in_place` / `select_nth_unstable_by`.
- Error/option chaining: `?`, `.map()`, `.and_then()`, `.unwrap_or_else()`, `std::mem::take` / `replace`.
- **Performance caveat:** inspect hot inner loops before rewriting into iterator chains; verify with benchmarks that bounds checks and auto-vectorization did not regress.

### Delegate hand-rolled primitives to mature crates (with WASM awareness)
Replace custom infrastructure with focused, well-maintained crates when genuinely better (`ndarray` views, optional `rayon` behind a `parallel` feature gate, standard collections/sorting).
- **WASM / wheel constraint:** gate OS-threaded crates (`rayon`) behind `default = []` / `parallel = ["dep:rayon"]` so `wasm32-unknown-unknown` builds cleanly with zero size bloat. Never add a heavy dependency merely to dodge the SLOC counter.

## Structural levers — PyO3 & WASM FFI seams

### Keep FFI crates strictly thin
`crates/*-py` and `crates/*-wasm` should contain **only** type extraction, GIL release (`py.detach(...)`), error mapping, and result conversion — zero algorithmic logic. If an algorithm or fallback exists in both Rust and Python/WASM, delete the duplicate copy and route through the core crate.

### Factor shared NumPy / JS buffer conversion helpers
PyO3 and `wasm-bindgen` bindings commonly repeat the same 15–30 lines per function: extracting `PyReadonlyArray2<f64>`, checking dimensionality/contiguity, coercing integer/`float32` inputs, handling empty arrays, and packing `(indptr, indices, data)` CSR tuples or `(edges, weights)`.
- Centralize array-view extraction and output packing into one internal helper module (`convert.rs`) used by every `#[pyclass]` and `#[pyfunction]`.

### Normalize once at one side of the seam
Avoid checking `k > 0`, casting dtypes, validating shapes, and resolving defaults identically in both Python and Rust. Pick one canonical validation seam (e.g., `ensure(...)` + dtype/contiguity normalization in Python, with minimal safety assertions in Rust, or vice versa) and keep the other side lean.

## Structural levers — Python & NumPy

### Vectorized NumPy / SciPy over Python loops
Explicit Python `for`-loops over points, edges, or bins are both verbose and slow. Replace them with:
- Broadcasting, boolean masks, fancy indexing, `np.bincount`, `np.add.at`, `np.searchsorted`, `np.diff`, `np.argsort`, `np.argpartition`.
- Canonical sparse/graph/solver primitives (`scipy.sparse.csr_array`, `scipy.sparse.csgraph.connected_components`, `scipy.optimize.linprog`) when available in dependencies.
- **Caveat:** watch peak memory on $O(n^2)$ broadcasts (`X[:, None] - Y[None, :]`); never replace a linear-memory Rust or chunked algorithm with an $O(n^2)$ NumPy broadcast just to save lines.

### Canonical arrays & frozen dataclasses over wrapper classes
Return flat NumPy arrays, CSR tuples `(indptr, indices, data)`, or small `@dataclass(frozen=True)` records rather than hand-rolled container classes wrapping sequences/views with boilerplate `__len__`/`__iter__`/`__getitem__` forwarding.

### Centralized validation (`ensure`), named array aliases, & dispatch tables
- Replace repeated multi-line `if not cond: raise ValueError(...)` blocks with one `ensure(cond, msg, exc=ValueError)` helper.
- Define core `NDArray[...]` `TypeAlias`es once in `types.py` so function signatures stay single-line and readable.
- Replace long string-to-class/metric `if/elif` chains with a typed lookup `dict` or `Enum`.
- Prefer one clean union signature with runtime normalization over repetitive `@typing.overload` stacks when static type checks (`pyrefly`/`pyright`) accept it cleanly.

### Shared oracle helpers & loop-driven tests
In `tests/`, replace copy-pasted test functions with standard Python `for` loops over `itertools.product` and shared brute-force oracle / invariant-checker functions.

## Dead-weight finds (Rust / Python / NumPy-specific)

- **Over-broad `pub` hiding dead code in Rust crates:** `rustc` does *not* emit `dead_code` warnings for `pub` items in library crates. Audit with `-W unreachable-pub` and tighten internal items to `pub(crate)` or private so `rustc`/`clippy` immediately exposes genuinely unused functions, structs, and fields.
- **Unexercised feature-gated or target-gated code:** Code behind `#[cfg(feature = "...")]` or `#[cfg(target_arch = "wasm32")]` rots silently if only default features are checked. Always audit across default, `--features parallel`, and `wasm32-unknown-unknown`.
- **Shadowed / stale Python implementations & `.pyi` stubs:** Pure-Python fallbacks left behind after porting to Rust, or `_core.pyi` stubs declaring removed PyO3 methods/parameters.
- **Dev scripts, benchmarks, and plotting harnesses inside `src/`:** Relocate profiling, verification drivers, and figure scripts to `benchmarks/`, `tests/`, or `docs/` so `src/` holds shipping code only.
- **Unused dependencies:** Stale crates in `Cargo.toml` or unused Python packages in `pyproject.toml` (`cargo-machete`, `cargo-udeps`).

## The irreducible floor (don't over- or under-estimate it)

Separate counted paths into three buckets before estimating savings:
- **True floor (exclude or isolate):** lockfiles (`Cargo.lock`, `uv.lock`), generated `wasm-bindgen` JS/`.d.ts` glue, compiled `.wasm`/`.so` artifacts, build dirs (`target/`, `dist/`, `site/`).
- **Partial floor (reducible with discipline):** PyO3/WASM binding crates and `_core.pyi` type stubs have an irreducible per-exported-symbol floor, *but* duplicated conversion boilerplate, unused exports, and copy-pasted wrappers inside them are genuinely reducible.
- **Protected floor (never cut):** comments, mathematical derivations, citations, docstrings, type annotations, and invariant/oracle tests. Cutting these is gaming — measure **code-only / LLoC** (excluding comments and docstrings) so they never distort the metric.

## Formatter gotchas (`rustfmt` & `ruff format`)

- Both `rustfmt` and `ruff format` enforce fixed line widths (commonly 100 columns) and automatically wrap chained expressions, nested constructors, and multi-argument signatures.
- Pin `rustfmt` and `ruff` configuration upfront and run format checks (`cargo fmt --all -- --check`, `ruff format --check .`, or `just lint` / `just rust-lint`) before every measurement so deltas are format-normalized.
- Widening `line-length`, inserting `#[rustfmt::skip]` / `# fmt: off`, or cramping ternary/comprehension one-liners to shave physical lines is **gaming** (SKILL §2) and usually fails cognitive-complexity gates anyway.

## Tooling

### Rust
- **`cargo clippy --workspace --all-targets -- -D warnings`** — primary semantic lint + dead-code check; also run with feature matrices (`--features parallel`) and `cargo check --target wasm32-unknown-unknown`.
- **`-W unreachable-pub`** (via `RUSTFLAGS` or crate lints) — finds `pub` items that are only reachable inside the crate, unlocking `dead_code` analysis when tightened to `pub(crate)`.
- **`cargo-machete` / `cargo-udeps`** — detects unused dependencies in `Cargo.toml`.
- **`cargo-bloat` / `twiggy`** — identifies monomorphization and WASM binary-size hotspots (often correlates with code duplication).
- **`rust-analyzer`** — workspace-wide references, incoming calls, and trait-impl navigation.

### Python / NumPy
- **`ruff check`** — fast lints including unused imports (`F401`), unused variables (`F841`), bugbear (`B`), pyupgrade (`UP`), and simplifications (`SIM`).
- **`pyrefly check`** (or `pyright`/`mypy`) — type checking and `_core.pyi` stub consistency.
- **`vulture`** — semantic-ish AST dead-code scanner for Python (`vulture src --min-confidence 80`). Cross-check `__all__`, dunder methods, PyO3/protocol hooks, and dynamic `getattr` before deleting.
- **`lint-imports` (`import-linter`)** — enforces acyclic layered architecture across modules.
- **`complexipy` / `radon cc`** — finds cognitive and cyclomatic complexity hotspots (best candidates for genuine structural simplification).
- **`radon raw`** — splits Python files into LOC, LLoC, SLOC, comments, multi-line docstrings, and blank lines (`just size`).

### Cross-language SLOC & duplication
- **`tokei` / `scc`** — fast, accurate language-aware counts separating **Code**, **Comments**, and **Blanks** across `.rs`, `.py`, and `.pyi`.
- **`just` recipes** — when a `justfile` is present, run all gates through its recipes (`just check`, `just rust-check`, `just lint`, `just types`, `just imports`, `just complexity`, `just size`, `just test`, `just coverage`, `just develop`).

## End-to-end verification & adversarial exercising (essential)

Unit tests alone miss PyO3 GIL/lifetime issues, NumPy memory-layout bugs, WASM breakage, and performance regressions. At every milestone:
1. **Rebuild & run the full multi-layer gate:** `just develop` (or `maturin develop --release`) so Python tests actually execute the *recompiled* Rust extension, then run `just check` (fmt, clippy across default + `--features parallel`, Rust unit tests, `wasm32-unknown-unknown` check, ruff, pyrefly, import-linter, complexipy, pytest).
2. **Adversarially exercise NumPy & boundary inputs:**
   - Degenerate sizes: $n = 0$ (empty), $n = 1$ (singleton), $n < k$, $d = 1$, high-$d$.
   - Degenerate geometry: duplicate/coincident points ($d = 0$), collinear points, negative coordinates, $r = 0$, $r = \infty$.
   - Memory layouts & dtypes: non-contiguous views (`X[::2]`), Fortran-ordered arrays (`np.asfortranarray(X)`), read-only arrays (`X.setflags(write=False)`), `int32`/`int64`/`float32`/`float64`, and NaN/Inf rejection.
3. **Verify mathematical oracles & invariants:** confirm exact agreement with $O(n^2)$ brute-force oracles, structural tree invariants, and non-trivial pruning counts (zero false prunes).
4. **Benchmark sanity check:** run pure-Rust microbenchmarks (`just rust-bench` / `cargo bench`) and Python end-to-end benchmarks (`just bench`) on representative sizes to confirm SLOC cuts did not introduce extra clones, allocations, or throughput regressions.
5. **Packaging & WASM smoke check (major milestones):** verify wheel import outside `src/` (`just test-wheel`) and WASM bundle build (`just wasm-build`) when applicable.
