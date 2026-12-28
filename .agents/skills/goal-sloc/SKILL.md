---
name: goal-sloc
description: Playbook for using lines-of-code (SLOC) as a north-star metric to genuinely simplify and improve an engineering solution — without gaming the number. Use when asked to "cut SLOC", "reduce/simplify the codebase", remove bloat/complexity/tech-debt, delete dead code or duplication, or hit a line-count target. Covers preflight (baseline + feedback loops + tooling), an honest reduction order, a self-audit against gaming, stop conditions, and a Rust / Python / NumPy reference.
---
# goal-sloc — SLOC as a north-star, honestly

**SLOC is a proxy, not the goal.** The goal is a *simpler, better-engineered, still-correct* system. SLOC is useful because it forces you to find dead weight and accidental complexity and to make real decisions. It is dangerous because it is trivially gameable, and because the cheapest ways to move it (deleting comments, packing/formatting lines, extracting helpers) often do **not** improve the system. Every line you remove is a claim you must defend: *"the system is now better-or-equal, and still works."*

Two non-negotiables: **ingenuity** (find the real structural wins) and **honesty** (never optimize the proxy at the system's expense; surface hard truths instead of hiding them).

### Self-audit (the load-bearing rule)
The dominant failure mode: *left alone, you will optimize the metric the cheap way and call it progress.* Defend against your own instinct:
- Every few milestones, **classify your reductions: % from structural work** (dead/placeholder removal, relocation, de-duplication, trait/vectorization consolidation, re-architecture) **vs. % from cheap levers** (formatting, whitespace, cosmetic micro-golfing, helper shuffling).
- **If cheap levers dominate, you are gaming yourself — stop and find structural work**, or report that the structural well is dry (which is itself the honest finding).
- Put this split in your milestone reports to the human; don't make them discover it.

---

## 0. Preflight — DO THIS BEFORE CUTTING ANYTHING
Skipping preflight is the #1 cause of broken, untrustworthy "simplification." Work the copy-paste **`references/preflight-checklist.md`**; don't start cutting until each item is answered.

**0a — Pin the target & understand the metric.**
- Confirm the *current* target: what number, **measured by exactly what tool/command**, and **has the bar moved?** SLOC goals are often social/moving, not in config — re-confirm whenever the human raises it; don't trust a stale goal artifact.
- Read the measuring tool. Which paths/files does it count (tracked-only? Rust `core`/`py`/`wasm` crates? Python `src/`? `.pyi` stubs? generated/lockfiles? tests?)? If *you* must define the metric, default to **code-only lines (non-blank, non-comment, non-docstring — e.g., `tokei`/`scc` Code or `radon raw` LLoC/SLOC)** so comments and docstrings are never incentivized for deletion, and state the exact scope so results are comparable.
- Record the baseline total + per-area breakdown (e.g., Rust core vs. PyO3/WASM FFI glue vs. Python surface vs. tests).

**0b — Establish feedback loops (the critical precondition).** You cannot safely reduce code you cannot verify. Rank your safety nets and **build the missing ones first**:
1. **Tests** green at baseline across all layers (Rust unit tests with default & optional features like `--features parallel`, Python/NumPy oracle & invariant tests), with real coverage on what you'll touch. **Sparse tests = the dominant risk** — augment coverage there first, or proceed with extreme caution + heavy runtime checks.
2. **Static analysis / type check / lint** clean (`cargo fmt --check`, `cargo clippy -- -D warnings`, `wasm32` target check, `ruff`, `pyrefly`/type checker, `import-linter`, `complexipy` — run via `just` recipes when a `justfile` exists). *No analyzer? The minimum bar is a parse/compile check + tests.* Re-run after every change.
3. **Build and EXERCISE the real system end-to-end** — rebuild native extensions (`maturin develop --release` / `just develop`) so Python executes the *recompiled* Rust code, run end-to-end Python/NumPy workloads, oracle checks, adversarial array inputs (empty, singleton, non-contiguous/Fortran views, mixed dtypes), WASM builds, and benchmark scripts. **The most common, most dangerous gap is testing stale wheels or unit contracts without exercising the real FFI/runtime path** — verify it end-to-end and *actually run it during the work*.

**0c — Guard rollback.** Work on a branch (never main). Keep changes in small, verified milestones (and commit per verified milestone when committing is permitted) so any change is cheaply revertible — aggressive deletion/rewrite is exactly when you need it.

**0d — Map the code with real tools (not grep).** Get a **dead-code/unused-export report** and a **dependency graph + complexity hotspots** from *semantic* tools (`rustc`/`clippy` with `pub(crate)` + `-W unreachable-pub`, `rust-analyzer`, `ruff`, `vulture`, `import-linter`, `complexipy`/`radon`). **grep is not code intelligence** — it misses relative imports, re-exports (`pub use`, `__all__`), trait impls, `#[pyfunction]`/`#[pymethods]`/`#[wasm_bindgen]` FFI exports, `#[cfg(...)]` targets, and dynamic `getattr` → false "dead code." Use grep only to *confirm* a tool's hit. Tooling fallback ladder when nothing is installed and you can't install: language server → a minimal AST/script (**`references/minimal-tools.md`** has paste-ready snippets) → grep-to-confirm-only.

**0e — Categorize & compute the floor.** Split counted code into **shipping** (Rust core, FFI glue, Python API), **test/benchmark/dev scaffolding**, and **generated/lockfile/vendored** (the "floor"). Compute the irreducible floor (lockfiles, generated `wasm-bindgen` glue, required FFI/stub signatures, protected comments/docstrings) and do the arithmetic: is the target even reachable above `floor + genuine feature minimum`? If not, say so now — the remaining gap is a *product/scope* decision, not engineering.

---

## 1. The honest reduction order
Legitimacy/value order — **but risk rises as you go down**: items 1–2 are safe; 6–8 are high-risk and require strong feedback loops (§0b). Verify after each (§4).

1. **Delete dead code** — files/exports/functions with *no* references (semantic-tool-verified, not grep). Pure win.
2. **Remove placeholder / no-op subsystems** — fully plumbed features that do nothing (a toggle hardcoded "unavailable", a method that's a logged no-op). Dead weight as features. Pure win.
3. **Relocate misplaced code to its correct home** — test/benchmark/dev/plotting scaffolding in shipping source (`src/` or `crates/`) → `tests/`, `benchmarks/`, or `tools/`. A real structure fix the (unchanged) counter rewards. (Moving a file ≠ editing the counter — §2.)
4. **De-duplicate genuine duplication** — repeated blocks → one parameterized helper, shared FFI conversion helper, generic trait impl, or data-driven dispatch table; N near-identical files → one.
5. **Idiomatic simplification & vectorization** — replace verbose imperative boilerplate with idiomatic Rust iterators/combinators/enums or vectorized NumPy/SciPy operations (while **never** deleting or truncating existing comments, mathematical derivations, or docstrings). Beware micro-golfing: if readability or performance drops, revert.
6. **Tests-as-spec clean-room rewrites** — rewrite the biggest files from scratch against their tests, discarding accumulated cruft. **Only safe when the tests are a faithful behavioral spec** — otherwise you rewrite bugs into features. (A modest density gain is typical on already-trimmed code; not a target.)
7. **Architectural simplification** — collapse redundant layers, kill antipatterns, deepen modules. **Mostly SLOC-neutral-to-positive — do it for *quality*, not the number.** Beware the traps in §5.
8. **Delegate to libraries** — replacing hand-rolled code with a mature dependency removes it from your counted tree *and* is usually better — but only when the lib is genuinely the better choice, never as a counter-dodge, and weigh the dep cost.

When 1–8 are exhausted and you're still above target, the only lever left is **feature/scope/platform cuts** — a product decision. **Escalate to the human with the floor math; never silently delete features.**

---

## 2. Gaming vs. honesty (read twice)
The line: did **the system actually get simpler/better**, or did you just move the number?

| Move | Verdict | Why |
|---|---|---|
| Edit the measuring tool to exclude paths | ❌ Gaming | Changing the ruler, not the thing. |
| Widen `rustfmt`/`ruff` line-length / pack lines / add `fmt: off` | ❌ Gaming | Cosmetic; no real change; harms readability. |
| Delete comments, math derivations, or docstrings to win | ❌ Gaming | Destroys documentation/invariants; measure code-only / LLoC instead. |
| Delete real features/tests to win | ❌ Gaming (unless dead/placeholder) | Scope cut disguised as cleanup — escalate. |
| Move test/benchmark/dev code out of shipping source | ✅ Legit | Correct structure; counter follows reality. |
| Remove dead/placeholder/duplicate code | ✅ Legit | Genuinely less system. |
| Replace imperative loops with idiomatic Rust/NumPy | ✅ Legit (if readable & fast) | Simpler, clearer, and often faster — verify benchmarks. |
| Delegate hand-rolled code to a real crate/lib | ✅ Legit (if better engineering) | Less owned code + better (weigh compile/WASM cost). |

**Measurement hazard:** auto-formatters can silently *re-inflate* the very lines you trimmed, making "wins" illusory. Pin one formatting decision; **measure format-normalized deltas** (reformat a copy consistently and diff) to separate real reduction from formatting noise. Don't let sub-agents reformat ad hoc.

**Honesty obligations:** report the floor truthfully; when the target conflicts with constraints (keep all features / platforms / no gaming), surface it with data and let the human choose; never claim "it works" you haven't run; report what you skipped and why; report the structural-vs-cheap split (self-audit).

---

## 3. Stop conditions & escalation
- **Diminishing returns:** when consecutive milestones yield little with rising risk, OR every remaining lever is SLOC-neutral architecture — **stop and report; don't manufacture churn.** (Beware refactor→regret→revert loops.)
- **Scope-creep guard:** don't start a re-architecture you can't *finish and verify* this session. A half-collapsed layer / half-migrated pattern is worse than none.
- **Floor reached:** when only feature/scope/platform cuts remain, escalate the tradeoff to the human with numbers — that's their call.

## 4. Verification cadence
Defined once, in **`references/preflight-checklist.md` → "During-work loop."** In short: static-analysis-or-compile + relevant tests after **every** change; at **milestones** rebuild native extensions (`just develop`), run the full Rust + Python + WASM suite (`just check`), **adversarially exercise** degenerate/strided/mixed-dtype NumPy inputs and oracle checks, and run benchmark sanity checks; then re-measure and checkpoint.

## 5. Traps & risks
| Risk | Mitigation |
|---|---|
| No/weak tests → refactoring blind | Augment coverage on touched areas first; lean on runtime exercising. |
| No runtime feedback loop | Build/secure end-to-end exercising *before* cutting; actually run it. |
| grep-as-analysis → false dead code | Semantic tool; grep only to confirm. |
| Formatter inflation | Pin one format; measure format-normalized deltas. |
| "Deep module / refactor ≠ fewer lines" | Cohesion work adds scaffolding; do it for design, don't sell it as a SLOC win. |
| **God-object trap** | Collapsing a redundant layer can *over-concentrate* responsibilities into the receiver — you recreate the smell you removed. Extract cohesive collaborators after collapsing. |
| Parallel agents stomp the tree | Run risky/overlapping edits **sequentially**; parallel only on disjoint files; verify globally after. |
| **Treating FFI glue (`PyO3`/`wasm-bindgen`) or `.pyi` stubs as untouchable OR free** | Per-symbol FFI signatures are a real floor, but duplicated conversion glue and copy-pasted per-type wrappers are reducible like any code. Know which is which. |
| **Performance / allocation regression** | Shorter Rust/NumPy code that introduces `.to_vec()`/`.copy()`, `Box<dyn Trait>` in hot loops, or $O(n^2)$ broadcasts trades speed/memory for lines. Run benchmarks at milestones. |
| Diminishing returns mistaken for failure | Recognize when only scope cuts remain; escalate (§3). |

## 6. References
- **`references/preflight-checklist.md`** — copy-paste preflight + the canonical during-work loop.
- **`references/minimal-tools.md`** — code-only SLOC-counting convention + paste-ready Rust/Python dead-code and orphan-module scripts when semantic tooling isn't installed.
- **`references/rust-python-numpy-sloc-reference.md`** — Rust / PyO3 / WASM / Python / NumPy specifics (trait generics, sum types, `pub(crate)` dead-code unlocking, thin FFI seams, vectorized NumPy, `rustfmt`/`ruff` gotchas, `clippy`/`vulture`/`radon`/`tokei`, adversarial NumPy + benchmark verification).
