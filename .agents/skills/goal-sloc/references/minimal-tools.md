# Minimal tools — when nothing is installed

Use real semantic tools if you can (`cargo clippy`, `rust-analyzer`, `cargo-machete`, `ruff`, `vulture`, `pyrefly`, `import-linter`, `complexipy`, `radon`, `tokei`/`scc`). When you can't install anything, here are paste-ready fallbacks. **Always cross-check any "dead code" hit before deleting — entrypoints (`main`, CLI commands, test functions, `#[pyfunction]`/`#[pymethods]`/`#[wasm_bindgen]` FFI exports, trait impls, `#[cfg(...)]` targets, `__all__`, dunders, dynamic `getattr`) look orphan but aren't.**

## SLOC counting convention
Default to **code-only lines (non-blank, non-comment, non-docstring)** so comments, mathematical derivations, and docstrings are never incentivized for deletion. State your exact file scope (e.g., `crates/*/src`, `src/`) so before/after numbers are comparable, and **measure both sides format-normalized** (`cargo fmt` + `ruff format` — see SKILL §2).

Preferred tools (if installed):
```bash
# Language-aware Code / Comments / Blanks split across Rust + Python:
tokei crates src -t=Rust,Python
# or:
scc crates src --include-ext rs,py,pyi
# Python logical lines of code (LLoC) & SLOC via radon (or `just size`):
radon raw src --summary
```

Portable zero-dep fallbacks:
```bash
# Raw tracked lines per top-level area (respects git; excludes target/build via .gitignore):
for d in crates/* src tests; do
  [ -d "$d" ] || continue
  n=$(git ls-files "$d" | xargs wc -l 2>/dev/null | tail -1 | awk '{print $1}')
  printf '%8s  %s\n' "${n:-0}" "$d"
done
```

Accurate Python code-only line counter (stdlib `tokenize` — excludes blank lines, `#` comments, and standalone docstrings):
```python
import io, pathlib, tokenize


def py_code_lines(path: pathlib.Path) -> int:
    src = path.read_text()
    lines: set[int] = set()
    prev_type = tokenize.INDENT
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in {
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
            tokenize.ENDMARKER,
        }:
            if tok.type in {tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE}:
                prev_type = tok.type
            continue
        # Skip standalone string literals (module/class/function docstrings)
        is_docstring = tok.type == tokenize.STRING and prev_type in {
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.NEWLINE,
        }
        if not is_docstring:
            lines.update(range(tok.start[0], tok.end[0] + 1))
        prev_type = tok.type
    return len(lines)


for p in sorted(pathlib.Path("src").rglob("*.py")):
    print(f"{py_code_lines(p):6d}  {p}")
```

Approximate Rust code-only line counter (skips blank lines, `//`/`///`/`//!` lines, and `/* ... */` blocks):
```python
import pathlib, re

BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def rs_code_lines(path: pathlib.Path) -> int:
    text = BLOCK_COMMENT.sub("", path.read_text())
    return sum(1 for line in text.splitlines() if (s := line.strip()) and not s.startswith("//"))


for p in sorted(pathlib.Path("crates").rglob("*.rs")):
    print(f"{rs_code_lines(p):6d}  {p}")
```

## Python — orphan modules & unused symbols (stdlib `ast`)
```python
import ast, collections, pathlib

root = pathlib.Path("src")
files = sorted(root.rglob("*.py"))
defs: dict[pathlib.Path, set[str]] = collections.defaultdict(set)
used: set[str] = set()

for f in files:
    tree = ast.parse(f.read_text())
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not (n.name.startswith("__") and n.name.endswith("__")):
                defs[f].add(n.name)
        if isinstance(n, ast.Name):
            used.add(n.id)
        if isinstance(n, ast.Attribute):
            used.add(n.attr)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                used.add(a.name.split(".")[0])
                if a.asname:
                    used.add(a.asname)
        # Preserve names exported via __all__ = [...]
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets
        ):
            for elt in ast.walk(n.value):
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    used.add(elt.value)

ENTRY = {"main"}  # add CLI/entry/callback names
for f, names in defs.items():
    dead = {n for n in names if n not in used and n not in ENTRY}
    if dead:
        print(f, sorted(dead))

mods = {f.stem for f in files}
imported: set[str] = set()
for f in files:
    for n in ast.walk(ast.parse(f.read_text())):
        if isinstance(n, ast.ImportFrom) and n.module:
            imported.add(n.module.split(".")[-1])
        if isinstance(n, ast.Import):
            for a in n.names:
                imported.add(a.name.split(".")[-1])
print("orphan modules:", sorted(mods - imported - {"__init__", "__main__"}))
```
Heuristic only — confirm each hit (public package exports, dynamic `getattr`, IPython display hooks, tests).

## Rust — semantic dead-code & over-exposed `pub` scan
`rustc` and `clippy` already provide exact semantic dead-code analysis for non-`pub` items; the main blind spot in library crates is over-broad `pub`:
```bash
# Find pub items that aren't actually reachable from outside the crate:
RUSTFLAGS="-W unreachable-pub" cargo check --workspace --all-targets
# Full semantic lint across features and WASM:
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p spatial_trees-core -p spatial_trees-py --features parallel --all-targets -- -D warnings
cargo check -p spatial_trees-core -p spatial_trees-wasm --target wasm32-unknown-unknown
```
Tighten reported `unreachable-pub` items to `pub(crate)` (or private), then re-run `cargo clippy` so `dead_code` fires on genuinely unused code. Check `cargo-machete` / `cargo-udeps` for unused crates, and always cross-check `#[pyfunction]`, `#[pymethods]`, `#[wasm_bindgen]`, and `#[cfg(...)]` attributes before deleting. See `rust-python-numpy-sloc-reference.md`.

## General
Architecture and call-graph tools (`rust-analyzer`, `import-linter`, `complexipy`, GitNexus) are great for fan-in/out, layering violations, and complexity hotspots — but treat automated **call-graph "uncalled" lists as candidates, not truth** (they miss FFI exports, macro-generated calls, trait dispatch, and dynamic Python attribute access). Always cross-check with semantic compiler/linter tools before deleting.
