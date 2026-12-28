set shell := ["sh", "-euc"]
set windows-shell := ["bash", "-euc"]
set positional-arguments
set ignore-comments

proj_dir := env("UV_PROJECT", justfile_dir())
venv := env("UV_PROJECT_ENVIRONMENT", proj_dir / ".venv")
venv_bin := if os_family() == "windows" { venv / "Scripts" } else { venv / "bin" }
path_sep := if os_family() == "windows" { ";" } else { ":" }
export VIRTUAL_ENV := venv
export UV_TOOL_DIR := env("UV_TOOL_DIR", if os_family() == "windows" { env("TEMP", ".") / "uv-tools" } else { "/tmp/uv-tools" })
export PYTHONPATH := proj_dir / "src" + path_sep + proj_dir
export PATH := venv_bin + path_sep + env("PATH")

src := "src"

# Run every quality gate (Rust + Python).
[default]
check: rust-check lint types imports complexity test

# List project commands.
help:
    @just --list

## 4-tier uv tool execution cascade (.venv -> PATH -> offline cache -> remote cache)
[no-exit-message]
probe tool *args:
    @if command -v "$1" >/dev/null 2>&1; then \
        "$@"; \
    elif uv tool run --offline "$1" --version >/dev/null 2>&1; then \
        uv tool run --offline "$@"; \
    else \
        uv tool run "$@"; \
    fi

# Install the package and all development/documentation tools.
setup:
    uv sync --all-groups

# Install runtime and test dependencies without dev/docs tooling (for CI test matrix).
setup-test:
    uv sync --no-dev --group test --no-install-project

# Compile and install the Rust PyO3 extension in-place for development.
develop *args:
    just probe maturin develop --release "$@"

# Run Rust formatting and Clippy lints.
rust-lint:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo clippy -p spatial_trees-core -p spatial_trees-py --features parallel --all-targets -- -D warnings

# Run pure-Rust unit tests for the independent core crate.
rust-test *args:
    cargo test -p spatial_trees-core "$@"
    cargo test -p spatial_trees-core --features parallel "$@"

# Run pure-Rust divan microbenchmarks for the core crate.
rust-bench *args:
    cargo bench -p spatial_trees-core -- "$@"

# Launch all Python benchmarks in parallel and report all results (or pass a specific script/filter).
bench *args:
    @if python -c "import scipy, memray" >/dev/null 2>&1; then \
        python benchmarks/run_all.py "$@"; \
    else \
        uv run --no-project --with-editable . --with scipy --with memray python benchmarks/run_all.py "$@"; \
    fi

# Run the fast (<60s) peak-memory, query, and overall performance baseline across all algorithms.
baseline *args:
    @if python -c "import memray" >/dev/null 2>&1; then \
        python benchmarks/bench_baseline.py "$@"; \
    else \
        uv run --no-project --with-editable . --with memray python benchmarks/bench_baseline.py "$@"; \
    fi

# Run the fast (<60s) baseline suite and save/overwrite benchmarks/results/baseline.json.
baseline-save *args:
    just baseline --save "$@"

# Compare current performance & peak memory against baseline JSON (or diff two JSONs: `just baseline-compare old.json new.json`).
baseline-compare *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ "$#" -eq 0 ]; then
        just baseline --compare benchmarks/results/baseline.json
    elif [[ "$1" == -* ]]; then
        just baseline --compare benchmarks/results/baseline.json "$@"
    elif [ "$#" -ge 2 ] && [ -f "$1" ] && [ -f "$2" ]; then
        old="$1"
        new="$2"
        shift 2
        just baseline --compare "$old" --from-json "$new" "$@"
    else
        target="$1"
        shift
        just baseline --compare "$target" "$@"
    fi

# Regenerate verified docs benchmark JSON snapshots in benchmarks/results/ (suite: all|proximity|mst|kernels|ordered|apps|ecosystem).
bench-data suite="all" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    suite="$1"
    shift
    unset VIRTUAL_ENV
    export PYTHONPATH=""
    uv_base=(
        uv run --no-project
        --config-settings-package 'spatial-trees:build-args=--features=parallel'
        --with .
    )
    run_proximity() {
        local refresh=("$1")
        shift
        "${uv_base[@]}" "${refresh[@]}" \
            --with scipy --with pykdtree --with scikit-learn \
            --with pykeops --with pynndescent --with memray \
            python benchmarks/bench_proximity.py ${1+"$@"}
    }
    run_other() {
        local only="$1"
        local refresh_flag="$2"
        shift 2
        local deps=()
        case "$only" in
            all)     deps=(--with scipy --with pykeops --with intervaltree --with sortedcontainers --with fast-hdbscan) ;;
            mst)     deps=(--with fast-hdbscan) ;;
            kernels) deps=(--with pykeops) ;;
            ordered) deps=(--with intervaltree --with sortedcontainers) ;;
        esac
        local refresh=()
        if [ -n "$refresh_flag" ]; then
            refresh=(--reinstall-package spatial-trees)
        fi
        "${uv_base[@]}" ${refresh[@]+"${refresh[@]}"} "${deps[@]}" \
            python benchmarks/bench_other_suites.py --only "$only" ${1+"$@"}
    }
    run_apps() {
        local refresh_flag="$1"
        shift
        local refresh=()
        if [ -n "$refresh_flag" ]; then
            refresh=(--reinstall-package spatial-trees)
        fi
        "${uv_base[@]}" ${refresh[@]+"${refresh[@]}"} \
            --with scipy --with scikit-learn --with networkx \
            python benchmarks/bench_applications.py ${1+"$@"}
    }
    case "$suite" in
        all)
            run_proximity "--reinstall-package=spatial-trees"
            run_other all ""
            run_apps ""
            ;;
        proximity)
            run_proximity "--reinstall-package=spatial-trees" ${1+"$@"}
            ;;
        mst|kernels|ordered)
            run_other "$suite" "refresh" ${1+"$@"}
            ;;
        other)
            run_other all "refresh" ${1+"$@"}
            ;;
        apps)
            run_apps "refresh" ${1+"$@"}
            ;;
        ecosystem)
            "${uv_base[@]}" --reinstall-package spatial-trees \
                --with scipy --with pykdtree --with scikit-learn --with pykeops \
                --with intervaltree --with sortedcontainers --with fast-hdbscan \
                python benchmarks/bench_ecosystem.py ${1+"$@"}
            ;;
        *)
            echo "Error: suite must be one of all, proximity, mst, kernels, ordered, other, apps, ecosystem (got '${suite}')" >&2
            exit 1
            ;;
    esac

# Rebuild Zensical benchmark tables and SVG figures from existing benchmarks/results/*.json snapshots.
bench-tables:
    rm -rf .cache/[0-9]*
    just docs

# Regenerate benchmark JSON snapshots and rebuild Zensical docs pages, tables, and figures (suite: all|proximity|mst|kernels|ordered).
bench-docs suite="all" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    suite="$1"
    shift
    just bench-data "$suite" ${1+"$@"}
    just bench-tables

# Run all Rust checks (fmt, clippy, core unit tests, no-default-features, and per-submodule wasm32 checks).
rust-check: rust-lint rust-test
    cargo check -p spatial_trees-core --no-default-features --features compact-errors --target wasm32-unknown-unknown
    cargo check -p spatial_trees-wasm --target wasm32-unknown-unknown
    for f in segment-tree btree kdtree quadtree kernels metric-trees wspd mst; do cargo check -p spatial_trees-wasm --target wasm32-unknown-unknown --no-default-features --features "$f"; done

# Build a size-optimized WebAssembly bundle (optional feature set) and report raw/gzip/brotli sizes.
wasm-build out="docs/assets/wasm" features="full":
    #!/usr/bin/env bash
    set -euo pipefail
    cargo build -p spatial_trees-wasm --target wasm32-unknown-unknown --profile wasm-release --no-default-features --features "{{features}}"
    mkdir -p "{{out}}"
    wasm-bindgen target/wasm32-unknown-unknown/wasm-release/spatial_trees_wasm.wasm --target web --out-dir "{{out}}"
    if command -v wasm-opt >/dev/null 2>&1; then
        wasm-opt -Oz \
            --enable-bulk-memory \
            --enable-nontrapping-float-to-int \
            --enable-sign-ext \
            --enable-mutable-globals \
            --enable-reference-types \
            --enable-multivalue \
            --strip-debug --strip-producers --dce \
            -o "{{out}}/spatial_trees_wasm_bg.wasm" "{{out}}/spatial_trees_wasm_bg.wasm"
    fi
    python3 - "{{out}}" "{{features}}" <<'PY'
    import gzip, pathlib, shutil, subprocess, sys
    out, feats = pathlib.Path(sys.argv[1]), sys.argv[2]
    wasm = (out / "spatial_trees_wasm_bg.wasm").read_bytes()
    js = (out / "spatial_trees_wasm.js").read_bytes()
    w_gz = len(gzip.compress(wasm, 9))
    j_gz = len(gzip.compress(js, 9))
    br_info = ""
    if shutil.which("brotli"):
        w_br = len(subprocess.check_output(["brotli", "-q", "11", "-c", str(out / "spatial_trees_wasm_bg.wasm")]))
        j_br = len(subprocess.check_output(["brotli", "-q", "11", "-c", str(out / "spatial_trees_wasm.js")]))
        br_info = f" | {(w_br + j_br)/1024:.1f} KB brotli (wasm {w_br/1024:.1f} + js {j_br/1024:.1f})"
    print(f"[{feats}] raw={(len(wasm)+len(js))/1024:.1f} KB (wasm {len(wasm)/1024:.1f} + js {len(js)/1024:.1f}) | gzip={(w_gz+j_gz)/1024:.1f} KB (wasm {w_gz/1024:.1f} + js {j_gz/1024:.1f}){br_info}")
    PY

# Build all 8 cohesive tree-shakable WASM submodules plus the combined `all` bundle.
# mode="docs" enables `inspect` on playground visualization tabs; mode="npm" builds lean library submodules.
wasm-build-submodules out="docs/assets/wasm" mode="docs":
    #!/usr/bin/env bash
    set -euo pipefail
    out="{{out}}"
    mode="{{mode}}"
    if [ "$mode" = "docs" ]; then
        specs=(
            "segment-tree:segment-tree"
            "btree:btree"
            "kdtree:kdtree,inspect"
            "quadtree:quadtree,inspect"
            "kernels:kernels,inspect"
            "metric-trees:metric-trees,inspect"
            "wspd:wspd,inspect"
            "mst:mst"
            "all:full"
        )
    elif [ "$mode" = "npm" ]; then
        specs=(
            "segment-tree:segment-tree"
            "btree:btree"
            "kdtree:kdtree"
            "quadtree:quadtree"
            "kernels:kernels"
            "metric-trees:metric-trees"
            "wspd:wspd"
            "mst:mst"
            "all:full"
        )
    else
        echo "Error: mode must be 'docs' or 'npm' (got '${mode}')" >&2
        exit 1
    fi
    for spec in "${specs[@]}"; do
        name="${spec%%:*}"
        feats="${spec#*:}"
        just wasm-build "${out}/${name}" "${feats}"
    done
    # Also keep top-level spatial_trees_wasm.* in sync with `all` for docs backwards compatibility.
    if [ "$mode" = "docs" ]; then
        cp "${out}/all"/spatial_trees_wasm* "${out}/"
    fi
    just wasm-sizes "$out"

# Run zero-dependency Node ESM smoke tests across all 9 built WebAssembly submodules.
wasm-test dir="packages/spatial_trees/dist":
    node packages/spatial_trees/test/smoke.mjs "{{dir}}"

# Build npm WebAssembly submodules, enforce size budgets, and run Node ESM smoke tests.
wasm-check:
    just wasm-build-submodules packages/spatial_trees/dist npm
    just wasm-test packages/spatial_trees/dist

# Check and report raw, gzip, and brotli sizes for all built WASM submodules (pass dir="docs/assets/wasm", "packages/spatial_trees/dist", or "all").
wasm-sizes dir="docs/assets/wasm" max_sub_kb="75" max_all_kb="215":
    #!/usr/bin/env bash
    set -euo pipefail
    python3 - "{{dir}}" "{{max_sub_kb}}" "{{max_all_kb}}" <<'PY'
    import gzip, pathlib, shutil, subprocess, sys

    target = sys.argv[1]
    max_sub_kb = float(sys.argv[2])
    max_all_kb = float(sys.argv[3])
    dirs = (
        [pathlib.Path("docs/assets/wasm"), pathlib.Path("packages/spatial_trees/dist")]
        if target == "all"
        else [pathlib.Path(target)]
    )
    names = ["segment-tree", "btree", "kdtree", "quadtree", "kernels", "metric-trees", "wspd", "mst", "all"]
    has_br = shutil.which("brotli") is not None
    failures: list[str] = []

    for root in dirs:
        print(f"\nWASM bundle sizes: {root} (budget: submodule <= {max_sub_kb:.0f} KB gz, all <= {max_all_kb:.0f} KB gz)")
        hdr = f"{'Submodule':14s} | {'WASM raw':>9s} | {'WASM gz':>8s} | {'JS gz':>6s} | {'Total gz':>9s}"
        if has_br:
            hdr += f" | {'Total br':>9s}"
        hdr += " | Status"
        print(hdr)
        print("-" * len(hdr))
        for n in names:
            wp = root / n / "spatial_trees_wasm_bg.wasm"
            jp = root / n / "spatial_trees_wasm.js"
            if not wp.exists() or not jp.exists():
                failures.append(f"{root}/{n}: missing built artifacts")
                miss = f"{n:14s} | {'—':>9s} | {'—':>8s} | {'—':>6s} | {'—':>9s}"
                if has_br:
                    miss += f" | {'—':>9s}"
                print(miss + " | MISSING")
                continue
            wb, jb = wp.read_bytes(), jp.read_bytes()
            wgz, jgz = len(gzip.compress(wb, 9)), len(gzip.compress(jb, 9))
            tot_gz_kb = (wgz + jgz) / 1024.0
            limit = max_all_kb if n == "all" else max_sub_kb
            status = "OK" if tot_gz_kb <= limit else f"OVER (>{limit:.0f} KB)"
            if tot_gz_kb > limit:
                failures.append(f"{root}/{n}: {tot_gz_kb:.1f} KB gz > {limit:.0f} KB budget")
            row = f"{n:14s} | {len(wb)/1024:6.1f} KB | {wgz/1024:5.1f} KB | {jgz/1024:4.1f} KB | {tot_gz_kb:6.1f} KB"
            if has_br:
                wbr = len(subprocess.check_output(["brotli", "-q", "11", "-c", str(wp)]))
                jbr = len(subprocess.check_output(["brotli", "-q", "11", "-c", str(jp)]))
                row += f" | {(wbr+jbr)/1024:6.1f} KB"
            print(f"{row} | {status}")

    if failures:
        print("\nSize check failed:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        print("Rebuild with: just wasm-build-submodules <dir> <docs|npm>", file=sys.stderr)
        sys.exit(1)
    PY

# Lint and format check.
lint:
    just probe ruff check .
    just probe ruff format --check .

# Auto-format Rust and Python sources.
format:
    cargo fmt --all
    just probe ruff check --fix .
    just probe ruff format .

# Type-checking.
types:
    just probe pyrefly check

# Acyclic module dependency check (configured in pyproject.toml).
imports:
    @out=$(just probe lint-imports 2>&1) || { printf '%s\n' "$out" | tail -n +12; exit 1; }; \
    printf '%s\n' "$out" | tail -n +12

# Cognitive complexity check.
complexity:
    just probe complexipy {{src}} --sort desc --failed --cache-dir .cache/complexipy

# Raw line-count metrics.
size:
    @out=$(just probe radon raw {{src}} --summary 2>&1) || { printf '%s\n' "$out"; exit 1; }; \
    printf '%s\n' "$out" | tail -n 12

# Run pytest suite.
test *args:
    just probe pytest "$@"

# Run pytest with coverage report.
coverage:
    just probe coverage run -m pytest
    just probe coverage report --show-missing --skip-covered

# Build source and wheel distributions.
build *args:
    uv build "$@"

# Generate live version, crate, and WASM bundle-size badge snippets for Zensical docs.
docs-badges:
    @if [ ! -f docs/assets/wasm/segment-tree/spatial_trees_wasm_bg.wasm ]; then just wasm-build-submodules docs/assets/wasm docs; fi
    python3 docs/_gen_badges.py

# Build the docs site statically (auto-builds WASM submodules and refreshes badges).
docs: docs-badges
    just probe zensical build --clean

# Serve the docs with live reload (bound to all interfaces for devcontainer port forwarding).
serve: docs-badges
    just probe zensical serve --dev-addr 0.0.0.0:8000

## Release & distribution recipes

# Verify package versions match across pyproject.toml, Cargo.toml, and optional JS package.json.
version-check expected="":
    #!/usr/bin/env bash
    set -euo pipefail
    uv run --no-project python - "$1" <<'PY'
    import json, pathlib, sys, tomllib

    expected = sys.argv[1].removeprefix("v")
    versions = {
        "pyproject.toml": tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"],
        "Cargo.toml": tomllib.loads(pathlib.Path("Cargo.toml").read_text())["workspace"]["package"]["version"],
    }
    js_pkg = pathlib.Path("packages/spatial_trees/package.json")
    if js_pkg.exists():
        versions["packages/spatial_trees/package.json"] = json.loads(js_pkg.read_text())["version"]

    if len(set(versions.values())) != 1:
        sys.exit(f"Version mismatch across manifests: {versions}")
    py_ver = versions["pyproject.toml"]
    if expected and py_ver != expected:
        sys.exit(f"Expected version {expected!r}, but manifests declare {py_ver!r}")
    print(f"All package manifests match version {py_ver}")
    PY

# Validate built wheel and sdist metadata with twine.
dist-check dir="dist":
    #!/usr/bin/env bash
    set -euo pipefail
    shopt -s nullglob
    files=("$1"/*.whl "$1"/*.tar.gz)
    if [ "${#files[@]}" -eq 0 ]; then
        echo "Error: no .whl or .tar.gz distributions found in '$1'" >&2
        exit 1
    fi
    just probe twine check --strict "${files[@]}"

# Smoke-test a built wheel or sdist in an isolated environment (verifies installed package, not src/).
test-wheel artifact python="":
    #!/usr/bin/env bash
    set -euo pipefail
    unset VIRTUAL_ENV
    py_args=()
    if [ -n "${2:-}" ]; then
        py_args=(--python "$2")
    fi
    PYTHONPATH="" uv run --isolated --no-project ${py_args[@]+"${py_args[@]}"} --with "$1" --with pytest \
        python -c "import pathlib, spatial_trees, spatial_trees._core; p = pathlib.Path(spatial_trees.__file__).resolve(); src = pathlib.Path('src').resolve(); assert not p.is_relative_to(src), f'Loaded from source tree: {p}'; print(f'Verified artifact: { spatial_trees.__name__} { spatial_trees.__version__} ({p})')"
    PYTHONPATH="{{proj_dir}}" uv run --isolated --no-project ${py_args[@]+"${py_args[@]}"} --with "$1" --with pytest \
        pytest tests

# Bump version across all manifests, lockfiles, and badges (part: patch|minor|major|X.Y.Z; flags: --dry-run, --tag, --release).
bump part="patch" *flags:
    #!/usr/bin/env bash
    set -euo pipefail
    raw_part="{{part}}"
    raw_flags="{{flags}}"
    # Allow `just bump --dry-run` / `just bump --tag` / `just bump --release` without repeating `patch`.
    if [[ "$raw_part" == --* ]]; then
        raw_flags="${raw_part}${raw_flags:+ ${raw_flags}}"
        raw_part="patch"
    fi

    dry_run=0
    do_tag=0
    do_release=0
    for f in $raw_flags; do
        case "$f" in
            --dry-run) dry_run=1 ;;
            --tag) do_tag=1 ;;
            --release) do_tag=1; do_release=1 ;;
            *) echo "Error: unknown flag '${f}' (expected --dry-run, --tag, or --release)" >&2; exit 1 ;;
        esac
    done

    if [ "$do_tag" -eq 1 ] && [ "$dry_run" -eq 0 ] && [ -n "$(git status --porcelain)" ]; then
        echo "Error: working tree is not clean. Commit or stash changes before using --tag or --release." >&2
        exit 1
    fi

    just version-check

    new_ver=$(python3 - "$raw_part" "$dry_run" <<'PY'
    import json, pathlib, re, sys, tomllib

    spec = sys.argv[1].strip()
    dry_run = sys.argv[2] == "1"

    cur = tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"]
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", cur)
    if not m:
        sys.exit(f"Error: current version {cur!r} is not X.Y.Z SemVer")
    maj, min_, pat = map(int, m.groups())

    key = spec.lower()
    if key == "patch":
        nxt = f"{maj}.{min_}.{pat + 1}"
    elif key == "minor":
        nxt = f"{maj}.{min_ + 1}.0"
    elif key == "major":
        nxt = f"{maj + 1}.0.0"
    else:
        cand = spec.removeprefix("v")
        if not re.fullmatch(r"\d+\.\d+\.\d+", cand):
            sys.exit(f"Error: part must be patch, minor, major, or X.Y.Z (got {spec!r})")
        nxt = cand

    if nxt == cur:
        sys.exit(f"Error: new version {nxt} equals current version {cur}")

    esc = re.escape(cur)
    edits = [
        ("pyproject.toml", rf'(?m)^version = "{esc}"$', f'version = "{nxt}"', 1),
        ("Cargo.toml", rf'(?m)^version = "{esc}"$', f'version = "{nxt}"', 1),
        ("src/spatial_trees/__init__.py", rf'__version__ = "{esc}"', f'__version__ = "{nxt}"', 1),
        ("docs/javascripts/spatial-playground.js", rf'return "{esc}";', f'return "{nxt}";', 1),
        ("README.md", rf'-v{esc}-', f'-v{nxt}-', 0),
        (
            "Cargo.lock",
            rf'(name = "spatial_trees-(?:core|py|wasm)"\nversion = "){esc}(")',
            rf"\g<1>{nxt}\g<2>",
            0,
        ),
        (
            "uv.lock",
            rf'(name = "spatial-trees"\nversion = "){esc}(")',
            rf"\g<1>{nxt}\g<2>",
            0,
        ),
    ]

    touched = []
    for rel, pattern, repl, req in edits:
        p = pathlib.Path(rel)
        if not p.exists():
            continue
        src = p.read_text()
        out, n = re.subn(pattern, repl, src)
        if req and n < req:
            sys.exit(f"Error: expected to update {rel}, but pattern matched {n} times")
        if n > 0:
            touched.append(rel)
            if not dry_run:
                p.write_text(out)

    js_pkg = pathlib.Path("packages/spatial_trees/package.json")
    if js_pkg.exists():
        data = json.loads(js_pkg.read_text())
        if data.get("version") != cur:
            sys.exit(f"Error: {js_pkg} has version {data.get('version')!r}, expected {cur!r}")
        data["version"] = nxt
        touched.append(str(js_pkg))
        if not dry_run:
            js_pkg.write_text(json.dumps(data, indent=2) + "\n")

    tag = f"v{nxt}"
    mode = "[dry-run] " if dry_run else ""
    print(f"{mode}Bumping version: {cur} -> {nxt} ({len(touched)} files)", file=sys.stderr)
    for rel in touched:
        print(f"  {rel}", file=sys.stderr)
    print(nxt)
    PY
    )

    tag="v${new_ver}"
    if [ "$dry_run" -eq 1 ]; then
        if [ "$do_release" -eq 1 ]; then
            echo "[dry-run] Would commit 'chore: release ${tag}', push HEAD, and push tag ${tag}"
        elif [ "$do_tag" -eq 1 ]; then
            echo "[dry-run] Would commit 'chore: release ${tag}' and create local annotated tag ${tag}"
        fi
        exit 0
    fi

    if [ -f docs/assets/wasm/kdtree/spatial_trees_wasm_bg.wasm ]; then
        python3 docs/_gen_badges.py
    fi
    just version-check "$new_ver"

    if [ "$do_tag" -eq 1 ]; then
        if git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
            echo "Error: tag ${tag} already exists locally." >&2
            exit 1
        fi
        git add -u
        git commit -m "chore: release ${tag}"
        if [ "$do_release" -eq 1 ]; then
            git push
            just release "$new_ver"
        else
            git tag -a "$tag" -m "Release ${tag}"
            echo "Committed and tagged ${tag} locally. Push when ready:"
            echo "  git push && git push origin ${tag}"
        fi
    else
        echo "Updated manifests to ${new_ver}. Next steps:"
        echo "  1. Update CHANGELOG.md if needed and review 'git diff'"
        echo "  2. git commit -am \"chore: release ${tag}\" && just release"
    fi

# Verify versions and git cleanliness, create annotated tag v<version> (defaults to pyproject.toml), and push to trigger GitHub Release.
release version="":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="{{version}}"
    if [ -z "$ver" ]; then
        ver=$(python3 -c 'import pathlib, tomllib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])')
    fi
    ver="${ver#v}"
    tag="v${ver}"
    just version-check "$ver"
    if [ -n "$(git status --porcelain)" ]; then
        echo "Error: working tree is not clean. Commit or stash changes before releasing." >&2
        exit 1
    fi
    if git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
        echo "Error: tag ${tag} already exists locally." >&2
        exit 1
    fi
    git tag -a "$tag" -m "Release ${tag}"
    git push origin "$tag"
    echo "Pushed ${tag}. Monitor the GitHub Release workflow at https://github.com/peekxc/spatial-trees/actions/workflows/release.yml"

# Download and SHA256-verify wheels and sdist from a GitHub Release.
download-release version dir="dist":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    out="$2"
    mkdir -p "$out"
    if command -v gh >/dev/null 2>&1; then
        gh release download "$tag" --pattern '*.whl' --pattern '*.tar.gz' --pattern 'SHA256SUMS.txt' --dir "$out" --clobber
    else
        uv run --no-project python - "$tag" "$out" <<'PY'
    import json, pathlib, sys, urllib.request

    tag, out_dir = sys.argv[1], pathlib.Path(sys.argv[2])
    url = f"https://api.github.com/repos/peekxc/spatial-trees/releases/tags/{tag}"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "spatial-trees-justfile"})
    with urllib.request.urlopen(req) as resp:
        release = json.loads(resp.read().decode())
    assets = [
        a for a in release.get("assets", [])
        if a["name"].endswith((".whl", ".tar.gz")) or a["name"] == "SHA256SUMS.txt"
    ]
    if not assets:
        sys.exit(f"No release artifacts found for tag {tag}")
    for asset in assets:
        dest = out_dir / asset["name"]
        print(f"Downloading {asset['name']}...")
        urllib.request.urlretrieve(asset["browser_download_url"], dest)
    PY
    fi
    uv run --no-project python - "$out" <<'PY'
    import hashlib, pathlib, sys

    out_dir = pathlib.Path(sys.argv[1])
    sums_file = out_dir / "SHA256SUMS.txt"
    if not sums_file.exists():
        sys.exit(f"Missing {sums_file}")
    verified = set()
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(None, 1)
        name = name.lstrip("*")
        target = out_dir / name
        if not target.exists():
            sys.exit(f"Missing artifact listed in SHA256SUMS.txt: {name}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            sys.exit(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        verified.add(name)
    present = {p.name for p in out_dir.iterdir() if p.suffix == ".whl" or p.name.endswith(".tar.gz")}
    if not verified or verified != present:
        sys.exit(f"SHA256SUMS.txt coverage mismatch: verified={sorted(verified)}, present={sorted(present)}")
    print(f"Verified SHA256 checksums for {len(verified)} artifacts in {sums_file}")
    PY

# Manually publish a GitHub Release to PyPI (or TestPyPI) via OIDC Trusted Publishing workflow.
publish-pypi version target="pypi":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    target="$2"
    case "$target" in
        pypi|testpypi) ;;
        *) echo "Error: target must be 'pypi' or 'testpypi' (got '${target}')" >&2; exit 1 ;;
    esac
    if command -v gh >/dev/null 2>&1; then
        gh workflow run publish-pypi.yml -f tag="$tag" -f target="$target"
        echo "Triggered publish-pypi.yml for ${tag} -> ${target}."
        echo "Track progress: https://github.com/peekxc/spatial-trees/actions/workflows/publish-pypi.yml"
    else
        echo "GitHub CLI (gh) is not installed." >&2
        echo "Either:" >&2
        echo "  1. Install gh ('brew install gh && gh auth login') and re-run: just publish-pypi ${ver} ${target}" >&2
        echo "  2. Dispatch manually in GitHub Actions: https://github.com/peekxc/spatial-trees/actions/workflows/publish-pypi.yml" >&2
        echo "  3. Publish locally from verified GitHub Release assets: just publish-pypi-local ${ver} ${target}" >&2
        exit 1
    fi

# Manually publish a GitHub Release to TestPyPI via OIDC Trusted Publishing workflow.
publish-testpypi version:
    just publish-pypi "{{version}}" testpypi

# Download verified GitHub Release artifacts and publish directly via uv publish (requires UV_PUBLISH_TOKEN).
publish-pypi-local version target="pypi":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    target="$2"
    stage="dist/release-${tag}"
    rm -rf "$stage"
    just download-release "$ver" "$stage"
    just dist-check "$stage"
    case "$target" in
        pypi) uv publish "$stage"/*.whl "$stage"/*.tar.gz ;;
        testpypi) uv publish --publish-url https://test.pypi.org/legacy/ --check-url https://test.pypi.org/simple/ "$stage"/*.whl "$stage"/*.tar.gz ;;
        *) echo "Error: target must be 'pypi' or 'testpypi' (got '${target}')" >&2; exit 1 ;;
    esac

## GitHub Actions / CI inspection recipes

# List recent GitHub Actions workflow runs (optional workflow filter, e.g. ci.yml, docs.yml, release.yml).
ci-status workflow="" limit="10":
    #!/usr/bin/env bash
    set -euo pipefail
    args=(--limit "{{limit}}")
    if [ -n "{{workflow}}" ]; then args+=(--workflow "{{workflow}}"); fi
    gh run list "${args[@]}"

# Pull failed step logs for a run ID, or automatically for the latest failed run (optional workflow filter).
ci-logs workflow="" run_id="":
    #!/usr/bin/env bash
    set -euo pipefail
    id="{{run_id}}"
    if [ -z "$id" ]; then
        args=(--status failure --limit 1 --json databaseId --jq '.[0].databaseId')
        if [ -n "{{workflow}}" ]; then args+=(--workflow "{{workflow}}"); fi
        id=$(gh run list "${args[@]}")
    fi
    if [ -z "$id" ] || [ "$id" = "null" ]; then
        echo "No failed workflow runs found." >&2
        exit 1
    fi
    echo "=== Run ${id} job summary ==="
    gh run view "$id" --json workflowName,headBranch,displayTitle,jobs \
        --jq '"\(.workflowName) [\(.headBranch)] \(.displayTitle)", (.jobs[] | "  [\(.conclusion // .status)] \(.name)")'
    echo ""
    echo "=== Failed step logs (run ${id}) ==="
    gh run view "$id" --log-failed

# Watch the latest (or specified) workflow run and print failed step logs automatically on failure.
ci-watch run_id="":
    #!/usr/bin/env bash
    set -euo pipefail
    id="{{run_id}}"
    if [ -z "$id" ]; then
        id=$(gh run list --limit 1 --json databaseId --jq '.[0].databaseId')
    fi
    gh run watch "$id" --exit-status || gh run view "$id" --log-failed
