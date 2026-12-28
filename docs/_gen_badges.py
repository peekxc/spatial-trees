"""Generate live version, crate, and WASM bundle-size badge snippets for Zensical docs.

Run automatically by `just docs` and `just serve` so no version or WASM bundle size
is hardcoded in `docs/**/*.md`.
"""

from __future__ import annotations

import gzip
import pathlib
import tomllib
from urllib.parse import quote

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "_includes" / "badges"
SUBMODULES = (
    "segment-tree",
    "btree",
    "kdtree",
    "quadtree",
    "kernels",
    "metric-trees",
    "wspd",
    "mst",
)
ALL_TARGETS = (*SUBMODULES, "all")


def _gzip_kb(path: pathlib.Path) -> float:
    return len(gzip.compress(path.read_bytes(), compresslevel=9)) / 1024.0


def _measure_wasm_sizes() -> dict[str, float]:
    """Measure total (WASM + JS) gzip-9 KiB for each built submodule."""
    candidates = (ROOT / "docs" / "assets" / "wasm", ROOT / "packages" / "spatial_trees" / "dist")
    wasm_root = next(
        (d for d in candidates if (d / "kdtree" / "spatial_trees_wasm_bg.wasm").exists()),
        None,
    )
    if wasm_root is None:
        msg = "No built WASM submodules found in docs/assets/wasm or packages/spatial_trees/dist"
        raise FileNotFoundError(msg)
    sizes: dict[str, float] = {}
    for name in ALL_TARGETS:
        wp = wasm_root / name / "spatial_trees_wasm_bg.wasm"
        jp = wasm_root / name / "spatial_trees_wasm.js"
        if wp.exists() and jp.exists():
            sizes[name] = _gzip_kb(wp) + _gzip_kb(jp)
    return sizes


def _python_range(classifiers: list[str]) -> str:
    prefix = "Programming Language :: Python :: 3."
    minors = sorted(
        int(c.removeprefix(prefix)) for c in classifiers if c.startswith(prefix) and c[-1].isdigit()
    )
    if not minors:
        return "3.12+"
    return f"3.{minors[0]}--3.{minors[-1]}" if len(minors) > 1 else f"3.{minors[0]}"


def _badge_a(href: str, title: str, key: str, val: str) -> str:
    return (
        f'<a class="mt-badge mt-badge-wasm" href="{href}" title="{title}">'
        f'<span class="mt-badge-key">{key}</span>'
        f'<span class="mt-badge-val">{val}</span></a>\n'
    )


def _shield(href: str, img_path: str, alt: str) -> str:
    return f'  <a href="{href}"><img src="https://img.shields.io/{img_path}" alt="{alt}"></a>'


def generate() -> dict[str, float]:
    """Read live manifests + WASM artifacts and write `docs/_includes/badges/*.html`."""
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    cargo = tomllib.loads((ROOT / "crates" / "spatial_trees-core" / "Cargo.toml").read_text())[
        "package"
    ]
    version = pyproj["version"]
    crate_name = cargo["name"]
    crate_badge = crate_name.replace("_", "__").replace("-", "--")
    py_range = _python_range(pyproj.get("classifiers", []))
    sizes = _measure_wasm_sizes()

    sub_vals = [sizes[m] for m in SUBMODULES if m in sizes]
    lo_kb, hi_kb = min(sub_vals), max(sub_vals)
    range_short = f"{round(lo_kb)}--{round(hi_kb)} KB gzip / module"
    range_exact = f"{lo_kb:.1f}–{hi_kb:.1f} KB gz"
    repo = "https://github.com/peekxc/spatial-trees"
    wf = "github/actions/workflow/status/peekxc/spatial-trees"
    st = "style=flat-square&logoColor=white"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Homepage hero badges (`docs/index.md`).
    wasm_label = quote(range_short, safe="")
    py_alt = py_range.replace("--", "-")
    rust_q = "style=flat-square&logo=rust&logoColor=black"
    hero_specs = (
        (
            f"{repo}/actions/workflows/ci.yml",
            f"{wf}/ci.yml?branch=main&{st}&logo=githubactions&label=",
            "CI",
        ),
        (
            f"{repo}/actions/workflows/docs.yml",
            f"{wf}/docs.yml?branch=main&{st}&logo=zensical&label=",
            "Docs",
        ),
        (
            f"{repo}/releases",
            f"badge/-v{version}-ea580c?{st}&logo=pypi",
            f"Version {version}",
        ),
        (
            f"{repo}/blob/main/pyproject.toml",
            f"badge/-{py_range}-3776ab?{st}&logo=python",
            f"Python {py_alt}",
        ),
        (
            f"{repo}/tree/main/crates/{crate_name}",
            f"badge/-{crate_badge}-dea584?{rust_q}",
            f"Rust {crate_name}",
        ),
        (
            "playground/",
            f"badge/-{wasm_label}-654ff0?{st}&logo=webassembly",
            f"Modular WASM {range_exact}",
        ),
        (
            f"{repo}/blob/main/LICENSE",
            f"badge/-Apache--2.0-16a34a?{st}&logo=apache",
            "Apache-2.0 License",
        ),
    )
    hero_lines = ['<p class="mt-hero-badges">', *(_shield(*s) for s in hero_specs), "</p>\n"]
    (OUT_DIR / "hero.html").write_text("\n".join(hero_lines))

    # 2. Per-submodule badges (`wasm_<slug>.html`).
    for name in ALL_TARGETS:
        if name not in sizes:
            continue
        slug = name.replace("-", "_")
        val = f"{sizes[name]:.1f} KB gz"
        html = _badge_a(
            "../playground/",
            f"WebAssembly {name} ({val})",
            "",
            f"{name} · {val}",
        )
        (OUT_DIR / f"wasm_{slug}.html").write_text(html)

    # 3. Modular range badges (nested & root) + playground lazy-init badge.
    (OUT_DIR / "wasm_modular.html").write_text(
        _badge_a("../playground/", f"WebAssembly ({range_exact})", "", range_exact)
    )
    (OUT_DIR / "wasm_modular_root.html").write_text(
        _badge_a("playground/", f"WebAssembly ({range_exact})", "", range_exact)
    )
    init_kb = sizes.get("kdtree", lo_kb)
    init_val = f"{init_kb:.1f} KB init · lazy"
    (OUT_DIR / "wasm_playground.html").write_text(
        _badge_a(
            f"{repo}/tree/main/packages/spatial_trees",
            f"WebAssembly ({init_val})",
            "",
            init_val,
        )
    )
    return sizes


if __name__ == "__main__":
    measured = generate()
    print(f"Generated docs/_includes/badges/ ({len(measured)} WASM targets)")
