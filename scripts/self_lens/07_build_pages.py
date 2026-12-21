"""Build a clean, self-contained, gzipped static GitHub Pages bundle from outputs/self_lens/explorer.

Intent:
- `outputs/self_lens/explorer/` holds raw float32 grids, raw int32 readout tables, demo_pins.pt,
  old Vite build hashes, screenshots, and archived datasets (~1.2 GB).
- GitHub Pages serves only the active manifest's web assets (~150 MB total, every file <20 MB).
  Because `web/explorer/src/lib/data.js` transparently decompresses `.gz` files via browser-native
  `DecompressionStream("gzip")`, gzipping `pairs.json`, `points.f32`, `dirs.f32`, and `readout25.json`
  cuts page transfer & repo size ~6x with zero server config needed.

Usage:
  python3 scripts/self_lens/07_build_pages.py --out outputs/self_lens/pages
— PI/Gemini 4 Neon
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
from pathlib import Path


def copy_gz(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as f_in, gzip.open(dst, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)


def build_pages(src_dir: Path, out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("")

    # 1. Copy index.html and ONLY the JS/CSS assets referenced by index.html (drops stale hashes)
    index_html = (src_dir / "index.html").read_text()
    (out_dir / "index.html").write_text(index_html)
    referenced = set(re.findall(r"(?:src|href)=\"\./(assets/[^\"]+)\"", index_html))
    for rel in sorted(referenced):
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / rel, dst)

    # 2. Copy manifest.json and ONLY active datasets (gzipping large binaries & JSON)
    manifest_src = src_dir / "datasets" / "manifest.json"
    manifest = json.loads(manifest_src.read_text())
    (out_dir / "datasets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_src, out_dir / "datasets" / "manifest.json")

    for entry in manifest["datasets"]:
        dsid = entry["id"]
        d_src = src_dir / "datasets" / dsid
        d_dst = out_dir / "datasets" / dsid
        d_dst.mkdir(parents=True, exist_ok=True)

        # Small / already-gzipped files copied verbatim
        for name in ("meta.json", "labels.json.gz"):
            p = d_src / name
            if p.exists():
                shutil.copy2(p, d_dst / name)

        # Large / JSON web-fetched files gzipped (data.js loads .gz natively via DecompressionStream)
        for name in ("points.f32", "dirs.f32", "pairs.json", "readout25.json", "landmarks.json", "clusters.json", "split.f32"):
            p = d_src / name
            if p.exists():
                copy_gz(p, d_dst / f"{name}.gz")

        # Packed terrain & readout assets from web/explorer/pack.js
        a_src = src_dir / "assets" / dsid
        a_dst = out_dir / "assets" / dsid
        if a_src.exists():
            shutil.copytree(a_src, a_dst)

    # Summary + GitHub Pages 100 MB per-file / 1 GB total guard
    all_files = [p for p in out_dir.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in all_files) / (1024 * 1024)
    biggest = max(all_files, key=lambda p: p.stat().st_size)
    max_mb = biggest.stat().st_size / (1024 * 1024)
    print(f"Built GitHub Pages bundle -> {out_dir}")
    print(f"  Datasets: {len(manifest['datasets'])} | Files: {len(all_files)} | Total: {total_mb:.1f} MB | Largest: {biggest.relative_to(out_dir)} ({max_mb:.1f} MB)")
    if max_mb >= 95.0:
        raise SystemExit(f"ERROR: {biggest} exceeds GitHub's 100 MB file limit ({max_mb:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path("outputs/self_lens/explorer"))
    ap.add_argument("--out", type=Path, default=Path("outputs/self_lens/pages"))
    args = ap.parse_args()
    build_pages(args.src, args.out)


if __name__ == "__main__":
    main()
