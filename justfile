# Self-Lens recipes. Run `just --list` to inspect.

default:
    @just --list

test:
    PYTHONPATH=src uv run pytest -q tests/self_lens/test_long_kv.py

layout:
    python3 ~/.agents/skills/repo-setup/scripts/check_layout.py .

# Rebuild web explorer and stage compact gzipped GitHub Pages bundle.
pages out="outputs/self_lens/pages":
    cd web/explorer && npm run build
    python3 scripts/self_lens/07_build_pages.py --out "{{out}}"
