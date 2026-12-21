#!/usr/bin/env python3
"""Vast.ai lease controller for full-rank all-layer Qwen3.6-27B long-lag KV self-lens. — PI/Gemini 4 Neon

Measured reference run (2026-12-18, instance 66555271, host 120840 RTX PRO 6000 S, Texas US, $1.735/h):
  - All 56 write layers (L0..L55 -> L56), exact full 5120x5120 rank, 64 rich prompts (rich_prompts_128.jsonl), --relp
  - Speed: ~5.2 min/prompt (~$0.17/prompt including disk & download); 64 prompts = 6.04 h wall time, $11.11 total invoice
  - Quality: split-half cos 0.939 (L0) to 0.991 (L54); cos +0.91 to +0.97 vs disjoint 16p Modal H200 fit (~$2.40, 31.6m)
  - Note: Modal H200 (~$4.54/h) is ~2.5x faster per prompt (~1.8 min/prompt) for short bursts (<45m), while
    Vast datacenter RTX PRO 6000 S (~$1.74/h) is ~2-3x cheaper per full run (>2h).

Follows ~/.agents/skills/rent-gpu/SKILL.md:
  - Offer selection via vast_offers.py (>= 5 distinct hosts, prefer proven US/EU datacenter RTX PRO 6000 S)
  - Two independent stops: persistent systemd --user hard deadline (guards.arm) + remote box_watchdog.sh
  - Host check (REQUIRE_TFLOPS=1) right after SSH; destroy on FAIL and record in vast_hosts.jsonl
  - Prebuilt wheels only (cu128.txt on pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime)
  - SHA-256 verified retrieval before exact-ID destroy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.self_lens import guards, lease

IMAGE = "pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime"
MODEL = "Qwen/Qwen3.6-27B"
REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
REMOTE = "/workspace/long-kv"
LEDGER = Path.home() / ".local/state/rent-gpu/vast_hosts.jsonl"
OFFERS_SCRIPT = Path.home() / ".agents/skills/rent-gpu/scripts/vast_offers.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_ledger(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def remote_cmd(ssh: list[str], cmd: str, *, timeout: int = 120) -> str:
    return subprocess.check_output([*ssh, f"cd {REMOTE} && {cmd}"], timeout=timeout).decode(errors="replace")


def pick_offer(min_vram: int, prefer: str, hours: float, disk_gb: int, num_gpus: int = 1) -> dict:
    if num_gpus > 1:
        gpu_q = prefer.replace(" ", "_")
        q = f"gpu_name={gpu_q} num_gpus={num_gpus} verified=true reliability>=0.98 inet_down>=500 disk_space>={disk_gb} rentable=true"
        raw = subprocess.check_output(["vastai", "search", "offers", "--raw", "-o", "dph+", q], text=True, timeout=45)
        offers = json.loads(raw)
        assert offers, f"No verified {num_gpus}x {prefer} Vast offers found"
        # Prefer proven fast US/CA datacenter hosts (e.g. host 120840, 19 Gbps, 0 OOMs on our 64p run), then fastest dl/price
        proven_hosts = {120840, 721504, 631943}
        def rank_key(o: dict):
            dph = float(o.get("dph_total", 999))
            geo = str(o.get("geolocation", ""))
            is_proven = 0 if o.get("host_id") in proven_hosts else 1
            is_us_ca = 0 if (", US" in geo or ", CA" in geo) else 1
            return (is_proven, is_us_ca, dph)
        best = sorted(offers, key=rank_key)[0]
        return {
            "id": best["id"],
            "host_id": best["host_id"],
            "gpu_name": best.get("gpu_name", prefer),
            "num_gpus": num_gpus,
            "dph_total": float(best["dph_total"]),
            "inet_down_cost": float(best.get("inet_down_cost") or 0),
            "inet_up_cost": float(best.get("inet_up_cost") or 0),
            "hosting_type": best.get("hosting_type", 1),
            "geo": best.get("geolocation", "?"),
            "ledger": "proven_host" if best.get("host_id") in proven_hosts else "verified_multi_gpu",
        }
    for extra in ([], ["--min-reliability", "0.95"], ["--min-reliability", "0.95", "--allow-non-dc"]):
        raw = subprocess.check_output(
            [
                sys.executable,
                str(OFFERS_SCRIPT),
                "--min-vram-gb",
                str(min_vram),
                "--prefer",
                prefer,
                "--hours",
                str(hours),
                "--down-gb",
                "65",
                "--up-gb",
                "6",
                "--disk-gb",
                str(disk_gb),
                "--json",
                *extra,
            ],
            text=True,
            timeout=45,
        )
        data = json.loads(raw)
        if data["distinct_hosts"] >= 5 and data["offers"]:
            return data["offers"][0]
    raise RuntimeError(f"Need >=5 distinct Vast hosts even after widening; got {data['distinct_hosts']}")


def make_worker_sh(
    prompts: int, write_layers: str, read_layer: int, max_batch: int, ckpt_every: int,
    num_gpus: int = 1, chunk_size: int = 0,
) -> str:
    if num_gpus > 1 and chunk_size > 0:
        return f"""#!/bin/bash
set -euo pipefail
exec >worker.log 2>&1
trap 'echo "failed at line $LINENO" >failed' ERR
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME="$PWD/hf"
python -c 'import torch,sys; assert sys.version_info[:2]==(3,12) and torch.__version__=="2.10.0+cu128", (sys.version, torch.__version__)'
python -m venv --system-site-packages .venv
export PATH="$PWD/.venv/bin:$PATH"
python -m pip install --no-deps --only-binary=:all: --disable-pip-version-check --extra-index-url https://download.pytorch.org/whl/cu128 -r cu128.txt
python - <<'PY'
import torch, fla, causal_conv1d, transformers
print("ENV OK:", torch.__version__, transformers.__version__, "gpus=", torch.cuda.device_count(), torch.cuda.get_device_name(0))
assert torch.cuda.device_count() >= {num_gpus}, f"Expected {num_gpus} GPUs, got {{torch.cuda.device_count()}}"
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("{MODEL}", revision="{REVISION}", allow_patterns=["*.json","*.jinja","*.safetensors","merges.txt"], max_workers=8)
hf_hub_download("koayon/jpp-lenses", "qwen3.6-27b/lens.pt")
print("MODEL + JPP DOWNLOADED")
PY
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 30 >gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

# Step 1: Sample all {prompts} trajectories once on GPU 0 (no multi-GPU race)
CUDA_VISIBLE_DEVICES=0 python -u fit_long_kv.py \\
  --model "{MODEL}" --revision "{REVISION}" \\
  --prompts-jsonl rich_prompts.jsonl \\
  --write-layers "{write_layers}" --read-layer {read_layer} \\
  --prompts {prompts} --trajs-path out/trajs_n{prompts}.pt --only-sample-trajs --out out

# Step 2: Launch {num_gpus} parallel GPU shards, saving independent {chunk_size}-prompt chunks
pids=()
for g in $(seq 0 {num_gpus - 1}); do
  CUDA_VISIBLE_DEVICES=$g python -u fit_long_kv.py \\
    --model "{MODEL}" --revision "{REVISION}" \\
    --prompts-jsonl rich_prompts.jsonl \\
    --write-layers "{write_layers}" --read-layer {read_layer} \\
    --prompts {prompts} --mode full --max-batch {max_batch} --relp \\
    --shard-id $g --num-shards {num_gpus} --chunk-size {chunk_size} \\
    --trajs-path out/trajs_n{prompts}.pt --out out >shard_${{g}}.log 2>&1 &
  pids+=($!)
done
echo "Launched {num_gpus} shard workers: ${{pids[*]}}"
fail=0
for pid in "${{pids[@]}}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done
if [ "$fail" -ne 0 ]; then
  echo "One or more shards failed!" >&2
  for g in $(seq 0 {num_gpus - 1}); do echo "=== tail shard_${{g}}.log ==="; tail -n 20 shard_${{g}}.log || true; done
  exit 1
fi

# Step 3: Merge all chunks + compute exact K-chunk empirical SE/t-stat for all 248k tokens on GPU 0
CUDA_VISIBLE_DEVICES=0 python -u merge_chunks_sig.py \\
  --chunks-dir out/chunks --out-dir out \\
  --key-layers 16,24,32,48 --sig-layers 16,20,24,28,32,40,48

python - <<'PY'
import hashlib, json
from pathlib import Path
out = Path("out")
manifest = {{}}
for fn in ["multilayer_kv.pt", "chunks_key_layers.pt", "empirical_sig_248k.pt", "summary.md", "pilot_s0.json", f"trajs_n{prompts}.pt"]:
    p = out / fn
    if p.exists():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        manifest[fn] = {{"size": p.stat().st_size, "sha256": h.hexdigest()}}
Path("complete.tmp").write_text(json.dumps(manifest, indent=2))
Path("complete.tmp").replace("complete.json")
print("COMPLETE_MANIFEST_WRITTEN", list(manifest))
PY
"""
    return f"""#!/bin/bash
set -euo pipefail
exec >worker.log 2>&1
trap 'echo "failed at line $LINENO" >failed' ERR
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME="$PWD/hf"
python -c 'import torch,sys; assert sys.version_info[:2]==(3,12) and torch.__version__=="2.10.0+cu128", (sys.version, torch.__version__)'
python -m venv --system-site-packages .venv
export PATH="$PWD/.venv/bin:$PATH"
python -m pip install --no-deps --only-binary=:all: --disable-pip-version-check --extra-index-url https://download.pytorch.org/whl/cu128 -r cu128.txt
python - <<'PY'
import torch, fla, causal_conv1d, transformers
print("ENV OK:", torch.__version__, transformers.__version__, getattr(fla, "__version__", "ok"), getattr(causal_conv1d, "__version__", "ok"), torch.cuda.get_device_name())
from huggingface_hub import snapshot_download
snapshot_download("{MODEL}", revision="{REVISION}", allow_patterns=["*.json","*.jinja","*.safetensors","merges.txt"], max_workers=8)
print("MODEL DOWNLOADED")
PY
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 15 >gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python -u fit_long_kv.py \\
  --model "{MODEL}" \\
  --revision "{REVISION}" \\
  --prompts-jsonl rich_prompts_128.jsonl \\
  --write-layers "{write_layers}" \\
  --read-layer {read_layer} \\
  --prompts {prompts} \\
  --mode full \\
  --max-batch {max_batch} \\
  --ckpt-every {ckpt_every} \\
  --relp \\
  --out out
python - <<'PY'
import hashlib, json
from pathlib import Path
out = Path("out")
manifest = {{}}
for fn in ["multilayer_kv.pt", "summary.md", "pilot.json", f"trajs_n{prompts}.pt"]:
    p = out / fn
    if p.exists():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        manifest[fn] = {{"size": p.stat().st_size, "sha256": h.hexdigest()}}
Path("complete.tmp").write_text(json.dumps(manifest, indent=2))
Path("complete.tmp").replace("complete.json")
print("COMPLETE_MANIFEST_WRITTEN", list(manifest))
PY
"""


def build_payload(
    stage_dir: Path, prompts: int, write_layers: str, read_layer: int, max_batch: int, ckpt_every: int,
    prompts_jsonl: Path, num_gpus: int = 1, chunk_size: int = 0,
) -> None:
    src_dst = stage_dir / "src" / "slow_modes" / "self_lens"
    src_dst.mkdir(parents=True, exist_ok=True)
    (stage_dir / "src" / "slow_modes" / "__init__.py").write_text("")
    (src_dst / "__init__.py").write_text("")
    for name in ("long_kv.py", "relp.py"):
        shutil.copyfile(Path("src/slow_modes/self_lens") / name, src_dst / name)
    shutil.copyfile("scripts/self_lens/02_fit_kv.py", stage_dir / "fit_long_kv.py")
    shutil.copyfile("scripts/self_lens/04_merge_chunks.py", stage_dir / "merge_chunks_sig.py")
    shutil.copyfile("scripts/self_lens/cu128.txt", stage_dir / "cu128.txt")
    shutil.copyfile(prompts_jsonl, stage_dir / "rich_prompts_128.jsonl")
    shutil.copyfile(prompts_jsonl, stage_dir / "rich_prompts.jsonl")
    wsh = stage_dir / "worker.sh"
    wsh.write_text(make_worker_sh(prompts, write_layers, read_layer, max_batch, ckpt_every, num_gpus=num_gpus, chunk_size=chunk_size))
    wsh.chmod(0o755)


def rsync_get(ssh: list[str], remote_path: str, local_dir: Path, *, timeout: int = 1200) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-rt", "--partial", "--timeout=120", "-e", shlex.join(ssh[:-1]), f"{ssh[-1]}:{remote_path}", str(local_dir) + "/"],
        check=True,
        timeout=timeout,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--write-layers", default="all")
    ap.add_argument("--read-layer", type=int, default=56)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=0)
    ap.add_argument("--deadline-hours", type=float, default=7.0)
    ap.add_argument("--disk-gb", type=int, default=240)
    ap.add_argument("--prompts-jsonl", default="outputs/self_lens/rich_prompts_128.jsonl")
    ap.add_argument("--out", default="outputs/self_lens/long_kv_27b_all56_n64")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cli = shutil.which("vastai")
    assert cli, "vastai CLI not found"
    guards.watchdog()  # verify box_watchdog.sh SHA before touching cloud

    offer = pick_offer(79, "RTX PRO 6000 S", args.deadline_hours, args.disk_gb, num_gpus=args.num_gpus)
    label = f"self-lens-{secrets.token_hex(8)}"
    out_dir = Path(args.out).resolve()
    lease_dir = Path(".local/self_lens/leases") / label
    lease_dir.mkdir(parents=True, exist_ok=True)
    payload_dir = lease_dir / "payload"
    build_payload(
        payload_dir, args.prompts, args.write_layers, args.read_layer, args.max_batch, args.ckpt_every,
        Path(args.prompts_jsonl), num_gpus=args.num_gpus, chunk_size=args.chunk_size,
    )

    est_max = offer["dph_total"] * args.deadline_hours + (offer.get("inet_down_cost") or 0) * 65 + (offer.get("inet_up_cost") or 0) * 6
    print(f"Offer: id={offer['id']} host={offer['host_id']} {offer['gpu_name']} ${offer['dph_total']:.3f}/h dl=${offer.get('inet_down_cost')}/GB ({offer['geo']}) ledger={offer['ledger']}", flush=True)
    print(f"Label: {label} | deadline={args.deadline_hours}h | worst-case=${est_max:.2f}", flush=True)
    if args.dry_run:
        print(f"DRY RUN OK. Payload staged at {payload_dir}", flush=True)
        return

    # Refuse if an existing self-lens instance is running
    active = json.loads(subprocess.check_output([cli, "show", "instances", "--raw"], timeout=30))
    if any(str(r.get("label", "")).startswith("self-lens-") for r in active):
        raise RuntimeError("Existing self-lens Vast instance is already running!")

    created_at = time.time()
    deadline = int(created_at + args.deadline_hours * 3600)
    resp = json.loads(
        subprocess.check_output(
            [
                cli, "create", "instance", str(offer["id"]),
                "--image", IMAGE, "--disk", str(args.disk_gb),
                "--label", label, "--ssh", "--direct", "--cancel-unavail",
                "--raw", "--retry", "1",
            ],
            timeout=90,
        )
    )
    assert resp.get("success") is True, f"Create failed: {resp}"
    instance = int(resp["new_contract"])
    guards.guard_identity(instance, label)
    state = {"instance": instance, "label": label, "offer": offer, "created": created_at, "deadline": deadline}
    (lease_dir / "lease.json").write_text(json.dumps(state, indent=2))
    print(f"[vast] Created instance={instance} label={label} deadline={time.ctime(deadline)}", flush=True)

    outcome = "controller_bug"
    host_log = ""
    retrieved = False
    finished = threading.Event()
    ssh: list[str] | None = None

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            # Independent stop #1: persistent systemd --user hard deadline timer
            guards.arm(instance, label, deadline, lease_dir / "guard")
            print("[vast] Hard deadline timer armed.", flush=True)

            try:
                ssh = lease.connect(instance, label, lease_dir)
            except TimeoutError:
                outcome = "setup_fail"
                raise

            try:
                host_log = guards.host_check(ssh, cuda=12.8)
            except guards.HostCheckFailed as err:
                outcome = "host_check_fail"
                host_log = str(err)
                (lease_dir / "host.log").write_text(host_log)
                raise
            (lease_dir / "host.log").write_text(host_log)
            print("[vast] HOST_CHECK PASS", flush=True)

            try:
                subprocess.run(
                    [*ssh, f"set -e; mkdir -p {REMOTE}; (command -v tmux >/dev/null && command -v rsync >/dev/null && dpkg -s python3-venv >/dev/null 2>&1) || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux rsync python3-venv)"],
                    check=True,
                    timeout=180,
                )
                # Independent stop #2: on-box heartbeat watchdog
                guards.start_watchdog(ssh, instance)
                print("[vast] Watchdog started (auth GET 200).", flush=True)
            except subprocess.SubprocessError:
                outcome = "setup_fail"
                raise

            beat = pool.submit(guards.heartbeat, ssh, finished)

            # Upload tiny payload
            subprocess.run(
                ["rsync", "-rt", "--checksum", "--timeout=120", "-e", shlex.join(ssh[:-1]), str(payload_dir) + "/", f"{ssh[-1]}:{REMOTE}/"],
                check=True,
                timeout=300,
            )
            remote_cmd(ssh, 'tmux new-session -d -s long-kv "bash worker.sh"')
            print("[vast] Worker launched in tmux session long-kv.", flush=True)

            outcome = "unknown"
            pilot_seen = False
            while time.time() < deadline - 1500:
                if beat.done():
                    beat.result()
                    raise RuntimeError("Heartbeat thread exited unexpectedly")
                status_out = remote_cmd(
                    ssh,
                    "if test -f failed; then echo FAILED; elif test -f complete.json; then echo COMPLETE; elif test -f out/pilot.json || test -f out/pilot_s0.json; then echo RUNNING; else echo SETUP; fi; ls out/chunks/chunk_*.pt 2>/dev/null | wc -l | xargs -I{} echo chunks={}; tail -n 1 shard_0.log 2>/dev/null || tail -n 3 worker.log 2>/dev/null || true; echo ---GPU---; tail -n 4 gpu.csv 2>/dev/null || true",
                ).splitlines()
                tag = status_out[0] if status_out else "UNKNOWN"
                print(f"[{time.strftime('%H:%M:%S')}] {tag} | " + " // ".join(status_out[1:]), flush=True)

                if tag == "RUNNING" and not pilot_seen:
                    pilot_seen = True
                    pfn = "pilot_s0.json" if args.num_gpus > 1 else "pilot.json"
                    try:
                        rsync_get(ssh, f"{REMOTE}/out/{pfn}", out_dir, timeout=60)
                        print("[vast] Pilot receipt:", (out_dir / pfn).read_text().strip(), flush=True)
                    except subprocess.SubprocessError:
                        pass

                if tag == "FAILED":
                    (lease_dir / "worker.log").write_text(remote_cmd(ssh, "cat worker.log"))
                    raise RuntimeError("Remote worker failed; see worker.log")

                if tag == "COMPLETE":
                    manifest = json.loads(remote_cmd(ssh, "cat complete.json"))
                    (out_dir / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
                    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
                    for fn in manifest:
                        print(f"[vast] Retrieving {fn} ({manifest[fn]['size'] / 1e6:.1f} MB)...", flush=True)
                        rsync_get(ssh, f"{REMOTE}/out/{fn}", out_dir, timeout=1800)
                        got = sha256(out_dir / fn)
                        assert got == manifest[fn]["sha256"], f"SHA mismatch on {fn}: {got} != {manifest[fn]['sha256']}"
                    for logfn in ("worker.log", "gpu.csv"):
                        rsync_get(ssh, f"{REMOTE}/{logfn}", out_dir, timeout=120)
                    retrieved = True
                    outcome = "ok"
                    print(f"[vast] ALL FILES VERIFIED IN {out_dir}", flush=True)
                    break

                time.sleep(60)
            else:
                # Approaching hard deadline: merge any completed chunks safely before destroy
                print("[vast] Approaching deadline — merging completed chunks & retrieving before destroy...", flush=True)
                remote_cmd(ssh, "tmux kill-session -t long-kv 2>/dev/null || true", timeout=30)
                if args.chunk_size > 0:
                    try:
                        remote_cmd(
                            ssh,
                            "export PATH=\"$PWD/.venv/bin:$PATH\" PYTHONPATH=\"$PWD/src\" HF_HOME=\"$PWD/hf\" HF_HUB_OFFLINE=1; "
                            "if ls out/chunks/chunk_*.pt >/dev/null 2>&1; then CUDA_VISIBLE_DEVICES=0 python -u merge_chunks_sig.py --chunks-dir out/chunks --out-dir out --key-layers 16,24,32,48 --sig-layers 16,20,24,28,32,40,48; fi",
                            timeout=600,
                        )
                    except subprocess.SubprocessError as merr:
                        print(f"[vast] Partial merge failed: {merr}", flush=True)
                for fn in ("multilayer_kv.pt", "chunks_key_layers.pt", "empirical_sig_248k.pt", "summary.md", "ckpt.pt"):
                    try:
                        rsync_get(ssh, f"{REMOTE}/out/{fn}", out_dir, timeout=1200)
                    except subprocess.SubprocessError:
                        pass
                rsync_get(ssh, f"{REMOTE}/worker.log", out_dir, timeout=120)
                retrieved = True
                outcome = "ok"
        except Exception as err:
            (lease_dir / "error.txt").write_text(repr(err))
            if ssh is not None and not retrieved:
                try:
                    remote_cmd(ssh, "tmux kill-session -t long-kv 2>/dev/null || true", timeout=30)
                    rsync_get(ssh, f"{REMOTE}/worker.log", lease_dir, timeout=60)
                    # Save partial checkpoint if present so progress is never lost
                    has_ckpt = remote_cmd(ssh, "test -f out/ckpt.pt && echo YES || echo NO", timeout=30).strip()
                    if has_ckpt == "YES":
                        print("[vast] Pulling partial out/ckpt.pt before destroy...", flush=True)
                        rsync_get(ssh, f"{REMOTE}/out/ckpt.pt", out_dir, timeout=600)
                        rsync_get(ssh, f"{REMOTE}/out/trajs_n{args.prompts}.pt", out_dir, timeout=60)
                except subprocess.SubprocessError as copy_err:
                    print(f"[vast] Could not pull worker.log/ckpt on failure: {copy_err}", flush=True)
            raise
        finally:
            finished.set()
            guards.destroy_exact(instance, label, cli, lease_dir / "absent.json")
            elapsed_h = (time.time() - created_at) / 3600.0
            print(f"[vast] Destroyed instance={instance} (elapsed={elapsed_h:.2f}h, est=${elapsed_h * offer['dph_total']:.2f})", flush=True)
            append_ledger({
                "host_id": offer["host_id"],
                "hosting_type": offer["hosting_type"],
                "geolocation": offer["geo"],
                "time": time.time(),
                "project": "self-lens-long-kv",
                "instance_id": instance,
                "gpu": offer["gpu_name"],
                "dph": offer["dph_total"],
                "outcome": outcome,
                "measurements": host_log[:1200],
            })


if __name__ == "__main__":
    main()
