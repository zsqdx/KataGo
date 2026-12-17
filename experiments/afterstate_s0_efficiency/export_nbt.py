"""Export any trained NBT checkpoint (predict_q_values=False or True) to official KataGo .bin.gz."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import torch


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_prefix(key: str) -> str:
    while key.startswith("module.") or key.startswith("_orig_mod."):
        if key.startswith("module."):
            key = key[len("module."):]
        elif key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
    return key


def _extract_policy_channels_from_bin(raw_bin: bytes) -> int:
    marker = b"\nmodel.policy_head\n"
    idx = raw_bin.find(marker)
    if idx < 0:
        raise ValueError("Could not find 'model.policy_head' marker in exported .bin")
    after = raw_bin[idx + len(marker): idx + len(marker) + 64]
    first_line = after.split(b"\n", 1)[0].decode("ascii").strip()
    return int(first_line)


def export_nbt_ckpt(
    ckpt_path: Path,
    out_path: Path,
    official_dir: Path,
    model_name: str | None = None,
    state_key: str = "auto",
    strip_extra_keys: bool = False,
) -> dict:
    ckpt_path = ckpt_path.resolve()
    out_path = out_path.resolve()
    official_dir = official_dir.resolve()

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    exporter = official_dir / "python" / "export_model_pytorch.py"
    if not exporter.is_file():
        raise FileNotFoundError(f"Official KataGo exporter not found: {exporter}")

    if model_name is None:
        stem = out_path.name
        if stem.endswith(".bin.gz"):
            model_name = stem[:-len(".bin.gz")]
        elif stem.endswith(".gz"):
            model_name = stem[:-len(".gz")]
        else:
            model_name = out_path.stem

    ckpt_sha = sha256_file(ckpt_path)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(obj).__name__}")

    # Pick state_dict key
    if state_key == "auto":
        for cand_key in ("model", "ema_model", "swa_model", "model_state_dict"):
            if cand_key in obj and isinstance(obj[cand_key], dict):
                chosen_key = cand_key
                break
        else:
            raise KeyError(f"No recognized model state dict key in checkpoint keys={list(obj.keys())}")
    else:
        if state_key not in obj:
            raise KeyError(f"Requested state_key={state_key!r} not in checkpoint keys={list(obj.keys())}")
        chosen_key = state_key

    raw_sd = obj[chosen_key]
    clean_sd = {}
    nonfinite = []
    for k, v in raw_sd.items():
        if k == "n_averaged":
            continue
        nk = _strip_prefix(k)
        if torch.is_tensor(v) and v.is_floating_point():
            if not torch.isfinite(v).all():
                nonfinite.append(nk)
        clean_sd[nk] = v
    if nonfinite:
        raise ValueError(f"Non-finite weights detected in {len(nonfinite)} tensors: {nonfinite[:5]}")

    if "config" not in obj or not isinstance(obj["config"], dict):
        raise KeyError("Checkpoint is missing 'config' dictionary required by KataGo exporter")
    cfg = dict(obj["config"])
    predict_q = bool(cfg.get("predict_q_values", False))

    # Validate against official KataGo Model(cfg, 19) before export (and optionally strip aux keys)
    py_dir = str(official_dir / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from katago.train.model_pytorch import Model

    ref_model = Model(cfg, 19)
    ref_keys = set(ref_model.state_dict().keys())
    extra_keys = sorted(set(clean_sd.keys()) - ref_keys)
    missing_keys = sorted(ref_keys - set(clean_sd.keys()))
    if missing_keys:
        raise ValueError(f"Checkpoint missing {len(missing_keys)} official KataGo keys: {missing_keys[:8]}")
    if extra_keys:
        if strip_extra_keys:
            for k in extra_keys:
                clean_sd.pop(k)
        else:
            raise ValueError(
                f"Checkpoint has {len(extra_keys)} extra non-KataGo keys (pass --strip-extra-keys to drop): {extra_keys[:8]}"
            )
    num_params = sum(int(p.numel()) for p in ref_model.parameters())

    # Check if we can pass original ckpt directly or write normalized temp ckpt
    needs_rewrite = (chosen_key != "model") or bool(extra_keys) or any(k != _strip_prefix(k) for k in raw_sd.keys())

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if needs_rewrite:
            tmp_ckpt = tmp / "normalized.ckpt"
            torch.save({"model": clean_sd, "config": cfg, "epoch": obj.get("epoch", 0)}, tmp_ckpt)
            export_ckpt = tmp_ckpt
        else:
            export_ckpt = ckpt_path

        cmd = [
            sys.executable,
            str(exporter),
            "-checkpoint", str(export_ckpt),
            "-export-dir", str(tmp),
            "-model-name", model_name,
            "-filename-prefix", model_name,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Official export_model_pytorch.py failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )

        bin_file = tmp / f"{model_name}.bin"
        if not bin_file.is_file():
            raise FileNotFoundError(f"Expected exported .bin file missing: {bin_file}")
        raw_bin = bin_file.read_bytes()

    # Verify KataGo binary header (supports v14/v15/v16/v17+ dynamically) and policy output channel count
    expected_version = int(cfg.get("version", getattr(ref_model, "version", 17)))
    header_parts = raw_bin.split(b"\n", 4)
    expected_header = [model_name.encode("ascii"), str(expected_version).encode("ascii"), b"22", b"19"]
    if header_parts[:4] != expected_header:
        raise ValueError(f"Unexpected KataGo .bin header: {header_parts[:4]} != {expected_header}")

    if expected_version >= 16:
        policy_out_ch = _extract_policy_channels_from_bin(raw_bin)
        expected_policy_ch = 4 if predict_q else 2
        if policy_out_ch != expected_policy_ch:
            raise ValueError(
                f"Policy head channel mismatch: exported {policy_out_ch}, expected {expected_policy_ch} (predict_q_values={predict_q})"
            )
    else:
        policy_out_ch = 2

    # Deterministic gzip compression (mtime=0) + round-trip check
    gz_bytes = gzip.compress(raw_bin, compresslevel=6, mtime=0)
    if gzip.decompress(gz_bytes) != raw_bin:
        raise RuntimeError("gzip round-trip verification failed!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gz_bytes)
    gz_sha = sha256_bytes(gz_bytes)
    raw_sha = sha256_bytes(raw_bin)

    meta = {
        "model_name": model_name,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "state_key": chosen_key,
        "stripped_extra_keys": extra_keys if strip_extra_keys else [],
        "output": str(out_path),
        "output_bytes": len(gz_bytes),
        "output_sha256": gz_sha,
        "raw_bin_bytes": len(raw_bin),
        "raw_bin_sha256": raw_sha,
        "katago_model_version": expected_version,
        "spatial_channels": 22,
        "global_channels": 19,
        "predict_q_values": predict_q,
        "policy_output_channels": policy_out_ch,
        "trunk_num_channels": int(cfg.get("trunk_num_channels", -1)),
        "num_blocks": len(cfg.get("block_kind", [])),
        "parameters": num_params,
        "epoch": obj.get("epoch"),
    }
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", type=Path, help="Input PyTorch .ckpt path")
    ap.add_argument("out", type=Path, help="Output KataGo .bin.gz path")
    ap.add_argument(
        "--official",
        type=Path,
        default=Path("/root/autodl-tmp/katago_se/official"),
        help="Path to KataGo official git repo",
    )
    ap.add_argument("--model-name", type=str, default=None, help="Model name embedded in KataGo header")
    ap.add_argument("--state-key", type=str, default="auto", help="Checkpoint state_dict key (auto|model|ema_model|swa_model)")
    ap.add_argument("--strip-extra-keys", action="store_true", help="Drop auxiliary non-KataGo training head keys")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON metadata output path")
    args = ap.parse_args()

    meta = export_nbt_ckpt(
        ckpt_path=args.ckpt,
        out_path=args.out,
        official_dir=args.official,
        model_name=args.model_name,
        state_key=args.state_key,
        strip_extra_keys=args.strip_extra_keys,
    )
    print(json.dumps(meta, indent=2), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
