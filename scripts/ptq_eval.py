#!/usr/bin/env python3
"""Paired Post-Training Quantization (PTQ) evaluator for KataGo checkpoints.

Evaluates simulated FP8 (static & dynamic per-token), NVFP4 (mixed FFN / mixed trunk / full),
and INT8 quantization on identical validation batches against the float baseline, reporting
exact `wsum`-weighted paired deltas across:
  p0loss, pacc1, vloss, oloss, smloss, leadloss (and total loss + Elo@p0).

Also reports:
  - 100% wrapper execution verification (every `blocks.*` linear & 1x1 bottleneck conv fired)
  - Dead & near-dead FFN hidden channel counts (matching `export_model_pytorch.py`)
  - Max activation magnitudes and INT8 `amax/clip` outlier ratios per layer kind
    (qk, v, out, ffn_up, ffn_down, bneck) to verify QK-Norm & Aurora outlier behavior.

Example:
  python3 scripts/ptq_eval.py \
      -ckpt b10qkn=/path/to/checkpoint.ckpt -use-swa \
      -data /mnt/disks/local_nvme/shuffled_tf3_all \
      --suite quick -bs 256 -batches 60 -out ptq_quick.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

# CRITICAL: disable all fused linear / 1x1-conv bypass paths BEFORE importing model_pytorch!
import quant_ops as Q

Q.disable_fused_linear_paths(disable_flex_attention=True)

import torch
from torch.amp import autocast

from katago.train import data_processing_pytorch, load_model
from katago.train.metrics_pytorch import Metrics

METRIC_KEYS: Tuple[str, ...] = (
    "p0loss",
    "pacc1",
    "vloss",
    "oloss",
    "smloss",
    "leadloss",
    "loss",
)


def build_suite(suite: str, custom_modes: Optional[str] = None) -> List[Tuple[str, Dict[str, Tuple[Any, Any]]]]:
    """Build list of `(label, cfg)` pairs for paired PTQ evaluation, always starting with `float`."""
    if custom_modes:
        configs: List[Tuple[str, Dict[str, Tuple[Any, Any]]]] = [("float", {})]
        for raw in custom_modes.split(","):
            m = raw.strip()
            if not m or m in ("float", "control"):
                continue
            configs.append((m, Q.mode_cfg(m)))
        return configs

    quick: List[Tuple[str, Dict[str, Tuple[Any, Any]]]] = [
        ("float", {}),
        ("fp8", Q.mode_cfg("fp8")),
        ("fp8_dyn", Q.mode_cfg("fp8_dyn")),
        ("fp4ffn", Q.mode_cfg("fp4ffn")),
        ("fp4ffn_static", Q.mode_cfg("fp4ffn_static")),
        ("fp4mix", Q.mode_cfg("fp4mix")),
        ("fp4", Q.mode_cfg("fp4")),
        ("int8", Q.mode_cfg("int8")),
        ("int8_keep_sens", Q.mode_cfg("int8_keep_sens")),
    ]
    if suite == "quick":
        return quick
    if suite != "full":
        raise ValueError(f"Unknown suite {suite!r}; expected 'quick' or 'full'")

    full = list(quick)
    full.append(("fp4 weights only", Q.all_kinds("fp4", None)))
    full.append(("fp4 activations only", Q.all_kinds(None, "fp4")))
    full.append(("fp4 W, fp8_dyn A", Q.all_kinds("fp4", "fp8_dyn")))
    full.append(("fp4 W, fp8 static A", Q.all_kinds("fp4", "fp8")))
    for k in Q.KINDS:
        full.append((f"fp4 only {k}", {k: ("fp4", "fp4")}))
    for k in Q.KINDS:
        full.append((f"fp8 only {k}", {k: ("fp8", "fp8")}))
    full.append(("W8 only (weights)", Q.all_kinds(8, None)))
    full.append(("A8 only (activations)", Q.all_kinds(None, 8)))
    for k in Q.KINDS:
        full.append((f"W8A8 only {k}", {k: (8, 8)}))
    full.append(("W4A8 all layers", Q.all_kinds(4, 8)))
    mixed_w4 = Q.all_kinds(8, 8)
    mixed_w4["ffn_up"] = (4, 8)
    mixed_w4["ffn_down"] = (4, 8)
    full.append(("W4A8 FFN, rest W8A8", mixed_w4))
    full.append(("W4 only (weights)", Q.all_kinds(4, None)))
    full.append(("ternary weights only", Q.all_kinds("t", None)))
    return full


def iter_batches(
    files: Sequence[str],
    bs: int,
    model: torch.nn.Module,
    pos_len: int,
    device: torch.device,
    max_batches: int,
):
    count = 0
    for batch in data_processing_pytorch.read_npz_training_data(
        list(files),
        bs,
        world_size=1,
        rank=0,
        pos_len=pos_len,
        device=device,
        randomize_symmetries=False,
        include_meta=model.get_has_metadata_encoder(),
        model_config=model.config,
        prefetch_depth=1,
    ):
        yield batch
        count += 1
        if count >= max_batches:
            return


def make_autocast_ctx(device: torch.device, use_bf16: bool):
    if use_bf16:
        return autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def eval_batch_metrics(
    model: torch.nn.Module,
    metrics_obj: Metrics,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
    has_meta: bool,
    metric_kwargs: Dict[str, Any],
) -> Dict[str, float]:
    input_meta = batch["metadataInputNC"] if has_meta else None
    with make_autocast_ctx(device, use_bf16):
        outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"], input_meta=input_meta)
    post = model.postprocess_output(outputs)
    m = metrics_obj.metrics_dict_batchwise(model, post, None, batch, **metric_kwargs)
    out: Dict[str, float] = {}
    for k in METRIC_KEYS:
        v = m[k + "_sum"]
        out[k + "_sum"] = float(v.detach().cpu().item() if isinstance(v, torch.Tensor) else v)
    wsum = m["wsum"]
    out["wsum"] = float(wsum.detach().cpu().item() if isinstance(wsum, torch.Tensor) else wsum)
    out["nsamp"] = float(m["nsamp"])
    return out


def calibrate_state(
    model: torch.nn.Module,
    st: Q.QuantState,
    calib_files: Sequence[str],
    bs: int,
    pos_len: int,
    device: torch.device,
    calib_batches: int,
    use_bf16: bool,
    verify_hooks: bool = True,
) -> Tuple[int, int, int]:
    """Run 'max' and 'hist' calibration passes and verify every wrapped layer executes."""
    model.eval()
    st.reset_calibration()
    st.ste = False
    st.gq = None
    has_meta = model.get_has_metadata_encoder()
    fired = 0
    total = len(st.kind)
    seen_batches = 0

    with torch.no_grad():
        for pass_mode in ("max", "hist"):
            st.mode = pass_mode
            batch_idx = 0
            for batch in iter_batches(calib_files, bs, model, pos_len, device, calib_batches):
                check_now = verify_hooks and pass_mode == "max" and batch_idx == 0
                if check_now:
                    st.reset_call_counts()
                    st.count_calls = True
                input_meta = batch["metadataInputNC"] if has_meta else None
                with make_autocast_ctx(device, use_bf16):
                    model(batch["binaryInputNCHW"], batch["globalInputNC"], input_meta=input_meta)
                if check_now:
                    st.count_calls = False
                    fired, total, missing = Q.verify_all_wrapped_layers_called(st)
                    if missing:
                        raise RuntimeError(
                            f"Quant wrapper bypass detected! Only {fired}/{total} wrapped blocks.* layers fired. "
                            f"First missing: {missing[:10]}"
                        )
                batch_idx += 1
            if pass_mode == "max":
                seen_batches = batch_idx
                if seen_batches == 0:
                    raise RuntimeError(
                        f"0 calibration batches read from {list(calib_files)} with bs={bs} "
                        "(check shard row count >= bs)."
                    )

    st.mode = "run"
    return seen_batches, fired, total


def parse_ckpt_arg(item: str) -> Tuple[str, str]:
    if "=" in item:
        tag, path = item.split("=", 1)
        return tag, path
    base = os.path.basename(item)
    tag = base[:-5] if base.endswith(".ckpt") else base
    return tag, item


def run_one(
    tag: str,
    ckpt_path: str,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    calib_files: Sequence[str],
    val_files: Sequence[str],
    configs: Sequence[Tuple[str, Dict[str, Tuple[Any, Any]]]],
) -> Dict[str, Any]:
    raw_model, swa_model, other = load_model.load_model(
        ckpt_path, use_swa=args.use_swa, device=device, pos_len=args.pos_len, verbose=False
    )
    model = swa_model if (args.use_swa and swa_model is not None) else raw_model
    if args.use_swa and swa_model is not None:
        del raw_model
    model.eval()

    st = Q.QuantState()
    wrapped_counts = Q.wrap_model_for_quant(model, st)
    total_wrapped = sum(wrapped_counts.values())
    nsamp_ckpt = int(other.get("train_state", {}).get("global_step_samples", 0))
    precision_str = "bf16" if use_bf16 else "fp32"
    print(
        f"== {tag}: {ckpt_path}  (swa={args.use_swa}, {precision_str}, "
        f"ckpt_samples={nsamp_ckpt / 1e6:.2f}M, wrapped={total_wrapped} {wrapped_counts})",
        flush=True,
    )

    # Dead FFN channel & output-channel diagnostics
    dead_ffn = Q.count_dead_ffn_channels(model)
    out_ch_metrics = Metrics.get_output_channel_metrics(model)
    print(
        f"   FFN channels: {dead_ffn['total_channels']} total across {dead_ffn['num_ffn_blocks']} blocks | "
        f"dead(<1e-15): {dead_ffn['dead_channels']} ({100.0 * dead_ffn['dead_frac']:.2f}%) | "
        f"near_dead(<1e-6): {dead_ffn['near_dead_channels']} ({100.0 * dead_ffn['near_dead_frac']:.2f}%) | "
        f"all_deadrows: {100.0 * out_ch_metrics['deadrows_batch']:.2f}%",
        flush=True,
    )

    # Calibration + wrapper verification
    t_cal = time.perf_counter()
    calib_n, fired, total = calibrate_state(
        model=model,
        st=st,
        calib_files=calib_files,
        bs=args.bs,
        pos_len=args.pos_len,
        device=device,
        calib_batches=args.calib,
        use_bf16=use_bf16,
        verify_hooks=True,
    )
    # Precompute clips for all evaluated configs AND INT8 (for outlier-ratio reporting)
    st.precompute_clips([cfg for _, cfg in configs] + [Q.all_kinds(8, 8)])
    act_stats = Q.summarize_activation_stats(st)
    print(
        f"   Calibration: {calib_n} batches ({calib_n * args.bs} rows) in {time.perf_counter() - t_cal:.1f}s | "
        f"hook verify: {fired}/{total} wrapped layers fired",
        flush=True,
    )
    for k, info in act_stats.items():
        ratio_txt = ""
        if "int8_amax_over_clip_max" in info:
            ratio_txt = (
                f" | amax/clip8 med={info['int8_amax_over_clip_median']:.2f} "
                f"max={info['int8_amax_over_clip_max']:.2f}"
            )
        print(
            f"   act[{k:8s}] ({info['count']:2d} layers): "
            f"min={info['min_amax']:.3f} med={info['median_amax']:.3f} max={info['max_amax']:.3f} "
            f"({info['max_layer']}){ratio_txt}",
            flush=True,
        )

    # Paired evaluation across all configs
    metrics_obj = Metrics(1, model)
    has_meta = model.get_has_metadata_encoder()
    has_intermediate = model.get_has_intermediate_head()
    metric_kwargs = Q.default_metric_kwargs(is_training=False, has_intermediate=has_intermediate)

    sums: Dict[str, Dict[str, float]] = {
        label: {k: 0.0 for k in METRIC_KEYS} for label, _ in configs
    }
    wsum_total = 0.0
    rows_total = 0
    batches_done = 0
    t_eval = time.perf_counter()

    with torch.no_grad():
        for batch in iter_batches(val_files, args.bs, model, args.pos_len, device, args.batches):
            batch_wsum: Optional[float] = None
            batch_nsamp: Optional[float] = None
            for label, cfg in configs:
                st.cfg = cfg
                bm = eval_batch_metrics(model, metrics_obj, batch, device, use_bf16, has_meta, metric_kwargs)
                for k in METRIC_KEYS:
                    sums[label][k] += bm[k + "_sum"]
                if batch_wsum is None:
                    batch_wsum = bm["wsum"]
                    batch_nsamp = bm["nsamp"]
            assert batch_wsum is not None and batch_nsamp is not None
            wsum_total += batch_wsum
            rows_total += int(round(batch_nsamp))
            batches_done += 1
        st.cfg = {}

    if batches_done == 0 or wsum_total <= 0.0:
        raise RuntimeError(
            f"0 usable evaluation batches (rows={rows_total}, wsum={wsum_total}) from {list(val_files)} with bs={args.bs}"
        )

    results: Dict[str, Dict[str, float]] = {}
    for label, _ in configs:
        results[label] = {k: sums[label][k] / wsum_total for k in METRIC_KEYS}

    base = results["float"]
    deltas: Dict[str, Dict[str, float]] = {}
    for label, _ in configs:
        if label == "float":
            continue
        d = {k: results[label][k] - base[k] for k in METRIC_KEYS}
        d["elo_at_p0"] = Q.format_elo_at_p0(d["p0loss"])
        deltas[label] = d

    eval_sec = time.perf_counter() - t_eval
    print(
        f"   Evaluated {batches_done} batches ({rows_total} rows, wsum={wsum_total:.1f}) in {eval_sec:.1f}s.",
        flush=True,
    )
    print(
        f"   float baseline: p0loss={base['p0loss']:.5f}  pacc1={base['pacc1']:.4f}  "
        f"vloss={base['vloss']:.5f}  oloss={base['oloss']:.5f}  "
        f"smloss={base['smloss']:.5f}  leadloss={base['leadloss']:.5f}",
        flush=True,
    )
    print(
        f"   {'configuration':24s} {'d_p0loss':>9s} {'d_pacc1':>8s} {'d_vloss':>9s} "
        f"{'d_oloss':>9s} {'d_smloss':>9s} {'d_lead':>9s} {'Elo@p0':>8s}",
        flush=True,
    )
    for label, _ in configs[1:]:
        d = deltas[label]
        print(
            f"   {label:24s} {d['p0loss']:+9.5f} {d['pacc1']:+8.4f} {d['vloss']:+9.5f} "
            f"{d['oloss']:+9.5f} {d['smloss']:+9.5f} {d['leadloss']:+9.5f} {d['elo_at_p0']:+8.1f}",
            flush=True,
        )

    Q.unwrap_model_for_quant(model)
    return {
        "ckpt": ckpt_path,
        "use_swa": bool(args.use_swa),
        "precision": precision_str,
        "ckpt_samples": nsamp_ckpt,
        "rows": rows_total,
        "wsum": wsum_total,
        "eval_batches": batches_done,
        "calib_batches": calib_n,
        "wrapped_counts": wrapped_counts,
        "wrapped_fired": fired,
        "wrapped_total": total,
        "dead_ffn": dead_ffn,
        "deadrows_batch": float(out_ch_metrics["deadrows_batch"]),
        "activation_stats": act_stats,
        "metrics": results,
        "deltas_vs_float": deltas,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired PTQ evaluation for KataGo checkpoints.")
    ap.add_argument("-ckpt", "--ckpt", action="append", required=True, help="Checkpoint path or tag=path (repeatable)")
    ap.add_argument("-use-swa", "--use-swa", action="store_true", default=False, help="Evaluate SWA weights from checkpoint")
    ap.add_argument("-data", "--data", required=True, help="Validation dir (with val/*.npz or *.npz) or .npz file")
    ap.add_argument("-calib-npz", "--calib-npz", action="append", default=None, help="Explicit calibration .npz path/dir/glob (repeatable)")
    ap.add_argument("--suite", "-suite", choices=["quick", "full"], default="quick", help="PTQ config suite (default: quick)")
    ap.add_argument("--modes", "-modes", default=None, help="Optional comma-separated mode list overriding --suite")
    ap.add_argument("-bs", "--bs", type=int, default=256, help="Batch size (default: 256)")
    ap.add_argument("-batches", "--batches", type=int, default=60, help="Number of validation batches (default: 60)")
    ap.add_argument("-calib", "--calib", type=int, default=16, help="Number of calibration batches (default: 16)")
    ap.add_argument("-pos-len", "--pos-len", type=int, default=19, help="Board size pos_len (default: 19)")
    ap.add_argument("-bf16", "--bf16", action="store_true", default=False, help="Force BF16 autocast (default on CUDA)")
    ap.add_argument("-fp32", "--fp32", action="store_true", default=False, help="Force FP32 (disables default CUDA BF16)")
    ap.add_argument("-device", "--device", default=None, help="Torch device (default: cuda if available else cpu)")
    ap.add_argument("-seed", "--seed", type=int, default=0, help="Random seed")
    ap.add_argument("-out", "--out", default=None, help="Output JSON file path")
    args = ap.parse_args()

    if args.bf16 and args.fp32:
        ap.error("Cannot pass both -bf16 and -fp32")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.fp32:
        use_bf16 = False
    elif args.bf16:
        use_bf16 = True
    else:
        use_bf16 = device.type == "cuda"

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    calib_files, val_files = Q.resolve_calib_and_val_files(args.data, args.calib_npz)
    configs = build_suite(args.suite, args.modes)

    out: Dict[str, Any] = {}
    for item in args.ckpt:
        tag, path = parse_ckpt_arg(item)
        out[tag] = run_one(tag, path, args, device, use_bf16, calib_files, val_files, configs)
        if args.out:
            out_dir = os.path.dirname(os.path.abspath(args.out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            tmp_path = args.out + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(out, f, indent=2)
            os.replace(tmp_path, args.out)


if __name__ == "__main__":
    main()
