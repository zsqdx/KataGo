#!/usr/bin/env python3
"""Low-LR Straight-Through Estimator (STE) Quantization-Aware Finetuning (QAT) for KataGo.

Supports single-GPU, CPU (smoke tests), and multi-GPU DDP (`-multi-gpus 0,1,2,3,4,5,6,7`)
with BF16 autocast (no GradScaler needed on Blackwell B200), optional `torch.compile`,
optional SWA during QAT, and paired before/after validation with post-QAT static scale
recalibration.

Saves clean KataGo-format `.ckpt` files (`model`, `swa_model`, `config`, `train_state`,
`metrics`) compatible with `refresh_batchnorm_stats.py` and `export_model_pytorch.py`.

Example (8x B200, 50M-sample NVFP4-FFN QAT fork from SWA checkpoint):
  python3 -u scripts/qat_finetune.py \
      -ckpt /path/to/checkpoint.ckpt -use-swa \
      -data /mnt/disks/local_nvme/shuffled_tf3_all \
      -traindata /mnt/disks/local_nvme/shuffled_tf3_all \
      -mode fp4ffn -samples 50000000 -bs 512 -lr 2e-5 -wd 0.0 \
      -multi-gpus 0,1,2,3,4,5,6,7 -bf16 -compile \
      -swa-period-samples 500000 -swa-scale 16 \
      -save-ckpt /path/to/qat_fp4ffn_50M.ckpt \
      -out /path/to/qat_fp4ffn_50M.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import inspect
import json
import math
import os
import random
import socket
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
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel
from torch.optim.swa_utils import AveragedModel

from katago.train import data_processing_pytorch, load_model, trainloop_helpers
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_autocast_ctx(device: torch.device, use_bf16: bool):
    if use_bf16:
        return autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def compute_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Linear warmup from 0 -> peak_lr, then cosine decay peak_lr -> min_lr_ratio * peak_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = peak_lr * min_lr_ratio
    return min_lr + (peak_lr - min_lr) * cosine


def build_adamw(model: torch.nn.Module, lr: float, wd: float, device: torch.device) -> torch.optim.Optimizer:
    decay_params: List[torch.nn.Parameter] = []
    nodecay_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if wd > 0.0 and p.ndim >= 2 and "norm" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": wd})
    if nodecay_params:
        groups.append({"params": nodecay_params, "weight_decay": 0.0})

    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.99)}
    if device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def make_clean_swa_state_dict(raw_model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Build a standard `AveragedModel`-compatible CPU state dict from `raw_model`."""
    sd: Dict[str, torch.Tensor] = {"n_averaged": torch.tensor(1, dtype=torch.int64)}
    for k, v in raw_model.state_dict().items():
        sd["module." + k] = v.detach().cpu().clone()
    return sd


def calibrate_model(
    model: torch.nn.Module,
    st: Q.QuantState,
    calib_files: Sequence[str],
    bs: int,
    pos_len: int,
    device: torch.device,
    calib_batches: int,
    use_bf16: bool,
    cfg: Dict[str, Tuple[Any, Any]],
    verify_hooks: bool = True,
) -> Tuple[int, int, int]:
    """Run 'max' and 'hist' calibration passes on `calib_files` and precompute static clips."""
    model.eval()
    st.reset_calibration()
    st.ste = False
    st.gq = None
    has_meta = model.get_has_metadata_encoder()
    fired = 0
    total = len(st.kind)
    seen = 0

    with torch.no_grad():
        for pass_mode in ("max", "hist"):
            st.mode = pass_mode
            gen = data_processing_pytorch.read_npz_training_data(
                list(calib_files),
                bs,
                world_size=1,
                rank=0,
                pos_len=pos_len,
                device=device,
                randomize_symmetries=False,
                include_meta=has_meta,
                model_config=model.config,
                prefetch_depth=1,
            )
            batch_idx = 0
            try:
                for batch in gen:
                    if batch_idx >= calib_batches:
                        break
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
            finally:
                gen.close()
            if pass_mode == "max":
                seen = batch_idx
                if seen == 0:
                    raise RuntimeError(
                        f"0 calibration batches read from {list(calib_files)} with bs={bs} "
                        "(check shard row count >= bs)."
                    )

    st.mode = "run"
    st.precompute_clips([cfg])
    return seen, fired, total


def evaluate_paired(
    model: torch.nn.Module,
    metrics_obj: Metrics,
    st: Q.QuantState,
    cfgs: Dict[str, Dict[str, Tuple[Any, Any]]],
    val_files: Sequence[str],
    bs: int,
    pos_len: int,
    device: torch.device,
    nbatches: int,
    use_bf16: bool,
) -> Dict[str, Any]:
    """Paired evaluation of `cfgs` on identical validation batches (`wsum`-weighted)."""
    model.eval()
    st.mode = "run"
    st.ste = False
    st.gq = None
    st.clear_wcache()
    has_meta = model.get_has_metadata_encoder()
    has_intermediate = model.get_has_intermediate_head()
    metric_kwargs = Q.default_metric_kwargs(is_training=False, has_intermediate=has_intermediate)

    sums: Dict[str, Dict[str, float]] = {k: {mk: 0.0 for mk in METRIC_KEYS} for k in cfgs}
    wsum_total = 0.0
    rows_total = 0
    batches_done = 0

    gen = data_processing_pytorch.read_npz_training_data(
        list(val_files),
        bs,
        world_size=1,
        rank=0,
        pos_len=pos_len,
        device=device,
        randomize_symmetries=False,
        include_meta=has_meta,
        model_config=model.config,
        prefetch_depth=1,
    )
    try:
        with torch.no_grad():
            for batch in gen:
                if batches_done >= nbatches:
                    break
                input_meta = batch["metadataInputNC"] if has_meta else None
                batch_wsum: Optional[float] = None
                batch_nsamp: Optional[float] = None
                for label, cfg in cfgs.items():
                    st.cfg = cfg
                    with make_autocast_ctx(device, use_bf16):
                        out = model(batch["binaryInputNCHW"], batch["globalInputNC"], input_meta=input_meta)
                    post = model.postprocess_output(out)
                    m = metrics_obj.metrics_dict_batchwise(model, post, None, batch, **metric_kwargs)
                    for mk in METRIC_KEYS:
                        v = m[mk + "_sum"]
                        sums[label][mk] += float(v.detach().cpu().item() if isinstance(v, torch.Tensor) else v)
                    if batch_wsum is None:
                        w = m["wsum"]
                        batch_wsum = float(w.detach().cpu().item() if isinstance(w, torch.Tensor) else w)
                        batch_nsamp = float(m["nsamp"])
                assert batch_wsum is not None and batch_nsamp is not None
                wsum_total += batch_wsum
                rows_total += int(round(batch_nsamp))
                batches_done += 1
    finally:
        gen.close()
        st.cfg = {}
        st.clear_wcache()

    if batches_done == 0 or wsum_total <= 0.0:
        raise RuntimeError(
            f"0 usable validation batches read from {list(val_files)} with evalbs={bs}."
        )

    metrics_out = {
        label: {mk: sums[label][mk] / wsum_total for mk in METRIC_KEYS}
        for label in cfgs
    }
    return {
        "rows": rows_total,
        "wsum": wsum_total,
        "batches": batches_done,
        "metrics": metrics_out,
    }


def format_eval_line(prefix: str, eval_res: Dict[str, Any]) -> str:
    parts = [f"{prefix} (rows={eval_res['rows']}, wsum={eval_res['wsum']:.1f}):"]
    for label, m in eval_res["metrics"].items():
        parts.append(
            f"  [{label}] p0loss={m['p0loss']:.5f} pacc1={m['pacc1']:.4f} "
            f"vloss={m['vloss']:.5f} oloss={m['oloss']:.5f} "
            f"smloss={m['smloss']:.5f} lead={m['leadloss']:.5f}"
        )
    return "\n".join(parts)


def save_katago_checkpoint(
    save_path: str,
    raw_model: torch.nn.Module,
    swa_model: Optional[AveragedModel],
    metrics_obj: Metrics,
    train_state: Dict[str, Any],
) -> None:
    """Save clean KataGo-format checkpoint loadable by refresh_batchnorm_stats.py & export_model_pytorch.py."""
    save_dir = os.path.dirname(os.path.abspath(save_path))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    model_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    if swa_model is not None:
        swa_sd = {k: v.detach().cpu().clone() for k, v in swa_model.state_dict().items()}
    else:
        swa_sd = make_clean_swa_state_dict(raw_model)

    state_dict: Dict[str, Any] = {
        "model": model_sd,
        "swa_model": swa_sd,
        "config": raw_model.config,
        "train_state": train_state,
        "metrics": metrics_obj.state_dict(),
    }
    tmp_path = save_path + ".tmp"
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, save_path)


def _worker(
    rank: int,
    world_size: int,
    gpu_ids: Optional[List[int]],
    master_addr: Optional[str],
    master_port: Optional[int],
    args: argparse.Namespace,
) -> None:
    is_ddp = world_size > 1
    if is_ddp:
        assert gpu_ids is not None
        gpu_id = gpu_ids[rank]
        if master_addr is not None:
            os.environ["MASTER_ADDR"] = master_addr
        if master_port is not None:
            os.environ["MASTER_PORT"] = str(master_port)
        torch.cuda.set_device(gpu_id)
        device = torch.device("cuda", gpu_id)
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(minutes=60),
        )
    else:
        if gpu_ids is not None and len(gpu_ids) == 1 and torch.cuda.is_available():
            torch.cuda.set_device(gpu_ids[0])
            device = torch.device("cuda", gpu_ids[0])
        elif args.device:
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

    try:
        torch.manual_seed(args.seed + rank)
        calib_files, val_files = Q.resolve_calib_and_val_files(args.data, args.calib_npz)
        train_files = Q.resolve_npz_files(args.traindata, default_subdir="train")
        if not train_files:
            raise FileNotFoundError(f"No training .npz files found under {args.traindata!r}")

        model_loaded, swa_loaded, other = load_model.load_model(
            args.ckpt, use_swa=args.use_swa, device=device, pos_len=args.pos_len, verbose=False
        )
        if args.use_swa and swa_loaded is not None:
            raw_model = swa_loaded
            del model_loaded
        else:
            raw_model = model_loaded

        if is_ddp:
            trainloop_helpers.align_conv1x1_weight_strides_for_ddp(raw_model)

        # Create SWA container BEFORE wrapping raw_model with quant closures so AveragedModel.deepcopy
        # never copies QuantState hooks into swa_model.module.
        swa_model: Optional[AveragedModel] = None
        if rank == 0 and args.swa_scale is not None:
            if args.swa_scale <= 0.0:
                raise ValueError(f"-swa-scale must be > 0, got {args.swa_scale}")
            new_factor = 1.0 / float(args.swa_scale)
            ema_avg = lambda avg_param, cur_param, num_averaged: avg_param + new_factor * (cur_param - avg_param)
            swa_model = AveragedModel(raw_model, avg_fn=ema_avg)

        st = Q.QuantState()
        wrapped_counts = Q.wrap_model_for_quant(raw_model, st)
        cfg = Q.mode_cfg(args.mode)
        eval_cfgs: Dict[str, Dict[str, Tuple[Any, Any]]] = (
            {"float": {}, args.mode: cfg} if cfg else {"float": {}}
        )

        # Training metrics object (world_size=1 for rank-0 eval; training uses loss_sum / bs)
        eval_metrics_obj = Metrics(1, raw_model)
        train_metrics_obj = Metrics(world_size, raw_model)
        if "metrics" in other:
            try:
                train_metrics_obj.load_state_dict(other["metrics"])
                eval_metrics_obj.load_state_dict(other["metrics"])
            except Exception:
                pass

        global_bs = args.bs * world_size
        total_steps = max(1, args.samples // global_bs)
        if args.warmup_steps is not None:
            warmup_steps = max(0, min(args.warmup_steps, total_steps))
        else:
            warmup_steps = int(round(total_steps * args.warmup_frac))
            if warmup_steps >= total_steps:
                warmup_steps = max(0, total_steps - 1)

        before_res: Optional[Dict[str, Any]] = None
        fired = 0
        total_wrapped = sum(wrapped_counts.values())
        if rank == 0:
            precision_str = "bf16" if use_bf16 else "fp32"
            print(
                f"== QAT start: ckpt={args.ckpt} (use_swa={args.use_swa}) mode={args.mode} gq={args.gq} "
                f"world_size={world_size} bs={args.bs} (global_bs={global_bs}) steps={total_steps} "
                f"samples={total_steps * global_bs} lr={args.lr} min_lr={args.lr * args.min_lr_ratio:.3e} "
                f"warmup={warmup_steps} wd={args.wd} {precision_str} compile={args.compile} "
                f"swa_scale={args.swa_scale} wrapped={total_wrapped} {wrapped_counts}",
                flush=True,
            )
            _, fired, total_wrapped = calibrate_model(
                raw_model,
                st,
                calib_files,
                args.evalbs,
                args.pos_len,
                device,
                args.calib_batches,
                use_bf16,
                cfg,
                verify_hooks=True,
            )
            print(f"   Calibration hook verify: {fired}/{total_wrapped} wrapped layers fired.", flush=True)
            before_batches = max(1, args.evalbatches)
            before_res = evaluate_paired(
                raw_model,
                eval_metrics_obj,
                st,
                eval_cfgs,
                val_files,
                args.evalbs,
                args.pos_len,
                device,
                before_batches,
                use_bf16,
            )
            print(format_eval_line("   BEFORE", before_res), flush=True)

        # Broadcast calibrated static scales (amax & clip) from rank 0 to all DDP ranks.
        if is_ddp:
            payload: List[Any] = [st.export_calibration() if rank == 0 else None]
            dist.broadcast_object_list(payload, src=0)
            if rank != 0:
                st.import_calibration(payload[0])
            dist.barrier()

        # Configure QAT forward/STE mode BEFORE optional compile + DDP wrapping.
        Q.get_fp4_tables(device)
        raw_model.train()
        st.mode = "run"
        st.cfg = cfg
        st.ste = bool(cfg)
        st.gq = None if args.gq == "none" else args.gq
        st.count_calls = False
        st.clear_wcache()

        compiled_model: torch.nn.Module = (
            torch.compile(raw_model, mode=args.compile_mode) if args.compile else raw_model
        )
        if is_ddp:
            assert gpu_ids is not None
            norm_kind = raw_model.get_norm_kind()
            train_model: torch.nn.Module = DistributedDataParallel(
                compiled_model,
                device_ids=[gpu_ids[rank]],
                output_device=gpu_ids[rank],
                broadcast_buffers=(norm_kind in ("brenorm", "fixbrenorm")),
                gradient_as_bucket_view=True,
                static_graph=True,
            )
        else:
            train_model = compiled_model

        opt = build_adamw(raw_model, lr=args.lr, wd=args.wd, device=device)
        has_meta = raw_model.get_has_metadata_encoder()
        has_intermediate = raw_model.get_has_intermediate_head()
        train_metric_kwargs = Q.default_metric_kwargs(is_training=True, has_intermediate=has_intermediate)

        t0 = time.perf_counter()
        step = 0
        pass_idx = 0
        samples_done = 0
        swa_sample_accum = 0
        run_p0 = 0.0
        run_v = 0.0
        run_loss = 0.0
        run_wsum = 0.0
        run_gnorm = 0.0
        run_steps = 0

        while step < total_steps:
            epoch_files = list(train_files)
            random.Random(args.seed + pass_idx).shuffle(epoch_files)
            pass_idx += 1

            gen = data_processing_pytorch.read_npz_training_data(
                epoch_files,
                args.bs,
                world_size=world_size,
                rank=rank,
                pos_len=args.pos_len,
                device=device,
                randomize_symmetries=True,
                include_meta=has_meta,
                model_config=raw_model.config,
                prefetch_depth=args.prefetch_depth,
            )
            batches_in_pass = 0
            try:
                for batch in gen:
                    batches_in_pass += 1
                    cur_lr = compute_lr(step, total_steps, args.lr, warmup_steps, args.min_lr_ratio)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                    input_meta = batch["metadataInputNC"] if has_meta else None
                    with make_autocast_ctx(device, use_bf16):
                        out = train_model(batch["binaryInputNCHW"], batch["globalInputNC"], input_meta=input_meta)
                    if not batch["valueTargetsNCHW"].is_contiguous():
                        batch["valueTargetsNCHW"] = batch["valueTargetsNCHW"].contiguous()
                    post = raw_model.postprocess_output(out)
                    m = train_metrics_obj.metrics_dict_batchwise(
                        raw_model, post, None, batch, **train_metric_kwargs
                    )
                    loss = m["loss_sum"] / float(args.bs)

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
                    opt.step()

                    step += 1
                    samples_done += global_bs

                    if swa_model is not None:
                        swa_sample_accum += global_bs
                        if swa_sample_accum >= args.swa_period_samples:
                            swa_sample_accum = 0
                            swa_model.update_parameters(raw_model)

                    if rank == 0:
                        w_val = float(m["wsum"].detach().cpu().item()) / float(world_size)
                        run_p0 += float(m["p0loss_sum"].detach().cpu().item())
                        run_v += float(m["vloss_sum"].detach().cpu().item())
                        run_loss += float(m["loss_sum"].detach().cpu().item())
                        run_wsum += w_val
                        run_gnorm += gnorm
                        run_steps += 1
                        if step % args.log_every == 0 or step == total_steps:
                            elapsed = max(time.perf_counter() - t0, 1e-6)
                            denom = max(run_wsum, 1e-12)
                            print(
                                f"   step {step:6d}/{total_steps} ({samples_done / 1e6:6.2f}M samp) | "
                                f"lr={cur_lr:.2e} | p0={run_p0 / denom:.5f} v={run_v / denom:.5f} "
                                f"loss={run_loss / denom:.5f} gnorm={run_gnorm / max(run_steps, 1):.3f} | "
                                f"{samples_done / elapsed:,.0f} samp/s",
                                flush=True,
                            )
                            run_p0 = run_v = run_loss = run_wsum = run_gnorm = 0.0
                            run_steps = 0

                    if step >= total_steps:
                        break
            finally:
                gen.close()

            if batches_in_pass == 0:
                raise RuntimeError(
                    f"Training pass yielded 0 batches from {len(epoch_files)} files with bs={args.bs}, "
                    f"world_size={world_size} (each shard needs >= bs * world_size = {global_bs} rows)."
                )

        train_sec = time.perf_counter() - t0
        if swa_model is not None and int(swa_model.n_averaged.item()) == 0:
            swa_model.update_parameters(raw_model)

        if is_ddp:
            dist.barrier()

        if rank == 0:
            # Post-QAT recalibration so static scales (fp8 / int8) match the adapted weights!
            calibrate_model(
                raw_model,
                st,
                calib_files,
                args.evalbs,
                args.pos_len,
                device,
                args.calib_batches,
                use_bf16,
                cfg,
                verify_hooks=False,
            )
            after_res = evaluate_paired(
                raw_model,
                eval_metrics_obj,
                st,
                eval_cfgs,
                val_files,
                args.evalbs,
                args.pos_len,
                device,
                args.evalbatches,
                use_bf16,
            )
            print(format_eval_line("   AFTER ", after_res), flush=True)

            after_swa_res: Optional[Dict[str, Any]] = None
            if swa_model is not None:
                swa_inner = swa_model.module
                swa_st = Q.QuantState()
                Q.wrap_model_for_quant(swa_inner, swa_st)
                calibrate_model(
                    swa_inner,
                    swa_st,
                    calib_files,
                    args.evalbs,
                    args.pos_len,
                    device,
                    args.calib_batches,
                    use_bf16,
                    cfg,
                    verify_hooks=False,
                )
                after_swa_res = evaluate_paired(
                    swa_inner,
                    eval_metrics_obj,
                    swa_st,
                    eval_cfgs,
                    val_files,
                    args.evalbs,
                    args.pos_len,
                    device,
                    args.evalbatches,
                    use_bf16,
                )
                Q.unwrap_model_for_quant(swa_inner)
                print(format_eval_line("   AFTER_SWA", after_swa_res), flush=True)

            # Print concise paired summary deltas
            if before_res is not None:
                bf = before_res["metrics"]["float"]
                af = after_res["metrics"]["float"]
                aq = after_res["metrics"].get(args.mode, af)
                bq = before_res["metrics"].get(args.mode, bf)
                print(
                    f"   SUMMARY ({args.mode}): "
                    f"d_p0(after_q - before_float)={aq['p0loss'] - bf['p0loss']:+.5f} "
                    f"(Elo@p0={Q.format_elo_at_p0(aq['p0loss'] - bf['p0loss']):+.1f}) | "
                    f"d_p0(after_q - after_float)={aq['p0loss'] - af['p0loss']:+.5f} "
                    f"(vs before_q - before_float={bq['p0loss'] - bf['p0loss']:+.5f}) | "
                    f"d_v(after_q - before_float)={aq['vloss'] - bf['vloss']:+.5f}",
                    flush=True,
                )

            # Save clean KataGo checkpoint
            if args.save_ckpt:
                train_state = dict(other.get("train_state", {}))
                base_samples = int(train_state.get("global_step_samples", 0))
                train_state["global_step_samples"] = base_samples + samples_done
                train_state["qat"] = {
                    "mode": args.mode,
                    "gq": args.gq,
                    "samples": samples_done,
                    "steps": total_steps,
                    "global_bs": global_bs,
                    "lr": float(args.lr),
                    "min_lr_ratio": float(args.min_lr_ratio),
                    "wd": float(args.wd),
                    "use_swa_init": bool(args.use_swa),
                    "swa_scale": (float(args.swa_scale) if args.swa_scale is not None else None),
                    "swa_n_averaged": (int(swa_model.n_averaged.item()) if swa_model is not None else 1),
                    "source_ckpt": os.path.abspath(args.ckpt),
                }
                save_katago_checkpoint(
                    args.save_ckpt, raw_model, swa_model, train_metrics_obj, train_state
                )
                print(f"   Saved QAT checkpoint: {args.save_ckpt}", flush=True)

            result_obj: Dict[str, Any] = {
                "ckpt": args.ckpt,
                "save_ckpt": args.save_ckpt,
                "use_swa_init": bool(args.use_swa),
                "mode": args.mode,
                "gq": args.gq,
                "samples": samples_done,
                "steps": total_steps,
                "world_size": world_size,
                "bs": args.bs,
                "global_bs": global_bs,
                "lr": args.lr,
                "min_lr_ratio": args.min_lr_ratio,
                "warmup_steps": warmup_steps,
                "wd": args.wd,
                "precision": "bf16" if use_bf16 else "fp32",
                "compile": bool(args.compile),
                "swa_scale": args.swa_scale,
                "swa_period_samples": args.swa_period_samples if args.swa_scale is not None else None,
                "seed": args.seed,
                "wrapped_counts": wrapped_counts,
                "wrapped_fired": fired,
                "wrapped_total": total_wrapped,
                "before": before_res,
                "after": after_res,
                "after_swa": after_swa_res,
                "minutes": train_sec / 60.0,
                "samples_per_sec": samples_done / max(train_sec, 1e-6),
            }
            print("RESULT " + json.dumps(result_obj), flush=True)
            if args.out:
                out_dir = os.path.dirname(os.path.abspath(args.out))
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                tmp_out = args.out + ".tmp"
                with open(tmp_out, "w") as f:
                    json.dump(result_obj, f, indent=2)
                os.replace(tmp_out, args.out)

        if is_ddp:
            dist.barrier()
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Low-LR STE QAT finetuning for KataGo checkpoints.")
    ap.add_argument("-ckpt", "--ckpt", required=True, help="Starting KataGo .ckpt path")
    ap.add_argument("-use-swa", "--use-swa", action="store_true", default=False, help="Initialize from SWA weights in -ckpt")
    ap.add_argument("-data", "--data", required=True, help="Validation dir (with val/*.npz or *.npz) or .npz file")
    ap.add_argument("-calib-npz", "--calib-npz", action="append", default=None, help="Explicit calibration .npz path/dir/glob")
    ap.add_argument("-traindata", "--traindata", required=True, help="Training dir (with train/*.npz or *.npz) or .npz file")
    ap.add_argument("-mode", "--mode", required=True, choices=list(Q.SUPPORTED_MODES), help="Quantization mode")
    ap.add_argument("-gq", "--gq", choices=["none", "tensor", "row"], default="none", help="Optional FP8 backward grad quant")
    ap.add_argument("-samples", "--samples", type=int, default=50000000, help="Total global training samples (default: 50M)")
    ap.add_argument("-bs", "--bs", type=int, default=256, help="Per-GPU batch size (default: 256)")
    ap.add_argument("-lr", "--lr", type=float, default=2e-5, help="Peak AdamW learning rate (default: 2e-5)")
    ap.add_argument("-min-lr-ratio", "--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor ratio (default: 0.1)")
    ap.add_argument("-warmup-frac", "--warmup-frac", type=float, default=0.05, help="Linear warmup fraction of steps (default: 0.05)")
    ap.add_argument("-warmup-steps", "--warmup-steps", type=int, default=None, help="Explicit linear warmup steps override")
    ap.add_argument("-wd", "--wd", type=float, default=0.0, help="AdamW weight decay (default: 0.0)")
    ap.add_argument("-grad-clip", "--grad-clip", type=float, default=5.0, help="Global grad norm clip (default: 5.0)")
    ap.add_argument("-bf16", "--bf16", action="store_true", default=False, help="Force BF16 autocast (default on CUDA, no GradScaler)")
    ap.add_argument("-fp32", "--fp32", action="store_true", default=False, help="Force FP32 (disables default CUDA BF16)")
    ap.add_argument("-compile", "--compile", action="store_true", default=False, help="Enable torch.compile on training model")
    ap.add_argument("-compile-mode", "--compile-mode", default="default", help="torch.compile mode (default: default)")
    ap.add_argument("-multi-gpus", "--multi-gpus", default=None, help="Comma-separated GPU IDs for DDP (e.g. 0,1,2,3,4,5,6,7)")
    ap.add_argument("-device", "--device", default=None, help="Single-process device override (e.g. cuda:0 or cpu)")
    ap.add_argument("-pos-len", "--pos-len", type=int, default=19, help="Board pos_len (default: 19)")
    ap.add_argument("-prefetch-depth", "--prefetch-depth", type=int, default=2, help="NPZ shard prefetch depth (default: 2)")
    ap.add_argument("-calib-batches", "--calib-batches", type=int, default=16, help="Calibration batches (default: 16)")
    ap.add_argument("-evalbatches", "--evalbatches", type=int, default=60, help="Validation batches before & after (default: 60)")
    ap.add_argument("-evalbs", "--evalbs", type=int, default=256, help="Validation & calibration batch size (default: 256)")
    ap.add_argument("-log-every", "--log-every", type=int, default=100, help="Log training stats every N steps")
    ap.add_argument("-swa-period-samples", "--swa-period-samples", type=int, default=500000, help="SWA update period in global samples")
    ap.add_argument("-swa-scale", "--swa-scale", type=float, default=None, help="Enable EMA SWA with factor 1/swa_scale (e.g. 16)")
    ap.add_argument("-save-ckpt", "--save-ckpt", default=None, help="Save final KataGo-format .ckpt to this path")
    ap.add_argument("-out", "--out", default=None, help="Write JSON results to this path")
    ap.add_argument("-seed", "--seed", type=int, default=0, help="Random seed (default: 0)")
    args = ap.parse_args()
    if args.bf16 and args.fp32:
        ap.error("Cannot pass both -bf16 and -fp32")
    return args


def main() -> None:
    args = parse_args()

    # Support either KataGo-style `-multi-gpus 0,1,...` spawn OR `torchrun` env vars.
    if args.multi_gpus is not None:
        gpu_ids = [int(x.strip()) for x in args.multi_gpus.split(",") if x.strip()]
        if not gpu_ids:
            raise ValueError(f"Empty -multi-gpus specification: {args.multi_gpus!r}")
        if len(gpu_ids) > 1:
            master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
            master_port = int(os.environ.get("MASTER_PORT", str(_find_free_port())))
            mp.set_start_method("spawn", force=True)
            mp.spawn(
                _worker,
                nprocs=len(gpu_ids),
                args=(len(gpu_ids), gpu_ids, master_addr, master_port, args),
            )
            return
        _worker(0, 1, gpu_ids, None, None, args)
        return

    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world > 1:
        env_rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", str(env_rank)))
        gpu_ids = list(range(env_world))
        gpu_ids[env_rank] = local_rank
        _worker(env_rank, env_world, gpu_ids, None, None, args)
        return

    _worker(0, 1, None, None, None, args)


if __name__ == "__main__":
    main()
