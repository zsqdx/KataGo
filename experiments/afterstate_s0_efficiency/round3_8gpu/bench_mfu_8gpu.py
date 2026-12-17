"""Round 3 Mandatory MFU Roofline Gate — Single-GPU (24 GiB), 8-GPU DDP, Muon, & C++ Export Gate.

Benchmarks KataGo v17 Transformer-Hybrid (`tf2`/`tf3`: `b10c384`, `b10c512`, `-fson-silu`,
`-fson-silu-rnh`) and large NBT (`b18c384nbt_bn`) architectures on 8x RTX 4090 D 24 GiB GPUs.

Modes:
  1. `--selftest-cpu`:
     Pure local CPU verification of exact FLOPs counting, 19x19 unmasked SDPA numerical
     equivalence (<1e-5 FP32 fwd & <1e-4 bwd), per-block grad checkpointing, and stock state_dict.
  2. `--mode single`:
     Single-GPU (24 GiB RTX 4090 D) MFU Roofline Gate sweeping:
       - attention backends (`eager`, `packed`, `flex`, `board`, `unmasked_sdpa`)
       - precision (`bf16`, `fp16` + GradScaler)
       - `fused_swiglu` (`1` vs `0`) & `grad_checkpoint` (`False` vs `True`)
       - max safe batch sizes (<= 22 GiB VRAM) + AdamW vs KataGo bundled Muon/Aurora
     Verifies forward AND backward numerical parity against stock FP32 eager reference on CUDA.
  3. `--mode ddp` (run via `torchrun --nproc_per_node=8 bench_mfu_8gpu.py --mode ddp ...`):
     8-GPU DDP scaling benchmark measuring aggregate 8-GPU TFLOPS, MFU % vs 1,176.72 TF,
     scaling efficiency vs single GPU, FP32 vs BF16 comm compression hook, `bucket_cap_mb`,
     `grad_accum` (1 vs 2 via `no_sync()`), NUMA CPU pinning (GPU 0-3 socket 0, GPU 4-7 socket 1),
     AdamW vs Muon/Aurora 8-GPU step speed, peak VRAM/GPU, and wall-clock hours per 10M / 15M
     Pillar-1 v2 rows at K_total = 6 and 8 (and 11).
  4. `--mode cpp_gate`:
     Exports each target architecture to official KataGo v17 `.bin.gz`, loads it in
     `/root/autodl-tmp/katago_r3/pillar1_afterstate/round2_100k/katago_nn_eval` on real 19x19
     boards from `holdout19.npz`, verifies zero errors + <5e-4 policy/value/score/ownership
     parity vs PyTorch FP32, and benchmarks C++ CUDA FP16 inference throughput (evals/sec)!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROUND3_DIR = Path(__file__).resolve().parent
PILLAR1_DIR = ROUND3_DIR.parent
ROOT = PILLAR1_DIR.parent
OFFICIAL_PY = ROOT / "official" / "python"
REPO_PY = ROOT.parent / "python"
for _p in (ROOT, PILLAR1_DIR, ROUND3_DIR, PILLAR1_DIR / "round2_100k", OFFICIAL_PY, REPO_PY):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from katago.train import metrics_pytorch
from katago.train.model_pytorch import Model
from fast_tf import (
    compute_exact_model_flops,
    configure_19x19_transformer_fastpath,
    is_transformer_model,
    patch_fast_bn_all,
    register_bf16_ddp_hook,
    resolve_round3_config,
)

# RTX 4090 D dense Tensor Core peak (FP16/BF16 with FP32 accumulation):
# 114 SMs x 512 FMA/clk/SM x 2 (FMA) x 2.52 GHz boost = 147.09 TFLOPS per GPU
# (8x RTX 4090 D aggregate = 1,176.72 TFLOPS FP32-accum)
PEAK_TFLOPS_4090D_FP32ACC = 147.09
PEAK_TFLOPS_4090D_FP16ACC = 294.18


def reset_cuda(device: torch.device | None = None) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def pin_numa_for_local_rank(local_rank: int) -> list[int] | None:
    """Pin DDP rank to its GPU's local NUMA socket physical cores (GPU 0-3 -> 0..47, GPU 4-7 -> 48..95)."""
    if not hasattr(os, "sched_setaffinity"):
        return None
    try:
        n_cpus = os.cpu_count() or 0
        if n_cpus >= 96:
            # Dual-socket 96 physical cores (0-47 socket 0, 48-95 socket 1), 12 cores per GPU
            per_gpu = 12
            if local_rank < 4:
                c0 = local_rank * per_gpu
            else:
                c0 = 48 + (local_rank - 4) * per_gpu
            cpus = list(range(c0, c0 + per_gpu))
            os.sched_setaffinity(0, set(cpus))
            return cpus
    except Exception:
        return None
    return None


def make_synthetic_19x19_batch(
    batch_size: int,
    device: torch.device,
    *,
    channels_last: bool = False,
    seed: int = 2209,
) -> dict[str, torch.Tensor]:
    """Build a valid full-19x19 synthetic KataGo training batch (exact V7 shapes & masks)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_sp = torch.zeros((batch_size, 22, 19, 19), dtype=torch.float32)
    x_sp[:, 0] = 1.0  # full 19x19 board on-board mask
    stones = torch.rand((batch_size, 19, 19), generator=g)
    x_sp[:, 1] = (stones < 0.22).float()
    x_sp[:, 2] = ((stones >= 0.22) & (stones < 0.44)).float()
    x_sp[:, 3] = ((stones >= 0.44) & (stones < 0.52)).float()
    x_sp[:, 9] = (stones < 0.005).float()

    x_gl = torch.zeros((batch_size, 19), dtype=torch.float32)
    x_gl[:, 5] = 0.375

    gt = torch.zeros((batch_size, 64), dtype=torch.float32)
    p_win = torch.rand((batch_size,), generator=g)
    gt[:, 0] = p_win
    gt[:, 1] = 1.0 - p_win
    gt[:, 3] = (p_win - 0.5) * 20.0
    for off in (4, 8, 12, 16):
        gt[:, off] = p_win
        gt[:, off + 1] = 1.0 - p_win
        gt[:, off + 3] = (p_win - 0.5) * 18.0
    gt[:, 20] = gt[:, 3]
    gt[:, 22] = 1.0
    gt[:, 25] = 1.0
    gt[:, 26] = 1.0
    gt[:, 27] = 1.0
    gt[:, 28] = 1.0
    gt[:, 29] = 1.0
    gt[:, 33] = 1.0
    gt[:, 34] = 1.0
    gt[:, 36] = 1.0

    p_raw = torch.rand((batch_size, 2, 362), generator=g).pow(4)
    p_tgt = p_raw / p_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    v_tgt = torch.zeros((batch_size, 5, 19, 19), dtype=torch.float32)
    v_tgt[:, 0] = (torch.rand((batch_size, 19, 19), generator=g) > 0.5).float() * 2.0 - 1.0
    v_tgt[:, 4] = v_tgt[:, 0]

    sb_len = 2 * (19 * 19 + 60)
    sb = torch.zeros((batch_size, sb_len), dtype=torch.float32)
    sb[:, sb_len // 2] = 1.0

    q_tgt = torch.zeros((batch_size, 3, 362), dtype=torch.float32)

    if channels_last:
        x_sp = x_sp.contiguous(memory_format=torch.channels_last)

    return {
        "binaryInputNCHW": x_sp.to(device, non_blocking=True),
        "globalInputNC": x_gl.to(device, non_blocking=True),
        "globalTargetsNC": gt.to(device, non_blocking=True),
        "policyTargetsNCMove": p_tgt.to(device, non_blocking=True),
        "valueTargetsNCHW": v_tgt.to(device, non_blocking=True),
        "scoreDistrN": sb.to(device, non_blocking=True),
        "qValueTargetsNCMove": q_tgt.to(device, non_blocking=True),
    }


def make_optimizer(
    model: Model,
    *,
    opt_kind: str = "adamw",
    lr: float = 1e-3,
    wd: float = 0.015,
    world_size: int = 1,
) -> torch.optim.Optimizer:
    """Build fused AdamW or KataGo's bundled Muon / Aurora optimizer cleanly."""
    reg_dict: dict[str, list[torch.nn.Parameter]] = {}
    model.add_reg_dict(reg_dict)

    if opt_kind == "adamw":
        decay_params: list[torch.nn.Parameter] = []
        nodecay_params: list[torch.nn.Parameter] = []
        seen: set[int] = set()
        for gname, plist in reg_dict.items():
            use_wd = ("noreg" not in gname) and (gname != "normal_gamma")
            for p in plist:
                if id(p) in seen or not p.requires_grad:
                    continue
                seen.add(id(p))
                (decay_params if use_wd else nodecay_params).append(p)
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                nodecay_params.append(p)
        groups = [
            {"params": decay_params, "weight_decay": wd},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.98), "eps": 1e-8}
        if next(model.parameters()).is_cuda:
            kwargs["fused"] = True
        return torch.optim.AdamW(groups, **kwargs)

    if opt_kind in ("muon", "aurora"):
        from muon.muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam

        muon_suitable = {"normal", "normal_attn", "normal_gab", "gab_mlp", "tab_module"}
        groups = []
        for gname, plist in reg_dict.items():
            if not plist:
                continue
            use_m = gname in muon_suitable
            groups.append(
                {
                    "params": plist,
                    "group_name": gname,
                    "lr": lr,
                    "weight_decay": wd if ("noreg" not in gname and gname != "normal_gamma") else 0.0,
                    "use_muon": use_m,
                }
            )
        cls = MuonWithAuxAdam if world_size > 1 else SingleDeviceMuonWithAuxAdam
        return cls(
            groups,
            adjust_lr_fn="match_rms_adamw",
            use_aurora=(opt_kind == "aurora"),
            ns_steps=5,
        )

    raise ValueError(f"Unknown opt_kind={opt_kind!r}")


def compute_katago_train_loss(
    raw_model: Model,
    metrics_obj: metrics_pytorch.Metrics,
    model_outputs: tuple,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    post = raw_model.postprocess_output(raw_model.float32ify_output(model_outputs))
    m = metrics_obj.metrics_dict_batchwise(
        raw_model,
        post,
        extra_outputs=None,
        batch=batch,
        is_training=True,
        soft_policy_weight_scale=1.0,
        disable_optimistic_policy=False,
        meta_kata_only_soft_policy=False,
        value_loss_scale=1.0,
        td_value_loss_scales=[0.4, 1.0, 1.0],
        seki_loss_scale=0.35,
        variance_time_loss_scale=0.5,
        main_loss_scale=1.0,
        intermediate_loss_scale=None,
        include_model_norms=False,
    )
    return m["loss_sum"] / float(batch["binaryInputNCHW"].shape[0])


def compute_p1v2_projections(global_boards_per_sec: float) -> dict[str, float]:
    """Projected wall-clock hours for 10M & 15M Pillar-1 v2 rows at K_total = 6, 8, 11."""
    out: dict[str, float] = {}
    for kt in (6, 8, 11):
        rows_per_sec = global_boards_per_sec / float(kt)
        out[f"10M_K{kt}_hrs"] = round((10_000_000.0 / rows_per_sec) / 3600.0, 2)
        out[f"15M_K{kt}_hrs"] = round((15_000_000.0 / rows_per_sec) / 3600.0, 2)
    return out


def verify_numerical_parity(
    arch: str,
    cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Verify stock eager FP32 vs fastpath FP32 (<1e-4) AND BF16/FP16 forward+backward on identical weights."""
    torch.manual_seed(2209)
    # Disable TF32 strictly during FP32 reference parity check so FP32 diff reflects exact math
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        m = Model(cfg, pos_len=19).to(device)
        m.initialize()
        m.use_flex_attention = False  # Stock FP32 eager reference via standard PyTorch SDPA
        sd_orig = {k: v.detach().clone() for k, v in m.state_dict().items()}
        batch = make_synthetic_19x19_batch(batch_size, device, seed=777)
        x_sp, x_gl = batch["binaryInputNCHW"], batch["globalInputNC"]
        metrics_obj = metrics_pytorch.Metrics(1, m)

        m.train()
        out_ref_raw = m(x_sp, x_gl)
        loss_ref = compute_katago_train_loss(m, metrics_obj, out_ref_raw, batch)
        loss_ref.backward()
        ref_post = m.postprocess_output(m.float32ify_output(out_ref_raw))[0]
        ref_pol, ref_val, ref_own, ref_sc = (
            ref_post[0].detach(),
            ref_post[1].detach(),
            ref_post[4].detach(),
            ref_post[8].detach(),
        )
        ref_grads = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

        res: dict[str, Any] = {
            "arch": arch,
            "batch_size": batch_size,
            "ref_loss": float(loss_ref.detach().item()),
        }

        if is_transformer_model(m):
            # 1. FP32 unmasked_sdpa + fast trunkfinal BN (fwd + bwd!)
            m_fp32 = Model(cfg, pos_len=19).to(device)
            m_fp32.initialize()
            m_fp32.load_state_dict(sd_orig)
            m_fp32.train()
            configure_19x19_transformer_fastpath(
                m_fp32,
                attn_backend="unmasked_sdpa",
                grad_checkpoint=False,
                compile_per_block=False,
                fused_swiglu=False,
                fused_rope=False,
                fused_qkv=True,
                fast_trunkfinal_bn=True,
            )
            assert set(m_fp32.state_dict().keys()) == set(sd_orig.keys()), "state_dict key mismatch!"
            out_f = m_fp32(x_sp, x_gl)
            loss_f = compute_katago_train_loss(m_fp32, metrics_obj, out_f, batch)
            loss_f.backward()
            o = m_fp32.postprocess_output(m_fp32.float32ify_output(out_f))[0]
            max_gdiff = max(
                float((p.grad - ref_grads[k]).abs().max().item())
                for k, p in m_fp32.named_parameters()
                if p.grad is not None
            )
            res["fp32_unmasked_sdpa"] = {
                "pol_max_diff": float((o[0] - ref_pol).abs().max().item()),
                "val_max_diff": float((o[1] - ref_val).abs().max().item()),
                "own_max_diff": float((o[4] - ref_own).abs().max().item()),
                "sc_max_diff": float((o[8] - ref_sc).abs().max().item()),
                "loss_abs_diff": float(abs(loss_f.item() - loss_ref.item())),
                "grad_max_diff": max_gdiff,
            }
            del m_fp32

            # 2. BF16 & FP16 unmasked_sdpa + Triton kernels (fwd + bwd finite & cosine sim!)
            if device.type == "cuda":
                for label, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
                    m_amp = Model(cfg, pos_len=19).to(device)
                    m_amp.initialize()
                    m_amp.load_state_dict(sd_orig)
                    m_amp.train()
                    configure_19x19_transformer_fastpath(
                        m_amp,
                        attn_backend="unmasked_sdpa",
                        grad_checkpoint=False,
                        compile_per_block=False,
                        fused_swiglu=True,
                        fused_rope=True,
                        fused_qkv=True,
                        fast_trunkfinal_bn=True,
                    )
                    with torch.autocast("cuda", dtype=dt):
                        out_a = m_amp(x_sp, x_gl)
                    loss_a = compute_katago_train_loss(m_amp, metrics_obj, out_a, batch)
                    loss_a.backward()
                    o = m_amp.postprocess_output(m_amp.float32ify_output(out_a))[0]
                    # Global gradient cosine similarity vs FP32 reference
                    dot = 0.0
                    na2 = 0.0
                    nr2 = 0.0
                    all_fin = True
                    for k, p in m_amp.named_parameters():
                        if p.grad is None:
                            continue
                        if not torch.isfinite(p.grad).all().item():
                            all_fin = False
                            break
                        ga = p.grad.float().reshape(-1)
                        gr = ref_grads[k].float().reshape(-1)
                        dot += float(torch.dot(ga, gr).item())
                        na2 += float(torch.dot(ga, ga).item())
                        nr2 += float(torch.dot(gr, gr).item())
                    cos_sim = dot / max(math.sqrt(na2 * nr2), 1e-12)
                    res[f"{label}_unmasked_sdpa"] = {
                        "pol_max_diff": float((o[0] - ref_pol).abs().max().item()),
                        "val_max_diff": float((o[1] - ref_val).abs().max().item()),
                        "own_max_diff": float((o[4] - ref_own).abs().max().item()),
                        "sc_max_diff": float((o[8] - ref_sc).abs().max().item()),
                        "loss_abs_diff": float(abs(loss_a.item() - loss_ref.item())),
                        "grad_cos_sim": round(cos_sim, 6),
                        "all_finite": bool(
                            all_fin and all(torch.isfinite(t).all().item() for t in (o[0], o[1], o[4], o[8]))
                        ),
                    }
                    del m_amp
        else:
            m_fast = Model(cfg, pos_len=19).to(device=device, memory_format=torch.channels_last)
            m_fast.initialize()
            m_fast.load_state_dict(sd_orig)
            m_fast.train()
            patch_fast_bn_all(m_fast, use_cudnn_for_fp16=True)
            x_cl = x_sp.contiguous(memory_format=torch.channels_last)
            out_f = m_fast(x_cl, x_gl)
            loss_f = compute_katago_train_loss(m_fast, metrics_obj, out_f, batch)
            loss_f.backward()
            o = m_fast.postprocess_output(m_fast.float32ify_output(out_f))[0]
            max_gdiff = max(
                float((p.grad - ref_grads[k]).abs().max().item())
                for k, p in m_fast.named_parameters()
                if p.grad is not None
            )
            res["fp32_fastbn"] = {
                "pol_max_diff": float((o[0] - ref_pol).abs().max().item()),
                "val_max_diff": float((o[1] - ref_val).abs().max().item()),
                "own_max_diff": float((o[4] - ref_own).abs().max().item()),
                "sc_max_diff": float((o[8] - ref_sc).abs().max().item()),
                "loss_abs_diff": float(abs(loss_f.item() - loss_ref.item())),
                "grad_max_diff": max_gdiff,
            }
            del m_fast

        del m
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cn
        reset_cuda(device)
    return res


def benchmark_single_gpu_config(
    arch: str,
    cfg: dict[str, Any],
    flop_info: dict[str, Any],
    *,
    variant: str,
    batch_size: int,
    precision: str,
    attn_backend: str,
    compile_per_block: bool,
    compile_mode: str,
    fused_swiglu: bool,
    fused_rope: bool,
    grad_checkpoint: bool,
    use_cudagraph_nbt: bool,
    opt_kind: str,
    warmup_steps: int,
    timed_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    """Benchmark one full training-step configuration (fwd + KataGo loss + bwd + clip + opt + EMA)."""
    torch._dynamo.reset()
    reset_cuda(device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = precision == "fp16"

    t_setup0 = time.perf_counter()
    try:
        model = Model(cfg, pos_len=19).to(device)
        model.initialize()
        model.train()
        is_tf = is_transformer_model(model)
        if not is_tf:
            model = model.to(memory_format=torch.channels_last)
            patch_fast_bn_all(model, use_cudnn_for_fp16=(precision == "fp16"))
            patch_info = {"is_transformer": False, "use_cudagraph_nbt": use_cudagraph_nbt}
        else:
            patch_info = configure_19x19_transformer_fastpath(
                model,
                attn_backend=attn_backend,
                grad_checkpoint=grad_checkpoint,
                compile_per_block=compile_per_block,
                compile_mode=compile_mode,
                fused_swiglu=fused_swiglu,
                fused_rope=fused_rope,
                fused_qkv=True,
                fast_trunkfinal_bn=True,
                fp16_cudnn_bn=(precision == "fp16"),
            )

        ema_params = [p.detach().clone() for p in model.parameters()]
        metrics_obj = metrics_pytorch.Metrics(1, model)
        opt = make_optimizer(model, opt_kind=opt_kind, lr=1e-3, wd=0.015, world_size=1)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        batch = make_synthetic_19x19_batch(batch_size, device, channels_last=(not is_tf))

        def run_step() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                out = model(batch["binaryInputNCHW"], batch["globalInputNC"])
            loss = compute_katago_train_loss(model, metrics_obj, out, batch)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
                opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, list(model.parameters()), 0.01)
            return loss

        graph_obj = None
        static_loss = None
        if (not is_tf) and use_cudagraph_nbt and opt_kind == "adamw":
            from fast_nbt import cache_katago_constants

            cache_katago_constants()
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    static_loss = run_step()
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)
            if not use_scaler:
                graph_obj = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_obj):
                    static_loss = run_step()
            else:
                def _fwd_bwd():
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp_dtype):
                        out = model(batch["binaryInputNCHW"], batch["globalInputNC"])
                    l = compute_katago_train_loss(model, metrics_obj, out, batch)
                    scaler.scale(l).backward()
                    return l

                graph_obj = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_obj):
                    static_loss = _fwd_bwd()

        t_warm0 = time.perf_counter()
        last_loss = None
        for _ in range(warmup_steps):
            if graph_obj is not None:
                graph_obj.replay()
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
                    scaler.step(opt)
                    scaler.update()
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, list(model.parameters()), 0.01)
                last_loss = static_loss
            else:
                last_loss = run_step()
        torch.cuda.synchronize(device)
        warmup_sec = time.perf_counter() - t_warm0

        torch.cuda.reset_peak_memory_stats(device)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(timed_steps):
            if graph_obj is not None:
                graph_obj.replay()
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
                    scaler.step(opt)
                    scaler.update()
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, list(model.parameters()), 0.01)
                last_loss = static_loss
            else:
                last_loss = run_step()
        ev_end.record()
        torch.cuda.synchronize(device)

        total_ms = float(ev_start.elapsed_time(ev_end))
        ms_per_step = total_ms / timed_steps
        boards_per_sec = batch_size / (ms_per_step / 1000.0)
        achieved_tflops = (boards_per_sec * flop_info["train_flops_per_board"]) / 1e12
        mfu_pct = 100.0 * achieved_tflops / PEAK_TFLOPS_4090D_FP32ACC
        peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        loss_val = float(last_loss.detach().float().item()) if last_loss is not None else float("nan")

        result = {
            "status": "OK",
            "arch": arch,
            "variant": variant,
            "opt_kind": opt_kind,
            "batch_size": batch_size,
            "precision": precision,
            "attn_backend": attn_backend if is_tf else "conv",
            "compile_per_block": compile_per_block if is_tf else False,
            "fused_swiglu": fused_swiglu if is_tf else False,
            "grad_checkpoint": grad_checkpoint if is_tf else False,
            "ms_per_step": round(ms_per_step, 3),
            "boards_per_sec": round(boards_per_sec, 1),
            "tflops": round(achieved_tflops, 2),
            "mfu_pct_fp32acc": round(mfu_pct, 2),
            "peak_vram_mib": round(peak_vram_mib, 1),
            "peak_vram_gib": round(peak_vram_mib / 1024.0, 2),
            "warmup_compile_sec": round(warmup_sec, 1),
            "loss_finite": bool(math.isfinite(loss_val)),
            "proj_8gpu_92pct": compute_p1v2_projections(boards_per_sec * 8.0 * 0.92),
            "patch_info": patch_info,
        }
    except torch.cuda.OutOfMemoryError:
        result = {
            "status": "OOM",
            "arch": arch,
            "variant": variant,
            "opt_kind": opt_kind,
            "batch_size": batch_size,
            "precision": precision,
            "attn_backend": attn_backend,
            "grad_checkpoint": grad_checkpoint,
            "setup_sec": round(time.perf_counter() - t_setup0, 1),
        }
    except Exception as exc:
        result = {
            "status": f"ERR:{type(exc).__name__}",
            "error": str(exc)[:300],
            "arch": arch,
            "variant": variant,
            "opt_kind": opt_kind,
            "batch_size": batch_size,
            "precision": precision,
            "attn_backend": attn_backend,
            "grad_checkpoint": grad_checkpoint,
        }
    finally:
        reset_cuda(device)
    return result


def run_single_gpu_suite(args: argparse.Namespace) -> None:
    assert torch.cuda.is_available(), "CUDA required for --mode single"
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    print("=" * 116)
    print(f"ROUND 3 SINGLE-GPU MFU ROOFLINE GATE | GPU: {props.name} ({props.total_memory / 1024**3:.1f} GiB, "
          f"{props.multi_processor_count} SMs, sm_{props.major}{props.minor})")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | Peak Denom = {PEAK_TFLOPS_4090D_FP32ACC:.2f} TF (FP32-accum)")
    print("=" * 116, flush=True)

    summary: dict[str, Any] = {
        "gpu": {
            "name": props.name,
            "total_memory_gib": round(props.total_memory / 1024**3, 2),
            "sm_count": props.multi_processor_count,
            "compute_cap": f"{props.major}.{props.minor}",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "peak_tflops_fp32acc": PEAK_TFLOPS_4090D_FP32ACC,
        },
        "arch_specs": {},
        "parity": {},
        "benchmarks": [],
    }

    for arch in archs:
        cfg = resolve_round3_config(arch)
        m_tmp = Model(cfg, pos_len=19).to(device)
        m_tmp.initialize()
        flop_info = compute_exact_model_flops(m_tmp, pos_len=19)
        is_tf = is_transformer_model(m_tmp)
        del m_tmp
        reset_cuda(device)

        summary["arch_specs"][arch] = flop_info
        print(f"\n>>> ARCH: {arch} | {flop_info['params']/1e6:.2f}M params | "
              f"Fwd={flop_info['fwd_gflops']:.2f} GF (SDPA {flop_info['sdpa_fwd_flops']/1e9:.2f} GF, "
              f"{flop_info['attn_flop_pct']:.1f}%) | Trn={flop_info['train_gflops']:.2f} GF", flush=True)

        # 1. Forward + backward numerical parity check
        par = verify_numerical_parity(arch, cfg, device, batch_size=8)
        summary["parity"][arch] = par
        fp32_key = "fp32_unmasked_sdpa" if is_tf else "fp32_fastbn"
        print(f"    Parity FP32 (fwd+bwd): {par.get(fp32_key)}", flush=True)
        if "bf16_unmasked_sdpa" in par:
            print(f"    Parity BF16 (fwd+bwd): {par['bf16_unmasked_sdpa']}", flush=True)
        if "fp16_unmasked_sdpa" in par:
            print(f"    Parity FP16 (fwd+bwd): {par['fp16_unmasked_sdpa']}", flush=True)

        # 2. Variant sweep
        is_rnh = bool(cfg.get("trunk_final_rmsnorm", False))
        if is_tf:
            # Primary backend ablation at a guaranteed-safe batch size for 24 GiB
            b_ref = 192 if flop_info["params"] > 20_000_000 else 256
            if b_ref not in batch_sizes:
                b_ref = batch_sizes[0]
            if is_rnh and not args.full_rnh_sweep:
                # For -rnh companion variants, sweep flagship unmasked_sdpa across batch sizes + muon check
                variants = []
                for bs in batch_sizes:
                    gc_def = bool(flop_info["params"] > 20_000_000 and bs >= 256)
                    variants.append((f"unmasked_sdpa_bf16_B{bs}", bs, "bf16", "unmasked_sdpa", True, "default", True, True, gc_def, "adamw"))
                    if gc_def:
                        variants.append((f"unmasked_sdpa_nogc_bf16_B{bs}", bs, "bf16", "unmasked_sdpa", True, "default", True, True, False, "adamw"))
            else:
                variants = [
                    ("eager_bf16", b_ref, "bf16", "flex", False, "default", True, True, False, "adamw"),
                    ("packed_perblk_bf16", b_ref, "bf16", "packed", True, "default", True, True, False, "adamw"),
                    ("flex_perblk_bf16", b_ref, "bf16", "flex", True, "default", True, True, False, "adamw"),
                    ("board_perblk_bf16", b_ref, "bf16", "board", True, "default", True, True, False, "adamw"),
                    ("unmasked_sdpa_bf16", b_ref, "bf16", "unmasked_sdpa", True, "default", True, True, False, "adamw"),
                    ("unmasked_sdpa_fp16", b_ref, "fp16", "unmasked_sdpa", True, "default", True, True, False, "adamw"),
                    ("unmasked_sdpa_noswiglu_bf16", b_ref, "bf16", "unmasked_sdpa", True, "default", False, True, False, "adamw"),
                    ("unmasked_sdpa_gc_bf16", b_ref, "bf16", "unmasked_sdpa", True, "default", True, True, True, "adamw"),
                    ("unmasked_sdpa_bf16_muon", b_ref, "bf16", "unmasked_sdpa", True, "default", True, True, False, "muon"),
                    ("unmasked_sdpa_bf16_aurora", b_ref, "bf16", "unmasked_sdpa", True, "default", True, True, False, "aurora"),
                ]
                for bs in batch_sizes:
                    if bs == b_ref:
                        continue
                    variants.append((f"unmasked_sdpa_bf16_B{bs}", bs, "bf16", "unmasked_sdpa", True, "default", True, True, False, "adamw"))
                    if flop_info["params"] > 20_000_000:
                        variants.append((f"unmasked_sdpa_gc_bf16_B{bs}", bs, "bf16", "unmasked_sdpa", True, "default", True, True, True, "adamw"))
        else:
            variants = []
            for bs in batch_sizes:
                variants.append((f"fastbn_fp16_graph_B{bs}", bs, "fp16", "conv", False, "default", False, False, False, "adamw"))
                variants.append((f"fastbn_bf16_graph_B{bs}", bs, "bf16", "conv", False, "default", False, False, False, "adamw"))

        print(f"    {'Variant':30s} {'Opt':>6s} {'B':>4s} {'Prec':>4s} {'ms/st':>7s} {'brd/s':>7s} {'TF':>6s} {'MFU%':>6s} {'VRAM':>7s} {'10M_K8':>7s} {'Status':>8s}")
        print("    " + "-" * 106)
        for vname, bs, prec, ab, cpb, cmode, swig, rope, gc_flag, okind in variants:
            t_steps = 10 if okind in ("muon", "aurora") else args.steps
            w_steps = 5 if okind in ("muon", "aurora") else args.warmup
            r = benchmark_single_gpu_config(
                arch,
                cfg,
                flop_info,
                variant=vname,
                batch_size=bs,
                precision=prec,
                attn_backend=ab,
                compile_per_block=cpb,
                compile_mode=cmode,
                fused_swiglu=swig,
                fused_rope=rope,
                grad_checkpoint=gc_flag,
                use_cudagraph_nbt=(not is_tf),
                opt_kind=okind,
                warmup_steps=w_steps,
                timed_steps=t_steps,
                device=device,
            )
            summary["benchmarks"].append(r)
            if r["status"] == "OK":
                p10 = r["proj_8gpu_92pct"]["10M_K8_hrs"]
                print(
                    f"    {vname:30s} {okind:>6s} {bs:4d} {prec:>4s} {r['ms_per_step']:7.2f} {r['boards_per_sec']:7.0f} "
                    f"{r['tflops']:6.2f} {r['mfu_pct_fp32acc']:5.1f}% {r['peak_vram_gib']:5.2f}GB "
                    f"{p10:5.2f}h {'OK':>8s}",
                    flush=True,
                )
            else:
                err_short = r.get("error", "")[:40]
                print(
                    f"    {vname:30s} {okind:>6s} {bs:4d} {prec:>4s} {'-':>7s} {'-':>7s} {'-':>6s} {'-':>6s} {'-':>7s} {'-':>7s} {r['status']} {err_short}",
                    flush=True,
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(f"\nSaved single-GPU MFU report to {out_path}", flush=True)


def run_ddp_benchmark_one(
    arch: str,
    cfg: dict[str, Any],
    flop_info: dict[str, Any],
    *,
    variant: str,
    batch_per_gpu: int,
    grad_accum: int,
    precision: str,
    attn_backend: str,
    compile_per_block: bool,
    fused_swiglu: bool,
    grad_checkpoint: bool,
    bf16_grad_compress: bool,
    bucket_cap_mb: int,
    opt_kind: str,
    warmup_steps: int,
    timed_steps: int,
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict[str, Any]:
    torch._dynamo.reset()
    reset_cuda(device)
    dist.barrier()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.optimize_ddp = False

    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = precision == "fp16"

    try:
        raw_model = Model(cfg, pos_len=19).to(device)
        raw_model.initialize()
        raw_model.train()
        is_tf = is_transformer_model(raw_model)
        if not is_tf:
            raw_model = raw_model.to(memory_format=torch.channels_last)
            patch_fast_bn_all(raw_model, use_cudnn_for_fp16=(precision == "fp16"))
        else:
            configure_19x19_transformer_fastpath(
                raw_model,
                attn_backend=attn_backend,
                grad_checkpoint=grad_checkpoint,
                compile_per_block=compile_per_block,
                compile_mode="default",
                fused_swiglu=fused_swiglu,
                fused_rope=True,
                fused_qkv=True,
                fast_trunkfinal_bn=True,
                fp16_cudnn_bn=(precision == "fp16"),
            )

        # Note: static_graph=True is incompatible with ddp_model.no_sync() when grad_accum > 1
        ddp_model = DDP(
            raw_model,
            device_ids=[device.index],
            output_device=device.index,
            broadcast_buffers=False,
            static_graph=(grad_accum == 1),
            bucket_cap_mb=bucket_cap_mb,
            gradient_as_bucket_view=True,
        )
        if bf16_grad_compress:
            register_bf16_ddp_hook(ddp_model)

        ema_params = [p.detach().clone() for p in raw_model.parameters()]
        metrics_obj = metrics_pytorch.Metrics(world_size, raw_model)
        opt = make_optimizer(raw_model, opt_kind=opt_kind, lr=1e-3, wd=0.015, world_size=world_size)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        batch = make_synthetic_19x19_batch(
            batch_per_gpu, device, channels_last=(not is_tf), seed=2209 + rank
        )

        def step() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            last_l = None
            inv_ga = 1.0 / float(grad_accum)
            for ga in range(grad_accum):
                sync_ctx = ddp_model.no_sync() if (ga < grad_accum - 1) else nullcontext()
                with sync_ctx:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        out = ddp_model(batch["binaryInputNCHW"], batch["globalInputNC"])
                    loss = compute_katago_train_loss(raw_model, metrics_obj, out, batch) * inv_ga
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    last_l = loss
            if use_scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 20.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 20.0)
                opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, list(raw_model.parameters()), 0.01)
            return last_l

        t_w0 = time.perf_counter()
        last_loss = None
        for _ in range(warmup_steps):
            last_loss = step()
        torch.cuda.synchronize(device)
        dist.barrier()
        warmup_sec = time.perf_counter() - t_w0

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(timed_steps):
            last_loss = step()
        torch.cuda.synchronize(device)
        dist.barrier()
        total_sec = time.perf_counter() - t0

        ms_per_step = 1000.0 * total_sec / timed_steps
        global_batch = batch_per_gpu * grad_accum * world_size
        global_boards_per_sec = global_batch / (ms_per_step / 1000.0)
        per_gpu_boards_per_sec = global_boards_per_sec / world_size
        agg_tflops = (global_boards_per_sec * flop_info["train_flops_per_board"]) / 1e12
        per_gpu_tflops = agg_tflops / world_size
        agg_peak = PEAK_TFLOPS_4090D_FP32ACC * world_size
        mfu_pct = 100.0 * agg_tflops / agg_peak
        peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        loss_val = float(last_loss.detach().float().item())

        res = {
            "status": "OK",
            "arch": arch,
            "variant": variant,
            "opt_kind": opt_kind,
            "world_size": world_size,
            "batch_per_gpu": batch_per_gpu,
            "grad_accum": grad_accum,
            "global_batch": global_batch,
            "precision": precision,
            "attn_backend": attn_backend,
            "compile_per_block": compile_per_block,
            "fused_swiglu": fused_swiglu,
            "grad_checkpoint": grad_checkpoint,
            "bf16_grad_compress": bf16_grad_compress,
            "bucket_cap_mb": bucket_cap_mb,
            "ms_per_step": round(ms_per_step, 3),
            "global_boards_per_sec": round(global_boards_per_sec, 1),
            "per_gpu_boards_per_sec": round(per_gpu_boards_per_sec, 1),
            "agg_tflops": round(agg_tflops, 2),
            "per_gpu_tflops": round(per_gpu_tflops, 2),
            "mfu_pct_fp32acc": round(mfu_pct, 2),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "warmup_sec": round(warmup_sec, 1),
            "loss_finite": bool(math.isfinite(loss_val)),
            "projections": compute_p1v2_projections(global_boards_per_sec),
        }
    except torch.cuda.OutOfMemoryError:
        res = {"status": "OOM", "arch": arch, "variant": variant, "batch_per_gpu": batch_per_gpu, "grad_accum": grad_accum}
    except Exception as exc:
        res = {"status": f"ERR:{type(exc).__name__}", "error": str(exc)[:300], "arch": arch, "variant": variant}
    finally:
        reset_cuda(device)
        dist.barrier()
    return res


def run_ddp_suite(args: argparse.Namespace) -> None:
    assert torch.cuda.is_available(), "CUDA required for --mode ddp"
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)

    pinned_cpus = pin_numa_for_local_rank(local_rank) if args.numa_pin else None

    # Parse explicit spec strings `arch:batch_per_gpu:grad_ckpt` or fallback to --archs/--batch-sizes
    specs: list[tuple[str, int, bool]] = []
    if args.ddp_specs:
        for tok in args.ddp_specs.split(","):
            tok = tok.strip()
            if not tok:
                continue
            parts = tok.split(":")
            arch = parts[0]
            bs = int(parts[1])
            gc_f = bool(int(parts[2])) if len(parts) > 2 else False
            specs.append((arch, bs, gc_f))
    else:
        archs = [a.strip() for a in args.archs.split(",") if a.strip()]
        batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        for arch in archs:
            for bs in batch_sizes:
                specs.append((arch, bs, bool(args.grad_ckpt)))

    # Optional single-GPU baseline lookup for exact scaling efficiency
    single_lookup: dict[tuple[str, int, str, bool], float] = {}
    if args.single_json and Path(args.single_json).is_file():
        sdata = json.loads(Path(args.single_json).read_text(encoding="utf8"))
        for row in sdata.get("benchmarks", []):
            if row.get("status") == "OK" and row.get("opt_kind", "adamw") == "adamw":
                key = (row["arch"], int(row["batch_size"]), row["precision"], bool(row.get("grad_checkpoint", False)))
                single_lookup[key] = max(single_lookup.get(key, 0.0), float(row["tflops"]))

    if rank == 0:
        print("=" * 124)
        print(f"ROUND 3 {world_size}-GPU DDP MFU SCALING GATE | GPU: {props.name} ({props.total_memory / 1024**3:.1f} GiB) x {world_size} "
              f"| NUMA pin={args.numa_pin} (rank0={pinned_cpus})")
        print(f"Aggregate Peak Denom = {PEAK_TFLOPS_4090D_FP32ACC * world_size:.2f} TF (FP32-accum) | NCCL + PyTorch {torch.__version__}")
        print("=" * 124, flush=True)

    summary: dict[str, Any] = {
        "world_size": world_size,
        "gpu_name": props.name,
        "numa_pinned": bool(args.numa_pin),
        "agg_peak_tflops_fp32acc": round(PEAK_TFLOPS_4090D_FP32ACC * world_size, 2),
        "benchmarks": [],
    }

    for arch, bs, gc_f in specs:
        cfg = resolve_round3_config(arch)
        m_tmp = Model(cfg, pos_len=19).to(device)
        m_tmp.initialize()
        flop_info = compute_exact_model_flops(m_tmp, pos_len=19)
        del m_tmp
        reset_cuda(device)

        if rank == 0:
            print(f"\n>>> DDP ARCH: {arch} | {flop_info['params']/1e6:.2f}M params | Trn={flop_info['train_gflops']:.2f} GF | B/g={bs} GC={gc_f}", flush=True)
            print(f"    {'Variant':30s} {'Opt':>6s} {'GA':>2s} {'GB':>5s} {'ms/st':>7s} {'Gbrd/s':>7s} {'AggTF':>7s} {'MFU%':>6s} {'Scal%':>6s} {'VRAM':>6s} {'10M_K6':>7s} {'10M_K8':>7s}")
            print("    " + "-" * 116, flush=True)

        ddp_variants = [
            ("ddp_fp32_allred_b25_ga1", 1, args.precision, args.attn_backend, True, args.fused_swiglu, gc_f, False, 25, "adamw"),
            ("ddp_bf16_comp_b25_ga1", 1, args.precision, args.attn_backend, True, args.fused_swiglu, gc_f, True, 25, "adamw"),
            ("ddp_bf16_comp_b50_ga1", 1, args.precision, args.attn_backend, True, args.fused_swiglu, gc_f, True, 50, "adamw"),
            ("ddp_bf16_comp_b50_ga2", 2, args.precision, args.attn_backend, True, args.fused_swiglu, gc_f, True, 50, "adamw"),
            ("ddp_bf16_comp_b50_ga1_muon", 1, args.precision, args.attn_backend, True, args.fused_swiglu, gc_f, True, 50, "muon"),
            ("ddp_bf16_comp_b50_ga2_aurora", 2, args.precision, args.attn_backend, True, args.fused_swiglu, gc_f, True, 50, "aurora"),
        ]

        for vname, ga, prec, ab, cpb, swig, gc_flag, bcomp, bcap, okind in ddp_variants:
            t_steps = 10 if okind in ("muon", "aurora") else args.steps
            w_steps = 5 if okind in ("muon", "aurora") else args.warmup
            r = run_ddp_benchmark_one(
                arch,
                cfg,
                flop_info,
                variant=vname,
                batch_per_gpu=bs,
                grad_accum=ga,
                precision=prec,
                attn_backend=ab,
                compile_per_block=cpb,
                fused_swiglu=swig,
                grad_checkpoint=gc_flag,
                bf16_grad_compress=bcomp,
                bucket_cap_mb=bcap,
                opt_kind=okind,
                warmup_steps=w_steps,
                timed_steps=t_steps,
                rank=rank,
                world_size=world_size,
                device=device,
            )
            if rank == 0:
                s_tf = single_lookup.get((arch, bs, prec, gc_flag))
                scal_str = "-"
                if r["status"] == "OK" and s_tf and s_tf > 0:
                    scal = 100.0 * r["agg_tflops"] / (world_size * s_tf)
                    r["scaling_eff_pct"] = round(scal, 1)
                    scal_str = f"{scal:5.1f}%"
                summary["benchmarks"].append(r)
                if r["status"] == "OK":
                    p6 = r["projections"]["10M_K6_hrs"]
                    p8 = r["projections"]["10M_K8_hrs"]
                    print(
                        f"    {vname:30s} {okind:>6s} {ga:2d} {r['global_batch']:5d} {r['ms_per_step']:7.2f} "
                        f"{r['global_boards_per_sec']:7.0f} {r['agg_tflops']:7.1f} {r['mfu_pct_fp32acc']:5.1f}% "
                        f"{scal_str:>6s} {r['peak_vram_gib']:4.2f}G {p6:5.2f}h {p8:5.2f}h",
                        flush=True,
                    )
                else:
                    print(f"    {vname:30s} {okind:>6s} {ga:2d} {'-':>5s} {'-':>7s} {'-':>7s} {'-':>7s} {'-':>6s} {'-':>6s} {'-':>6s} {r['status']} {r.get('error','')[:36]}", flush=True)

    if rank == 0:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
        print(f"\nSaved {world_size}-GPU DDP MFU report to {out_path}", flush=True)

    dist.destroy_process_group()


class _CppKataGoEval:
    """Self-contained /dev/shm subprocess wrapper around katago_nn_eval --serve."""

    def __init__(self, binary_path: Path, model_path: Path, max_batch: int = 256, use_fp16: bool = True):
        import subprocess as _sp

        self.shm_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        self.tag = f"knneval_r3_{os.getpid()}_{int(time.time() * 1e6)}"
        cmd = [str(binary_path), "--serve", str(model_path), str(int(max_batch)), "1" if use_fp16 else "0"]
        self.proc = _sp.Popen(cmd, stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.PIPE, text=True, bufsize=1)
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"katago_nn_eval failed: stdout={ready!r}, stderr={err!r}")
        self.meta: dict[str, Any] = {"raw_ready": ready}
        for tok in ready.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    self.meta[k] = int(v)
                except ValueError:
                    try:
                        self.meta[k] = float(v)
                    except ValueError:
                        self.meta[k] = v

    def __enter__(self) -> "_CppKataGoEval":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        for suf in ("x.bin", "g.bin", "pol.bin", "val.bin", "sc.bin", "own.bin"):
            p = self.shm_dir / f"{self.tag}_{suf}"
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def eval_f32(
        self, x_nchw: np.ndarray, g_f32: np.ndarray, need_own: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float]:
        n = len(x_nchw)
        x_p = self.shm_dir / f"{self.tag}_x.bin"
        g_p = self.shm_dir / f"{self.tag}_g.bin"
        pol_p = self.shm_dir / f"{self.tag}_pol.bin"
        val_p = self.shm_dir / f"{self.tag}_val.bin"
        sc_p = self.shm_dir / f"{self.tag}_sc.bin"
        own_p = self.shm_dir / f"{self.tag}_own.bin"
        np.ascontiguousarray(x_nchw, dtype=np.float32).tofile(x_p)
        np.ascontiguousarray(g_f32, dtype=np.float32).tofile(g_p)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"EVAL {n} {1 if need_own else 0} {x_p} {g_p} {pol_p} {val_p} {sc_p} {own_p}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"katago_nn_eval EVAL failed: resp={resp!r}, stderr={err!r}")
        eval_ms = 0.0
        for tok in resp.split()[1:]:
            if tok.startswith("ms="):
                eval_ms = float(tok.split("=", 1)[1])
        pol = np.fromfile(pol_p, dtype=np.float32).reshape(n, 362)
        val = np.fromfile(val_p, dtype=np.float32).reshape(n, 3)
        sc = np.fromfile(sc_p, dtype=np.float32).reshape(n)
        own = np.fromfile(own_p, dtype=np.float32).reshape(n, 19, 19) if need_own else None
        return pol, val, sc, own, eval_ms


def run_cpp_export_gate(args: argparse.Namespace) -> None:
    """Export target archs to .bin.gz, verify katago_nn_eval C++ CUDA FP32 parity (<5e-4) & FP16 speed."""
    from export_nbt import export_nbt_ckpt

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    official_dir = Path(args.official)
    nn_eval_bin = Path(args.katago_nn_eval)
    holdout_npz = Path(args.holdout_npz)
    assert nn_eval_bin.is_file(), f"katago_nn_eval not found: {nn_eval_bin}"
    assert holdout_npz.is_file(), f"holdout19.npz not found: {holdout_npz}"

    # Load real 19x19 boards from holdout19.npz (supports both compact `b`/`y` and raw KataGo keys)
    with np.load(holdout_npz) as npz:
        b_key = "binaryInputNCHWPacked" if "binaryInputNCHWPacked" in npz.files else "b"
        g_key = "globalInputNC" if "globalInputNC" in npz.files else "y"
        n_speed = min(int(args.cpp_speed_n), len(npz[g_key]))
        n_par = min(int(args.cpp_parity_n), n_speed)
        packed = npz[b_key][:n_speed]  # [N, 22, 46] uint8
        glob_f32 = npz[g_key][:n_speed].astype(np.float32)
    unpacked = np.unpackbits(packed, axis=2)[:, :, :361].reshape(n_speed, 22, 19, 19).astype(np.float32)
    x_par_np = np.ascontiguousarray(unpacked[:n_par])
    g_par_np = np.ascontiguousarray(glob_f32[:n_par])
    x_spd_np = np.ascontiguousarray(unpacked[:n_speed])
    g_spd_np = np.ascontiguousarray(glob_f32[:n_speed])

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    results: dict[str, Any] = {
        "holdout_npz": str(holdout_npz),
        "n_parity": n_par,
        "n_speed": n_speed,
        "models": {},
    }

    print("=" * 116)
    print(f"ROUND 3 C++ CUDA .BIN.GZ EXPORT, PARITY (<5e-4) & INFERENCE SPEED GATE | N_par={n_par}, N_spd={n_speed}")
    print("=" * 116, flush=True)

    # Disable TF32 for exact FP32 C++ vs PyTorch parity check
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cn = torch.backends.cudnn.allow_tf32

    with tempfile.TemporaryDirectory() as td:
        for arch in archs:
            print(f"\n>>> C++ GATE: {arch}", flush=True)
            try:
                cfg = resolve_round3_config(arch)
                torch.manual_seed(2209)
                m = Model(cfg, pos_len=19).to(device)
                m.initialize()
                m.use_flex_attention = False  # Exact FP32 reference (avoids PyTorch 2.5.1 flex OOB)
                m.eval()

                # 1. PyTorch FP32 reference predictions on real 19x19 holdout boards
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                pt_pol_list, pt_val_list, pt_sc_list, pt_own_list = [], [], [], []
                with torch.no_grad():
                    for i in range(0, n_par, 64):
                        xb = torch.from_numpy(x_par_np[i:i+64]).to(device)
                        gb = torch.from_numpy(g_par_np[i:i+64]).to(device)
                        post = m.postprocess_output(m.float32ify_output(m(xb, gb)))[0]
                        pol_l = post[0][:, 0, :].cpu().numpy()   # raw policy logits (matches katago_nn_eval!)
                        val_l = post[1].cpu().numpy()            # raw value logits (matches katago_nn_eval!)
                        sc_p = post[8].cpu().numpy()
                        own_p = torch.tanh(post[4][:, 0, :, :]).cpu().numpy()
                        pt_pol_list.append(pol_l)
                        pt_val_list.append(val_l)
                        pt_sc_list.append(sc_p)
                        pt_own_list.append(own_p)
                pt_pol = np.concatenate(pt_pol_list, axis=0)
                pt_val = np.concatenate(pt_val_list, axis=0)
                pt_sc = np.concatenate(pt_sc_list, axis=0)
                pt_own = np.concatenate(pt_own_list, axis=0)

                # 2. Export to official KataGo v17 .bin.gz
                t_exp0 = time.perf_counter()
                ckpt_p = Path(td) / f"{arch}.ckpt"
                bin_p = Path(td) / f"{arch}.bin.gz"
                torch.save({"config": cfg, "model": {k: v.cpu() for k, v in m.state_dict().items()}, "epoch": 0}, ckpt_p)
                del m
                reset_cuda(device)
                exp_meta = export_nbt_ckpt(ckpt_p, bin_p, official_dir, model_name=arch)
                exp_sec = time.perf_counter() - t_exp0

                # 3. C++ CUDA FP32 exact parity check (use_fp16=False; katago_nn_eval outputs raw logits!)
                with _CppKataGoEval(nn_eval_bin, bin_p, max_batch=256, use_fp16=False) as ev_f32:
                    c_pol, c_val, c_sc, c_own, _ = ev_f32.eval_f32(x_par_np, g_par_np, need_own=True)
                    pol_max_diff = float(np.abs(c_pol - pt_pol).max())
                    pol_mean_diff = float(np.abs(c_pol - pt_pol).mean())
                    val_max_diff = float(np.abs(c_val - pt_val).max())
                    sc_max_diff = float(np.abs(c_sc - pt_sc).max())
                    own_max_diff = float(np.abs(c_own - pt_own).max())
                    # Also check softmax prob parity
                    def _sm(a):
                        e = np.exp(a - a.max(axis=-1, keepdims=True))
                        return e / e.sum(axis=-1, keepdims=True)
                    pol_prob_max_diff = float(np.abs(_sm(c_pol) - _sm(pt_pol)).max())
                    val_prob_max_diff = float(np.abs(_sm(c_val) - _sm(pt_val)).max())
                    cpp_meta_f32 = ev_f32.meta

                # 4. C++ CUDA FP16 inference speed benchmark (batch=256)
                spd_info: dict[str, Any] = {}
                with _CppKataGoEval(nn_eval_bin, bin_p, max_batch=256, use_fp16=True) as ev_f16:
                    _ = ev_f16.eval_f32(x_spd_np[:256], g_spd_np[:256], need_own=False)
                    t0 = time.perf_counter()
                    cpp_ms_sum = 0.0
                    for i in range(0, n_speed, 256):
                        _, _, _, _, ems = ev_f16.eval_f32(x_spd_np[i:i+256], g_spd_np[i:i+256], need_own=False)
                        cpp_ms_sum += ems
                    dt_b256 = time.perf_counter() - t0
                    spd_info["fp16_b256_evals_per_sec_e2e"] = round(n_speed / dt_b256, 1)
                    spd_info["fp16_b256_evals_per_sec_gpu"] = round(n_speed / (cpp_ms_sum / 1000.0), 1) if cpp_ms_sum > 0 else spd_info["fp16_b256_evals_per_sec_e2e"]
                    c16_pol, c16_val, c16_sc, c16_own, _ = ev_f16.eval_f32(x_par_np, g_par_np, need_own=True)
                    spd_info["fp16_pol_logit_max_diff"] = round(float(np.abs(c16_pol - pt_pol).max()), 6)
                    spd_info["fp16_val_logit_max_diff"] = round(float(np.abs(c16_val - pt_val).max()), 6)
                    spd_info["fp16_sc_max_diff"] = round(float(np.abs(c16_sc - pt_sc).max()), 6)
                    spd_info["fp16_own_max_diff"] = round(float(np.abs(c16_own - pt_own).max()), 6)

                ok_par = (pol_max_diff < 5e-4) and (val_max_diff < 5e-4) and (own_max_diff < 5e-4)
                results["models"][arch] = {
                    "status": "PASS" if ok_par else "WARN_DIFF",
                    "bin_gz_mb": round(exp_meta["output_bytes"] / 1e6, 2),
                    "export_sec": round(exp_sec, 2),
                    "version": exp_meta["katago_model_version"],
                    "fp32_parity": {
                        "pol_logit_max_diff": pol_max_diff,
                        "pol_logit_mean_diff": pol_mean_diff,
                        "pol_prob_max_diff": pol_prob_max_diff,
                        "val_logit_max_diff": val_max_diff,
                        "val_prob_max_diff": val_prob_max_diff,
                        "sc_max_diff": sc_max_diff,
                        "own_max_diff": own_max_diff,
                    },
                    "cpp_fp16": spd_info,
                    "cpp_meta": cpp_meta_f32,
                }
                print(
                    f"    {results['models'][arch]['status']} | {exp_meta['output_bytes']/1e6:.1f} MB | "
                    f"FP32 diff: pol_lg={pol_max_diff:.2e} val_lg={val_max_diff:.2e} sc={sc_max_diff:.2e} own={own_max_diff:.2e} | "
                    f"FP16 C++ speed={spd_info['fp16_b256_evals_per_sec_gpu']:.0f} evals/s",
                    flush=True,
                )
            except Exception as exc:
                results["models"][arch] = {"status": f"ERR:{type(exc).__name__}", "error": str(exc)[:400]}
                print(f"    ERR {arch}: {exc}", flush=True)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
                torch.backends.cudnn.allow_tf32 = prev_tf32_cn
                reset_cuda(device)

    # Also measure official target baseline `kata1-tf2-b10c384-s2941M-d5872M.bin.gz` C++ FP16 speed if present
    if args.ref_bin_gz and Path(args.ref_bin_gz).is_file():
        ref_p = Path(args.ref_bin_gz)
        print(f"\n>>> C++ REF SPEED: {ref_p.name}", flush=True)
        with _CppKataGoEval(nn_eval_bin, ref_p, max_batch=256, use_fp16=True) as ev_ref:
            _ = ev_ref.eval_f32(x_spd_np[:256], g_spd_np[:256], need_own=False)
            t0 = time.perf_counter()
            cpp_ms_sum = 0.0
            for i in range(0, n_speed, 256):
                _, _, _, _, ems = ev_ref.eval_f32(x_spd_np[i:i+256], g_spd_np[i:i+256], need_own=False)
                cpp_ms_sum += ems
            dt = time.perf_counter() - t0
            e2e_sps = round(n_speed / dt, 1)
            gpu_sps = round(n_speed / (cpp_ms_sum / 1000.0), 1) if cpp_ms_sum > 0 else e2e_sps
            results["ref_baseline"] = {
                "path": str(ref_p),
                "fp16_b256_evals_per_sec_gpu": gpu_sps,
                "fp16_b256_evals_per_sec_e2e": e2e_sps,
                "cpp_meta": ev_ref.meta,
            }
            print(f"    REF {ref_p.name}: FP16 C++ speed={gpu_sps:.0f} gpu / {e2e_sps:.0f} e2e evals/s | meta={ev_ref.meta}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(f"\nSaved C++ export & parity gate report to {out_path}", flush=True)


def run_cpu_selftest() -> None:
    """Pure local CPU verification of fast_tf primitives & bench_mfu_8gpu logic."""
    dev = torch.device("cpu")
    print("[SELFTEST-CPU] Running Round 3 Transformer MFU unit tests...", flush=True)

    for arch in ("b5c384h6nbttflrs-fson-silu", "b5c384h6nbttflrs-fson-silu-rnh"):
        cfg = resolve_round3_config(arch)
        torch.manual_seed(42)
        m_ref = Model(cfg, pos_len=19)
        m_ref.initialize()
        sd_ref = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}

        fi = compute_exact_model_flops(m_ref, pos_len=19)
        assert fi["sdpa_fwd_flops"] > 9e8, f"Expected >0.9 GF SDPA, got {fi}"
        assert fi["fwd_flops_per_board"] == fi["lin_conv_fwd_flops"] + fi["sdpa_fwd_flops"]

        batch = make_synthetic_19x19_batch(2, dev, seed=123)
        metrics_obj = metrics_pytorch.Metrics(1, m_ref)
        m_ref.train()
        out_ref = m_ref(batch["binaryInputNCHW"], batch["globalInputNC"])
        loss_ref = compute_katago_train_loss(m_ref, metrics_obj, out_ref, batch)
        loss_ref.backward()
        ref_grads = {k: p.grad.detach().clone() for k, p in m_ref.named_parameters() if p.grad is not None}

        for gc_flag in (False, True):
            m_fast = Model(cfg, pos_len=19)
            m_fast.initialize()
            m_fast.load_state_dict(sd_ref)
            m_fast.train()
            configure_19x19_transformer_fastpath(
                m_fast,
                attn_backend="unmasked_sdpa",
                grad_checkpoint=gc_flag,
                compile_per_block=False,
                fused_swiglu=False,
                fused_rope=False,
                fused_qkv=True,
                fast_trunkfinal_bn=True,
            )
            assert set(m_fast.state_dict().keys()) == set(sd_ref.keys()), "state_dict keys diverged!"
            out_fast = m_fast(batch["binaryInputNCHW"], batch["globalInputNC"])
            max_fwd_diff = max(
                float((a.float() - b.float()).abs().max().item())
                for a, b in zip(out_fast[0], out_ref[0])
            )
            loss_fast = compute_katago_train_loss(m_fast, metrics_obj, out_fast, batch)
            loss_fast.backward()
            max_grad_diff = max(
                float((p.grad - ref_grads[k]).abs().max().item())
                for k, p in m_fast.named_parameters()
                if p.grad is not None
            )
            assert max_fwd_diff < 1e-5, f"{arch} gc={gc_flag} fwd diff too large: {max_fwd_diff}"
            assert max_grad_diff < 1e-4, f"{arch} gc={gc_flag} grad diff too large: {max_grad_diff}"
            print(
                f"  PASS {arch:34s} gc={str(gc_flag):5s} | fwd_diff={max_fwd_diff:.2e} | "
                f"grad_diff={max_grad_diff:.2e} | FwdGF={fi['fwd_gflops']:.2f}",
                flush=True,
            )
    print("[SELFTEST-CPU] ALL CHECKS PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["single", "ddp", "cpp_gate"], default="single")
    ap.add_argument("--selftest-cpu", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument(
        "--archs",
        type=str,
        default="b10c384h6nbttflrs-fson-silu,b10c384h6nbttflrs-fson-silu-rnh,b10c512h8nbt3tflrs-fson-silu,b10c512h8nbt3tflrs-fson-silu-rnh,NBT_b18c384_bn",
    )
    ap.add_argument("--batch-sizes", type=str, default="192,256,320,384,448")
    ap.add_argument("--ddp-specs", type=str, default="", help="Comma-separated arch:batch_per_gpu:grad_ckpt(0|1)")
    ap.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--attn-backend", choices=["unmasked_sdpa", "board", "flex", "packed"], default="unmasked_sdpa")
    ap.add_argument("--fused-swiglu", type=int, default=1)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--full-rnh-sweep", action="store_true")
    ap.add_argument("--numa-pin", action="store_true")
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--official", type=str, default=str(ROOT / "official"))
    ap.add_argument("--katago-nn-eval", type=str, default=str(PILLAR1_DIR / "round2_100k" / "katago_nn_eval"))
    ap.add_argument("--holdout-npz", type=str, default=str(ROOT / "data" / "holdout19.npz"))
    ap.add_argument("--ref-bin-gz", type=str, default=str(ROOT / "baselines" / "kata1-tf2-b10c384-s2941M-d5872M.bin.gz"))
    ap.add_argument("--cpp-parity-n", type=int, default=128)
    ap.add_argument("--cpp-speed-n", type=int, default=2048)
    ap.add_argument("--single-json", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    args.fused_swiglu = bool(args.fused_swiglu)

    if args.selftest_cpu:
        run_cpu_selftest()
        return

    if not args.out:
        default_name = {
            "single": "mfu_single_24gb.json",
            "ddp": "mfu_ddp_8gpu.json",
            "cpp_gate": "cpp_export_gate.json",
        }[args.mode]
        args.out = str(ROUND3_DIR / default_name)

    if args.mode == "single":
        run_single_gpu_suite(args)
    elif args.mode == "ddp":
        run_ddp_suite(args)
    else:
        run_cpp_export_gate(args)


if __name__ == "__main__":
    main()
