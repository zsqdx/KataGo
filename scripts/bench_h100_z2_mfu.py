#!/usr/bin/env python3
"""Single-GPU H100 SXM MFU / Roofline / NVTX profiling harness for Z2-Twin-Stream models.

Mirrors `train.py` (stock FP16 AMP + GradScaler + Aurora w/ real wd_floor + PackedTokens +
compiled KataGo loss + optional whole-step CUDA Graph capture) and emits clean NVTX ranges
for `nsys profile --capture-range=cudaProfilerApi` and `ncu --nvtx --nvtx-include "step_profile/"`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "python"))

import torch
from torch.amp import GradScaler, autocast

from katago.train import modelconfigs, trainloop_helpers
from katago.train.metrics_pytorch import Metrics
from katago.train.model_pytorch import Model, PackedTokens, _pack_board_tokens


def calc_analytical_train_flops_per_sample(config: dict, pos_len: int = 19) -> tuple[float, float]:
    """Return (fwd_flops_per_sample, train_3x_flops_per_sample) for 19x19."""
    s = pos_len * pos_len
    is_z2 = bool(config.get("color_equivariant_z2", False))
    streams = 2 if is_z2 else 1
    c_main = config["trunk_num_channels"]
    c_mid = config["mid_num_channels"]
    c_ffn = config["transformer_ffn_channels"]
    gemm_w = 0
    sdpa_flops = 0
    for _, bkind in config["block_kind"]:
        if bkind == "bottlenest2transformerropesg":
            nbt = 2
        elif bkind == "bottlenest3transformerropesg":
            nbt = 3
        else:
            continue
        gemm_w += (2 * c_main * c_mid + nbt * (4 * c_mid * c_mid + 3 * c_mid * c_ffn)) * streams
        sdpa_flops += nbt * (4 * s * s * c_mid * streams)
    fwd = 2 * s * gemm_w + sdpa_flops
    return float(fwd), float(3.0 * fwd)


def make_synthetic_batch(batch_size: int, pos_len: int, device: torch.device, prepack: bool = True):
    s = pos_len * pos_len
    bin_in = torch.zeros((batch_size, 22, pos_len, pos_len), dtype=torch.float32, device=device)
    bin_in[:, 0, :, :] = 1.0
    bin_in[:, 1, :, :] = (torch.rand((batch_size, pos_len, pos_len), device=device) < 0.25).float()
    bin_in[:, 2, :, :] = ((bin_in[:, 1] == 0) & (torch.rand((batch_size, pos_len, pos_len), device=device) < 0.25)).float()
    glob_in = torch.randn((batch_size, 19), dtype=torch.float32, device=device) * 0.1

    num_moves = s + 1
    policy_t = torch.zeros((batch_size, 2, num_moves), dtype=torch.float32, device=device)
    policy_t[:, 0, 0] = 1.0
    policy_t[:, 1, 1] = 1.0

    glob_t = torch.zeros((batch_size, 64), dtype=torch.float32, device=device)
    glob_t[:, 0] = 0.5
    glob_t[:, 1] = 0.5
    glob_t[:, 4] = 0.5
    glob_t[:, 5] = 0.5
    glob_t[:, 8] = 0.5
    glob_t[:, 9] = 0.5
    glob_t[:, 12] = 0.5
    glob_t[:, 13] = 0.5
    for idx in (25, 26, 27, 28, 29, 33, 34):
        glob_t[:, idx] = 1.0

    score_distr_len = (pos_len * pos_len + 60) * 2
    score_t = torch.zeros((batch_size, score_distr_len), dtype=torch.float32, device=device)
    score_t[:, score_distr_len // 2] = 100.0

    val_spatial_t = torch.zeros((batch_size, 5, pos_len, pos_len), dtype=torch.float32, device=device)

    batch = {
        "binaryInputNCHW": bin_in,
        "globalInputNC": glob_in,
        "policyTargetsNCMove": policy_t,
        "globalTargetsNC": glob_t,
        "scoreDistrN": score_t,
        "valueTargetsNCHW": val_spatial_t,
    }
    if prepack:
        packed, packed_index = _pack_board_tokens(bin_in[:, 0:1, :, :].contiguous())
        batch["packedPos"] = packed.pos
        batch["packedCuSeqlens"] = packed.cu_seqlens
        batch["packedIndex"] = packed_index
        batch["packedMaxSeqlen"] = packed.max_seqlen
    return batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-kind", default="b15c1024z2h4nbt3tflrsqkn-fson-silu")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--pos-len", type=int, default=19)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(mode=default)")
    p.add_argument("--compile-loss", action="store_true", help="Enable compiled training loss (mirrors train.py)")
    p.add_argument("--prepack", action="store_true", default=True, help="Prepack tokens outside timed step (mirrors train.py)")
    p.add_argument("--no-prepack", dest="prepack", action="store_false")
    p.add_argument("--cudagraph", action="store_true", help="Capture whole fwd+loss+bwd step in a CUDA Graph")
    p.add_argument("--peak-tflops", type=float, default=989.0, help="GPU FP16 dense peak TFLOPS (H100 SXM=989)")
    p.add_argument("--opt", choices=["aurora", "none"], default="aurora")
    p.add_argument("--nvtx-iter", type=int, default=-1, help="Emit step_profile NVTX/cudaProfiler range on this timed iter")
    p.add_argument("--torch-prof", action="store_true", help="Print top-30 CUDA kernels via torch.profiler on 1 step")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    use_cuda = args.device.startswith("cuda")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"

    config = modelconfigs.config_of_name[args.model_kind]
    raw_model = Model(config, args.pos_len).to(device)
    raw_model.initialize()
    raw_model.train()
    raw_model.attn_logit_penalty_cap = 250.0
    raw_model.attn_logit_penalty_batch_frac = 0.25

    n_params = sum(x.numel() for x in raw_model.parameters())
    fwd_flops, train_flops = calc_analytical_train_flops_per_sample(config, args.pos_len)

    if use_cuda:
        model = trainloop_helpers.wrap_model_for_training(raw_model, device, world_size=1, no_compile=(not args.compile))
        if not args.compile:
            trainloop_helpers.configure_model_for_compile(raw_model)
    else:
        model = raw_model

    metrics_obj = Metrics(world_size=1, raw_model=raw_model)
    compile_loss = args.compile_loss or args.compile
    metrics_fn = trainloop_helpers.make_training_metrics_fn(
        metrics_obj, no_compile=(not compile_loss), model_norms_only_at_print=True
    )

    optimizer = None
    if args.opt == "aurora":
        from muon.muon import SingleDeviceMuonWithAuxAdam

        reg_dict = {
            "normal": [], "normal_gamma": [], "normal_attn": [],
            "output": [], "noreg": [], "output_noreg": [],
        }
        raw_model.add_reg_dict(reg_dict)
        muon_params = [x for x in (reg_dict["normal"] + reg_dict["normal_attn"]) if x.ndim >= 2]
        muon_ids = {id(x) for x in muon_params}
        aux_params = [x for x in raw_model.parameters() if id(x) not in muon_ids]
        param_groups = [
            dict(params=muon_params, use_muon=True, lr=1e-3, weight_decay=1e-4, momentum=0.95),
            dict(params=aux_params, use_muon=False, lr=1e-3, betas=(0.95, 0.995), eps=1e-6, weight_decay=1e-4),
        ]
        optimizer = SingleDeviceMuonWithAuxAdam(
            param_groups,
            adjust_lr_fn="match_rms_adamw",
            use_aurora=True,
            aurora_pp_iterations=2,
            aurora_pp_beta=0.5,
        )
        # Match train.py real per-output-channel floored weight decay norms!
        floors = {p: 0.05 * float(p.detach().reshape(p.shape[0], -1).norm(dim=1).mean().item()) for p in muon_params}
        optimizer.set_weight_decay_floor_norms(floors)

    scaler = GradScaler("cuda", init_scale=256.0) if use_cuda else None
    batch = make_synthetic_batch(args.batch_size, args.pos_len, device, prepack=args.prepack)

    def _run_fwd_loss_bwd(zero_set_to_none: bool):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=zero_set_to_none)
        else:
            raw_model.zero_grad(set_to_none=zero_set_to_none)

        if raw_model.packed_tokens and "packedIndex" in batch:
            raw_model._prepacked_tokens = (
                PackedTokens(
                    pos=batch["packedPos"],
                    cu_seqlens=batch["packedCuSeqlens"],
                    max_seqlen=batch["packedMaxSeqlen"],
                ),
                batch["packedIndex"],
            )

        if use_cuda:
            with autocast("cuda", dtype=torch.float16):
                outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        else:
            outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        post = raw_model.postprocess_output(outputs)
        metrics = metrics_fn(
            raw_model,
            post,
            None,
            batch,
            is_training=True,
            soft_policy_weight_scale=1.0,
            disable_optimistic_policy=False,
            meta_kata_only_soft_policy=False,
            value_loss_scale=1.0,
            td_value_loss_scales=[0.0, 0.0, 0.0],
            seki_loss_scale=1.0,
            variance_time_loss_scale=1.0,
            main_loss_scale=1.0,
            intermediate_loss_scale=None,
            include_model_norms=False,
        )
        loss = metrics["loss_sum"]
        if hasattr(raw_model, "attn_logit_penalty_per_sample") and raw_model.attn_logit_penalty_per_sample is not None:
            loss = loss + 2e-5 * (raw_model.attn_logit_penalty_per_sample.mean() * args.batch_size)
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        return metrics

    def _run_opt(metrics: dict):
        if optimizer is not None:
            trainloop_helpers.unscale_and_clip_gradients_and_record(
                scaler, optimizer, raw_model, 11000.0, metrics, args.batch_size
            )
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

    cg_graph = None
    cg_stream = None
    if args.cudagraph and use_cuda:
        cg_stream = torch.cuda.Stream(device=device)

    def run_step(do_nvtx: bool):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if use_cuda else None
        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_push("step_profile")
        if args.cudagraph and cg_graph is not None:
            ev[0].record()
            cg_graph.replay()
            ev[1].record()
            ev[2].record()
            ev[3].record()
            if do_nvtx:
                torch.cuda.nvtx.range_push("opt_step")
            _run_opt({})
            if do_nvtx:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_pop()
            ev[4].record()
            torch.cuda.synchronize()
            return (
                ev[0].elapsed_time(ev[3]),
                0.0,
                0.0,
                ev[3].elapsed_time(ev[4]),
                ev[0].elapsed_time(ev[4]),
            )

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            raw_model.zero_grad(set_to_none=True)

        if raw_model.packed_tokens and "packedIndex" in batch:
            raw_model._prepacked_tokens = (
                PackedTokens(
                    pos=batch["packedPos"],
                    cu_seqlens=batch["packedCuSeqlens"],
                    max_seqlen=batch["packedMaxSeqlen"],
                ),
                batch["packedIndex"],
            )

        if use_cuda:
            ev[0].record()
        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_push("forward")
        if use_cuda:
            with autocast("cuda", dtype=torch.float16):
                outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        else:
            outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        post = raw_model.postprocess_output(outputs)
        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_pop()
        if use_cuda:
            ev[1].record()

        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_push("loss")
        metrics = metrics_fn(
            raw_model,
            post,
            None,
            batch,
            is_training=True,
            soft_policy_weight_scale=1.0,
            disable_optimistic_policy=False,
            meta_kata_only_soft_policy=False,
            value_loss_scale=1.0,
            td_value_loss_scales=[0.0, 0.0, 0.0],
            seki_loss_scale=1.0,
            variance_time_loss_scale=1.0,
            main_loss_scale=1.0,
            intermediate_loss_scale=None,
            include_model_norms=False,
        )
        loss = metrics["loss_sum"]
        if hasattr(raw_model, "attn_logit_penalty_per_sample") and raw_model.attn_logit_penalty_per_sample is not None:
            loss = loss + 2e-5 * (raw_model.attn_logit_penalty_per_sample.mean() * args.batch_size)
        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_pop()
        if use_cuda:
            ev[2].record()

        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_push("backward")
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_pop()
        if use_cuda:
            ev[3].record()

        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_push("opt_step")
        _run_opt(metrics)
        if do_nvtx and use_cuda:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
        if use_cuda:
            ev[4].record()
            torch.cuda.synchronize()
            return (
                ev[0].elapsed_time(ev[1]),
                ev[1].elapsed_time(ev[2]),
                ev[2].elapsed_time(ev[3]),
                ev[3].elapsed_time(ev[4]),
                ev[0].elapsed_time(ev[4]),
            )
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    print(
        f"GPU: {gpu_name} | model={args.model_kind} | params={n_params/1e6:.2f}M | "
        f"B={args.batch_size} | compile={args.compile} | compile_loss={compile_loss} | "
        f"prepack={args.prepack} | cg={args.cudagraph} | opt={args.opt}"
    )
    print(f"Analytical FLOPs/samp: fwd={fwd_flops/1e9:.2f} GF, train(3x)={train_flops/1e9:.2f} GF")

    if args.cudagraph and use_cuda:
        # All warmups and capture MUST share the same non-default stream so AccumulateGrad binds cleanly.
        cg_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(cg_stream):
            for _ in range(max(3, args.warmup)):
                m = _run_fwd_loss_bwd(zero_set_to_none=False)
                _run_opt(m)
        torch.cuda.current_stream(device).wait_stream(cg_stream)
        torch.cuda.synchronize()
        cg_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_graph, stream=cg_stream):
            _run_fwd_loss_bwd(zero_set_to_none=False)
        torch.cuda.synchronize()
        for _ in range(2):
            run_step(False)
    else:
        for _ in range(args.warmup):
            run_step(False)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(args.iters):
        if i == args.nvtx_iter and use_cuda:
            torch.cuda.cudart().cudaProfilerStart()
        times.append(run_step(i == args.nvtx_iter))
        if i == args.nvtx_iter and use_cuda:
            torch.cuda.cudart().cudaProfilerStop()

    if args.torch_prof and use_cuda:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            run_step(False)
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))

    if not use_cuda:
        print("CPU dry-run PASSED.")
        return

    avg_fwd = sum(t[0] for t in times) / len(times)
    avg_loss = sum(t[1] for t in times) / len(times)
    avg_bwd = sum(t[2] for t in times) / len(times)
    avg_opt = sum(t[3] for t in times) / len(times)
    avg_tot = sum(t[4] for t in times) / len(times)
    min_tot = min(t[4] for t in times)

    sps_1gpu = args.batch_size / (avg_tot / 1000.0)
    tflops = sps_1gpu * train_flops / 1e12
    mfu = 100.0 * tflops / args.peak_tflops
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 3)

    print(
        f"RESULT: tot={avg_tot:.2f}ms (min={min_tot:.2f}ms) | "
        f"fwd={avg_fwd:.2f}ms loss={avg_loss:.2f}ms bwd={avg_bwd:.2f}ms opt={avg_opt:.2f}ms"
    )
    print(
        f"THROUGHPUT: 1-GPU={sps_1gpu:,.1f} samp/s (8-GPU ideal={8*sps_1gpu:,.0f} samp/s) | "
        f"TFLOPS={tflops:.1f} | MFU={mfu:.1f}% (vs {args.peak_tflops:.0f}T) | "
        f"VRAM alloc={peak_alloc:.2f} GiB reserved={peak_res:.2f} GiB"
    )


if __name__ == "__main__":
    main()
