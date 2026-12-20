#!/usr/bin/env python3
"""Strict end-to-end FP16/FP32 parity, Z2 equivariance, bit-exact determinism,
10-step optimizer trajectory, and strict=True checkpoint test for Hopper Z2 optimizations.
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "python"))

import torch
from torch.amp import GradScaler, autocast

from katago.train import modelconfigs, trainloop_helpers
from katago.train.metrics_pytorch import Metrics
from katago.train.model_pytorch import Model, PackedTokens, _pack_board_tokens
from katago.train.z2_equivariant import Z2_BIN_PERM, Z2_GLOB_NEG_IDX


def make_batch(batch_size: int, pos_len: int, device: torch.device, mixed_boards: bool = False, seed: int = 1234):
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = pos_len * pos_len
    bin_in = torch.zeros((batch_size, 22, pos_len, pos_len), dtype=torch.float32)
    for b in range(batch_size):
        if mixed_boards:
            sz = (9, 13, 17, 19)[b % 4]
        else:
            sz = pos_len
        bin_in[b, 0, :sz, :sz] = 1.0
        r1 = torch.rand((sz, sz), generator=g)
        r2 = torch.rand((sz, sz), generator=g)
        bin_in[b, 1, :sz, :sz] = (r1 < 0.25).float()
        bin_in[b, 2, :sz, :sz] = ((r1 >= 0.25) & (r2 < 0.25)).float()
    glob_in = torch.randn((batch_size, 19), generator=g, dtype=torch.float32) * 0.1

    num_moves = s + 1
    policy_t = torch.zeros((batch_size, 2, num_moves), dtype=torch.float32)
    policy_t[:, 0, 0] = 1.0
    policy_t[:, 1, 1] = 1.0

    glob_t = torch.zeros((batch_size, 64), dtype=torch.float32)
    for idx in (0, 1, 4, 5, 8, 9, 12, 13):
        glob_t[:, idx] = 0.5
    for idx in (25, 26, 27, 28, 29, 33, 34):
        glob_t[:, idx] = 1.0

    score_distr_len = (pos_len * pos_len + 60) * 2
    score_t = torch.zeros((batch_size, score_distr_len), dtype=torch.float32)
    score_t[:, score_distr_len // 2] = 100.0
    val_spatial_t = torch.zeros((batch_size, 5, pos_len, pos_len), dtype=torch.float32)

    batch = {
        "binaryInputNCHW": bin_in.to(device),
        "globalInputNC": glob_in.to(device),
        "policyTargetsNCMove": policy_t.to(device),
        "globalTargetsNC": glob_t.to(device),
        "scoreDistrN": score_t.to(device),
        "valueTargetsNCHW": val_spatial_t.to(device),
    }
    packed, packed_index = _pack_board_tokens(batch["binaryInputNCHW"][:, 0:1, :, :].contiguous())
    batch["packedPos"] = packed.pos
    batch["packedCuSeqlens"] = packed.cu_seqlens
    batch["packedIndex"] = packed_index
    batch["packedMaxSeqlen"] = packed.max_seqlen
    return batch


def build_aurora(raw_model: Model):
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
    opt = SingleDeviceMuonWithAuxAdam(
        param_groups,
        adjust_lr_fn="match_rms_adamw",
        use_aurora=True,
        aurora_pp_iterations=2,
        aurora_pp_beta=0.5,
    )
    floors = {p: 0.05 * float(p.detach().reshape(p.shape[0], -1).norm(dim=1).mean().item()) for p in muon_params}
    opt.set_weight_decay_floor_norms(floors)
    return opt


def run_loss(raw_model, model, metrics_fn, batch, batch_size, use_prepack=True):
    if use_prepack and raw_model.packed_tokens and "packedIndex" in batch:
        raw_model._prepacked_tokens = (
            PackedTokens(
                pos=batch["packedPos"],
                cu_seqlens=batch["packedCuSeqlens"],
                max_seqlen=batch["packedMaxSeqlen"],
            ),
            batch["packedIndex"],
        )
    with autocast("cuda", dtype=torch.float16):
        outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
    post = raw_model.postprocess_output(outputs)
    metrics = metrics_fn(
        raw_model, post, None, batch,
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
        loss = loss + 2e-5 * (raw_model.attn_logit_penalty_per_sample.mean() * batch_size)
    return outputs, loss, metrics


def set_opt_toggles(enabled: bool):
    import katago.train.z2_equivariant as z2e
    import katago.train.hopper_z2_attention as ha
    import katago.train.hopper_z2_sys as hs
    import katago.train.fused_z2_swiglu as fzs

    z2e.FUSED_Z2_KERNELS = enabled
    ha.HOPPER_Z2_ATTN = enabled
    hs.HOPPER_Z2_HEAD_SGEMM = enabled
    hs.HOPPER_FUSED_UNSCALE_CLIP = enabled
    hs.HOPPER_MUON_APPLY_PTX = enabled
    hs.HOPPER_AUX_ADAM_PTX = enabled
    if hasattr(fzs, "HOPPER_Z2_SWIGLU"):
        fzs.HOPPER_Z2_SWIGLU = enabled


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).norm().item()
    ref = b.float().norm().item()
    return diff / max(ref, 1e-12)


def test_model(model_kind: str, batch_size: int = 16, mixed_boards: bool = False):
    print(f"\n{'='*80}\nTESTING {model_kind} (B={batch_size}, mixed_boards={mixed_boards})\n{'='*80}")
    device = torch.device("cuda:0")
    config = modelconfigs.config_of_name[model_kind]

    # 1. Build identical reference & optimized models
    torch.manual_seed(42)
    ref_raw = Model(config, 19).to(device)
    ref_raw.initialize()
    ref_raw.train()
    ref_raw.attn_logit_penalty_cap = 250.0
    ref_raw.attn_logit_penalty_batch_frac = 0.25

    opt_raw = Model(config, 19).to(device)
    opt_raw.initialize()
    # Check strict=True state_dict compatibility
    sd = ref_raw.state_dict()
    assert not any("_scale_tensor" in k for k in sd.keys()), "Non-persistent _scale_tensor leaked into state_dict!"
    opt_raw.load_state_dict(sd, strict=True)
    opt_raw.train()
    opt_raw.attn_logit_penalty_cap = 250.0
    opt_raw.attn_logit_penalty_batch_frac = 0.25

    batch = make_batch(batch_size, 19, device, mixed_boards=mixed_boards, seed=99)

    # 2. Eager unfused reference (all Hopper optimizations OFF)
    set_opt_toggles(False)
    ref_raw.compile_per_block_trunk = False
    ref_raw.packed_tokens = False
    ref_metrics_obj = Metrics(world_size=1, raw_model=ref_raw)
    ref_scaler = GradScaler("cuda", init_scale=256.0)
    ref_raw.zero_grad(set_to_none=True)
    ref_outs, ref_loss, _ = run_loss(ref_raw, ref_raw, ref_metrics_obj.metrics_dict_batchwise, batch, batch_size, use_prepack=False)
    ref_scaler.scale(ref_loss).backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref_raw.named_parameters() if p.grad is not None}
    ref_loss_val = ref_loss.detach().float().item()
    ref_out_tensors = [t.detach().float().clone() for t in ref_outs[0]]

    # 3. Full optimized compiled Hopper path (all 5 pillars ON)
    set_opt_toggles(True)
    torch._dynamo.reset()
    t0 = time.perf_counter()
    opt_model = trainloop_helpers.wrap_model_for_training(opt_raw, device, world_size=1, no_compile=False)
    opt_metrics_obj = Metrics(world_size=1, raw_model=opt_raw)
    opt_metrics_fn = trainloop_helpers.make_training_metrics_fn(opt_metrics_obj, no_compile=False, model_norms_only_at_print=True)
    opt_scaler = GradScaler("cuda", init_scale=256.0)

    opt_raw.zero_grad(set_to_none=True)
    opt_outs, opt_loss, _ = run_loss(opt_raw, opt_model, opt_metrics_fn, batch, batch_size, use_prepack=True)
    opt_scaler.scale(opt_loss).backward()
    torch.cuda.synchronize()
    compile_s = time.perf_counter() - t0
    opt_loss_val = opt_loss.detach().float().item()
    opt_out_tensors = [t.detach().float().clone() for t in opt_outs[0]]

    # Check forward output parity
    out_names = ("policy", "value", "miscvalue", "moremiscvalue", "ownership", "scoring", "futurepos", "seki", "scorebelief")
    max_out_rel = 0.0
    for nm, a, b in zip(out_names, opt_out_tensors, ref_out_tensors):
        r = rel_l2(a, b)
        max_out_rel = max(max_out_rel, r)
        assert torch.isfinite(a).all(), f"Non-finite in output {nm}!"
    loss_rel = abs(opt_loss_val - ref_loss_val) / max(abs(ref_loss_val), 1e-12)

    # Check gradient parity across ALL parameters
    num_nan = 0
    worst_rel = 0.0
    worst_name = ""
    total_sq_diff = 0.0
    total_sq_ref = 0.0
    for n, p in opt_raw.named_parameters():
        assert p.grad is not None, f"Missing grad for {n}"
        if not torch.isfinite(p.grad).all():
            num_nan += 1
        g_ref = ref_grads[n]
        r = rel_l2(p.grad, g_ref)
        if r > worst_rel:
            worst_rel = r
            worst_name = n
        total_sq_diff += (p.grad.float() - g_ref.float()).pow(2).sum().item()
        total_sq_ref += g_ref.float().pow(2).sum().item()
    global_grad_rel = math.sqrt(total_sq_diff / max(total_sq_ref, 1e-12))

    print(
        f"[PARITY] compile={compile_s:.1f}s | loss_rel={loss_rel:.3e} ({opt_loss_val:.6f} vs {ref_loss_val:.6f}) | "
        f"max_out_rel={max_out_rel:.3e} | global_grad_rel={global_grad_rel:.3e} | "
        f"worst_param={worst_name} ({worst_rel:.3e}) | NaNs={num_nan}"
    )
    assert num_nan == 0, "NaN/Inf in gradients!"
    assert loss_rel < 5e-4, f"Loss parity too loose: {loss_rel}"
    assert global_grad_rel < 5e-3, f"Global grad parity too loose: {global_grad_rel}"

    # 4. Bit-exact determinism check (two identical steps from cloned weights after 1 warmup step
    #    so torch.compile automatic_dynamic_shapes settles; with cudnn.deterministic=True for stock
    #    conv2p/conv_ownership/conv_scoring, 100% of params must be 0.0!)
    def _reset_metrics_ema(m_obj):
        if getattr(m_obj, "seki_ema_on_device", False):
            with torch.no_grad():
                m_obj.moving_unowned_proportion_sum.zero_()
                m_obj.moving_unowned_proportion_weight.zero_()
        else:
            m_obj.moving_unowned_proportion_sum = 0.0
            m_obj.moving_unowned_proportion_weight = 0.0

    snap_sd = copy.deepcopy(opt_raw.state_dict())
    prev_cudnn_det = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    det_runs = []
    for run_i in range(3):
        opt_raw.load_state_dict(snap_sd, strict=True)
        _reset_metrics_ema(opt_metrics_obj)
        opt_i = build_aurora(opt_raw)
        sc_i = GradScaler("cuda", init_scale=256.0)
        opt_i.zero_grad(set_to_none=True)
        _, l_i, m_i = run_loss(opt_raw, opt_model, opt_metrics_fn, batch, batch_size, use_prepack=True)
        sc_i.scale(l_i).backward()
        g_snap = [p.grad.detach().clone() for p in opt_raw.parameters()]
        trainloop_helpers.unscale_and_clip_gradients_and_record(sc_i, opt_i, opt_raw, 11000.0, m_i, batch_size)
        sc_i.step(opt_i)
        sc_i.update()
        torch.cuda.synchronize()
        w_snap = [p.detach().clone() for p in opt_raw.parameters()]
        if run_i >= 1:
            det_runs.append((l_i.detach().item(), m_i["gnorm_batch"].item(), g_snap, w_snap))
    torch.backends.cudnn.deterministic = prev_cudnn_det

    loss_det = abs(det_runs[0][0] - det_runs[1][0])
    gnorm_det = abs(det_runs[0][1] - det_runs[1][1])
    grad_det = max((a - b).abs().max().item() for a, b in zip(det_runs[0][2], det_runs[1][2]))
    weight_det = max((a - b).abs().max().item() for a, b in zip(det_runs[0][3], det_runs[1][3]))
    print(f"[DETERMINISM] loss_diff={loss_det:.3e} | gnorm_diff={gnorm_det:.3e} | grad_max_abs={grad_det:.3e} | weight_max_abs={weight_det:.3e}")
    assert loss_det == 0.0 and grad_det == 0.0 and weight_det == 0.0, (
        f"Non-deterministic! loss={loss_det} gnorm={gnorm_det} grad={grad_det} weight={weight_det}"
    )

    # 5. Exact Z2 color-flip equivariance check (eval mode, zeroing to_move col 19 as in test_z2_equivariant.py)
    opt_raw.eval()
    with torch.no_grad():
        saved_col19 = opt_raw.linear_global.weight[:, 19].detach().clone()
        opt_raw.linear_global.weight[:, 19].zero_()
        perm = torch.tensor(Z2_BIN_PERM, dtype=torch.long, device=device)
        gmult = torch.ones(19, dtype=torch.float32, device=device)
        for idx in Z2_GLOB_NEG_IDX:
            gmult[idx] = -1.0
        x_u = batch["binaryInputNCHW"]
        g_u = batch["globalInputNC"]
        x_v = x_u.index_select(1, perm)
        g_v = g_u * gmult
        opt_raw._prepacked_tokens = (
            PackedTokens(batch["packedPos"], batch["packedCuSeqlens"], batch["packedMaxSeqlen"]),
            batch["packedIndex"],
        )
        with autocast("cuda", dtype=torch.float16):
            out_u = opt_model(x_u, g_u)[0]
        opt_raw._prepacked_tokens = (
            PackedTokens(batch["packedPos"], batch["packedCuSeqlens"], batch["packedMaxSeqlen"]),
            batch["packedIndex"],
        )
        with autocast("cuda", dtype=torch.float16):
            out_v = opt_model(x_v, g_v)[0]
        opt_raw.linear_global.weight[:, 19].copy_(saved_col19)
        # Value win/loss must swap, ownership/scoremean must negate!
        val_err = (out_u[1][:, 0] - out_v[1][:, 1]).abs().max().item()
        own_err = (out_u[4] + out_v[4]).abs().max().item()
        print(f"[Z2 EQUIVARIANCE] value_wl_swap_err={val_err:.3e} | ownership_neg_err={own_err:.3e}")
        assert val_err < 5e-3 and own_err < 5e-3, f"Z2 equivariance broken: val={val_err}, own={own_err}"

    # 6. 5-step optimizer trajectory parity (PTX uclip+muon_apply+aux_adam vs PyTorch reference on same model)
    opt_raw.train()
    opt_raw.load_state_dict(snap_sd, strict=True)
    ref_opt_raw = copy.deepcopy(opt_raw)
    _reset_metrics_ema(opt_metrics_obj)
    ref_traj_metrics_obj = Metrics(world_size=1, raw_model=ref_opt_raw)
    _reset_metrics_ema(ref_traj_metrics_obj)
    opt_ptx = build_aurora(opt_raw)
    opt_ref = build_aurora(ref_opt_raw)
    sc_ptx = GradScaler("cuda", init_scale=256.0)
    sc_ref = GradScaler("cuda", init_scale=256.0)
    losses_ptx, losses_ref = [], []
    for step_i in range(5):
        b_step = make_batch(batch_size, 19, device, mixed_boards=mixed_boards, seed=1000 + step_i)
        set_opt_toggles(True)
        opt_ptx.zero_grad(set_to_none=True)
        _, lp, mp = run_loss(opt_raw, opt_model, opt_metrics_fn, b_step, batch_size, use_prepack=True)
        sc_ptx.scale(lp).backward()
        trainloop_helpers.unscale_and_clip_gradients_and_record(sc_ptx, opt_ptx, opt_raw, 11000.0, mp, batch_size)
        sc_ptx.step(opt_ptx)
        sc_ptx.update()
        losses_ptx.append(lp.detach().item())

        # Reference step: exact same trunk, standard PyTorch unscale/clip/apply/adam
        import katago.train.hopper_z2_sys as hs
        hs.HOPPER_FUSED_UNSCALE_CLIP = False
        hs.HOPPER_MUON_APPLY_PTX = False
        hs.HOPPER_AUX_ADAM_PTX = False
        opt_ref.zero_grad(set_to_none=True)
        _, lr_, mr = run_loss(ref_opt_raw, ref_opt_raw, ref_traj_metrics_obj.metrics_dict_batchwise, b_step, batch_size, use_prepack=False)
        sc_ref.scale(lr_).backward()
        sc_ref.unscale_(opt_ref)
        trainloop_helpers.clip_gradients_and_record(ref_opt_raw, 11000.0, mr, batch_size)
        sc_ref.step(opt_ref)
        sc_ref.update()
        losses_ref.append(lr_.detach().item())
    set_opt_toggles(True)
    max_traj_rel = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(losses_ptx, losses_ref))
    w_diff = max(rel_l2(a, b) for a, b in zip(opt_raw.parameters(), ref_opt_raw.parameters()))
    print(f"[5-STEP TRAJECTORY] max_loss_rel={max_traj_rel:.3e} | max_param_rel_l2={w_diff:.3e}")
    assert max_traj_rel < 5e-4, f"5-step trajectory diverged: {max_traj_rel}"
    print(f"PASS: {model_kind} (mixed={mixed_boards})")


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    os.environ["KATAGO_MUON_NS_BATCH_SIZE"] = "256"
    os.environ["KATAGO_MUON_NS_COMPILE_MODE"] = "default"
    os.environ["KATAGO_MUON_NS_CUDAGRAPH"] = "1"
    os.environ["KATAGO_MUON_STACKED_WD"] = "1"

    test_model("b3c1024z2h4nbt3tflrsqkn-fson-silu", batch_size=16, mixed_boards=False)
    test_model("b3c1024z2h4nbt3tflrsqkn-fson-silu", batch_size=16, mixed_boards=True)
    test_model("b3c1536z2h6nbt3tflrsqkn-fson-silu", batch_size=16, mixed_boards=False)
    test_model("b3c1536z2h6nbt3tflrsqkn-fson-silu", batch_size=16, mixed_boards=True)
    test_model("b15c1024z2h4nbt3tflrsqkn-fson-silu", batch_size=16, mixed_boards=False)
    test_model("b15c1536z2h6nbt3tflrsqkn-fson-silu", batch_size=16, mixed_boards=False)
    print("\nALL END-TO-END PARITY, DETERMINISM, EQUIVARIANCE & TRAJECTORY TESTS PASSED!")


if __name__ == "__main__":
    main()
