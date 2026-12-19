"""CPU unit tests verifying Pass-1, Pass-2, and Pass-3 forensic audit bugfixes and v17-compatible Color-Flip + Flag."""

from __future__ import annotations

import ast
import contextlib
import datetime
import gzip
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
import zlib

import numpy as np
import pytest
import torch

from katago.train import afterstate_s0
from katago.train import data_processing_pytorch as dp_mod
from katago.train import load_model as load_model_mod
from katago.train import model_pytorch
from katago.train import modelconfigs
from katago.train import perf_config
from katago.train import trainloop_helpers
from katago.train.data_processing_pytorch import (
    ColorFlipConfig,
    GLOBAL_TARGETS_NC_CHANNELS,
    _compute_packed_layout_np,
    apply_color_flip_batch,
    apply_symmetry,
    read_npz_training_data,
)
from katago.train.metrics_pytorch import Metrics
from katago.train.model_pytorch import EXTRA_SCORE_DISTR_RADIUS, Model, NormMask, RMSNormMask, _pack_board_tokens
from muon import muon as muon_mod
from muon.muon import SingleDeviceMuonWithAuxAdam
import check_training_paths as ctp_mod
import refresh_batchnorm_stats as refresh_bn_mod
import train as train_mod


REPO_ROOT = Path(__file__).resolve().parents[2]
PTX_DIR = REPO_ROOT / "python" / "katago" / "train" / "ptx_kernels"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_small_qkn_config(use_qk_norm: bool = True, q_dim: int = 32, v_dim: int = 32):
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrsqkn-fson-silu"])
    cfg["attention_qk_norm"] = use_qk_norm
    cfg["trunk_num_channels"] = 32
    cfg["mid_num_channels"] = 32
    cfg["gpool_num_channels"] = 8
    cfg["p1_num_channels"] = 8
    cfg["g1_num_channels"] = 8
    cfg["v1_num_channels"] = 8
    cfg["sbv2_num_channels"] = 8
    cfg["v2_size"] = 16
    cfg["transformer_heads"] = 2
    cfg["transformer_kv_heads"] = 2
    cfg["attention_query_head_dim"] = q_dim
    cfg["attention_value_head_dim"] = v_dim
    cfg["transformer_ffn_channels"] = 32
    cfg["block_kind"] = [cfg["block_kind"][0]]
    return cfg


def _make_small_tfrs_config():
    cfg = dict(modelconfigs.config_of_name["b7c96h3tfrs"])
    cfg["trunk_num_channels"] = 32
    cfg["transformer_heads"] = 2
    cfg["transformer_kv_heads"] = 2
    cfg["attention_query_head_dim"] = 8
    cfg["attention_value_head_dim"] = 8
    cfg["transformer_ffn_channels"] = 32
    cfg["block_kind"] = cfg["block_kind"][:1]
    return cfg


def _run_export(tmp_path: Path, model: Model, *flags: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = tmp_path / "checkpoint.ckpt"
    torch.save({"config": model.config, "model": model.state_dict()}, ckpt_path)
    exporter = REPO_ROOT / "python" / "export_model_pytorch.py"
    env = dict(os.environ)
    env["KATAGO_FUSED_SWIGLU_KERNEL"] = "0"
    return subprocess.run(
        [
            sys.executable, str(exporter),
            "-checkpoint", str(ckpt_path),
            "-export-dir", str(tmp_path),
            "-model-name", "unit-test-net",
            "-filename-prefix", "net",
            *flags,
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, env=env,
    )


# ---------------------------------------------------------------------------
# 1. PTX, Triton board_attention, and fused_swiglu kernel fixes
# ---------------------------------------------------------------------------

def test_ptx_kernel_fixes():
    fused_src = (PTX_DIR / "fused_rope_attn_ptx.cu").read_text()
    assert "const float* gkn2_ptr = (has_gkn2 && norm_batch > 0) ? gkn2_c.data_ptr<float>() : nullptr;" in fused_src
    assert "gkn2_ptr = (has_gkn2 && norm_batch > 0) ? gqn2_c.data_ptr<float>()" not in fused_src

    rope_src = (PTX_DIR / "rope_qkn_ptx.cu").read_text()
    start = rope_src.index("void st_global_wb_v4_u32")
    fn_body = rope_src[start : rope_src.index("\n}", start) + 2]
    assert ': "memory"' in fn_body

    # Pass-3 P2-2: all shfl.sync.bfly.b32 instructions must be asm volatile, and cvt.rn.bf16x2.f32
    # must be guarded by __CUDA_ARCH__ >= 800.
    assert 'asm("shfl.sync.bfly.b32' not in rope_src
    assert rope_src.count('asm volatile("shfl.sync.bfly.b32') == 10
    cvt_start = rope_src.index("uint32_t f32x2_to_bf16x2")
    cvt_body = rope_src[cvt_start : rope_src.index("\n}", cvt_start) + 2]
    assert "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800" in cvt_body
    assert "cvt.rn.bf16x2.f32" in cvt_body
    assert "#else" in cvt_body


def test_board_attention_bwd_scales_ds_before_cast_in_all_4_kernels():
    src = (REPO_ROOT / "python" / "katago" / "train" / "board_attention.py").read_text()

    def fn_body(name: str) -> str:
        start = src.index(f"def {name}(")
        next_def = src.find("\n@triton.jit", start + 1)
        next_top = src.find("\n_TMA_FWD_SETTING", start + 1)
        next_cfg = src.find("\n# Measured", start + 1)
        ends = [x for x in (next_def, next_top, next_cfg) if x != -1]
        return src[start : min(ends)]

    b1 = fn_body("_attn_bwd_kernel")
    assert "ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None]) * scale" in b1
    assert "tl.dot(ds_lo, k) * scale" not in b1
    assert "(dk * scale)" not in b1

    b2 = fn_body("_varlen_bwd_kernel")
    assert "ds = p * (_dot(do, tl.trans(v), IEEE) - delta[:, None]) * scale" in b2
    assert "_dot(ds_lo, k, IEEE) * scale" not in b2
    assert "(dk * scale)" not in b2

    b3 = fn_body("_varlen_bwd_dq_tma_kernel")
    assert b3.count("ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None]) * scale") == 2
    assert "(dq * scale)" not in b3

    b4 = fn_body("_varlen_bwd_dkv_tma_kernel")
    assert b4.count("ds_t = p_t * (tl.dot(v, tl.trans(do)) - delta[None, :]) * scale") == 2
    assert "(dk * scale)" not in b4


def test_fused_swiglu_tma_ready_clones_unaligned_contiguous_slice():
    src = (REPO_ROOT / "python" / "katago" / "train" / "fused_swiglu.py").read_text()
    start = src.index("def _tma_ready(")
    body = src[start : src.index("\n\n", start)]
    assert "t.clone(memory_format=torch.contiguous_format)" in body
    assert "t = t.contiguous()" not in body

    # Empirically verify an unaligned contiguous slice stays unaligned with .contiguous()
    # but becomes 16-byte aligned with .clone(memory_format=torch.contiguous_format).
    buf = torch.empty(10, 64, dtype=torch.float16)
    # Offset by 1 element (2 bytes) inside a flat view -> still contiguous, guaranteed misaligned mod 16!
    sliced = buf.view(-1)[1 : 1 + 8 * 64].view(8, 64)
    assert sliced.is_contiguous()
    assert sliced.data_ptr() % 16 != 0
    assert sliced.contiguous().data_ptr() == sliced.data_ptr()
    cloned = sliced.clone(memory_format=torch.contiguous_format)
    assert cloned.is_contiguous()
    assert cloned.data_ptr() % 16 == 0


# ---------------------------------------------------------------------------
# 2. model_pytorch.py fixes: NormMask, _rms_norm_amp, ADDMM 4D residual, parity idx
# ---------------------------------------------------------------------------

def test_normmask_fp16_and_last_batchnorm_guards(monkeypatch):
    monkeypatch.delenv("KATAGO_AMP_NORMMASK", raising=False)
    assert model_pytorch.env_flag("KATAGO_AMP_NORMMASK", default=False) is False

    monkeypatch.setattr(model_pytorch, "AMP_NORMMASK", True)
    mask = torch.ones(2, 1, 8, 8, dtype=torch.float32)

    def make_nm_cfg(norm_kind):
        return {
            "norm_kind": norm_kind,
            "bnorm_epsilon": 1e-4,
            "bnorm_running_avg_momentum": 0.01,
            "gamma_weight_decay_center_1": True,
        }

    # FP16 must NEVER stay in float16 regardless of norm_kind or is_last_batchnorm.
    for norm_kind in ("fixup", "fixscale", "fixscaleonenorm"):
        for is_last in (False, True):
            nm = NormMask(
                c_in=16,
                config=make_nm_cfg(norm_kind),
                fixup_use_gamma=True,
                is_last_batchnorm=is_last,
            )
            x_fp16 = torch.ones(2, 16, 8, 8, dtype=torch.float16, requires_grad=True)
            out = nm.apply_gamma_beta_scale_mask(x_fp16, mask)
            assert out.dtype == torch.float32, f"FP16 leaked low precision for {norm_kind} is_last={is_last}"

            out.backward(torch.full_like(out, 2000.0))
            assert torch.isfinite(nm.beta.grad).all()
            assert torch.isfinite(nm.gamma.grad).all()
            assert nm.beta.grad.abs().max().item() > 100000.0

    # BF16 with is_last_batchnorm=True must NEVER stay in bfloat16 (norm_trunkfinal protection).
    for norm_kind in ("fixup", "fixscale", "fixscaleonenorm"):
        nm_last = NormMask(
            c_in=16,
            config=make_nm_cfg(norm_kind),
            fixup_use_gamma=True,
            is_last_batchnorm=True,
        )
        x_bf16 = torch.ones(2, 16, 8, 8, dtype=torch.bfloat16)
        assert nm_last.apply_gamma_beta_scale_mask(x_bf16, mask).dtype == torch.float32

        nm_inner = NormMask(
            c_in=16,
            config=make_nm_cfg(norm_kind),
            fixup_use_gamma=True,
            is_last_batchnorm=False,
        )
        assert nm_inner.apply_gamma_beta_scale_mask(x_bf16, mask).dtype == torch.bfloat16

        monkeypatch.setattr(model_pytorch, "AMP_NORMMASK", False)
        assert nm_inner.apply_gamma_beta_scale_mask(x_bf16, mask).dtype == torch.float32
        monkeypatch.setattr(model_pytorch, "AMP_NORMMASK", True)


def test_rms_norm_amp_fp16_guard_prevents_dweight_overflow(monkeypatch):
    monkeypatch.setattr(model_pytorch, "FUSED_RMSNORM", False)
    monkeypatch.setattr(model_pytorch, "RMSNORM_CAST_WEIGHT", True)

    rn = torch.nn.RMSNorm(16)
    x_fp16 = torch.ones(2, 64, 16, dtype=torch.float16, requires_grad=True)
    y = model_pytorch._rms_norm_amp(rn, x_fp16)
    y.backward(torch.full_like(y, 1000.0))
    assert torch.isfinite(rn.weight.grad).all()
    assert rn.weight.grad.abs().min().item() > 100000.0

    rn_bf16 = torch.nn.RMSNorm(16)
    x_bf16 = torch.ones(2, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = model_pytorch._rms_norm_amp(rn_bf16, x_bf16)
    y_bf16.backward(torch.ones_like(y_bf16))
    assert torch.isfinite(rn_bf16.weight.grad).all()


def test_addmm_residual_preserves_skip_connection_for_4d_nchw(monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setattr(model_pytorch, "FUSED_SWIGLU_KERNEL", False)
    monkeypatch.setattr(model_pytorch, "FUSED_ROPE_BACKWARD", False)
    monkeypatch.setattr(model_pytorch, "FUSED_QK_NORM", False)
    monkeypatch.setattr(model_pytorch, "FUSED_RMSNORM", False)

    cfg = _make_small_qkn_config(use_qk_norm=False, q_dim=8, v_dim=8)
    cfg["mid_num_channels"] = 16
    nbt = model_pytorch.NestedBottleneckTransformerBlock(
        name="test_nbt",
        internal_length=1,
        c_main=32,
        c_mid=16,
        config=cfg,
        activation="silu",
        pos_len=5,
        use_swiglu=True,
        use_rope=True,
    )
    nbt.initialize(fixup_scale=1.0)
    nbt.eval()

    x = torch.randn(2, 32, 5, 5)
    mask = torch.ones(2, 1, 5, 5)
    mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)
    mask_sum = float(mask.sum().item())

    monkeypatch.setattr(model_pytorch, "ADDMM_RESIDUAL", False)
    with torch.no_grad():
        out_ref = nbt(x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)

    monkeypatch.setattr(model_pytorch, "ADDMM_RESIDUAL", True)
    with torch.no_grad():
        out_addmm = nbt(x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)

    assert torch.allclose(out_ref, out_addmm, atol=1e-6, rtol=1e-6)


def test_value_head_uses_explicit_komi_parity_index():
    src = inspect.getsource(model_pytorch.ValueHead.forward)
    assert "input_global[:,18:19]" in src
    assert "input_global[:,-1:]" not in src


# ---------------------------------------------------------------------------
# 3. muon/muon.py fixes
# ---------------------------------------------------------------------------

def test_muon_aux_adam_removed_fused_adamw_and_matches_scalar_reference(monkeypatch):
    # Pass-3 P0-2: buggy torch._fused_adamw_ path was completely deleted; even if env var is set,
    # AuxAdam always runs the clean _foreach path and matches the scalar reference bit-for-bit.
    monkeypatch.setenv("KATAGO_MUON_FUSED_AUX_ADAM", "1")
    fused_called = []
    monkeypatch.setattr(torch, "_fused_adamw_", lambda *a, **kw: fused_called.append(True), raising=False)

    torch.manual_seed(99)
    p_reg = torch.nn.Parameter(torch.randn(32, dtype=torch.float32))
    p_noreg = torch.nn.Parameter(torch.randn(32, dtype=torch.float32))
    p_reg_ref = torch.nn.Parameter(p_reg.detach().clone())
    p_noreg_ref = torch.nn.Parameter(p_noreg.detach().clone())

    opt = SingleDeviceMuonWithAuxAdam([
        {"params": [p_reg], "use_muon": False, "lr": 1e-3, "weight_decay": 1e-2},
        {"params": [p_noreg], "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
    ])
    assert not hasattr(opt, "use_fused_aux_adam")
    assert not hasattr(opt, "_fused_adam_step_cache")

    opt_ref = SingleDeviceMuonWithAuxAdam([
        {"params": [p_reg_ref], "use_muon": False, "lr": 1e-3, "weight_decay": 1e-2},
        {"params": [p_noreg_ref], "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
    ])
    opt_ref.use_foreach_aux_adam = False

    for _ in range(5):
        g1 = torch.randn(32, dtype=torch.float32)
        g2 = torch.randn(32, dtype=torch.float32)
        p_reg.grad = g1.clone()
        p_noreg.grad = g2.clone()
        p_reg_ref.grad = g1.clone()
        p_noreg_ref.grad = g2.clone()
        opt.step()
        opt_ref.step()

    assert fused_called == []
    assert torch.allclose(p_reg, p_reg_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(p_noreg, p_noreg_ref, atol=1e-6, rtol=1e-6)
    assert "_fused_adamw_" not in inspect.getsource(muon_mod._MuonWithAuxAdamBase)


def test_muon_no_static_out_aliasing_on_transposed_deferred_updates(monkeypatch):
    p_tall = torch.nn.Parameter(torch.randn(16, 1))
    p_tall.grad = torch.randn(16, 1)
    p_wide = torch.nn.Parameter(torch.randn(1, 16))
    p_wide.grad = torch.randn(1, 16)

    opt = SingleDeviceMuonWithAuxAdam([
        {"params": [p_tall, p_wide], "use_muon": True, "lr": 0.02, "weight_decay": 0.0},
    ])

    captured_ns_outputs = []

    def fake_ns(inp, steps=5):
        out = inp.to(torch.bfloat16).clone()
        captured_ns_outputs.append(out)
        return out

    monkeypatch.setattr(muon_mod, "zeropower_via_newtonschulz5_compiled", fake_ns)

    deferred = {}
    opt._step_muon_params_batched(opt.param_groups[0], [0, 1], deferred_updates=deferred)
    assert len(captured_ns_outputs) == 1
    static_out = captured_ns_outputs[0]

    snap_tall = deferred[p_tall].clone()
    snap_wide = deferred[p_wide].clone()
    assert deferred[p_tall].data_ptr() != static_out.data_ptr()
    assert deferred[p_wide].data_ptr() != static_out.data_ptr()

    static_out.fill_(999.0)
    assert torch.equal(deferred[p_tall], snap_tall)
    assert torch.equal(deferred[p_wide], snap_wide)


def test_muon_cudagraph_and_ptx_defaults_false_and_compile_mode_guards(monkeypatch):
    monkeypatch.delenv("KATAGO_MUON_NS_CUDAGRAPH", raising=False)
    monkeypatch.delenv("KATAGO_PTX_KERNELS", raising=False)
    monkeypatch.delenv("KATAGO_PERF_CONFIG", raising=False)
    p = torch.nn.Parameter(torch.randn(8, 8))
    opt_default = SingleDeviceMuonWithAuxAdam([{"params": [p], "use_muon": True}])
    assert opt_default._use_ns_cudagraph is False
    assert opt_default._use_ptx_apply is False

    monkeypatch.setenv("KATAGO_MUON_NS_CUDAGRAPH", "1")
    for mode in ("max-autotune", "reduce-overhead"):
        monkeypatch.setattr(muon_mod, "_NS_COMPILE_MODE", mode)
        opt = SingleDeviceMuonWithAuxAdam([{"params": [p], "use_muon": True}])
        assert opt._use_ns_cudagraph is False

    monkeypatch.setattr(muon_mod, "_NS_COMPILE_MODE", "max-autotune-no-cudagraphs")
    opt2 = SingleDeviceMuonWithAuxAdam([{"params": [p], "use_muon": True}])
    assert opt2._use_ns_cudagraph is True


def test_muon_ptx_apply_requires_contiguous_params():
    src = inspect.getsource(muon_mod._MuonWithAuxAdamBase._apply_muon_updates)
    assert "p.is_contiguous()" in src

    base = torch.randn(8, 16)
    p = torch.nn.Parameter(base.t())  # non-contiguous (16, 8)
    assert not p.is_contiguous()
    u = torch.randn(16, 8, dtype=torch.bfloat16)
    opt = SingleDeviceMuonWithAuxAdam([{"params": [p], "use_muon": True, "lr": 0.01, "weight_decay": 0.01}])
    before = p.detach().clone()
    with torch.no_grad():
        opt._apply_muon_updates(opt.param_groups[0], [p], [u])
    assert not torch.equal(p, before)


# ---------------------------------------------------------------------------
# 4. afterstate_s0.py P0 seki_weight_scale fix
# ---------------------------------------------------------------------------

def test_afterstate_s0_ineligible_rows_zero_ownership_weight_and_preserve_seki_ema():
    n = 4
    pos_len = 19
    bin_packed = np.zeros((n, 22, 46), dtype=np.uint8)
    bin_packed[:, 0, :45] = 0xFF
    bin_packed[:, 0, 45] = 0x80
    glob_in = np.zeros((n, 19), dtype=np.float32)
    pol = np.ones((n, 2, 362), dtype=np.float32)
    gtgt = np.zeros((n, GLOBAL_TARGETS_NC_CHANNELS), dtype=np.float32)
    gtgt[:, 24] = 0.0
    gtgt[:, 25] = 1.0
    gtgt[:, 26] = 1.0
    gtgt[:, 27] = 1.0
    gtgt[:, 28] = 1.0
    gtgt[:, 29] = 1.0
    gtgt[:, 33] = 1.0
    gtgt[:, 34] = 1.0
    gtgt[:, 35] = 0.0
    gtgt[:, 64] = 1.0  # reanalyzed -> forces ineligible without needing C++ .so
    sd = np.zeros((n, 842), dtype=np.float32)
    sd[:, 421] = 100.0
    val = np.ones((n, 5, pos_len, pos_len), dtype=np.float32)
    q_raw = np.zeros((n, 3, 362), dtype=np.int16)

    cfg = afterstate_s0.AfterstateS0Config(mode="antithetic", prob=1.0, weight=1.0)
    _, _, _, out_gtgt, _, out_val, _ = afterstate_s0.augment_shard_with_s0(
        bin_packed, glob_in, pol, gtgt, sd, val, q_raw,
        include_qvalues=False, config=cfg, rand=np.random.default_rng(0),
    )

    inelig = out_gtgt[1::2]
    assert np.all(inelig[:, 24] == 1.0)
    assert np.all(inelig[:, 25] == 0.0)
    assert np.all(inelig[:, 26] == 0.0)
    assert np.all(inelig[:, 27] == 0.0)
    assert np.all(inelig[:, 28] == 0.0)
    assert np.all(inelig[:, 29] == 0.0)
    assert np.all(inelig[:, 33] == 0.0)
    assert np.all(inelig[:, 34] == 0.0)
    assert np.all(inelig[:, 35] == 1.0)

    small_cfg = dict(modelconfigs.config_of_name["b1c6nbt"])
    model = Model(small_cfg, pos_len=pos_len)
    metrics = Metrics(world_size=1, raw_model=model)

    seki_logits = torch.zeros((2 * n, 4, pos_len, pos_len))
    target_seki = torch.zeros((2 * n, pos_len, pos_len))
    target_own = torch.from_numpy(out_val[:, 0, :, :])
    weight_own = torch.from_numpy(out_gtgt[:, 27])
    global_w = torch.from_numpy(out_gtgt[:, 25])
    mask = torch.ones((2 * n, pos_len, pos_len))
    mask_sum_hw = mask.sum(dim=(1, 2))

    _, seki_scale = metrics.loss_seki_samplewise(
        seki_logits, target_seki, target_own, weight_own, mask, mask_sum_hw, global_w,
        is_training=True, skip_moving_update=False,
    )
    moving_unowned = (metrics.moving_unowned_proportion_sum / metrics.moving_unowned_proportion_weight).item()
    assert moving_unowned == pytest.approx(0.0, abs=1e-7)
    assert float(seki_scale) == pytest.approx(8.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 5. Color-Flip + Flag: transforms, 1.0x loss balance, disable_optimistic_policy,
#    packed tokens parity, DDP world_size=2, v17 export -> eval_bin_gz_val parity
# ---------------------------------------------------------------------------

def _make_synthetic_batch(b: int = 3, pos_len: int = 19, board_h: int = 13, board_w: int = 11):
    torch.manual_seed(123)
    binary = torch.zeros((b, 22, pos_len, pos_len), dtype=torch.float32)
    binary[:, 0, :board_h, :board_w] = 1.0
    for c in range(1, 22):
        if c == 8:
            continue
        binary[:, c, :board_h, :board_w] = (torch.rand((b, board_h, board_w)) > 0.7).float()

    glob = torch.randn((b, 19), dtype=torch.float32)
    pol = torch.rand((b, 2, pos_len * pos_len + 1), dtype=torch.float32) + 0.01
    gtgt = torch.randn((b, GLOBAL_TARGETS_NC_CHANNELS), dtype=torch.float32)
    for off in (0, 4, 8, 12, 16):
        probs = torch.softmax(torch.randn((b, 3)), dim=1)
        gtgt[:, off : off + 3] = probs
    gtgt[:, 24] = 0.0
    gtgt[:, 25] = 1.0
    gtgt[:, 26] = 1.0
    gtgt[:, 27] = 1.0
    gtgt[:, 28] = 1.0
    gtgt[:, 29] = 1.0
    gtgt[:, 33] = 1.0
    gtgt[:, 34] = 1.0
    gtgt[:, 35] = 0.0

    sd_len = 2 * (pos_len * pos_len + EXTRA_SCORE_DISTR_RADIUS)
    sd = torch.zeros((b, sd_len), dtype=torch.float32)
    for i in range(b):
        sd[i, 100 + i * 37] = 70.0
        sd[i, 101 + i * 37] = 30.0

    val = torch.randn((b, 5, pos_len, pos_len), dtype=torch.float32) * binary[:, 0:1]
    qval = torch.randn((b, 3, pos_len * pos_len + 1), dtype=torch.float32)
    qval[:, 2, :] = torch.randint(0, 50, (b, pos_len * pos_len + 1)).float()
    return binary, glob, pol, gtgt, sd, val, qval


@pytest.mark.parametrize("policy_mode", ["disable", "keep_no_opt"])
def test_color_flip_exact_transform_all_channels_and_non_mutation(policy_mode):
    binary, glob, pol, gtgt, sd, val, qval = _make_synthetic_batch(b=3, pos_len=19, board_h=13, board_w=11)
    gtgt_before = gtgt.clone()
    cfg = ColorFlipConfig(mode="plane8", policy_mode=policy_mode)

    out_bin, out_glob, out_pol, out_gtgt, out_sd, out_val, out_q = apply_color_flip_batch(
        binary, glob, pol, gtgt, sd, val, qval, cfg
    )

    # Caller's input tensor must NEVER be mutated in place.
    assert torch.equal(gtgt, gtgt_before)

    assert out_bin.shape == (6, 22, 19, 19)
    assert out_glob.shape == (6, 19)
    assert out_pol.shape == (6, 2, 362)
    assert out_gtgt.shape == (6, 80)
    assert out_sd.shape == (6, 842)
    assert out_val.shape == (6, 5, 19, 19)
    assert out_q.shape == (6, 3, 362)

    # Even rows == original rows (with 2x policy weights in disable mode for 1.0x loss balance)
    assert torch.equal(out_bin[0::2], binary)
    assert torch.equal(out_glob[0::2], glob)
    assert torch.equal(out_pol[0::2], pol)
    expected_gtgt_orig = gtgt.clone()
    if policy_mode == "disable":
        expected_gtgt_orig[:, 26] *= 2.0
        expected_gtgt_orig[:, 28] *= 2.0
    assert torch.equal(out_gtgt[0::2], expected_gtgt_orig)
    assert torch.equal(out_sd[0::2], sd)
    assert torch.equal(out_val[0::2], val)
    assert torch.equal(out_q[0::2], qval)

    # Odd rows == exact flipped rows
    fb, fg, fp, ft, fs, fv, fq = (
        out_bin[1::2], out_glob[1::2], out_pol[1::2], out_gtgt[1::2],
        out_sd[1::2], out_val[1::2], out_q[1::2],
    )

    assert torch.equal(fb[:, 1], binary[:, 2])
    assert torch.equal(fb[:, 2], binary[:, 1])
    assert torch.equal(fb[:, 18], binary[:, 19])
    assert torch.equal(fb[:, 19], binary[:, 18])
    assert torch.equal(fb[:, 20], binary[:, 21])
    assert torch.equal(fb[:, 21], binary[:, 20])
    assert torch.equal(fb[:, 8], binary[:, 0])
    assert (fb[:, 8, 13:, :] == 0.0).all()
    assert (fb[:, 8, :, 11:] == 0.0).all()
    for unchanged_c in (0, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17):
        assert torch.equal(fb[:, unchanged_c], binary[:, unchanged_c])

    for c in range(19):
        if c in (5, 16, 18):
            assert torch.equal(fg[:, c], -glob[:, c])
        else:
            assert torch.equal(fg[:, c], glob[:, c])

    assert torch.equal(fp, pol)

    swap_map = {0: 1, 1: 0, 4: 5, 5: 4, 8: 9, 9: 8, 12: 13, 13: 12, 16: 17, 17: 16}
    neg_set = {3, 7, 11, 15, 19, 20, 21, 47, 57, 58, 61}
    for c in range(GLOBAL_TARGETS_NC_CHANNELS):
        if c in swap_map:
            assert torch.equal(ft[:, c], gtgt[:, swap_map[c]])
        elif c in neg_set:
            assert torch.equal(ft[:, c], -gtgt[:, c])
        elif c in (26, 28) and policy_mode == "disable":
            assert torch.equal(ft[:, c], torch.zeros_like(gtgt[:, c]))
        else:
            assert torch.equal(ft[:, c], gtgt[:, c])

    assert torch.equal(fs, torch.flip(sd, dims=[1]))
    offsets = torch.arange(-420.5, 421.5, 1.0)
    mean_orig = (sd / 100.0 * offsets).sum(dim=1)
    mean_flip = (fs / 100.0 * offsets).sum(dim=1)
    assert torch.allclose(mean_flip, -mean_orig, atol=1e-5)

    assert torch.equal(fv, -val)
    assert torch.equal(fq, torch.zeros_like(qval))


def test_color_flip_disable_preserves_exact_1x_policy_ratio_and_logged_metrics():
    """Verify 2x orig / 0x flip policy weights preserve exact 1.0x Value:Policy ratio,
    1.0x policy gradient scale, 1.0x p0lopt/p0sopt, and 1.0x logged p0loss/p1loss/pacc1/ptentr."""
    torch.manual_seed(7)
    pos_len = 19
    cfg = _make_small_tfrs_config()
    model = Model(cfg, pos_len=pos_len)
    model.initialize()
    metrics_obj = Metrics(world_size=1, raw_model=model)

    binary, glob, pol, gtgt, sd, val, _ = _make_synthetic_batch(b=3, pos_len=pos_len, board_h=9, board_w=9)
    gtgt[:, 0] = 0.9
    gtgt[:, 1] = 0.1
    gtgt[:, 2] = 0.0
    gtgt[:, 3] = 20.0
    gtgt[:, 12] = 0.9
    gtgt[:, 13] = 0.1
    gtgt[:, 15] = 20.0
    gtgt[:, 25] = torch.tensor([1.0, 0.5, 1.5])  # non-uniform global weights

    out_bin, out_glob, out_pol, out_gtgt, out_sd, out_val, _ = apply_color_flip_batch(
        binary, glob, pol, gtgt, sd, val, None,
        ColorFlipConfig(mode="plane8", policy_mode="disable"),
    )

    batch_orig = {
        "binaryInputNCHW": binary,
        "globalInputNC": glob,
        "policyTargetsNCMove": pol,
        "globalTargetsNC": gtgt,
        "scoreDistrN": sd,
        "valueTargetsNCHW": val,
    }
    batch_cf = {
        "binaryInputNCHW": out_bin,
        "globalInputNC": out_glob,
        "policyTargetsNCMove": out_pol,
        "globalTargetsNC": out_gtgt,
        "scoreDistrN": out_sd,
        "valueTargetsNCHW": out_val,
    }

    # Build exact symmetric-in-perspective predictions so value loss on flip == value loss on orig,
    # allowing exact 1.0x Value:Policy loss ratio and per-policy-logit gradient verification.
    with torch.no_grad():
        raw_orig = model(binary, glob)
        post_orig_det = model.postprocess_output(raw_orig)

    def _clone_leaf_post(post_tuple):
        head0 = tuple(t.detach().clone().requires_grad_(True) for t in post_tuple[0])
        return (head0,)

    def _mirror_post_for_cf(post_tuple):
        # Interleave (orig, mirrored_orig) so flip predictions are exact sign-symmetric counterparts.
        (
            pol_l, val_l, tdv_l, tds, own, sc, fp, seki,
            sm, ssd, lead, vt, stve, stse, sb,
        ) = post_tuple[0]
        def pair(a, b):
            return torch.stack((a, b), dim=1).reshape(a.shape[0] * 2, *a.shape[1:])
        val_flip = val_l[:, [1, 0, 2]]
        tdv_flip = tdv_l[:, :, [1, 0, 2]]
        seki_flip = seki[:, [0, 2, 1, 3]]
        head0 = (
            pair(pol_l, pol_l),
            pair(val_l, val_flip),
            pair(tdv_l, tdv_flip),
            pair(tds, -tds),
            pair(own, -own),
            pair(sc, -sc),
            pair(fp, -fp),
            pair(seki, seki_flip),
            pair(sm, -sm),
            pair(ssd, ssd),
            pair(lead, -lead),
            pair(vt, vt),
            pair(stve, stve),
            pair(stse, stse),
            pair(sb, torch.flip(sb, dims=[1])),
        )
        return (tuple(t.detach().clone().requires_grad_(True) for t in head0),)

    post_orig = _clone_leaf_post(post_orig_det)
    post_cf = _mirror_post_for_cf(post_orig_det)

    def eval_m(post, batch):
        return metrics_obj.metrics_dict_batchwise(
            model, post, None, batch,
            is_training=False,
            soft_policy_weight_scale=8.0,
            disable_optimistic_policy=False,
            meta_kata_only_soft_policy=False,
            value_loss_scale=0.6,
            td_value_loss_scales=[0.6, 0.6, 0.6],
            seki_loss_scale=1.0,
            variance_time_loss_scale=1.0,
            main_loss_scale=None,
            intermediate_loss_scale=None,
            include_model_norms=False,
        )

    m_orig = eval_m(post_orig, batch_orig)
    m_cf = eval_m(post_cf, batch_cf)

    # wsum doubles (N -> 2N), and EVERY per-sample logged metric (sum / wsum) is exact 1.0x!
    assert m_cf["wsum"].item() == pytest.approx(2.0 * m_orig["wsum"].item(), rel=1e-6)
    for key in (
        "p0loss_sum", "p1loss_sum", "p0softloss_sum", "p1softloss_sum",
        "p0lopt_sum", "p0loptw_sum", "p0sopt_sum", "p0soptw_sum",
        "pacc1_sum", "ptentr_sum", "ptsoftentr_sum",
        "vloss_sum", "oloss_sum", "smloss_sum", "sbcdfloss_sum", "sbpdfloss_sum",
    ):
        per_samp_orig = m_orig[key].item() / m_orig["wsum"].item()
        per_samp_cf = m_cf[key].item() / m_cf["wsum"].item()
        assert per_samp_cf == pytest.approx(per_samp_orig, rel=1e-5, abs=1e-6), f"Mismatch in {key}"

    # Exact 1.0x Value:Policy loss ratio
    ratio_orig = m_orig["vloss_sum"].item() / m_orig["p0loss_sum"].item()
    ratio_cf = m_cf["vloss_sum"].item() / m_cf["p0loss_sum"].item()
    assert ratio_cf == pytest.approx(ratio_orig, rel=1e-5)

    # Exact 1.0x policy gradient (per-sample normalized loss) on original rows, and exact 0 gradient on flipped rows!
    (m_orig["loss_sum"] / m_orig["wsum"]).backward()
    (m_cf["loss_sum"] / m_cf["wsum"]).backward()
    grad_pol_orig = post_orig[0][0].grad
    grad_pol_cf = post_cf[0][0].grad
    assert torch.allclose(grad_pol_cf[0::2], grad_pol_orig, atol=1e-6, rtol=1e-5)
    assert torch.equal(grad_pol_cf[1::2], torch.zeros_like(grad_pol_cf[1::2]))


def test_color_flip_packed_tokens_parity_with_pack_board_tokens():
    """Verify _compute_packed_layout_np(np.repeat(mask_nhw, 2, axis=0), symm) matches _pack_board_tokens
    bit-for-bit across all 8 symmetries on mixed 9x9, 13x13, 19x19, and 10x14 boards."""
    pos_len = 19
    dims = [(9, 9), (13, 13), (19, 19), (10, 14)]
    mask_raw = np.zeros((len(dims), pos_len, pos_len), dtype=bool)
    for i, (h, w) in enumerate(dims):
        mask_raw[i, :h, :w] = True

    mask_t = torch.from_numpy(mask_raw.astype(np.float32)).unsqueeze(1)  # (4, 1, 19, 19)
    for symm in range(8):
        # Reference: apply_symmetry on GPU/torch, then interleave (s, flip(s)), then _pack_board_tokens
        sym_mask = apply_symmetry(mask_t, symm)
        interleaved_mask = torch.stack((sym_mask, sym_mask), dim=1).reshape(len(dims) * 2, 1, pos_len, pos_len)
        ref_packed, ref_index = _pack_board_tokens(interleaved_mask)

        # CPU precompute path used by read_npz_training_data with color_flip
        idx_np, cu_np = _compute_packed_layout_np(np.repeat(mask_raw, 2, axis=0), symm)
        seq_len_full = pos_len * pos_len
        idx_t = torch.from_numpy(idx_np)
        pos_t = torch.stack([idx_t % seq_len_full, idx_t // seq_len_full]).to(torch.int32)

        assert torch.equal(idx_t, ref_index), f"packedIndex mismatch at symm={symm}"
        assert torch.equal(torch.from_numpy(cu_np), ref_packed.cu_seqlens), f"cu_seqlens mismatch at symm={symm}"
        assert torch.equal(pos_t, ref_packed.pos), f"packedPos mismatch at symm={symm}"


def _write_synthetic_npz(path: Path, n_raw: int = 8, pos_len: int = 19, board_h: int = 9, board_w: int = 11):
    rng = np.random.default_rng(7)
    bin_unpacked = np.zeros((n_raw, 22, pos_len, pos_len), dtype=np.uint8)
    bin_unpacked[:, 0, :board_h, :board_w] = 1
    for c in range(1, 22):
        if c == 8:
            continue
        bin_unpacked[:, c, :board_h, :board_w] = (rng.random((n_raw, board_h, board_w)) > 0.75).astype(np.uint8)
    bin_packed = np.packbits(bin_unpacked.reshape(n_raw, 22, pos_len * pos_len), axis=2)

    glob_in = rng.standard_normal((n_raw, 19)).astype(np.float32)
    # Stamp unique row ID in channel 5 (komi) so DDP rank partitioning is easy to audit
    glob_in[:, 5] = np.arange(1, n_raw + 1, dtype=np.float32)
    pol = rng.integers(1, 10, size=(n_raw, 2, 362), dtype=np.int16)
    gtgt = np.zeros((n_raw, GLOBAL_TARGETS_NC_CHANNELS), dtype=np.float32)
    gtgt[:, 0] = 0.7
    gtgt[:, 1] = 0.3
    gtgt[:, 3] = 5.5
    gtgt[:, 25] = 1.0
    gtgt[:, 26] = 1.0
    gtgt[:, 27] = 1.0
    gtgt[:, 28] = 1.0
    sd = np.zeros((n_raw, 842), dtype=np.int8)
    sd[:, 430] = 100
    val = rng.integers(-1, 2, size=(n_raw, 5, pos_len, pos_len), dtype=np.int8)
    qval = rng.integers(0, 100, size=(n_raw, 3, 362), dtype=np.int16)

    np.savez(
        path,
        binaryInputNCHWPacked=bin_packed,
        globalInputNC=glob_in,
        policyTargetsNCMove=pol,
        globalTargetsNC=gtgt,
        scoreDistrN=sd,
        valueTargetsNCHW=val,
        qValueTargetsNCMove=qval,
    )


def test_read_npz_training_data_color_flip_end_to_end_and_ddp_world_size_2(tmp_path):
    pos_len = 19
    npz_path = tmp_path / "shard0.npz"
    _write_synthetic_npz(npz_path, n_raw=8, pos_len=pos_len, board_h=9, board_w=11)

    model_cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu"])
    model_cfg["predict_q_values"] = True

    batches_off = list(read_npz_training_data(
        [str(npz_path)], batch_size=4, world_size=1, rank=0, pos_len=pos_len,
        device=torch.device("cpu"), randomize_symmetries=True, include_meta=False,
        model_config=model_cfg, color_flip_config=None,
    ))
    batches_on = list(read_npz_training_data(
        [str(npz_path)], batch_size=4, world_size=1, rank=0, pos_len=pos_len,
        device=torch.device("cpu"), randomize_symmetries=True, include_meta=False,
        model_config=model_cfg, color_flip_config=ColorFlipConfig(mode="plane8", policy_mode="disable"),
    ))
    assert len(batches_off) == 2
    assert len(batches_on) == 4

    for b in batches_on:
        bx, gx, gt = b["binaryInputNCHW"], b["globalInputNC"], b["globalTargetsNC"]
        assert bx.shape == (4, 22, 19, 19)
        assert torch.equal(bx[0::2, 0], bx[1::2, 0])
        assert torch.equal(bx[0::2, 9:14], bx[1::2, 9:14])
        assert torch.equal(gx[0::2, 0:5], gx[1::2, 0:5])
        assert (bx[0::2, 8] == 0.0).all()
        assert torch.equal(bx[1::2, 8], bx[0::2, 0])
        assert bx[1::2, 8].sum().item() == 2 * 9 * 11
        assert (gt[0::2, 26] == 2.0).all()
        assert (gt[0::2, 28] == 2.0).all()
        assert (gt[1::2, 26] == 0.0).all()
        assert (gt[1::2, 28] == 0.0).all()
        assert (b["qValueTargetsNCMove"][1::2] == 0.0).all()

    # DDP world_size=2 slicing: 8 raw rows, batch_size=4 -> raw_batch_size=2 -> 2 steps/rank,
    # disjoint row IDs whose union covers all 8 rows!
    r0 = list(read_npz_training_data(
        [str(npz_path)], batch_size=4, world_size=2, rank=0, pos_len=pos_len,
        device=torch.device("cpu"), randomize_symmetries=False, include_meta=False,
        model_config=model_cfg, color_flip_config=ColorFlipConfig(mode="plane8", policy_mode="disable"),
    ))
    r1 = list(read_npz_training_data(
        [str(npz_path)], batch_size=4, world_size=2, rank=1, pos_len=pos_len,
        device=torch.device("cpu"), randomize_symmetries=False, include_meta=False,
        model_config=model_cfg, color_flip_config=ColorFlipConfig(mode="plane8", policy_mode="disable"),
    ))
    assert len(r0) == 2 and len(r1) == 2
    ids_r0 = [int(x) for b in r0 for x in b["globalInputNC"][0::2, 5].tolist()]
    ids_r1 = [int(x) for b in r1 for x in b["globalInputNC"][0::2, 5].tolist()]
    assert len(set(ids_r0) & set(ids_r1)) == 0
    assert set(ids_r0) | set(ids_r1) == set(range(1, 9))
    for b in r0 + r1:
        assert torch.equal(b["globalInputNC"][1::2, 5], -b["globalInputNC"][0::2, 5])


@pytest.mark.parametrize("disable_opt", [False, True])
def test_metrics_zeroes_optimistic_policy_on_color_flipped_rows(disable_opt):
    torch.manual_seed(0)
    pos_len = 19
    cfg = _make_small_tfrs_config()
    assert cfg["version"] == 17

    model = Model(cfg, pos_len=pos_len)
    model.initialize()
    metrics_obj = Metrics(world_size=1, raw_model=model)

    binary, glob, pol, gtgt, sd, val, _ = _make_synthetic_batch(b=2, pos_len=pos_len, board_h=9, board_w=9)
    gtgt[:, 0] = 1.0
    gtgt[:, 1] = 0.0
    gtgt[:, 2] = 0.0
    gtgt[:, 3] = 50.0
    gtgt[:, 12] = 1.0
    gtgt[:, 13] = 0.0
    gtgt[:, 15] = 50.0

    out_bin, out_glob, out_pol, out_gtgt, out_sd, out_val, _ = apply_color_flip_batch(
        binary, glob, pol, gtgt, sd, val, None,
        ColorFlipConfig(mode="plane8", policy_mode="keep_no_opt"),
    )

    def run_metrics_on_slice(sl):
        batch = {
            "binaryInputNCHW": out_bin[sl],
            "globalInputNC": out_glob[sl],
            "policyTargetsNCMove": out_pol[sl],
            "globalTargetsNC": out_gtgt[sl],
            "scoreDistrN": out_sd[sl],
            "valueTargetsNCHW": out_val[sl],
        }
        with torch.no_grad():
            raw_out = model(batch["binaryInputNCHW"], batch["globalInputNC"])
            post = model.postprocess_output(raw_out)
            return metrics_obj.metrics_dict_batchwise(
                model, post, None, batch,
                is_training=False,
                soft_policy_weight_scale=8.0,
                disable_optimistic_policy=disable_opt,
                meta_kata_only_soft_policy=False,
                value_loss_scale=0.6,
                td_value_loss_scales=[0.6, 0.6, 0.6],
                seki_loss_scale=1.0,
                variance_time_loss_scale=1.0,
                main_loss_scale=None,
                intermediate_loss_scale=None,
                include_model_norms=False,
            )

    res_orig = run_metrics_on_slice(slice(0, None, 2))
    res_flip = run_metrics_on_slice(slice(1, None, 2))

    assert res_orig["p0loptw_sum"].item() > 0.5
    assert res_orig["p0soptw_sum"].item() > 0.5
    assert res_orig["p0lopt_sum"].item() > 0.0
    assert res_orig["p0sopt_sum"].item() > 0.0

    # Both disable_optimistic_policy=False and True MUST zero optimistic heads on plane8=1 rows!
    assert res_flip["p0loptw_sum"].item() == 0.0
    assert res_flip["p0soptw_sum"].item() == 0.0
    assert res_flip["p0lopt_sum"].item() == 0.0
    assert res_flip["p0sopt_sum"].item() == 0.0
    assert res_flip["p0loss_sum"].item() > 0.0
    assert res_flip["p1loss_sum"].item() > 0.0


def test_qkn_export_to_eval_bin_gz_val_numerical_parity_with_plane8_weight(tmp_path, monkeypatch):
    """Real export_model_pytorch -> eval_bin_gz_val.load_bin_gz_model numerical parity (<1e-5)
    on a b10c384h6nbttflrsqkn-fson-silu architecture with nonzero conv_spatial.weight[:, 8]
    evaluated at plane 8 == 0."""
    torch.manual_seed(11)
    monkeypatch.setattr(model_pytorch, "FUSED_SWIGLU_KERNEL", False)
    monkeypatch.setattr(model_pytorch, "FUSED_ROPE_BACKWARD", False)
    monkeypatch.setattr(model_pytorch, "FUSED_QK_NORM", False)
    monkeypatch.setattr(model_pytorch, "FUSED_RMSNORM", False)

    cfg = _make_small_qkn_config(use_qk_norm=True, q_dim=16, v_dim=16)
    model = Model(cfg, pos_len=19)
    model.initialize()
    # Explicitly set large nonzero weights on unused V7 plane 8 (as learned during Color-Flip training)
    with torch.no_grad():
        model.conv_spatial.weight[:, 8, :, :].fill_(2.5)
    model.eval()

    result = _run_export(tmp_path, model)
    assert result.returncode == 0, result.stdout
    bin_path = tmp_path / "net.bin"
    assert bin_path.exists()

    eval_mod = _load_script_module("eval_bin_gz_val_test", SCRIPTS_DIR / "eval_bin_gz_val.py")
    reloaded, desc, _ = eval_mod.load_bin_gz_model(
        str(bin_path), model_kind=None, pos_len=19, device="cpu", use_flex_attention=False,
    )
    assert desc.version == 17
    reloaded.eval()

    binary, glob, _, _, _, _, _ = _make_synthetic_batch(b=2, pos_len=19, board_h=13, board_w=13)
    assert (binary[:, 8] == 0.0).all()  # inference always has plane 8 == 0

    with torch.no_grad():
        post_train = model.postprocess_output(model(binary, glob))[0]
        post_export = reloaded.postprocess_output(reloaded(binary, glob))[0]

    # Verify exported plane-8 weights are intact and ALL v17 inference heads match < 1e-5.
    assert torch.allclose(reloaded.conv_spatial.weight[:, 8], model.conv_spatial.weight[:, 8], atol=1e-6)
    # postprocess_output tuple indices for all exported v17 inference heads:
    # 0: policy_logits (ch 0 = main policy), 1: value_logits, 4: ownership_pretanh,
    # 8: scoremean, 9: scorestdev, 10: lead, 11: variance_time,
    # 12: shortterm_value_error, 13: shortterm_score_error.
    assert (post_train[0][:, 0, :] - post_export[0][:, 0, :]).abs().max().item() < 1e-5
    for idx in (1, 4, 8, 9, 10, 11, 12, 13):
        max_diff = (post_train[idx] - post_export[idx]).abs().max().item()
        assert max_diff < 1e-5, f"Exported inference head {idx} mismatch: max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 6. export_model_pytorch.py guards: NaN logit bound & imbalanced QK-Norm FP16
# ---------------------------------------------------------------------------

def test_export_rejects_nan_logit_bound_and_imbalanced_qkn_scales(tmp_path, monkeypatch):
    monkeypatch.setattr(model_pytorch, "FUSED_SWIGLU_KERNEL", False)
    monkeypatch.setattr(model_pytorch, "FUSED_ROPE_BACKWARD", False)
    monkeypatch.setattr(model_pytorch, "FUSED_QK_NORM", False)
    monkeypatch.setattr(model_pytorch, "FUSED_RMSNORM", False)

    # Case A: NaN in attention logit bound must be rejected even with -ignore-attn-logit-bound.
    cfg = _make_small_tfrs_config()
    m_nan = Model(cfg, pos_len=19)
    m_nan.initialize()
    attn_block = next(b for b in m_nan.modules() if isinstance(b, model_pytorch.TransformerAttentionBlock))
    with torch.no_grad():
        attn_block.q_proj.weight[0, 0] = float("nan")
    res_nan = _run_export(tmp_path / "nan_case", m_nan, "-ignore-attn-logit-bound")
    assert res_nan.returncode != 0
    assert "Nonfinite attention logit bound" in res_nan.stdout, res_nan.stdout

    # Case B: Imbalanced QK-Norm scales (huge w_q=15000, tiny w_k=1e-6 -> product << 7500,
    # but sqrt(32) * 15000 = 84853 >= 60000 -> FP16 overflow in applyQKNormHalfKernel!).
    qkn_cfg = _make_small_qkn_config(use_qk_norm=True, q_dim=32, v_dim=32)
    m_qkn = Model(qkn_cfg, pos_len=19)
    m_qkn.initialize()
    qkn_block = next(b for b in m_qkn.modules() if isinstance(b, model_pytorch.TransformerAttentionBlock))
    with torch.no_grad():
        qkn_block.q_norm.weight.fill_(15000.0)
        qkn_block.k_norm.weight.fill_(1e-6)
    res_fail = _run_export(tmp_path / "qkn_fail", m_qkn)
    assert res_fail.returncode != 0
    assert "QK-Norm FP16 scale bound" in res_fail.stdout, res_fail.stdout

    # With -ignore-attn-logit-bound, finite imbalanced QK-Norm scale exports with warning.
    res_override = _run_export(tmp_path / "qkn_override", m_qkn, "-ignore-attn-logit-bound")
    assert res_override.returncode == 0, res_override.stdout
    assert "WARNING (-ignore-attn-logit-bound)" in res_override.stdout


# ---------------------------------------------------------------------------
# 7. refresh_batchnorm_stats.py FP64 variance cancellation + swa_model None guard
# ---------------------------------------------------------------------------

def test_refresh_batchnorm_stats_fp64_avoids_cancellation_and_swa_none_guard():
    class TinyBNModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = NormMask(
                c_in=4,
                config={
                    "norm_kind": "bnorm",
                    "bnorm_epsilon": 1e-4,
                    "bnorm_running_avg_momentum": 0.01,
                    "gamma_weight_decay_center_1": True,
                },
                fixup_use_gamma=True,
                is_last_batchnorm=False,
            )

        def forward(self, x, mask, mask_sum_hw, mask_sum):
            return self.bn(x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)

    m = TinyBNModel()
    bn_modules = refresh_bn_mod.find_batchnorm_modules(m)
    assert len(bn_modules) == 1

    # Construct x = 10000.0 + {-1, +1} (exact mean=10000.0, exact var=1.0).
    # In FP32, E[x^2] = 1e8 + 1 rounds to 1e8, giving catastrophic var = 0!
    sign = torch.tensor([1.0, -1.0], dtype=torch.float32).repeat(16).view(2, 1, 4, 4).expand(2, 4, 4, 4).contiguous()
    x = 10000.0 + sign
    mask = torch.ones(2, 1, 4, 4, dtype=torch.float32)
    mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)
    mask_sum = float(mask.sum().item())

    batches = [(x, mask, mask_sum_hw, mask_sum)]
    fresh = refresh_bn_mod.compute_fresh_stats(
        m, bn_modules, make_reader=lambda: iter(batches),
        forward_fn=lambda mod, b: mod(*b), num_batches=1, device=torch.device("cpu"),
    )
    assert torch.allclose(fresh["bn.running_mean"], torch.full((4,), 10000.0), atol=1e-3)
    assert torch.allclose(fresh["bn.running_std"], torch.full((4,), math.sqrt(1.0 + 1e-4)), atol=1e-3)

    src = inspect.getsource(refresh_bn_mod.main)
    assert 'state_dict.get("swa_model") is not None' in src


# ---------------------------------------------------------------------------
# 8. fast_shuffle_tf3.py holdout leakage & manifest invalidation fixes
# ---------------------------------------------------------------------------

def _make_mini_tf3_tgz(tgz_path: Path, filenames: list[str], rows_per_file: int = 2):
    """Build a valid gzipped tar of tiny KataGo 19x19 tf3 .npz files for holdout/scatter tests."""
    with gzip.open(tgz_path, "wb") as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            for idx, fname in enumerate(filenames):
                # Build an in-memory .npz with full 19x19 on-board mask
                bin_packed = np.zeros((rows_per_file, 22, 46), dtype=np.uint8)
                bin_packed[:, 0, :45] = 0xFF
                bin_packed[:, 0, 45] = 0x80
                arrs = {
                    "binaryInputNCHWPacked": bin_packed,
                    "globalInputNC": np.zeros((rows_per_file, 19), dtype=np.float32),
                    "policyTargetsNCMove": np.ones((rows_per_file, 2, 362), dtype=np.int16),
                    "globalTargetsNC": np.zeros((rows_per_file, 80), dtype=np.float32),
                    "scoreDistrN": np.zeros((rows_per_file, 842), dtype=np.int8),
                    "valueTargetsNCHW": np.zeros((rows_per_file, 5, 19, 19), dtype=np.int8),
                    "qValueTargetsNCMove": np.zeros((rows_per_file, 3, 362), dtype=np.int16),
                }
                bio = io.BytesIO()
                with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for k, v in arrs.items():
                        nbio = io.BytesIO()
                        np.save(nbio, v, allow_pickle=False)
                        zf.writestr(k + ".npy", nbio.getvalue())
                raw = bio.getvalue()
                ti = tarfile.TarInfo(name=f"kata1-tf3-test/{fname}")
                ti.size = len(raw)
                ti.mtime = 1700000000 + idx
                tf.addfile(ti, io.BytesIO(raw))


def test_fast_shuffle_holdout_cache_invalidation_and_cross_day_protection(tmp_path, monkeypatch):
    fs = _load_script_module("fast_shuffle_tf3_test", SCRIPTS_DIR / "fast_shuffle_tf3.py")

    # Provide a trivial no-op ZstdCompressor stub if zstandard isn't installed in the local CPU venv.
    class _DummyZstd:
        class ZstdCompressor:
            def __init__(self, level=1):
                pass
            def compress(self, data):
                return bytes(data)

    if fs.zstd is None:
        monkeypatch.setattr(fs, "zstd", _DummyZstd)

    day1_tgz = tmp_path / "2026-12-17npzs.tgz"
    day2_tgz = tmp_path / "2026-12-18npzs.tgz"
    _make_mini_tf3_tgz(day1_tgz, [f"d1_{i:02d}.npz" for i in range(6)], rows_per_file=2)
    _make_mini_tf3_tgz(day2_tgz, [f"d2_{i:02d}.npz" for i in range(6)], rows_per_file=2)

    eval_dir = tmp_path / "eval"
    excl1, info1 = fs.extract_chronological_holdout_from_tgz(
        day1_tgz, eval_dir, teacher_filter="kata1-tf3-",
        holdout_files_count=3, dev_rows_target=2, holdout_rows_target=2,
    )
    assert info1["source_tgz"] == "2026-12-17npzs.tgz"
    assert excl1 == {"d1_03.npz", "d1_04.npz", "d1_05.npz"}

    # Bug 8A check: when newest_tgz advances to 2026-12-18npzs.tgz, cached 2026-12-17 manifest
    # MUST NOT be blindly reused — holdout must rebuild for 2026-12-18npzs.tgz!
    excl2, info2 = fs.extract_chronological_holdout_from_tgz(
        day2_tgz, eval_dir, teacher_filter="kata1-tf3-",
        holdout_files_count=3, dev_rows_target=2, holdout_rows_target=2,
    )
    assert info2["source_tgz"] == "2026-12-18npzs.tgz"
    assert excl2 == {"d2_03.npz", "d2_04.npz", "d2_05.npz"}

    # Bug 8B check: --phase1-only scatters day2 with exclude_basenames=None -> excluded_files=0.
    # Subsequent full run with exclude_basenames=excl2 MUST invalidate the cached manifest and re-scatter!
    bucket_dir = tmp_path / "buckets"
    (bucket_dir / "_manifests").mkdir(parents=True)
    (bucket_dir / "t0000").mkdir()
    (bucket_dir / "v0000").mkdir()

    m_phase1 = fs.scatter_one_day_worker((
        "2026-12-18", str(day2_tgz), str(bucket_dir), "kata1-tf3-",
        1, 1, 100, 0.0, None, 1, False,
    ))
    assert m_phase1["excluded_files"] == 0
    assert m_phase1["train_files"] == 6
    assert not fs.is_day_manifest_valid(m_phase1, excl2)

    m_full = fs.scatter_one_day_worker((
        "2026-12-18", str(day2_tgz), str(bucket_dir), "kata1-tf3-",
        1, 1, 100, 0.0, excl2, 1, False,
    ))
    assert m_full["excluded_files"] == 3
    assert m_full["exclude_count"] == 3
    assert m_full["holdout_sha"] == fs.exclude_set_sha256(excl2)
    assert m_full["train_files"] == 3
    assert fs.is_day_manifest_valid(m_full, excl2)


# ---------------------------------------------------------------------------
# 9. train.py CLI, DDP small-shard skip, GradScaler checkpointing & overflow skip
# ---------------------------------------------------------------------------

def test_train_py_color_flip_cli_validation_shard_skip_and_grad_scaler():
    parser = train_mod.build_arg_parser()

    defaults = vars(parser.parse_args(["-traindir", "/tmp/t", "-datadir", "/tmp/d", "-pos-len", "19", "-batch-size", "128"]))
    assert defaults["color_flip_mode"] == "off"
    assert defaults["color_flip_policy_mode"] == "disable"
    assert defaults["afterstate_s0_mode"] == "off"

    parsed = vars(parser.parse_args([
        "-traindir", "/tmp/t", "-datadir", "/tmp/d", "-pos-len", "19", "-batch-size", "128",
        "-color-flip-mode", "plane8", "-color-flip-policy-mode", "keep_no_opt",
    ]))
    assert parsed["color_flip_mode"] == "plane8"
    assert parsed["color_flip_policy_mode"] == "keep_no_opt"

    train_mod.validate_augmentation_args("off", "off", 127)
    train_mod.validate_augmentation_args("off", "plane8", 128)
    train_mod.validate_augmentation_args("antithetic", "off", 128)

    with pytest.raises(ValueError, match="mutually exclusive"):
        train_mod.validate_augmentation_args("antithetic", "plane8", 128)
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_mod.validate_augmentation_args("root-cooldown", "plane8", 128)
    with pytest.raises(ValueError, match="even -batch-size"):
        train_mod.validate_augmentation_args("off", "plane8", 127)
    with pytest.raises(ValueError, match="even -batch-size"):
        train_mod.validate_augmentation_args("antithetic", "off", 127)

    # DDP small-shard skip: num_rows < file_batch_size * world_size -> 0 batches (skipped!).
    assert train_mod.calc_file_batches_for_subepoch(400, file_batch_size=64, world_size=8) == 0
    assert train_mod.calc_file_batches_for_subepoch(511, file_batch_size=64, world_size=8) == 0
    assert train_mod.calc_file_batches_for_subepoch(512, file_batch_size=64, world_size=8) == 8
    assert train_mod.calc_file_batches_for_subepoch(1023, file_batch_size=64, world_size=8) == 8
    assert train_mod.calc_file_batches_for_subepoch(1024, file_batch_size=64, world_size=8) == 16

    # GradScaler step detection: normal step (same/grown scale) -> True; overflow backoff -> False.
    class _FakeOpt:
        def __init__(self):
            self.steps = 0
        def step(self):
            self.steps += 1

    class _FakeScaler:
        def __init__(self, scale: float, overflow: bool):
            self._scale = scale
            self._overflow = overflow
            self.get_scale_calls = 0
        def get_scale(self):
            self.get_scale_calls += 1
            return self._scale
        def step(self, opt):
            if not self._overflow:
                opt.step()
        def update(self):
            if self._overflow:
                self._scale *= 0.5

    opt = _FakeOpt()
    assert train_mod.step_optimizer_with_scaler(opt, None) is True
    assert opt.steps == 1
    scaler_ok = _FakeScaler(65536.0, overflow=False)
    assert train_mod.step_optimizer_with_scaler(opt, scaler_ok) is True
    assert opt.steps == 2
    assert scaler_ok.get_scale_calls == 0
    assert "step" not in opt.__dict__
    scaler_skip = _FakeScaler(65536.0, overflow=True)
    assert train_mod.step_optimizer_with_scaler(opt, scaler_skip) is False
    assert opt.steps == 2
    assert scaler_skip.get_scale_calls == 0
    assert "step" not in opt.__dict__

    # Native AMP-scaling optimizer fallback checks scale_after > 0.0 and >= scale_before.
    class _NativeAmpOpt(_FakeOpt):
        _step_supports_amp_scaling = True

    amp_opt = _NativeAmpOpt()
    assert train_mod.step_optimizer_with_scaler(amp_opt, _FakeScaler(65536.0, overflow=False)) is True
    assert train_mod.step_optimizer_with_scaler(amp_opt, _FakeScaler(65536.0, overflow=True)) is False
    assert train_mod.step_optimizer_with_scaler(amp_opt, _FakeScaler(0.0, overflow=False)) is False

    # Verify save/load GradScaler checkpointing and skipped-step guards are wired in _main_impl.
    main_src = inspect.getsource(train_mod._main_impl)
    assert 'state_dict["grad_scaler"] = scaler.state_dict()' in main_src
    assert 'scaler.load_state_dict(state_dict["grad_scaler"])' in main_src
    assert "if optimizer_stepped:" in main_src
    assert "if lookahead_k is not None and optimizer_stepped:" in main_src
    assert "if optimizer_stepped and swa_model is not None and swa_scale is not None:" in main_src


def test_data_processing_stream_lifecycle_and_perf_config_packed_tokens():
    src = inspect.getsource(read_npz_training_data)
    # Empty npz_files must return BEFORE creating prefetch_stream!
    empty_idx = src.index("if not npz_files:")
    stream_idx = src.index("prefetch_stream = torch.cuda.Stream")
    assert empty_idx < stream_idx

    # perf_config.get_setting("KATAGO_PACKED_TOKENS") must be used instead of raw os.environ.get.
    assert 'perf_config.get_setting("KATAGO_PACKED_TOKENS")' in src
    assert 'os.environ.get("KATAGO_PACKED_TOKENS"' not in src

    # Stream tensor allocations (h_base, gpu_bit_shifts, color_flip_tensors) must be inside try: ... finally:.
    try_idx = src.index("try:")
    shift_idx = src.index("gpu_bit_shifts = (")
    fin_idx = src.index("finally:")
    assert try_idx < shift_idx < fin_idx
    assert "prefetch_stream.synchronize()" in src[fin_idx:]


def test_training_scripts_and_gitignore_safety():
    fp16_lines = [
        ln for ln in (SCRIPTS_DIR / "train_b10c384_fp16_clean.sh").read_text().splitlines()
        if not ln.lstrip().startswith("#")
    ]
    fp16_script = "\n".join(fp16_lines)
    assert "unset KATAGO_PERF_CONFIG" in fp16_script
    assert "-use-fp16" in fp16_script
    assert "-use-bf16" not in fp16_script
    assert "-use-tf32-matmul" not in fp16_script
    assert 'BATCH_SIZE="${BATCH_SIZE:-128}"' in fp16_script
    assert "-afterstate-s0-mode off" in fp16_script
    assert 'COLOR_FLIP_MODE="${COLOR_FLIP_MODE:-off}"' in fp16_script
    assert 'MODEL_KIND="${MODEL_KIND:-b10c384h6nbttflrs-fson-silu}"' in fp16_script
    assert 'SWA_SCALE="${SWA_SCALE:-64}"' in fp16_script
    assert 'NORMAL_WD_FACTOR="${NORMAL_WD_FACTOR:-1.0}"' in fp16_script
    assert 'NORMAL_ATTN_WD_FACTOR="${NORMAL_ATTN_WD_FACTOR:-1.0}"' in fp16_script
    assert '-normal-wd-factor "${NORMAL_WD_FACTOR}"' in fp16_script
    assert '-normal-attn-wd-factor "${NORMAL_ATTN_WD_FACTOR}"' in fp16_script
    assert 'KATAGO_FUSED_SWIGLU_KERNEL="${KATAGO_FUSED_SWIGLU_KERNEL:-1}"' in fp16_script
    assert 'KATAGO_BOARD_ATTN_TMA_FWD="${KATAGO_BOARD_ATTN_TMA_FWD:-1}"' in fp16_script
    for forced in (
        "export KATAGO_AMP_NORMMASK=0",
        "export KATAGO_RMSNORM_CAST_WEIGHT=0",
        "export KATAGO_ADDMM_RESIDUAL=0",
        "export KATAGO_MUON_FUSED_AUX_ADAM=0",
        "export KATAGO_MUON_NS_CUDAGRAPH=0",
        "export KATAGO_PTX_FUSED_ROPE_ATTN=0",
        "export KATAGO_FUSED_SWIGLU_PERSISTENT=0",
        "export KATAGO_BOARD_ATTN_TMA_2PASS=0",
        "export KATAGO_FUSED_ROPE_PACKED_PERSISTENT=0",
        "export KATAGO_FUSED_RMSNORM=0",
        "export KATAGO_DDP_BF16_GRAD_COMPRESSION=0",
        "export KATAGO_DYNAMO_OPTIMIZE_DDP=0",
        "export KATAGO_COMPILE_MODE=default",
        "export KATAGO_MUON_NS_COMPILE_MODE=max-autotune-no-cudagraphs",
    ):
        assert forced in fp16_script
    assert "--exclude='.*\\.tmp($|/)'" in fp16_script
    assert "trap - EXIT INT TERM" in fp16_script
    assert 'wait "${SYNC_PID}"' in fp16_script

    b200_body = (SCRIPTS_DIR / "train_b10c384qkn_b200.sh").read_text()
    assert "export KATAGO_ADDMM_RESIDUAL=0" in b200_body
    assert "--exclude='.*\\.tmp($|/)'" in b200_body
    assert "trap - EXIT INT TERM" in b200_body
    assert 'wait "${SYNC_PID}"' in b200_body

    s5090_body = (SCRIPTS_DIR / "train_b10c384qkn_5090.sh").read_text()
    assert 'KATAGO_PTX_KERNELS="${KATAGO_PTX_KERNELS:-0}"' in s5090_body
    assert "export KATAGO_FUSED_RMSNORM=0" in s5090_body
    assert "export KATAGO_MUON_NS_CUDAGRAPH=0" in s5090_body
    assert "python3 -m katago.train.ptx_kernels.build_ptx_ext" in s5090_body

    for body in (b200_body, s5090_body):
        assert 'AFTERSTATE_S0_MODE="${AFTERSTATE_S0_MODE:-off}"' in body
        assert 'KATAGO_AMP_NORMMASK="${KATAGO_AMP_NORMMASK:-0}"' in body
        assert 'KATAGO_RMSNORM_CAST_WEIGHT="${KATAGO_RMSNORM_CAST_WEIGHT:-0}"' in body
        assert 'KATAGO_MUON_FUSED_AUX_ADAM="${KATAGO_MUON_FUSED_AUX_ADAM:-0}"' in body
        assert "-afterstate-s0-mode root-cooldown" not in body

    # Behavioral check: legacy BF16 scripts MUST fail fast without ALLOW_LEGACY_BF16=1!
    for legacy_script in ("train_b10c384qkn_b200.sh", "train_b10c384qkn_5090.sh"):
        env = dict(os.environ)
        env.pop("ALLOW_LEGACY_BF16", None)
        res = subprocess.run(
            ["bash", str(SCRIPTS_DIR / legacy_script)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, env=env,
        )
        assert res.returncode != 0
        assert "Legacy BF16" in res.stdout, res.stdout

    gitignore = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert "results/" in gitignore


# ---------------------------------------------------------------------------
# 10. Pass-3 behavioral regression tests
# ---------------------------------------------------------------------------

def _make_tiny_train_datadir(datadir: Path, n_rows: int = 8, pos_len: int = 19) -> None:
    """Create a minimal valid train.py datadir (train/ + val/ with .npz + index.json + .json)."""
    for split, fname in (("train", "data_0.npz"), ("val", "val_0.npz")):
        sdir = datadir / split
        sdir.mkdir(parents=True, exist_ok=True)
        npz_path = sdir / fname
        _write_synthetic_npz(npz_path, n_raw=n_rows, pos_len=pos_len, board_h=9, board_w=9)
        (sdir / "index.json").write_text(json.dumps({"files": [{"name": fname, "num_rows": n_rows}]}))
        (datadir / f"{split}.json").write_text(json.dumps({"range": [0, n_rows]}))


def test_train_py_fresh_fp16_end_to_end_overflow_skip_and_grad_scaler_checkpointing(tmp_path, monkeypatch):
    """Real behavioral execution of train._main_impl on CPU covering:
    1. Fresh -use-fp16 init (no UnboundLocalError on unbound state_dict).
    2. Overflow-skipped step leaves running_metrics, global_step_samples, swa_sample_accum,
       lookahead_counter, and StepNormTracker untouched while stepped batches advance them.
    3. Regular save() writes grad_scaler; skip_optimizer=True archival save omits grad_scaler.
    4. Resume load() restores grad_scaler ONLY when optimizer restored AND not initial_checkpoint.
    """
    datadir = tmp_path / "data"
    _make_tiny_train_datadir(datadir, n_rows=8, pos_len=19)

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(train_mod.time, "sleep", lambda _: None)
    monkeypatch.setattr(train_mod, "autocast", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setenv("KATAGO_DATA_PREFETCH_THREAD", "0")
    monkeypatch.setenv("KATAGO_DEFER_METRICS_SYNC", "0")
    monkeypatch.setenv("KATAGO_STEP_NORMS_ONLY_AT_PRINT", "0")
    monkeypatch.setenv("KATAGO_MODEL_NORMS_ONLY_AT_PRINT", "1")

    # Trigger archival longterm checkpoint save (skip_optimizer=True) on epoch 0.
    real_timedelta = datetime.timedelta
    monkeypatch.setattr(
        train_mod.datetime,
        "timedelta",
        lambda *a, **kw: real_timedelta(seconds=-1) if kw.get("hours") == 12 else real_timedelta(*a, **kw),
    )

    # Track every FakeGradScaler instance created by train._main_impl.
    created_scalers = []
    # Pattern for run 1 (2 batches of size 4): batch 0 overflows (skip), batch 1 steps!
    overflow_schedule = [True, False]

    class _FakeGradScaler:
        def __init__(self, device_type="cuda"):
            self._scale = 65536.0
            self.load_calls = []
            self.step_calls = 0
            created_scalers.append(self)

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return self._scale

        def step(self, optimizer):
            idx = self.step_calls
            self.step_calls += 1
            should_overflow = overflow_schedule[idx] if idx < len(overflow_schedule) else False
            self._last_overflow = should_overflow
            if not should_overflow:
                optimizer.step()

        def update(self):
            if getattr(self, "_last_overflow", False):
                self._scale *= 0.5

        def state_dict(self):
            return {"scale": self._scale, "growth_factor": 2.0, "backoff_factor": 0.5}

        def load_state_dict(self, sd):
            self.load_calls.append(dict(sd))
            self._scale = float(sd["scale"])

    monkeypatch.setattr(train_mod, "GradScaler", _FakeGradScaler)

    def _run_train(traindir: Path, extra_args: list[str]):
        parser = train_mod.build_arg_parser()
        cli = [
            "-traindir", str(traindir),
            "-datadir", str(datadir),
            "-pos-len", "19",
            "-batch-size", "4",
            "-model-kind", "b1c6nbt",
            "-use-fp16",
            "-no-compile",
            "-samples-per-epoch", "8",
            "-sub-epochs", "1",
            "-max-val-samples", "4",
            "-swa-period-samples", "4",
            "-swa-scale", "2",
            "-lookahead-k", "2",
            "-lookahead-alpha", "0.5",
            "-no-export",
            *extra_args,
        ]
        args = vars(parser.parse_args(cli))
        train_mod.make_dirs(args)
        with pytest.raises(SystemExit) as exc_info:
            train_mod._main_impl(0, 1, args, [0], [], [], None)
        assert exc_info.value.code == 0

    # 1. Fresh FP16 init + 1 epoch (2 batches: batch 0 overflows & skips, batch 1 steps).
    traindir1 = tmp_path / "run_fresh"
    _run_train(traindir1, ["-use-muon", "-max-epochs-this-instance", "1"])

    ckpt_path = traindir1 / "checkpoint.ckpt"
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # Only batch 1 stepped -> global_step_samples == 4 (NOT 8!), running_metrics nsamp == 4 (NOT 8!).
    assert ckpt["train_state"]["global_step_samples"] == 4
    assert ckpt["train_state"]["train_steps_since_last_reload"] == 4
    assert ckpt["running_metrics"]["sums"]["nsamp"] == pytest.approx(4.0)
    # Regular save() persisted the backed-off scale (65536 -> 32768).
    assert ckpt["grad_scaler"]["scale"] == pytest.approx(32768.0)
    # Archival longterm save (skip_optimizer=True) omitted BOTH optimizer AND grad_scaler!
    longterm_ckpts = list((traindir1 / "longterm_checkpoints").glob("*.ckpt"))
    assert len(longterm_ckpts) == 1
    archival = torch.load(longterm_ckpts[0], map_location="cpu")
    assert "optimizer" not in archival
    assert "grad_scaler" not in archival

    # 2. Resume with same optimizer (-use-muon) -> MUST restore grad_scaler (scale=32768.0).
    created_scalers.clear()
    _run_train(traindir1, ["-use-muon", "-max-epochs-this-instance", "0"])
    assert len(created_scalers) == 1
    assert len(created_scalers[0].load_calls) == 1
    assert created_scalers[0].get_scale() == pytest.approx(32768.0)

    # 3. Resume with changed optimizer (-use-adamw vs Muon ckpt) -> MUST NOT restore grad_scaler!
    created_scalers.clear()
    _run_train(traindir1, ["-use-adamw", "-max-epochs-this-instance", "0"])
    assert len(created_scalers) == 1
    assert created_scalers[0].load_calls == []
    assert created_scalers[0].get_scale() == pytest.approx(65536.0)

    # 4. Fresh run adopting ckpt via -initial-checkpoint -> MUST NOT restore grad_scaler!
    traindir_init = tmp_path / "run_init_ckpt"
    created_scalers.clear()
    _run_train(traindir_init, ["-use-muon", "-initial-checkpoint", str(ckpt_path), "-max-epochs-this-instance", "0"])
    assert len(created_scalers) == 1
    assert created_scalers[0].load_calls == []
    assert created_scalers[0].get_scale() == pytest.approx(65536.0)

    # 5. Resume from a skip_optimizer checkpoint (no "optimizer" key, even if "grad_scaler" injected)
    #    -> restored_optimizer is False -> MUST NOT restore grad_scaler!
    traindir_noopt = tmp_path / "run_noopt"
    traindir_noopt.mkdir(parents=True)
    noopt_ckpt = dict(ckpt)
    noopt_ckpt.pop("optimizer", None)
    noopt_ckpt["grad_scaler"] = {"scale": 1024.0}
    torch.save(noopt_ckpt, traindir_noopt / "checkpoint.ckpt")
    created_scalers.clear()
    _run_train(traindir_noopt, ["-use-muon", "-max-epochs-this-instance", "0"])
    assert len(created_scalers) == 1
    assert created_scalers[0].load_calls == []
    assert created_scalers[0].get_scale() == pytest.approx(65536.0)


@pytest.mark.parametrize(
    "spatial,cgroup_size",
    [(False, None), (True, None), (True, 4)],
)
def test_rmsnorm_mask_fp16_overflow_and_offboard_inf_resistance(spatial, cgroup_size):
    """Pass-3 P0-2/P1-1: RMSNormMask.forward computes x^2/rms in FP32 with torch.where(mask>0.5, x, 0),
    preventing FP16 |x|>=256 square overflow AND off-board inf*0=NaN."""
    torch.manual_seed(5)
    c_in = 8
    rn = RMSNormMask(c_in=c_in, config={}, spatial=spatial, cgroup_size=cgroup_size)
    mask = torch.zeros(2, 1, 5, 5, dtype=torch.float32)
    mask[:, :, :3, :4] = 1.0
    mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)
    mask_sum = float(mask.sum().item())

    # On-board values ~500 (500^2 = 250000 > FP16 max 65504!); off-board cells = +inf and NaN!
    x_clean_fp32 = torch.randn(2, c_in, 5, 5, dtype=torch.float32) * 50.0 + 500.0
    x_clean_fp32 = x_clean_fp32 * mask
    x_fp16 = x_clean_fp32.to(torch.float16).clone()
    x_fp16[:, :, 3:, :] = float("inf")
    x_fp16[:, :, :, 4:] = float("nan")
    x_fp16.requires_grad_(True)

    out = rn(x_fp16, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert (out * (1.0 - mask) == 0.0).all()

    # Compare on-board output against clean FP32 reference (using exact FP16-quantized on-board values).
    x_ref = torch.where(mask > 0.5, x_fp16.detach().float(), 0.0)
    with torch.no_grad():
        out_ref = rn(x_ref, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)
    assert torch.allclose(out, out_ref, atol=1e-5, rtol=1e-5)

    # Backward must be 100% finite on parameters and on-board input gradients (no inf*0 NaN).
    out.sum().backward()
    for p in rn.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert torch.isfinite(x_fp16.grad).all()
    assert (x_fp16.grad * (1.0 - mask) == 0.0).all()


@pytest.mark.parametrize("norm_kind", ["bnorm", "brenorm"])
def test_normmask_nan_resistant_running_stats_and_fp16_backward_headroom(norm_kind, monkeypatch):
    """Pass-3 P1-2/P2-1/P2-2:
    1. _compute_bnorm_values casts x.float() so FP16 |x|=500 does not overflow var.
    2. Nonfinite batch stats never poison running_mean/running_std (or renorm buffers).
    3. apply_gamma_beta_scale_mask casts x.float() before x * self.scale + beta, recovering
       FP16 GradScaler backward headroom on scale < 1 layers (e.g. normactconvp.norm).
    """
    monkeypatch.setattr(model_pytorch, "AMP_NORMMASK", False)
    cfg = {
        "norm_kind": norm_kind,
        "bnorm_epsilon": 1e-4,
        "bnorm_running_avg_momentum": 0.1,
        "gamma_weight_decay_center_1": True,
    }
    nm = NormMask(c_in=4, config=cfg, fixup_use_gamma=True, is_last_batchnorm=False)
    if norm_kind == "brenorm":
        nm.set_brenorm_params(0.1, 2.0, 2.0)
    nm.train()

    mask = torch.ones(2, 1, 4, 4, dtype=torch.float32)
    mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)
    mask_sum = float(mask.sum().item())

    # Step 1: Large FP16 values (~500 -> 500^2 overflows FP16, must stay finite in FP32).
    x_big = (torch.randn(2, 4, 4, 4) * 10.0 + 500.0).to(torch.float16)
    out_big = nm(x_big, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)
    assert torch.isfinite(out_big).all()
    assert torch.isfinite(nm.running_mean).all()
    assert torch.isfinite(nm.running_std).all()

    mean_before = nm.running_mean.clone()
    std_before = nm.running_std.clone()
    if norm_kind == "brenorm":
        rmean_before = nm.renorm_running_mean.clone()
        rstd_before = nm.renorm_running_std.clone()
        uclip_before = nm.renorm_upper_rclippage.clone()
        lclip_before = nm.renorm_lower_rclippage.clone()
        dclip_before = nm.renorm_dclippage.clone()

    # Step 2: Poison channel 0 with +inf and channel 1 with NaN; channels 2..3 remain finite.
    x_bad = torch.randn(2, 4, 4, 4, dtype=torch.float32)
    x_bad[0, 0, 0, 0] = float("inf")
    x_bad[0, 1, 0, 0] = float("nan")
    _ = nm(x_bad, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)

    assert torch.isfinite(nm.running_mean).all()
    assert torch.isfinite(nm.running_std).all()
    assert torch.equal(nm.running_mean[:2], mean_before[:2])
    assert torch.equal(nm.running_std[:2], std_before[:2])
    assert not torch.equal(nm.running_mean[2:], mean_before[2:])
    if norm_kind == "brenorm":
        assert torch.isfinite(nm.renorm_running_mean).all()
        assert torch.isfinite(nm.renorm_running_std).all()
        assert torch.equal(nm.renorm_running_mean[:2], rmean_before[:2])
        assert torch.equal(nm.renorm_running_std[:2], rstd_before[:2])
        assert torch.equal(nm.renorm_upper_rclippage, uclip_before)
        assert torch.equal(nm.renorm_lower_rclippage, lclip_before)
        assert torch.equal(nm.renorm_dclippage, dclip_before)

    # Step 3: FP16 backward headroom with scale=0.1, gamma=None (e.g. normactconvp.norm):
    # grad_out=200000 overflows FP16 (>65504) if cast before multiplying by 0.1,
    # but 200000 * 0.1 = 20000 is finite in FP16 when x is cast to FP32 first!
    nm_scale = NormMask(
        c_in=4,
        config={"norm_kind": "fixscaleonenorm", "bnorm_epsilon": 1e-4, "bnorm_running_avg_momentum": 0.01},
        fixup_use_gamma=False,
        is_last_batchnorm=False,
    )
    nm_scale.set_scale(0.1)
    x_fp16 = torch.ones(2, 4, 4, 4, dtype=torch.float16, requires_grad=True)
    y = nm_scale.apply_gamma_beta_scale_mask(x_fp16, mask)
    assert y.dtype == torch.float32
    y.backward(torch.full_like(y, 200000.0))
    assert torch.isfinite(x_fp16.grad).all()
    assert torch.allclose(x_fp16.grad.float(), torch.full_like(x_fp16.grad, 20000.0).float(), rtol=1e-2)


def test_module_unsafe_defaults_are_false_and_perf_config_settings():
    """Pass-3 P0-3: Verify clean-env defaults in model_pytorch and muon are False, and new keys
    are registered in perf_config.SETTING_NAMES."""
    for name in ("KATAGO_PTX_FUSED_ROPE_ATTN", "KATAGO_PTX_SWIGLU", "KATAGO_MUON_FUSED_AUX_ADAM"):
        assert name in perf_config.SETTING_NAMES

    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("KATAGO_")}
    clean_env["PYTHONPATH"] = str(REPO_ROOT / "python")
    code = (
        "import torch; "
        "from katago.train import model_pytorch as mp; "
        "from muon.muon import SingleDeviceMuonWithAuxAdam; "
        "p = torch.nn.Parameter(torch.randn(4, 4)); "
        "opt = SingleDeviceMuonWithAuxAdam([{'params': [p], 'use_muon': True}]); "
        "assert mp.FUSED_RMSNORM is False; "
        "assert mp.PTX_KERNELS is False; "
        "assert mp.PTX_SWIGLU is False; "
        "assert mp.PTX_FUSED_ROPE_ATTN is False; "
        "assert mp.AMP_NORMMASK is False; "
        "assert mp.RMSNORM_CAST_WEIGHT is False; "
        "assert mp.ADDMM_RESIDUAL is False; "
        "assert opt._use_ns_cudagraph is False; "
        "assert opt._use_ptx_apply is False; "
        "print('DEFAULTS_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, env=clean_env,
    )
    assert res.returncode == 0, res.stdout
    assert "DEFAULTS_OK" in res.stdout


def test_metrics_pytorch_fp16_guard_keep_no_opt_1x_qvalues_1x_and_beta_typo():
    """Pass-3 P1-1/P1-2/P1-3/P2-4:
    1. FP16 head outputs cast to FP32 inside metrics_dict_batchwise (no FP16 loss overflow).
    2. policy_mode='keep_no_opt' + optimistic_policy_weight_mult=2.0 preserves exact 1.0x
       optimistic policy loss, weight sum, and gradients (both disable_optimistic_policy False & True).
    3. predict_q_values=True + qvalue_color_flip_scale=2.0 preserves exact 1.0x qwlloss/qscloss
       and gradients on original rows while zeroing flipped rows.
    4. '.endswith(\".beta\")' typo fixed in metrics_pytorch.py.
    """
    torch.manual_seed(17)
    pos_len = 19
    cfg = _make_small_tfrs_config()
    cfg["predict_q_values"] = True
    model = Model(cfg, pos_len=pos_len)
    model.initialize()
    assert model.policy_head.num_policy_outputs == 8
    metrics_obj = Metrics(world_size=1, raw_model=model)

    binary, glob, pol, gtgt, sd, val, qval = _make_synthetic_batch(b=3, pos_len=pos_len, board_h=9, board_w=9)
    gtgt[:, 0] = 0.9
    gtgt[:, 1] = 0.1
    gtgt[:, 2] = 0.0
    gtgt[:, 3] = 25.0
    gtgt[:, 12] = 0.9
    gtgt[:, 13] = 0.1
    gtgt[:, 15] = 25.0
    gtgt[:, 25] = torch.tensor([1.0, 0.5, 1.5])
    # Ensure non-zero visit counts and valid bounded target WL/score for Q-values.
    qval[:, 0, :] = torch.randint(-30000, 30001, (3, 362)).float()
    qval[:, 1, :] = torch.randint(-1200, 1201, (3, 362)).float()
    qval[:, 2, :] = torch.randint(1, 50, (3, 362)).float()

    batch_orig = {
        "binaryInputNCHW": binary,
        "globalInputNC": glob,
        "policyTargetsNCMove": pol,
        "globalTargetsNC": gtgt,
        "scoreDistrN": sd,
        "valueTargetsNCHW": val,
        "qValueTargetsNCMove": qval,
    }

    # 1. FP16 head outputs with large values (500.0) that would overflow FP16 when squared -> finite FP32!
    with torch.no_grad():
        post_det = model.postprocess_output(model(binary, glob))
    post_fp16 = (tuple((t.detach() + 0.0).to(torch.float16) for t in post_det[0]),)
    # Push pred_scoremean (idx 8) to 500.0 in FP16 so (pred - target)^2 > 65504 in FP16!
    head0_fp16 = list(post_fp16[0])
    head0_fp16[8] = torch.full_like(head0_fp16[8], 500.0)
    m_fp16 = metrics_obj.metrics_dict_batchwise(
        model, (tuple(head0_fp16),), None, batch_orig,
        is_training=False, soft_policy_weight_scale=8.0, disable_optimistic_policy=False,
        meta_kata_only_soft_policy=False, value_loss_scale=0.6, td_value_loss_scales=[0.6, 0.6, 0.6],
        seki_loss_scale=1.0, variance_time_loss_scale=1.0, main_loss_scale=None,
        intermediate_loss_scale=None, include_model_norms=False,
    )
    assert m_fp16["loss_sum"].dtype == torch.float32 and torch.isfinite(m_fp16["loss_sum"])
    assert m_fp16["smloss_sum"].dtype == torch.float32 and torch.isfinite(m_fp16["smloss_sum"])

    # 2 & 3. keep_no_opt (optimistic_policy_weight_mult=2.0) AND Q-values (qvalue_color_flip_scale=2.0).
    out_bin, out_glob, out_pol, out_gtgt, out_sd, out_val, out_q = apply_color_flip_batch(
        binary, glob, pol, gtgt, sd, val, qval,
        ColorFlipConfig(mode="plane8", policy_mode="keep_no_opt"),
    )
    batch_cf = {
        "binaryInputNCHW": out_bin,
        "globalInputNC": out_glob,
        "policyTargetsNCMove": out_pol,
        "globalTargetsNC": out_gtgt,
        "scoreDistrN": out_sd,
        "valueTargetsNCHW": out_val,
        "qValueTargetsNCMove": out_q,
    }

    def _pair_post(post_tuple):
        head0 = tuple(
            torch.stack((t.detach(), t.detach()), dim=1).reshape(t.shape[0] * 2, *t.shape[1:]).clone().requires_grad_(True)
            for t in post_tuple[0]
        )
        return (head0,)

    for disable_opt in (False, True):
        post_o = (tuple(t.detach().clone().requires_grad_(True) for t in post_det[0]),)
        post_c = _pair_post(post_det)

        mo = metrics_obj.metrics_dict_batchwise(
            model, post_o, None, batch_orig,
            is_training=False, soft_policy_weight_scale=8.0, disable_optimistic_policy=disable_opt,
            meta_kata_only_soft_policy=False, value_loss_scale=0.6, td_value_loss_scales=[0.6, 0.6, 0.6],
            seki_loss_scale=1.0, variance_time_loss_scale=1.0, main_loss_scale=None,
            intermediate_loss_scale=None, include_model_norms=False,
        )
        mc = metrics_obj.metrics_dict_batchwise(
            model, post_c, None, batch_cf,
            is_training=False, soft_policy_weight_scale=8.0, disable_optimistic_policy=disable_opt,
            meta_kata_only_soft_policy=False, value_loss_scale=0.6, td_value_loss_scales=[0.6, 0.6, 0.6],
            seki_loss_scale=1.0, variance_time_loss_scale=1.0, main_loss_scale=None,
            intermediate_loss_scale=None, include_model_norms=False,
            optimistic_policy_weight_mult=2.0, qvalue_color_flip_scale=2.0,
        )

        for key in ("p0lopt_sum", "p0loptw_sum", "p0sopt_sum", "p0soptw_sum", "qwlloss_sum", "qscloss_sum"):
            assert mc[key].item() / mc["wsum"].item() == pytest.approx(
                mo[key].item() / mo["wsum"].item(), rel=1e-5, abs=1e-6
            ), f"1.0x mismatch for {key} (disable_opt={disable_opt})"
            assert mo[key].item() > 0.0

        (mo["loss_sum"] / mo["wsum"]).backward()
        (mc["loss_sum"] / mc["wsum"]).backward()
        g_o = post_o[0][0].grad  # (B, 8, 362)
        g_c = post_c[0][0].grad  # (2B, 8, 362)
        # Optimistic policy heads (4, 5) and Q-value heads (6, 7): 1.0x grad on orig rows, 0 on flipped!
        for ch in (4, 5, 6, 7):
            assert torch.allclose(g_c[0::2, ch], g_o[:, ch], atol=1e-6, rtol=1e-5)
            assert torch.equal(g_c[1::2, ch], torch.zeros_like(g_c[1::2, ch]))

    # 4. Typo check: '.endwith(' must not exist anywhere in metrics_pytorch.py.
    metrics_src = (REPO_ROOT / "python" / "katago" / "train" / "metrics_pytorch.py").read_text()
    assert ".endwith(" not in metrics_src
    assert 'elif name.endswith(".beta"):' in metrics_src


def test_fast_load_npz_selected_crc32_and_npy_v3_utf8(tmp_path, monkeypatch):
    """Pass-3 P2-1: _fast_load_npz_selected validates file_size + CRC-32 and decodes NPY v3.0 as UTF-8."""
    monkeypatch.setattr(dp_mod, "_isal_zlib", zlib)
    monkeypatch.setenv("KATAGO_FAST_ISAL_NPZ", "1")

    arr_a = np.arange(24, dtype=np.float32).reshape(4, 6)
    good_npz = tmp_path / "good.npz"
    np.savez_compressed(good_npz, a=arr_a)
    loaded = dp_mod._fast_load_npz_selected(str(good_npz), {"a"})
    assert loaded is not None
    assert np.array_equal(loaded["a"], arr_a)

    # Corrupt stored CRC-32 in central directory -> must return None (reject silent corruption)!
    raw_bytes = bytearray(good_npz.read_bytes())
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        orig_crc = zf.infolist()[0].CRC
    crc_le = struct.pack("<I", orig_crc)
    bad_crc_le = struct.pack("<I", orig_crc ^ 0x12345678)
    # Replace CRC in both local header and central directory
    corrupted = bytes(raw_bytes).replace(crc_le, bad_crc_le)
    bad_npz = tmp_path / "bad_crc.npz"
    bad_npz.write_bytes(corrupted)
    assert dp_mod._fast_load_npz_selected(str(bad_npz), {"a"}) is None

    # Build a valid NPY v3.0 entry with UTF-8 header inside a compressed .npz
    v3_npz = tmp_path / "v3.npz"
    arr_v3 = np.array([[1, 2], [3, 4]], dtype=np.int32)
    hdr_dict = "{'descr': '<i4', 'fortran_order': False, 'shape': (2, 2), } "
    hdr_bytes = hdr_dict.encode("utf-8")
    pad_len = (64 - (12 + len(hdr_bytes) + 1) % 64) % 64
    hdr_full = hdr_bytes + b" " * pad_len + b"\n"
    npy_v3 = b"\x93NUMPY\x03\x00" + struct.pack("<I", len(hdr_full)) + hdr_full + arr_v3.tobytes()
    with zipfile.ZipFile(v3_npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.npy", npy_v3)
    loaded_v3 = dp_mod._fast_load_npz_selected(str(v3_npz), {"a"})
    assert loaded_v3 is not None
    assert np.array_equal(loaded_v3["a"], arr_v3)


def test_prefetch_batches_early_exit_closes_generator_and_step_norm_discard(monkeypatch):
    """Pass-3 P1-3/P1-4: breaking early from prefetch_batches unblocks full queue, closes the
    underlying generator on the worker thread, and joins cleanly. Also test StepNormTracker.discard()."""
    monkeypatch.setenv("KATAGO_DATA_PREFETCH_THREAD", "1")
    monkeypatch.setenv("KATAGO_ASYNC_PREFETCH_STREAM", "0")

    closed = threading.Event()
    produced = []

    def _gen():
        try:
            for i in range(100):
                produced.append(i)
                yield {"idx": i}
        finally:
            closed.set()

    t0 = time.perf_counter()
    seen = []
    for item in trainloop_helpers.prefetch_batches(_gen(), depth=1):
        seen.append(item["idx"])
        # Give worker a moment to fill the depth=1 queue and block on put()
        time.sleep(0.05)
        break
    elapsed = time.perf_counter() - t0

    assert seen == [0]
    assert closed.is_set(), "prefetch_batches did not close underlying generator on early exit!"
    assert elapsed < 1.0, f"prefetch_batches hung on early exit ({elapsed:.2f}s)"

    # Test StepNormTracker.discard()
    p = torch.nn.Parameter(torch.ones(8))
    opt = torch.optim.SGD([{"params": [p], "group_name": "normal"}], lr=0.1)
    model = torch.nn.Module()
    model.register_parameter("w", p)
    tracker = trainloop_helpers.StepNormTracker(opt)
    tracker.capture(model, is_print_batch=True)
    assert tracker.old_params is not None
    tracker.discard()
    assert tracker.old_params is None
    m = {}
    tracker.record(model, m)
    assert m == {}


def test_load_swa_none_plain_path_disables_all_flags_and_brenorm_refresh(monkeypatch):
    """Pass-3 P1-2/P1-4/P2-2:
    1. load_swa_model_state_dict({'swa_model': None}) returns None.
    2. check_training_paths.plain_path disables & restores all custom fused/PTX/AMP flags.
    3. brenorm model supports set_brenorm_params(0.0, 1.0, 0.0) as invoked by refresh_batchnorm_stats.
    """
    assert load_model_mod.load_swa_model_state_dict({"swa_model": None}) is None
    assert load_model_mod.load_swa_model_state_dict({}) is None

    cfg = _make_small_tfrs_config()
    m = Model(cfg, pos_len=19)
    sentinel = object()
    overrides = {
        "FUSED_RMSNORM": True,
        "PTX_FUSED_ROPE_ATTN": True,
        "PTX_SWIGLU": True,
        "_PTX_KERNELS_MOD": sentinel,
        "FUSED_HEAD_CONV1": True,
        "ADDMM_RESIDUAL": True,
        "AMP_NORMMASK": True,
        "RMSNORM_CAST_WEIGHT": True,
        "VARLEN_FA2": True,
    }
    for k, v in overrides.items():
        monkeypatch.setattr(model_pytorch, k, v)

    with ctp_mod.plain_path(m):
        for k in overrides:
            expected = None if k == "_PTX_KERNELS_MOD" else False
            assert getattr(model_pytorch, k) is expected, f"{k} was not disabled in plain_path"

    for k, v in overrides.items():
        assert getattr(model_pytorch, k) is v, f"{k} was not restored after plain_path"

    # brenorm model refresh guard
    brn_cfg = dict(modelconfigs.config_of_name["b1c6nbt"])
    brn_cfg["norm_kind"] = "brenorm"
    brn_model = Model(brn_cfg, pos_len=19)
    brn_model.initialize()
    assert brn_model.get_norm_kind() == "brenorm"
    brn_model.set_brenorm_params(0.0, 1.0, 0.0)
    for _, nm in refresh_bn_mod.find_batchnorm_modules(brn_model):
        assert nm.renorm_avg_momentum == 0.0
        assert nm.rmax == 1.0
        assert nm.dmax == 0.0
    assert "set_brenorm_params(0.0, 1.0, 0.0)" in inspect.getsource(refresh_bn_mod.main)


def test_export_rejects_nonfinite_parameter_anywhere_in_model(tmp_path, monkeypatch):
    """Pass-3 P2-3: Full-model finite-parameter sweep rejects NaN/Inf in non-attention layers before writing .bin."""
    monkeypatch.setattr(model_pytorch, "FUSED_SWIGLU_KERNEL", False)
    monkeypatch.setattr(model_pytorch, "FUSED_ROPE_BACKWARD", False)
    monkeypatch.setattr(model_pytorch, "FUSED_QK_NORM", False)
    monkeypatch.setattr(model_pytorch, "FUSED_RMSNORM", False)

    cfg = _make_small_tfrs_config()
    m = Model(cfg, pos_len=19)
    m.initialize()
    with torch.no_grad():
        m.conv_spatial.weight[0, 0, 0, 0] = float("nan")
    res = _run_export(tmp_path / "nonfinite_param", m, "-ignore-attn-logit-bound", "-ignore-attn-pv-bound")
    assert res.returncode != 0
    assert "Nonfinite parameter" in res.stdout, res.stdout
    assert not (tmp_path / "nonfinite_param" / "net.bin").exists()


def test_fast_shuffle_tf3_pass3_hardening(tmp_path):
    """Pass-3 P1-5/P2-1:
    1. fast_read_npz_isal validates CRC-32 and file_size.
    2. parse_npy_bytes handles NPY v3.0 UTF-8 and fortran_order=True arrays safely via ast.literal_eval.
    3. matches_teacher_filter prevents filename substring false positives.
    4. Holdout cache invalidates on holdout_files_count/teacher_filter/missing .npz changes.
    5. Day manifest invalidates on num_train_buckets/num_val_buckets/val_frac/teacher_filter changes.
    """
    fs = _load_script_module("fast_shuffle_tf3_pass3_test", SCRIPTS_DIR / "fast_shuffle_tf3.py")

    # 1. CRC-32 corruption raises ValueError in fast_read_npz_isal
    arr = np.arange(19, dtype=np.float32).reshape(1, 19)
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        nbio = io.BytesIO()
        np.save(nbio, arr, allow_pickle=False)
        zf.writestr("globalInputNC.npy", nbio.getvalue())
    good_zip = bio.getvalue()
    parsed = fs.fast_read_npz_isal(good_zip)
    assert np.array_equal(parsed["globalInputNC"], arr)

    with zipfile.ZipFile(io.BytesIO(good_zip), "r") as zf:
        orig_crc = zf.infolist()[0].CRC
    bad_zip = good_zip.replace(struct.pack("<I", orig_crc), struct.pack("<I", orig_crc ^ 0xFF))
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        fs.fast_read_npz_isal(bad_zip)

    # 2. fortran_order=True & NPY v3.0 UTF-8
    f_arr = np.asfortranarray(np.arange(12, dtype=np.int32).reshape(3, 4))
    fbio = io.BytesIO()
    np.save(fbio, f_arr, allow_pickle=False)
    f_parsed = fs.parse_npy_bytes(fbio.getvalue())
    assert f_parsed.flags["C_CONTIGUOUS"]
    assert np.array_equal(f_parsed, f_arr)
    assert "eval(" not in inspect.getsource(fs.parse_npy_bytes) or "literal_eval(" in inspect.getsource(fs.parse_npy_bytes)

    # 3. Teacher filter consistency
    assert fs.matches_teacher_filter("./kata1-tf3-s123/game0.npz", "kata1-tf3-") is True
    assert fs.matches_teacher_filter("./kata1-b18c384/kata1-tf3-spoof.npz", "kata1-tf3-") is False

    # 4. Holdout cache invalidation on config change or missing .npz
    tgz = tmp_path / "2026-12-19npzs.tgz"
    _make_mini_tf3_tgz(tgz, [f"g_{i:02d}.npz" for i in range(6)], rows_per_file=2)
    eval_dir = tmp_path / "eval"
    excl_a, info_a = fs.extract_chronological_holdout_from_tgz(
        tgz, eval_dir, teacher_filter="kata1-tf3-",
        holdout_files_count=3, dev_rows_target=2, holdout_rows_target=2,
    )
    assert info_a["teacher_filter"] == "kata1-tf3-"
    assert info_a["holdout_files_count"] == 3
    assert fs.is_holdout_cache_valid(info_a, eval_dir, tgz.name, "kata1-tf3-", 3, 2, 2)
    assert not fs.is_holdout_cache_valid(info_a, eval_dir, tgz.name, "kata1-tf3-", 4, 2, 2)
    assert not fs.is_holdout_cache_valid(info_a, eval_dir, tgz.name, "kata1-tf4-", 3, 2, 2)
    assert not fs.is_holdout_cache_valid(info_a, eval_dir, tgz.name, "kata1-tf3-", 3, 4, 2)
    # Deleting one output .npz must invalidate cache and rebuild!
    (eval_dir / "tf3_dev_8192.npz").unlink()
    assert not fs.is_holdout_cache_valid(info_a, eval_dir, tgz.name, "kata1-tf3-", 3, 2, 2)
    excl_b, info_b = fs.extract_chronological_holdout_from_tgz(
        tgz, eval_dir, teacher_filter="kata1-tf3-",
        holdout_files_count=4, dev_rows_target=2, holdout_rows_target=2,
    )
    assert (eval_dir / "tf3_dev_8192.npz").is_file()
    assert len(excl_b) == 4 and excl_b != excl_a
    assert info_b["holdout_files_count"] == 4

    # 5. Day manifest invalidation on bucket/val_frac/teacher_filter mismatch
    m_good = {
        "verified": True,
        "excluded_files": 0,
        "num_train_buckets": 1536,
        "num_val_buckets": 16,
        "val_frac": 0.01,
        "teacher_filter": "kata1-tf3-",
    }
    assert fs.is_day_manifest_valid(m_good, None, 1536, 16, 0.01, "kata1-tf3-")
    assert not fs.is_day_manifest_valid(m_good, None, 1024, 16, 0.01, "kata1-tf3-")
    assert not fs.is_day_manifest_valid(m_good, None, 1536, 32, 0.01, "kata1-tf3-")
    assert not fs.is_day_manifest_valid(m_good, None, 1536, 16, 0.02, "kata1-tf3-")
    assert not fs.is_day_manifest_valid(m_good, None, 1536, 16, 0.01, "kata1-tf4-")


def test_empty_sequence_guards_in_fused_swiglu_and_fused_rope():
    """Pass-3 P2-3: Verify AST of all Triton launch helpers in fused_swiglu.py and fused_rope.py
    contains an explicit zero-length early return (m == 0 / seq_len == 0) before kernel launch."""
    swiglu_tree = ast.parse((REPO_ROOT / "python" / "katago" / "train" / "fused_swiglu.py").read_text())
    swiglu_fns = {n.name: n for n in swiglu_tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in ("_persistent_fwd_impl", "_persistent_bwd_impl", "_fwd_impl", "_bwd_intermediates_impl"):
        src_dump = ast.dump(swiglu_fns[fn_name])
        assert "id='m'" in src_dump and "value=0" in src_dump
        has_zero_return = any(
            isinstance(node, ast.If)
            and any(isinstance(s, ast.Return) for s in node.body)
            and "id='m'" in ast.dump(node.test)
            and "value=0" in ast.dump(node.test)
            for node in ast.walk(swiglu_fns[fn_name])
        )
        assert has_zero_return, f"{fn_name} missing m == 0 early return guard"

    rope_tree = ast.parse((REPO_ROOT / "python" / "katago" / "train" / "fused_rope.py").read_text())
    rope_fns = {n.name: n for n in rope_tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in ("_fwd_impl", "_bwd_impl", "_qkn_fwd_impl", "_qkn_bwd_impl"):
        zero_returns = [
            node for node in ast.walk(rope_fns[fn_name])
            if isinstance(node, ast.If)
            and any(isinstance(s, ast.Return) for s in node.body)
            and "id='seq_len'" in ast.dump(node.test)
            and "value=0" in ast.dump(node.test)
        ]
        min_expected = 2 if fn_name == "_qkn_bwd_impl" else 1
        assert len(zero_returns) >= min_expected, f"{fn_name} missing seq_len == 0 early return guard"
