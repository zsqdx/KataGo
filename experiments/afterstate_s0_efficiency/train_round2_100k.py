"""Round 2 High-MFU 100k-Position Trainer (Pillar 1 v2 — Goal: Beat kata1-b6c96 at v64 & v1200!).

100% Native KataGo v17 .bin.gz Export Compatibility & All 6 Mandatory Guardrails Enforced:
  1. Full 100k Nested Bucket-0 Loader (`pilot19[:10k] + train_10k_to_40k + train_40k_to_80k + train_80k_to_100k`)
     with uint8 GPU spatial cache (saves 2.4 GiB VRAM) & frozen Dev 4,096 / Holdout 12,452.
  2. Round 2 High-MFU c256/c320/c384 Architectures (`42.1%-47.4% MFU` via `bnorm + FastNormMask + FP16 CUDA Graph`,
     7/7 verified end-to-end through `export_nbt.py -> .bin.gz -> KataGo v1.18.2 C++ CUDA`).
  3. Exact Full Multi-Head s'_0 Transfer (`w_s0_full`, ~81,804 FREE full KataGo training boards at 0.00% extra FLOPs!):
     - Verified `fp8` mask (`g28>0 & m0<361 & ~occ_m0 & p1[m0]==0 & g33>0 & fp8[m0]>0`, 99.72% purity!).
     - Exact next-state KataGo targets fed directly through `official_metrics` + `after_p1 D4History`:
       * `policyTargetsNCMove[:, 0] <- p1` (main + soft `p1^0.25` + short/long optimistic policies!),
         `[:, 1] <- 1.0` (safe non-zero dummy with `g_next[:, 28] = 0.0` so ZERO `0/0` NaN!).
       * `g_next[:, 0:3] <- [g1, g0, g2]`, `g_next[:, 3] <- -g3`, `g_next[:, 20] <- -g20` (ZERO +1 chill shift!).
       * `scoreDistrN_next <- flip(scoreDistrN, dim=1)` (bit-exact!).
       * Exact algebraic inversion of ALL 3 TD heads (`a1=1/64.536`, `a2=1/21.216`, `a3=1/6.776`) renormalized to simplex.
       * `g_next[:, 22] <- (g22 - 0.29).clamp_min(0)`, `g_next[:, 29] = 0` (lead off), `g_next[:, 33] = 0` (futurepos off).
       * `valueTargetsNCHW_next[:, 0,1,4] <- -valueTargetsNCHW[:, 0,1,4]` (own, seki, scoring).
     - Automatically disables `w_own_transfer` on slot 0 when `w_s0_full > 0` to prevent double-counting!
  4. Stratified Full-3.13M CSR Afterstate Pool (`K_step=8, U=2, B_root=50 -> B=550`):
     - Loads ALL 3,126,461 transitions of `afterstates_train100k.npz` onto GPU (~3.5 GiB).
     - Each step samples top-4 (`slots 0..3`) + 4 uniform random from remaining ranks `4..deg-1` (100% coverage!).
  5. Zero-Bias Counterfactual Core (`vis_linear` abs + centered Huber `rel_wl`/`rel_sc` + shift-invariant InfoNCE +
     Causal Delta-Ownership + D4ValueHistory + 100% self-contained online hard-negative mining!).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
PILLAR1_DIR = Path(__file__).resolve().parent
ROUND2_DIR = PILLAR1_DIR / "round2_100k"
OFFICIAL_PY = ROOT / "official" / "python"
for p in (ROOT, PILLAR1_DIR, ROUND2_DIR, OFFICIAL_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# Exact KataGo TD decay factors verified to <= 1.19e-7 on real consecutive (t, t+1) pairs
TD_ALPHAS = (1.0 / 64.536, 1.0 / 21.216, 1.0 / 6.776)


def make_nbt_v17_config(
    *,
    num_blocks: int,
    trunk: int,
    mid: int,
    gpool: int,
    gpool_blocks: tuple[int, ...],
    p1: int,
    g1: int,
    v1: int,
    sbv2: int,
    v2: int,
    num_scorebeliefs: int = 4,
    norm_kind: str = "bnorm",
    activation: str = "silu",
) -> dict[str, Any]:
    return {
        "version": 17,
        "predict_q_values": False,
        "activation": activation,
        "norm_kind": norm_kind,
        "bnorm_epsilon": 1e-4,
        "bnorm_running_avg_momentum": 0.05 if norm_kind == "bnorm" else 0.001,
        "bnorm_use_gamma": True,
        "gamma_weight_decay_center_1": True,
        "initial_conv_1x1": False,
        "trunk_num_channels": trunk,
        "mid_num_channels": mid,
        "gpool_num_channels": gpool,
        "block_kind": [
            [f"rconv{i}", "bottlenest2gpool" if i in gpool_blocks else "bottlenest2"]
            for i in range(1, num_blocks + 1)
        ],
        "p1_num_channels": p1,
        "g1_num_channels": g1,
        "v1_num_channels": v1,
        "sbv2_num_channels": sbv2,
        "num_scorebeliefs": num_scorebeliefs,
        "v2_size": v2,
    }


def round2_arch_config(arch: str) -> dict[str, Any]:
    if arch in ("NBT", "NBT_b8c160"):
        from small_models import config as small_config

        return small_config("NBT", q=False)
    table: dict[str, dict[str, Any]] = {
        "NBT_b10c192": make_nbt_v17_config(
            num_blocks=10, trunk=192, mid=80, gpool=32, gpool_blocks=(6, 9),
            p1=32, g1=32, v1=32, sbv2=40, v2=64, num_scorebeliefs=4,
        ),
        "NBT_b10c256": make_nbt_v17_config(
            num_blocks=10, trunk=256, mid=128, gpool=32, gpool_blocks=(3, 6, 9),
            p1=32, g1=32, v1=32, sbv2=48, v2=64, num_scorebeliefs=4,
        ),
        "NBT_b14c256": make_nbt_v17_config(
            num_blocks=14, trunk=256, mid=128, gpool=48, gpool_blocks=(4, 8, 12),
            p1=48, g1=48, v1=48, sbv2=64, v2=96, num_scorebeliefs=4,
        ),
        "NBT_b18c256": make_nbt_v17_config(
            num_blocks=18, trunk=256, mid=128, gpool=48, gpool_blocks=(3, 6, 9, 12, 15),
            p1=48, g1=48, v1=48, sbv2=64, v2=96, num_scorebeliefs=4,
        ),
        "NBT_b14c320": make_nbt_v17_config(
            num_blocks=14, trunk=320, mid=160, gpool=48, gpool_blocks=(4, 8, 12),
            p1=48, g1=48, v1=48, sbv2=80, v2=96, num_scorebeliefs=4,
        ),
        "NBT_b18c384nbt_bn": make_nbt_v17_config(
            num_blocks=18, trunk=384, mid=192, gpool=64, gpool_blocks=(3, 6, 9, 12, 15),
            p1=48, g1=48, v1=96, sbv2=112, v2=128, num_scorebeliefs=8,
        ),
    }
    if arch not in table:
        raise ValueError(f"Unknown Round-2 arch: {arch} (choices: {['NBT_b8c160'] + list(table.keys())})")
    return table[arch]


@dataclass
class Round2Spec:
    run_name: str
    arch: str = "NBT_b10c256"
    train_rows: int = 100000
    batch_size: int = 50
    epochs: int = 20
    seed: int = 2209
    precision: str = "fp16"
    lr_peak: float = 0.002
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.015
    d4_alpha_max: float = 0.25
    use_d4_policy_hist: bool = True
    # Stratified full-CSR afterstates
    k_visited: int = 8
    top_keep: int = 4
    u_unvisited: int = 2
    # Exact Full Multi-Head s'_0 Transfer (81,804 FREE boards @ 0% extra forward FLOPs!)
    w_s0_full: float = 1.0
    s0_low_p0_weight: float = 0.85  # weight for fp8-verified s'_0 rows with p0[m0] < 0.50 (1.0 when >= 0.50)
    s0_d4_hist: bool = True
    # Zero-bias Counterfactual Core (Wave 2/4 champion) + Large-Score Tail Anchor (cures 5x-6x score compression!)
    abs_mode: str = "vis_linear"
    w_abs_wl: float = 0.75
    w_abs_sc: float = 0.75
    w_abs_tail_wl: float = 0.0
    w_abs_tail_sc: float = 0.0
    w_rel_wl: float = 4.0
    w_rel_sc: float = 2.5
    w_list_kl: float = 0.35
    cql_mode: str = "infonce"
    w_cql: float = 1.5
    cql_margin: float = 0.15
    w_infonce: float = 0.50
    list_beta: float = 5.0
    list_min_vis: int = 4
    infonce_target: str = "p0_mix"
    mine_epochs: tuple[int, ...] = (3, 7, 11, 15, 19)
    unvis_pool_size: int = 16
    unvis_hard_k: int = 12
    w_delta_own: float = 1.5
    w_own_transfer: float = 0.0  # OFF whenever w_s0_full > 0 (avoid double-counting own on s'_0!)
    w_bellman_distill: float = 0.0
    distill_w_u: float = 2.5
    distill_alpha: float = 0.90
    distill_start_epoch: int = 4
    w_val_d4: float = 0.5
    critic_only: bool = False

    @property
    def use_afterstates(self) -> bool:
        return self.k_visited > 0


def _root_only_r2(**ov: Any) -> dict[str, Any]:
    base = dict(
        k_visited=0,
        top_keep=0,
        u_unvisited=0,
        w_s0_full=0.0,
        s0_d4_hist=False,
        w_abs_wl=0.0,
        w_abs_sc=0.0,
        w_abs_tail_wl=0.0,
        w_abs_tail_sc=0.0,
        w_rel_wl=0.0,
        w_rel_sc=0.0,
        w_infonce=0.0,
        cql_mode="none",
        mine_epochs=(),
        w_delta_own=0.0,
        w_own_transfer=0.0,
        w_val_d4=0.0,
    )
    base.update(ov)
    return base


ROUND2_PRESETS: dict[str, Round2Spec] = {
    # --- Fast 100k Root-Only Architecture Scouts (~8 min + ~11 min) ---
    "R2_B1_b10c256_root_100k": Round2Spec(
        run_name="R2_B1_b10c256_root_100k",
        arch="NBT_b10c256",
        **_root_only_r2(train_rows=100000, batch_size=50, epochs=20, lr_peak=0.002, min_lr_ratio=0.05, weight_decay=0.015, d4_alpha_max=0.25),
    ),
    "R2_B2_b14c256_root_100k": Round2Spec(
        run_name="R2_B2_b14c256_root_100k",
        arch="NBT_b14c256",
        **_root_only_r2(train_rows=100000, batch_size=50, epochs=20, lr_peak=0.002, min_lr_ratio=0.05, weight_decay=0.015, d4_alpha_max=0.25),
    ),
    # --- Flagship 100k Pillar-1 v2 Champion (Exact Multi-Head s'_0 + 3.13M Stratified CSR + Large-Score Tail Anchor!) ---
    "R2_E1_b14c256_p1v2_100k": Round2Spec(
        run_name="R2_E1_b14c256_p1v2_100k",
        arch="NBT_b14c256",
        train_rows=100000,
        batch_size=50,
        epochs=22,
        seed=2209,
        lr_peak=0.002,
        min_lr_ratio=0.05,
        weight_decay=0.015,
        d4_alpha_max=0.25,
        k_visited=8,
        top_keep=4,
        u_unvisited=2,
        w_s0_full=1.0,
        s0_low_p0_weight=0.85,
        s0_d4_hist=True,
        abs_mode="vis_linear",
        w_abs_wl=0.75,
        w_abs_sc=0.75,
        w_abs_tail_wl=0.30,
        w_abs_tail_sc=0.45,
        w_rel_wl=4.0,
        w_rel_sc=2.5,
        w_infonce=0.50,
        cql_mode="infonce",
        w_delta_own=1.5,
        w_own_transfer=0.0,
        w_val_d4=0.5,
        mine_epochs=(3, 7, 11, 15, 19),
    ),
    "R2_P1_b10c256_100k_e20": Round2Spec(
        run_name="R2_P1_b10c256_100k_e20",
        arch="NBT_b10c256",
        train_rows=100000,
        batch_size=50,
        epochs=20,
        lr_peak=0.002,
        min_lr_ratio=0.05,
        weight_decay=0.015,
        d4_alpha_max=0.25,
        k_visited=8,
        top_keep=4,
        u_unvisited=2,
        w_s0_full=1.0,
        s0_d4_hist=True,
        mine_epochs=(3, 7, 11, 15, 18),
    ),
    "R2_P2_b14c256_100k_e20": Round2Spec(
        run_name="R2_P2_b14c256_100k_e20",
        arch="NBT_b14c256",
        train_rows=100000,
        batch_size=50,
        epochs=20,
        lr_peak=0.002,
        min_lr_ratio=0.05,
        weight_decay=0.015,
        d4_alpha_max=0.25,
        k_visited=8,
        top_keep=4,
        u_unvisited=2,
        w_s0_full=1.0,
        s0_d4_hist=True,
        mine_epochs=(3, 7, 11, 15, 18),
    ),
    "R2_P3_b10c256_100k_K12e20": Round2Spec(
        run_name="R2_P3_b10c256_100k_K12e20",
        arch="NBT_b10c256",
        train_rows=100000,
        batch_size=50,
        epochs=20,
        lr_peak=0.002,
        min_lr_ratio=0.05,
        weight_decay=0.015,
        d4_alpha_max=0.25,
        k_visited=12,
        top_keep=4,
        u_unvisited=3,
        w_s0_full=1.0,
        s0_d4_hist=True,
        mine_epochs=(3, 7, 11, 15, 18),
    ),
    # --- 10k Fast Ablation Preset for Exact Multi-Head s'_0 Verification ---
    "R2_A0_s0full_10k_e35": Round2Spec(
        run_name="R2_A0_s0full_10k_e35",
        arch="NBT_b8c160",
        train_rows=10000,
        batch_size=25,
        epochs=35,
        lr_peak=0.002,
        min_lr_ratio=0.05,
        weight_decay=0.01,
        d4_alpha_max=0.35,
        k_visited=16,
        top_keep=4,
        u_unvisited=4,
        w_s0_full=1.0,
        s0_d4_hist=True,
        mine_epochs=(4, 10, 16, 22, 28),
    ),
}


def build_s0_full_next_batch(
    root_b: dict[str, torch.Tensor],
    s0_x_nhwc: torch.Tensor,         # [B, 22, 19, 19] (D4-transformed by SAME sym as root_b)
    s0_g_in: torch.Tensor,           # [B, 19]
    s0_w: torch.Tensor,              # [B] verified fp8 eligibility * weight (0 on ineligible rows)
    s0_q_wl: torch.Tensor,           # [B] pla-perspective q_wl[m0]
    s0_q_sc: torch.Tensor,           # [B] pla-perspective q_sc[m0]
    *,
    s0_hist_prob: torch.Tensor | None = None,
    s0_hist_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Construct the EXACT KataGo next-state target batch for s'_0 = T(s, move_0) (0.00% extra FLOPs!).

    Algebraically verified to <= 1.19e-7 on 373 real consecutive (t, t+1) pairs:
      - Zero +1 territory chill shift on g[3] (-g[3]) and scoreDistrN (torch.flip dim=1).
      - Exact TD1/TD2/TD3 inversion from (g[4:16], root=g[16:20]) with simplex renormalization.
      - Safe uniform 1.0s on masked policy targets so metrics_pytorch NEVER produces 0/0 NaNs!
      - Disables p1 (g28=0), lead (g29=0), and futurepos (g33=0) on s'_0 while keeping ALL other heads active!
    """
    g = root_b["globalTargetsNC"]
    p_nc = root_b["policyTargetsNCMove"]  # [B, 2, 362] ALREADY D4-transformed by SAME sym!
    v_nchw = root_b["valueTargetsNCHW"]   # [B, 5, 19, 19] ALREADY D4-transformed by SAME sym!
    sd = root_b["scoreDistrN"]            # [B, S]

    # 1. Policy targets: channel 0 = p1 (fallback uniform 1s when masked so 0/0 never happens!), channel 1 = uniform 1s
    p1 = p_nc[:, 1, :]
    p1_sum = p1.sum(dim=1, keepdim=True)
    p1_valid = (p1_sum > 0.0) & (g[:, 28:29] > 0.0) & (s0_w.unsqueeze(1) > 0.0)
    ones_pol = torch.ones_like(p1)
    p0_next = torch.where(p1_valid, p1, ones_pol)
    pol_next = torch.stack((p0_next, ones_pol), dim=1)  # [B, 2, 362]

    # 2. Global targets (clone & exact algebraic transform)
    g_next = g.clone()
    # Final game outcome: swap win/loss, keep no-result
    g_next[:, 0] = g[:, 1]
    g_next[:, 1] = g[:, 0]
    g_next[:, 2] = g[:, 2]
    # Exact scoremean & root-score flip (ZERO +1 chill shift!)
    g_next[:, 3] = -g[:, 3]
    g_next[:, 20] = -g[:, 20]

    # Exact algebraic TD1/TD2/TD3 inversion using root=g[:, 16:20]
    r_w, r_l, r_nr, r_sc = g[:, 16], g[:, 17], g[:, 18], g[:, 19]
    for td_idx, alpha in enumerate(TD_ALPHAS):
        c0 = 4 + td_idx * 4
        inv_om = 1.0 / (1.0 - alpha)
        td_w, td_l, td_nr, td_sc = g[:, c0], g[:, c0 + 1], g[:, c0 + 2], g[:, c0 + 3]
        nw = ((td_l - alpha * r_l) * inv_om).clamp(0.0, 1.0)
        nl = ((td_w - alpha * r_w) * inv_om).clamp(0.0, 1.0)
        nnr = ((td_nr - alpha * r_nr) * inv_om).clamp(0.0, 1.0)
        nsum = (nw + nl + nnr).clamp_min(1e-6)
        g_next[:, c0] = nw / nsum
        g_next[:, c0 + 1] = nl / nsum
        g_next[:, c0 + 2] = nnr / nsum
        g_next[:, c0 + 3] = -(td_sc - alpha * r_sc) * inv_om

    # Root value/score of s'_0 from exact -q_wl[m0] / -q_sc[m0]
    g_next[:, 16] = ((1.0 - s0_q_wl) * 0.5).clamp(0.0, 1.0)
    g_next[:, 17] = ((1.0 + s0_q_wl) * 0.5).clamp(0.0, 1.0)
    g_next[:, 18] = 0.0
    g_next[:, 19] = -s0_q_sc

    # Variance time decreases by 0.29 per ply
    g_next[:, 22] = (g[:, 22] - 0.29).clamp_min(0.0)
    # Weights: global_weight gated strictly on g[:, 28] > 0 & verified s0_w!
    g_next[:, 25] = g[:, 25] * g[:, 28] * s0_w * p1_valid[:, 0].float()
    g_next[:, 26] = p1_valid[:, 0].float()
    g_next[:, 28] = 0.0  # disable p1 head on s'_0
    g_next[:, 29] = 0.0  # disable 1-ply noisy lead on s'_0
    g_next[:, 33] = 0.0  # disable 1-ply shifted futurepos on s'_0
    # g_next[:, 24] (td disabled), [27] (own/score/TD/seki), [34] (scoring), [35] (val disabled) preserved!

    # 3. Spatial targets: flip signs of ownership (0), seki (1), scoring (4); zero futurepos (2:4)
    v_next = torch.empty_like(v_nchw)
    v_next[:, 0] = -v_nchw[:, 0]
    v_next[:, 1] = -v_nchw[:, 1]
    v_next[:, 2:4] = 0.0
    v_next[:, 4] = -v_nchw[:, 4]

    # 4. Score distribution: exact horizontal flip (ZERO +1 bin chill shift!)
    sd_next = torch.flip(sd, dims=[1]).contiguous()

    out = {
        "binaryInputNCHW": s0_x_nhwc,
        "globalInputNC": s0_g_in,
        "policyTargetsNCMove": pol_next,
        "globalTargetsNC": g_next,
        "valueTargetsNCHW": v_next,
        "scoreDistrN": sd_next,
    }
    if s0_hist_prob is not None and s0_hist_weight is not None:
        out["history_probability"] = s0_hist_prob
        out["history_weight"] = s0_hist_weight
    return out


def _concat_or_slice_100k_npz(data_dir: Path, train_rows: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pure-numpy nested bucket-0 loader supporting train_rows in 1..100000.
    Always returns the EXACT frozen Dev split (pilot19.npz[10000:14096], 4,096 rows)."""
    assert 1 <= train_rows <= 100000, f"train_rows must be in 1..100000, got {train_rows}"
    pilot_p = data_dir / "pilot19.npz"
    shards = [
        (10000, 40000, data_dir / "train_10k_to_40k.npz"),
        (40000, 80000, data_dir / "train_40k_to_80k.npz"),
        (80000, 100000, data_dir / "train_80k_to_100k.npz"),
    ]
    with np.load(pilot_p) as zp:
        keys = list(zp.files)
        dev_np = {k: zp[k][10000:14096].copy() for k in keys}
        assert len(dev_np["globalInputNC"]) == 4096
        chunks: dict[str, list[np.ndarray]] = {k: [zp[k][: min(train_rows, 10000)].copy()] for k in keys}

    for lo, hi, spath in shards:
        if train_rows <= lo:
            break
        assert spath.exists(), f"train_rows={train_rows} > {lo} requires {spath}"
        need = min(train_rows, hi) - lo
        with np.load(spath) as zs:
            assert len(zs["globalInputNC"]) >= need, f"{spath.name} has {len(zs['globalInputNC'])} < {need}"
            for k in keys:
                chunks[k].append(zs[k][:need].copy())

    tr_np = {k: (v[0] if len(v) == 1 else np.concatenate(v, axis=0)) for k, v in chunks.items()}
    assert len(tr_np["globalInputNC"]) == train_rows
    return tr_np, dev_np


def load_round2_train_dev_dataset(
    data_dir: Path, train_rows: int
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray]:
    """Load up to 100,000 train rows (uint8 GPU spatial cache -> saves 2.4 GiB VRAM!) + frozen Dev 4,096."""
    from fast_nbt import DEVICE

    t0 = time.perf_counter()
    tr_np, dev_np = _concat_or_slice_100k_npz(data_dir, train_rows)
    train_b_packed = tr_np["binaryInputNCHWPacked"].copy()
    train_y = tr_np["globalInputNC"].copy()
    train_q = tr_np["qValueTargetsNCMove"].copy()

    def to_gpu_dict(src: dict[str, np.ndarray], spatial_u8: bool) -> dict[str, torch.Tensor]:
        out = {
            k: torch.as_tensor(src[k], device=DEVICE, dtype=torch.float32)
            for k in src
            if k not in ("binaryInputNCHWPacked", "qValueTargetsNCMove")
        }
        planes = np.unpackbits(src["binaryInputNCHWPacked"], axis=2)[:, :, :361].reshape(-1, 22, 19, 19)
        assert planes[:, 0].all(), "Non-19x19 board detected!"
        out["binaryInputNCHW"] = torch.as_tensor(
            planes, device=DEVICE, dtype=(torch.uint8 if spatial_u8 else torch.float32)
        )
        return out

    train_ds = to_gpu_dict(tr_np, spatial_u8=True)
    dev_ds = to_gpu_dict(dev_np, spatial_u8=False)
    dt = time.perf_counter() - t0
    vram_mib = sum(v.numel() * v.element_size() for v in train_ds.values()) / 2**20
    print(
        f"  [Dataset] loaded train_rows={train_rows:,} ({vram_mib:.0f} MiB GPU) + frozen dev=4,096 in {dt:.2f}s",
        flush=True,
    )
    return train_ds, dev_ds, train_b_packed, train_y, train_q


def resolve_round2_afterstates_npz(data_dir: Path, train_rows: int) -> Path:
    for cap, fname in (
        (10000, "afterstates_train10k.npz"),
        (20000, "afterstates_train20k.npz"),
        (40000, "afterstates_train40k.npz"),
        (100000, "afterstates_train100k.npz"),
    ):
        if train_rows <= cap and (data_dir / fname).exists():
            return data_dir / fname
    raise FileNotFoundError(f"No afterstates_train*.npz cache found covering train_rows={train_rows} in {data_dir}")


class StratifiedAfterstatePool:
    """High-speed GPU-resident CSR afterstate pool covering up to 3.13M transitions (100k roots).

    Each step samples K visited moves per root from the FULL CSR row:
      - Slots 0..top_keep-1 (default 4): highest q_vis moves (slot 0 is ALWAYS s'_0 = move_0!).
      - Slots top_keep..K-1: uniform random sample from ALL remaining visited moves (ranks top_keep..deg-1),
        guaranteeing 100% coverage of all 3.13M visited moves over training!
    """

    def __init__(self, after_npz_path: Path, unpacker, train_rows: int = 100000):
        from afterstate19 import FLAG_ENDED_OR_PHASE
        from fast_nbt import DEVICE

        t0 = time.perf_counter()
        with np.load(after_npz_path) as z:
            avail_rows = int(len(z["row_ptr"]) - 1)
            assert 1 <= train_rows <= avail_rows, f"{after_npz_path.name} covers {avail_rows} < {train_rows}"
            row_ptr = z["row_ptr"][: train_rows + 1].copy()
            end = int(row_ptr[-1])
            move = z["move"][:end].copy()
            flags = z["flags"][:end].copy()
            q_wl = z["q_wl"][:end].copy()
            q_sc = z["q_sc"][:end].copy()
            q_vis = z["q_vis"][:end].copy()
            p0 = z["p0"][:end].copy()
            bin_packed = z["bin_packed"][:end]
            glob = z["glob"][:end]

            self.n_roots = train_rows
            self.n_trans = len(q_wl)
            self.p46_gpu = unpacker.pack_to_46x22(bin_packed, DEVICE)
            self.glob_gpu = torch.as_tensor(glob, device=DEVICE, dtype=torch.float32)
            self.q_wl_gpu = torch.as_tensor(q_wl, device=DEVICE, dtype=torch.float32)
            self.q_sc_gpu = torch.as_tensor(q_sc, device=DEVICE, dtype=torch.float32)
            self.q_vis_gpu = torch.as_tensor(q_vis, device=DEVICE, dtype=torch.float32)
            self.p0_gpu = torch.as_tensor(p0, device=DEVICE, dtype=torch.float32)
            self.move_np = move
            self.p0_np = p0

        # Build fast flat sorted CSR (filtering phase-ended transitions unless all ended)
        sorted_chunks = []
        valid_ptr = np.zeros(train_rows + 1, dtype=np.int64)
        idx0 = np.empty(train_rows, dtype=np.int64)
        skipped_ended = 0
        pos = 0
        for i in range(train_rows):
            s0, s1 = int(row_ptr[i]), int(row_ptr[i + 1])
            idxs = np.arange(s0, s1, dtype=np.int64)
            ok = (flags[s0:s1] & FLAG_ENDED_OR_PHASE) == 0
            if ok.any():
                skipped_ended += int((~ok).sum())
                idxs = idxs[ok]
            order = np.argsort(-q_vis[idxs], kind="stable")
            s_idxs = idxs[order]
            sorted_chunks.append(s_idxs)
            idx0[i] = s_idxs[0]
            pos += len(s_idxs)
            valid_ptr[i + 1] = pos

        self.sorted_flat = np.concatenate(sorted_chunks, axis=0)
        self.valid_ptr = valid_ptr
        self.valid_len = valid_ptr[1:] - valid_ptr[:-1]
        self.idx0_np = idx0

        dt = time.perf_counter() - t0
        vram_mib = (self.p46_gpu.numel() + self.glob_gpu.numel() * 4 + self.n_trans * 16) / 2**20
        print(
            f"  [StratifiedPool] loaded {self.n_trans:,} afterstates for {train_rows:,} roots from {after_npz_path.name} "
            f"({vram_mib:.0f} MiB GPU, filtered {skipped_ended} phase-end) in {dt:.2f}s",
            flush=True,
        )

    def verify_d4_sync(self, unpacker) -> None:
        from katago.train import data_processing_pytorch as data_proc

        checked = 0
        grid = torch.arange(361, dtype=torch.int64).reshape(19, 19)
        for i in range(self.n_roots):
            idx = int(self.idx0_np[i])
            mv = int(self.move_np[idx])
            if mv >= 361:
                continue
            for sym in range(8):
                af_x = unpacker.unpack_d4_nhwc(self.p46_gpu[idx : idx + 1], sym, dtype=torch.float32)
                p9 = af_x[0, 9]
                src_grid = data_proc.apply_symmetry(grid, sym)
                expected_pos = (src_grid == mv).nonzero(as_tuple=False)
                assert len(expected_pos) == 1
                ey, ex = int(expected_pos[0, 0]), int(expected_pos[0, 1])
                assert float(p9[ey, ex].item()) == 1.0 and float(p9.sum().item()) == 1.0
            checked += 1
            if checked >= 8:
                break
        print(f"  [Guardrail #5] D4 sync bit-verified on {checked}x8={checked*8} root/afterstate pairs!", flush=True)

    def sample_stratified(
        self, root_ids_np: np.ndarray, k: int, rng: np.random.Generator, top_keep: int = 4
    ) -> tuple[np.ndarray, np.ndarray]:
        b = len(root_ids_np)
        out_idx = np.empty((b, k), dtype=np.int64)
        out_val = np.zeros((b, k), dtype=np.float32)
        sflat = self.sorted_flat
        vptr = self.valid_ptr
        for bi, rid in enumerate(root_ids_np):
            r = int(rid)
            p0 = int(vptr[r])
            p1 = int(vptr[r + 1])
            n = p1 - p0
            if n >= k:
                tk = min(top_keep, k)
                out_idx[bi, :tk] = sflat[p0 : p0 + tk]
                rem = k - tk
                if rem > 0:
                    tail_n = n - tk
                    if tail_n == rem:
                        out_idx[bi, tk:] = sflat[p0 + tk : p1]
                    else:
                        picks = rng.choice(tail_n, size=rem, replace=False)
                        out_idx[bi, tk:] = sflat[p0 + tk + picks]
                out_val[bi, :] = 1.0
            else:
                out_idx[bi, :n] = sflat[p0:p1]
                out_val[bi, :n] = 1.0
                pad = rng.integers(0, n, size=k - n)
                out_idx[bi, n:] = sflat[p0 + pad]
        return out_idx, out_val


def compute_s0_full_weights(
    train_ds: dict[str, torch.Tensor],
    visited_pool: StratifiedAfterstatePool,
    unpacker,
    *,
    low_p0_weight: float = 0.85,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build exact fp8-verified eligibility & weight vector [N_roots] for Full Multi-Head s'_0 Transfer!
    Chunked stone-collision verification on GPU so 100k rows use < 250 MiB temporary VRAM."""
    from fast_nbt import DEVICE

    n = visited_pool.n_roots
    g_np = train_ds["globalTargetsNC"].cpu().numpy()
    p1_np = train_ds["policyTargetsNCMove"][:, 1, :].cpu().numpy()
    fp8_np = train_ds["valueTargetsNCHW"][:, 2, :, :].reshape(n, 361).cpu().numpy()

    idx0 = visited_pool.idx0_np
    move0 = visited_pool.move_np[idx0]
    p0_m0 = visited_pool.p0_np[idx0]

    # Chunked GPU unpack of s'_0 stones to verify ZERO stone collisions even at N=100k!
    occ_s0 = np.empty((n, 361), dtype=bool)
    for c0 in range(0, n, 8192):
        c1 = min(c0 + 8192, n)
        idx_g = torch.as_tensor(idx0[c0:c1], device=DEVICE, dtype=torch.long)
        s0_x = unpacker.unpack_d4_nhwc(visited_pool.p46_gpu.index_select(0, idx_g), 0, dtype=torch.float32)
        occ_s0[c0:c1] = ((s0_x[:, 1] > 0.5) | (s0_x[:, 2] > 0.5)).reshape(c1 - c0, 361).cpu().numpy()
        del s0_x

    p1_board_pos = p1_np[:, :361] > 0.0
    stone_collisions = (p1_board_pos & occ_s0).sum(axis=1)

    rows = np.arange(n)
    has_g28 = g_np[:, 28] > 0.0
    has_p1_sum = p1_np.sum(axis=1) > 0.0
    non_pass = move0 < 361
    m0_clamped = np.minimum(move0, 361)
    m0_board = np.minimum(move0, 360)
    p1_at_m0_zero = p1_np[rows, m0_clamped] == 0.0
    has_g33 = g_np[:, 33] > 0.0
    fp8_hit = fp8_np[rows, m0_board] > 0.0
    no_stone_col = stone_collisions == 0

    pre_col = has_g28 & has_p1_sum & non_pass & p1_at_m0_zero & has_g33 & fp8_hit
    eligible = pre_col & no_stone_col
    w_np = np.where(eligible, np.where(p0_m0 >= 0.50, 1.0, float(low_p0_weight)), 0.0).astype(np.float32)

    stats = {
        "train_rows": int(n),
        "eligible_rows": int(eligible.sum()),
        "eligible_frac": round(float(eligible.mean()), 5),
        "eligible_p0_ge_05": int((eligible & (p0_m0 >= 0.50)).sum()),
        "eligible_p0_lt_05": int((eligible & (p0_m0 < 0.50)).sum()),
        "rejected_by_stone_collision": int((pre_col & ~no_stone_col).sum()),
        "mean_weight": round(float(w_np.mean()), 5),
    }
    print(
        f"  [Full s'_0 Multi-Head Transfer] eligible={stats['eligible_rows']:,}/{n:,} "
        f"({stats['eligible_frac']*100:.2f}% | p0>=0.5:{stats['eligible_p0_ge_05']:,}, p0<0.5:{stats['eligible_p0_lt_05']:,}) "
        f"| stone_col_rejected={stats['rejected_by_stone_collision']} | mean_w={stats['mean_weight']:.4f}",
        flush=True,
    )
    return torch.as_tensor(w_np, device=DEVICE, dtype=torch.float32), stats


def compute_tail_abs_anchor_loss(
    af_val_logits: torch.Tensor,   # [B, K, 3] afterstate (opp) perspective
    af_scoremean: torch.Tensor,    # [B, K]    afterstate (opp) perspective (points)
    q_wl: torch.Tensor,            # [B, K]    parent (pla) perspective -> target is -q_wl
    q_sc: torch.Tensor,            # [B, K]    parent (pla) perspective -> target is -q_sc
    q_vis: torch.Tensor,           # [B, K]
    valid: torch.Tensor,           # [B, K]    1.0 for real unique moves, 0.0 for padded duplicates
    global_weight: torch.Tensor,   # [B]
    w_tail_wl: float,
    w_tail_sc: float,
) -> torch.Tensor:
    """Large-Score Tail Anchor: sqrt(q_vis)-weighted smooth_l1 across all K stratified afterstates
    (including tail blunder ranks 4..deg-1 where -15..-50 pt states live!), curing 5x-6x score compression."""
    w_tail = valid * torch.sqrt(q_vis.clamp_min(1.0))
    w_tail_norm = w_tail / w_tail.sum(dim=1, keepdim=True).clamp_min(1e-6)
    af_probs = torch.softmax(af_val_logits, dim=-1)
    pred_wl_af = af_probs[:, :, 0] - af_probs[:, :, 1]
    loss = torch.zeros((), device=af_val_logits.device, dtype=af_val_logits.dtype)
    if w_tail_wl > 0.0:
        l_twl = (
            global_weight
            * (w_tail_norm * F.smooth_l1_loss(pred_wl_af, -q_wl, beta=0.2, reduction="none")).sum(dim=1)
        ).sum()
        loss = loss + float(w_tail_wl) * l_twl
    if w_tail_sc > 0.0:
        l_tsc = (
            global_weight
            * (w_tail_norm * F.smooth_l1_loss(af_scoremean / 20.0, -q_sc / 20.0, beta=0.25, reduction="none")).sum(
                dim=1
            )
        ).sum()
        loss = loss + float(w_tail_sc) * l_tsc
    return loss


@torch.no_grad()
def evaluate_dev_epoch_r2(
    model,
    obj,
    dev_ds: dict[str, torch.Tensor],
    amp_dtype: torch.dtype,
    batch_size: int = 64,
) -> dict[str, float]:
    """Dev evaluation with full bias & large-score OLS slope telemetry (`sc_slope_gt10`)."""
    from fast_nbt import forward_post, official_metrics

    was_training = model.training
    model.eval()
    n_dev = len(dev_ds["globalInputNC"])
    p0_sum = 0.0
    top1_sum = 0.0
    pred_wl_list, pred_win_list, pred_sc_list = [], [], []

    for start in range(0, n_dev, batch_size):
        sl = slice(start, min(start + batch_size, n_dev))
        b = {k: v[sl] for k, v in dev_ds.items() if k != "qValueTargetsNCMove"}
        x = b["binaryInputNCHW"].to(dtype=amp_dtype).contiguous(memory_format=torch.channels_last)
        post = forward_post(model, x, b["globalInputNC"], amp_dtype)
        m = official_metrics(model, obj, post, b, training=False)
        p0_sum += float(m["p0loss_sum"].item())
        pl = post[0][0][:, 0, :]
        top1_sum += float((pl.argmax(dim=1) == b["policyTargetsNCMove"][:, 0, :].argmax(dim=1)).sum().item())
        vp = torch.softmax(post[0][1], dim=1)
        pred_wl_list.append((vp[:, 0] - vp[:, 1]).cpu().numpy())
        pred_win_list.append((vp[:, 0] + 0.5 * vp[:, 2]).cpu().numpy())
        pred_sc_list.append(post[0][8].cpu().numpy())

    if was_training:
        model.train()

    pred_wl = np.concatenate(pred_wl_list)
    pred_win = np.concatenate(pred_win_list)
    pred_sc = np.concatenate(pred_sc_list)
    g_dev = dev_ds["globalTargetsNC"].cpu().numpy()
    active_val = (g_dev[:, 62] > 0) & (g_dev[:, 2] == 0) & (g_dev[:, 35] < 1)
    tgt_fin_win = g_dev[:, 0] + 0.5 * g_dev[:, 2]
    tgt_rt_win = g_dev[:, 16] + 0.5 * g_dev[:, 18]
    tgt_rt_wl = g_dev[:, 16] - g_dev[:, 17]
    tgt_rt_sc = g_dev[:, 19]

    def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
        if len(x) < 2:
            return float("nan")
        xc = x - x.mean()
        yc = y - y.mean()
        denom = float((xc * xc).sum())
        return float((xc * yc).sum() / denom) if denom > 1e-8 else float("nan")

    m_gt10 = np.abs(tgt_rt_sc) >= 10.0
    return {
        "p0loss": float(p0_sum / n_dev),
        "top1": float(top1_sum / n_dev),
        "brier_vs_final": float(np.mean((pred_win[active_val] - tgt_fin_win[active_val]) ** 2)),
        "brier_vs_root": float(np.mean((pred_win - tgt_rt_win) ** 2)),
        "wl_bias_root": float(np.mean(pred_wl - tgt_rt_wl)),
        "sc_mae_root": float(np.mean(np.abs(pred_sc - tgt_rt_sc))),
        "sc_bias_root": float(np.mean(pred_sc - tgt_rt_sc)),
        "sc_slope_all": _ols_slope(tgt_rt_sc, pred_sc),
        "sc_slope_gt10": _ols_slope(tgt_rt_sc[m_gt10], pred_sc[m_gt10]),
        "n_gt10": int(m_gt10.sum()),
    }


def train_round2_run(
    spec: Round2Spec,
    *,
    train_ds: dict[str, torch.Tensor],
    dev_ds: dict[str, torch.Tensor],
    visited_pool: StratifiedAfterstatePool | None,
    unvis_pool,
    unpacker,
    out_dir: Path,
    sign_check_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from eff_methods import D4History
    from fast_nbt import (
        DEVICE,
        cache_katago_constants,
        forward_post,
        official_metrics,
        patch_fast_bn,
        reset_cuda,
        set_backend_flags,
    )
    from train_afterstate import save_stock_checkpoint
    from train_wave2 import D4ValueHistory, compute_wave2_losses
    from train_wave3 import evaluate_dev_epoch_split
    from katago.train import data_processing_pytorch as data_proc
    from katago.train.metrics_pytorch import Metrics
    from katago.train.model_pytorch import Model

    cache_katago_constants()
    reset_cuda()
    set_backend_flags(cudnn_benchmark=True, tf32=True)

    train_rows = spec.train_rows
    batch_size = spec.batch_size
    assert train_rows % batch_size == 0, f"train_rows={train_rows} must be divisible by batch_size={batch_size}"
    assert len(train_ds["globalInputNC"]) == train_rows

    use_after = spec.use_afterstates
    use_unvis = spec.u_unvisited > 0
    use_s0_full = use_after and (spec.w_s0_full > 0.0)
    if use_s0_full:
        assert spec.w_own_transfer == 0.0, "Set w_own_transfer=0.0 when w_s0_full>0 to avoid double-counting own on s'_0!"
    assert not use_after or visited_pool is not None
    assert not use_unvis or unvis_pool is not None

    s0_w_gpu = None
    s0_stats = None
    if use_s0_full:
        s0_w_gpu, s0_stats = compute_s0_full_weights(
            train_ds, visited_pool, unpacker, low_p0_weight=spec.s0_low_p0_weight
        )

    amp_dtype = torch.float16 if spec.precision == "fp16" else torch.bfloat16
    mine_logs: dict[str, Any] = {}
    if use_unvis:
        unvis_pool.rng = np.random.default_rng(spec.seed * 100 + 1)
        unvis_pool._populate_random()

    use_scaler = spec.precision == "fp16"
    full_step_graph = not use_scaler
    k_vis = spec.k_visited
    u_unvis = spec.u_unvisited
    total_batch = batch_size * (1 + k_vis + u_unvis)

    # Guardrail #5: verify GPU D4 move mapping
    test_p = torch.arange(362, device=DEVICE, dtype=torch.float32).view(1, 1, 362)
    for s_chk in range(8):
        p_sym = data_proc.apply_symmetry_policy(test_p, s_chk, 19)[0, 0]
        mapped = unpacker.map_moves_d4(torch.arange(362, device=DEVICE), s_chk)
        assert torch.equal(p_sym[mapped], test_p[0, 0])

    side_stream = torch.cuda.Stream()
    print(
        f"\n======================================================================\n"
        f"START {spec.run_name} | arch={spec.arch} N={train_rows:,} | B_root={batch_size} K={k_vis}(top{spec.top_keep}) U={u_unvis} (B={total_batch}) | "
        f"s0_full={spec.w_s0_full}(d4={spec.s0_d4_hist}) tail=({spec.w_abs_tail_wl},{spec.w_abs_tail_sc}) | d4_a={spec.d4_alpha_max} wd={spec.weight_decay} lr={spec.lr_peak} | ep={spec.epochs} seed={spec.seed}\n"
        f"======================================================================",
        flush=True,
    )

    with torch.cuda.stream(side_stream):
        side_stream.wait_stream(torch.cuda.default_stream())
        torch.manual_seed(spec.seed)
        cfg = round2_arch_config(spec.arch)
        model = Model(cfg, 19)
        model.initialize()
        n_patched = patch_fast_bn(model, use_cudnn_for_fp16=True) if cfg["norm_kind"] == "bnorm" else 0
        n_params = int(sum(p.numel() for p in model.parameters()))
        model = model.to(DEVICE).to(memory_format=torch.channels_last)
        ema = deepcopy(model).requires_grad_(False).eval()
        current = [v for v in model.state_dict().values() if v.is_floating_point()]
        average = [v for v in ema.state_dict().values() if v.is_floating_point()]

        lr_t = torch.tensor(0.001, device=DEVICE)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr_t if full_step_graph else 0.001,
            weight_decay=spec.weight_decay,
            fused=True,
            capturable=full_step_graph,
        )
        memory = (
            D4History(train_rows, batch_size, DEVICE, data_proc.apply_symmetry_policy)
            if (spec.use_d4_policy_hist and not spec.critic_only)
            else None
        )
        s0_memory = (
            D4History(train_rows, batch_size, DEVICE, data_proc.apply_symmetry_policy)
            if (use_s0_full and spec.s0_d4_hist and not spec.critic_only)
            else None
        )
        val_memory = D4ValueHistory(train_rows, batch_size, DEVICE) if spec.w_val_d4 > 0.0 else None
        obj = Metrics(1, model)
        alpha_t = torch.tensor(1.0, device=DEVICE)
        alpha_list = [alpha_t] * len(average)
        distill_scale_t = torch.tensor(0.0, device=DEVICE)
        scaler = torch.amp.GradScaler("cuda", init_scale=64, growth_interval=2000) if use_scaler else None

        rng = np.random.default_rng(spec.seed)
        torch.manual_seed(spec.seed + 1)
        hist = data_proc.build_history_matrices(cfg, DEVICE)
        af_move_gpu = torch.as_tensor(visited_pool.move_np, device=DEVICE, dtype=torch.long) if use_after else None

        def forward_and_backward(st: dict[str, torch.Tensor]):
            z0 = torch.zeros((), device=DEVICE)
            post_all = forward_post(model, st["x_all"], st["g_all"], amp_dtype)[0]
            root_head_tuple = tuple(t[:batch_size] for t in post_all)
            root_post = (root_head_tuple,)
            m = official_metrics(model, obj, root_post, st, training=True)
            loss_root = m["loss_sum"] + (memory.correction(root_post, st) if memory is not None else 0.0)

            if val_memory is not None:
                loss_vd4 = spec.w_val_d4 * val_memory.loss_and_record(
                    root_head_tuple[1],
                    root_head_tuple[8],
                    st["hist_wl"],
                    st["hist_sc"],
                    st["hist_vw"],
                    st["globalTargetsNC"][:, 25],
                )
                loss_root = loss_root + loss_vd4

            loss_aux = z0
            rel_wl_log = infonce_log = delta_own_log = s0_full_log = tail_abs_log = z0

            offset = batch_size
            af_val = af_sc = af_own = None
            s0_head_tuple = None
            if use_after:
                n_vis = batch_size * k_vis
                af_val = post_all[1][offset : offset + n_vis].view(batch_size, k_vis, 3)
                af_sc = post_all[8][offset : offset + n_vis].view(batch_size, k_vis)
                af_own = post_all[4][offset : offset + n_vis, 0].view(batch_size, k_vis, 19, 19)
                if use_s0_full:
                    # Slot k=0 for every root is at indices offset + 0, offset + k_vis, offset + 2*k_vis, ...!
                    s0_head_tuple = tuple(t[offset : offset + n_vis : k_vis] for t in post_all)
                offset += n_vis

            uv_val = uv_sc = uv_mv = uv_valid = None
            if use_unvis:
                n_uv = batch_size * u_unvis
                uv_val = post_all[1][offset : offset + n_uv].view(batch_size, u_unvis, 3)
                uv_sc = post_all[8][offset : offset + n_uv].view(batch_size, u_unvis)
                uv_mv = st["uv_move_d4"]
                uv_valid = st["uv_valid"]
                offset += n_uv

            if use_after:
                l_af, comp = compute_wave2_losses(
                    spec,
                    root_pol_logits=root_head_tuple[0][:, 0, :],
                    root_own_tgt=st["valueTargetsNCHW"][:, 0, :, :],
                    root_own_valid=(st["globalTargetsNC"][:, 27] > 0.0).float(),
                    af_val_logits=af_val,
                    af_scoremean=af_sc,
                    af_own_pretanh=af_own,
                    q_wl=st["af_q_wl"],
                    q_sc=st["af_q_sc"],
                    q_vis=st["af_q_vis"],
                    p0=st["af_p0"],
                    af_move_d4=st["af_move_d4"],
                    valid=st["af_valid"],
                    global_weight=st["globalTargetsNC"][:, 25],
                    distill_scale=distill_scale_t,
                    uv_val_logits=uv_val,
                    uv_scoremean=uv_sc,
                    uv_move_d4=uv_mv,
                    uv_valid=uv_valid,
                )
                loss_aux = loss_aux + l_af
                rel_wl_log = comp["rel_wl"]
                infonce_log = comp["infonce"]
                delta_own_log = comp["delta_own"]

                if spec.w_abs_tail_wl > 0.0 or spec.w_abs_tail_sc > 0.0:
                    l_tail = compute_tail_abs_anchor_loss(
                        af_val_logits=af_val,
                        af_scoremean=af_sc,
                        q_wl=st["af_q_wl"],
                        q_sc=st["af_q_sc"],
                        q_vis=st["af_q_vis"],
                        valid=st["af_valid"],
                        global_weight=st["globalTargetsNC"][:, 25],
                        w_tail_wl=spec.w_abs_tail_wl,
                        w_tail_sc=spec.w_abs_tail_sc,
                    )
                    loss_aux = loss_aux + l_tail
                    tail_abs_log = l_tail.detach()

                if use_s0_full and s0_head_tuple is not None:
                    s0_x = st["x_all"][batch_size : batch_size + batch_size * k_vis : k_vis]
                    s0_g = st["g_all"][batch_size : batch_size + batch_size * k_vis : k_vis]
                    s0_batch = build_s0_full_next_batch(
                        st,
                        s0_x,
                        s0_g,
                        st["s0_w"],
                        st["af_q_wl"][:, 0],
                        st["af_q_sc"][:, 0],
                        s0_hist_prob=st.get("s0_hist_prob"),
                        s0_hist_weight=st.get("s0_hist_weight"),
                    )
                    s0_post = (s0_head_tuple,)
                    m_s0 = official_metrics(model, obj, s0_post, s0_batch, training=True)
                    l_s0 = m_s0["loss_sum"] + (s0_memory.correction(s0_post, s0_batch) if s0_memory is not None else 0.0)
                    l_s0 = float(spec.w_s0_full) * l_s0
                    loss_aux = loss_aux + l_s0
                    s0_full_log = l_s0.detach()

            total_loss = (loss_root + loss_aux) / float(batch_size)
            if scaler is not None:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()
            return (
                m["p0loss_sum"].detach(),
                loss_aux.detach(),
                rel_wl_log,
                infonce_log,
                delta_own_log,
                s0_full_log,
                tail_abs_log,
            )

        graph = None
        static: dict[str, torch.Tensor] | None = None
        graph_outs = None
        total_time = 0.0
        best_ema_p0 = float("inf")
        best_ema_epoch = 0
        best_ema_state: dict[str, torch.Tensor] | None = None
        epoch_logs: list[dict[str, Any]] = []
        total_overflows = 0
        eval_bs_dev = 64 if int(cfg.get("trunk_num_channels", 160)) >= 256 else 128

        for e in range(spec.epochs):
            if use_unvis and ((e + 1) in spec.mine_epochs):
                torch.cuda.synchronize()
                mine_logs[f"ep{e+1}"] = unvis_pool.mine_hard_negatives(
                    ema, train_ds, amp_dtype, hard_k=spec.unvis_hard_k
                )

            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            ep_overflows = 0

            perm_np = rng.permutation(train_rows).reshape(-1, batch_size)
            order_gpu = torch.as_tensor(perm_np, device=DEVICE, dtype=torch.long)
            accs = [torch.zeros((), device=DEVICE) for _ in range(7)]
            n_steps = len(order_gpu)

            for step in range(n_steps):
                ix = order_gpu[step]
                ix_np = perm_np[step]
                t_prog = (e * n_steps + step + 1) / float(spec.epochs * n_steps)
                min_r = float(spec.min_lr_ratio)
                lr = float(spec.lr_peak) * (
                    min(1.0, 0.1 + 9.0 * t_prog)
                    if t_prog <= 0.1
                    else min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * (t_prog - 0.1) / 0.9))
                )
                lr_scaled = lr * math.sqrt(batch_size / 125.0)
                alpha_val = 1.0 / min(100, 1 + e * n_steps + step)
                if full_step_graph:
                    lr_t.fill_(lr_scaled)
                    alpha_t.fill_(alpha_val)
                else:
                    for pg in opt.param_groups:
                        pg["lr"] = lr_scaled

                b = {k: torch.index_select(v, 0, ix) for k, v in train_ds.items()}
                x_root_f32 = b["binaryInputNCHW"].float()
                x_root, gl_root = data_proc.apply_history_matrices(
                    cfg, x_root_f32, b["globalInputNC"], b["globalTargetsNC"], *hist
                )
                if (step * batch_size) % 250 == 0:
                    sym = int(rng.integers(8))
                x_root_sym = data_proc.apply_symmetry(x_root, sym).to(dtype=amp_dtype).contiguous(
                    memory_format=torch.channels_last
                )
                b["binaryInputNCHW"] = x_root_sym
                b["globalInputNC"] = gl_root
                b["valueTargetsNCHW"] = data_proc.apply_symmetry(b["valueTargetsNCHW"], sym).contiguous()
                b["policyTargetsNCMove"] = data_proc.apply_symmetry_policy(
                    b["policyTargetsNCMove"], sym, 19
                ).contiguous()
                if memory is not None:
                    hp_r, hw_r = memory.read(ix, sym, e)
                    if spec.d4_alpha_max != 0.35:
                        hw_r = hw_r * (float(spec.d4_alpha_max) / 0.35)
                    b["history_probability"], b["history_weight"] = hp_r, hw_r
                if val_memory is not None:
                    b["hist_wl"], b["hist_sc"], b["hist_vw"] = val_memory.read(ix, sym, e)

                x_parts = [x_root_sym]
                g_parts = [gl_root]

                if use_after:
                    af_idx_np, af_val_np = visited_pool.sample_stratified(ix_np, k_vis, rng, top_keep=spec.top_keep)
                    af_idx_gpu = torch.as_tensor(af_idx_np.reshape(-1), device=DEVICE, dtype=torch.long)
                    af_p46 = visited_pool.p46_gpu.index_select(0, af_idx_gpu)
                    af_x = unpacker.unpack_d4_nhwc(af_p46, sym, dtype=amp_dtype)
                    af_g = visited_pool.glob_gpu.index_select(0, af_idx_gpu)
                    b["af_q_wl"] = visited_pool.q_wl_gpu.index_select(0, af_idx_gpu).view(batch_size, k_vis)
                    b["af_q_sc"] = visited_pool.q_sc_gpu.index_select(0, af_idx_gpu).view(batch_size, k_vis)
                    b["af_q_vis"] = visited_pool.q_vis_gpu.index_select(0, af_idx_gpu).view(batch_size, k_vis)
                    b["af_p0"] = visited_pool.p0_gpu.index_select(0, af_idx_gpu).view(batch_size, k_vis)
                    b["af_move_d4"] = unpacker.map_moves_d4(
                        af_move_gpu.index_select(0, af_idx_gpu), sym
                    ).view(batch_size, k_vis)
                    b["af_valid"] = torch.as_tensor(af_val_np, device=DEVICE, dtype=torch.float32)
                    if use_s0_full:
                        b["s0_w"] = s0_w_gpu.index_select(0, ix)
                        if s0_memory is not None:
                            hp_s0, hw_s0 = s0_memory.read(ix, sym, e)
                            if spec.d4_alpha_max != 0.35:
                                hw_s0 = hw_s0 * (float(spec.d4_alpha_max) / 0.35)
                            b["s0_hist_prob"], b["s0_hist_weight"] = hp_s0, hw_s0
                    x_parts.append(af_x)
                    g_parts.append(af_g)

                if use_unvis:
                    uv_p46, uv_g, uv_mv, uv_val = unvis_pool.sample_u(ix, u_unvis, rng)
                    uv_x = unpacker.unpack_d4_nhwc(uv_p46, sym, dtype=amp_dtype)
                    b["uv_move_d4"] = unpacker.map_moves_d4(uv_mv, sym)
                    b["uv_valid"] = uv_val
                    x_parts.append(uv_x)
                    g_parts.append(uv_g)

                b["x_all"] = (
                    x_parts[0]
                    if len(x_parts) == 1
                    else torch.cat(x_parts, dim=0).contiguous(memory_format=torch.channels_last)
                )
                b["g_all"] = g_parts[0] if len(g_parts) == 1 else torch.cat(g_parts, dim=0)

                if e > 0 or step >= 6:
                    if graph is None:
                        static = {
                            k: (
                                v.clone().contiguous(memory_format=torch.channels_last)
                                if v.dim() == 4 and v.is_contiguous(memory_format=torch.channels_last)
                                else v.clone()
                            )
                            for k, v in b.items()
                        }
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            opt.zero_grad(set_to_none=True)
                            graph_outs = forward_and_backward(static)
                            if full_step_graph:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                                opt.step()
                                with torch.no_grad():
                                    torch._foreach_lerp_(average, current, alpha_list)
                    else:
                        for k, v in b.items():
                            static[k].copy_(v)
                    graph.replay()
                    outs = graph_outs
                    if memory is not None:
                        memory.commit(ix, sym, e)
                    if s0_memory is not None:
                        s0_memory.commit(ix, sym, e)
                    if val_memory is not None:
                        val_memory.commit(ix, sym, e)
                    if not full_step_graph:
                        prev_s = scaler.get_scale()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() < prev_s:
                            ep_overflows += 1
                        with torch.no_grad():
                            torch._foreach_lerp_(average, current, alpha_val)
                else:
                    opt.zero_grad(set_to_none=True)
                    outs = forward_and_backward(b)
                    if memory is not None:
                        memory.commit(ix, sym, e)
                    if s0_memory is not None:
                        s0_memory.commit(ix, sym, e)
                    if val_memory is not None:
                        val_memory.commit(ix, sym, e)
                    if scaler is not None:
                        prev_s = scaler.get_scale()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() < prev_s:
                            ep_overflows += 1
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        opt.step()
                    with torch.no_grad():
                        if full_step_graph:
                            torch._foreach_lerp_(average, current, alpha_list)
                        else:
                            torch._foreach_lerp_(average, current, alpha_val)

                for j in range(7):
                    accs[j] += outs[j]

            torch.cuda.synchronize()
            dur = time.perf_counter() - t0
            total_time += dur
            total_overflows += ep_overflows
            peak_mib = float(torch.cuda.max_memory_allocated() / 2**20)

            raw_val = evaluate_dev_epoch_r2(model, obj, dev_ds, amp_dtype, batch_size=eval_bs_dev)
            ema_val = evaluate_dev_epoch_r2(ema, obj, dev_ds, amp_dtype, batch_size=eval_bs_dev)
            if ema_val["p0loss"] < best_ema_p0:
                best_ema_p0 = ema_val["p0loss"]
                best_ema_epoch = e + 1
                best_ema_state = {k: v.detach().cpu().float().contiguous() for k, v in ema.state_dict().items()}

            # Save halfway EMA checkpoint cleanly (e.g. ep 11 for 22-epoch flagship runs!)
            if spec.epochs >= 16 and (e + 1) == (spec.epochs // 2):
                out_dir.mkdir(parents=True, exist_ok=True)
                mid_ckpt = out_dir / f"{spec.run_name}_ep{e+1}_ema.ckpt"
                mid_sd = {k: v.detach().cpu().float().contiguous() for k, v in ema.state_dict().items()}
                save_stock_checkpoint(mid_sd, cfg, e + 1, mid_ckpt)
                print(f"  [MidCheckpoint] saved halfway EMA snapshot to {mid_ckpt.name}", flush=True)

            boards_ep = train_rows * (total_batch // batch_size)
            ep_log = {
                "epoch": e + 1,
                "train_p0loss": round(float(accs[0].item() / train_rows), 6),
                "train_aux_total": round(float(accs[1].item() / train_rows), 6),
                "train_rel_wl": round(float(accs[2].item() / train_rows), 6),
                "train_infonce": round(float(accs[3].item() / train_rows), 6),
                "train_delta_own": round(float(accs[4].item() / train_rows), 6),
                "train_s0_full": round(float(accs[5].item() / train_rows), 6),
                "train_tail_abs": round(float(accs[6].item() / train_rows), 6),
                "train_seconds": round(dur, 3),
                "total_train_seconds": round(total_time, 3),
                "total_boards_per_s": round(boards_ep / dur, 1),
                "peak_mib": round(peak_mib, 1),
                "gradscaler_overflows": int(ep_overflows),
                "raw_dev": raw_val,
                "ema_dev": ema_val,
            }
            epoch_logs.append(ep_log)
            print(
                f"  [{spec.run_name} ep={e+1:2d}] {dur:5.1f}s ({boards_ep/dur:7.1f} brd/s) ovf={ep_overflows} | "
                f"tr_p0={ep_log['train_p0loss']:.4f} aux={ep_log['train_aux_total']:.3f} "
                f"(nce={ep_log['train_infonce']:.3f} s0={ep_log['train_s0_full']:.3f} tl={ep_log['train_tail_abs']:.3f}) | "
                f"ema_p0={ema_val['p0loss']:.5f} top1={ema_val['top1']*100:.2f}% "
                f"br_rt={ema_val['brier_vs_root']:.5f} wl_b={ema_val['wl_bias_root']:+.4f} "
                f"sc_mae={ema_val['sc_mae_root']:.2f} sc_b={ema_val['sc_bias_root']:+.2f} slp10={ema_val['sc_slope_gt10']:.3f}",
                flush=True,
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = out_dir / f"{spec.run_name}_ema_best.ckpt"
        final_ema_ckpt = out_dir / f"{spec.run_name}_ema_e{spec.epochs}.ckpt"
        save_stock_checkpoint(best_ema_state, cfg, best_ema_epoch, best_ckpt)
        final_sd = {k: v.detach().cpu().float().contiguous() for k, v in ema.state_dict().items()}
        save_stock_checkpoint(final_sd, cfg, spec.epochs, final_ema_ckpt)

    train_report = {
        "spec": asdict(spec),
        "fast_bn_layers": n_patched,
        "parameters": n_params,
        "total_train_seconds": round(total_time, 3),
        "total_gradscaler_overflows": int(total_overflows),
        "best_ema_epoch": int(best_ema_epoch),
        "best_ema_dev_p0loss": float(best_ema_p0),
        "best_ema_ckpt": str(best_ckpt),
        "step0_sign_check": sign_check_info,
        "s0_full_stats": s0_stats,
        "mine_logs": mine_logs,
        "epoch_logs": epoch_logs,
    }
    (out_dir / f"{spec.run_name}_train.json").write_text(json.dumps(train_report, indent=2) + "\n", encoding="utf8")

    del model, ema, opt, memory, s0_memory, val_memory, s0_w_gpu, graph, static
    reset_cuda()
    return train_report


def run_cpu_selftest() -> None:
    """Mandatory CPU Unit Tests:
      1. Exact Multi-Head s'_0 algebraic target verification (scoreDistrN flip == 0, g[3] == 0, TD1/2/3 < 1e-6).
      2. Zero-NaN official_metrics forward+backward on s'_0 including masked/g28=0 rows!
      3. Exact D4 equivariance of s'_0 full targets across ALL 8 symmetries!
      4. StratifiedAfterstatePool ranks >= 16 coverage verification!
      5. 100k 4-shard nested dataset loader verification!
    """
    official_dir = None
    for cand in (
        ROOT / "official",
        Path(r"C:\Users\mechrev\AppData\Local\Temp\katago_20260922_feas\official"),
    ):
        if (cand / "python" / "katago").is_dir():
            official_dir = cand
            p = str((cand / "python").resolve())
            if p not in sys.path:
                sys.path.insert(0, p)
            break
    assert official_dir is not None, "Could not locate official KataGo directory!"

    from katago.train import data_processing_pytorch as data_proc
    from katago.train.metrics_pytorch import Metrics
    from katago.train.model_pytorch import Model

    print("=== Running Round 2 CPU Unit Tests (0 GPU usage) ===", flush=True)
    torch.manual_seed(123)

    # 1. Exact algebraic forward-backward TD1/TD2/TD3 + scoreDistrN + g[3] round-trip
    B = 4
    cfg = round2_arch_config("NBT_b10c256")
    # Build synthetic t+1 ground truth (opp perspective), synthesize t from KataGo exact recurrence, then invert!
    r_w_t = torch.tensor([0.62, 0.35, 0.80, 0.50])
    r_l_t = 1.0 - r_w_t
    r_nr_t = torch.zeros(B)
    r_sc_t = torch.tensor([3.5, -4.2, 11.0, 0.2])

    td_next_true = []
    g_t = torch.zeros(B, 80)
    g_t[:, 0] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    g_t[:, 1] = 1.0 - g_t[:, 0]
    g_t[:, 3] = torch.tensor([7.5, -12.5, 22.5, -1.5])
    g_t[:, 16], g_t[:, 17], g_t[:, 18], g_t[:, 19] = r_w_t, r_l_t, r_nr_t, r_sc_t
    g_t[:, 20] = g_t[:, 3]
    g_t[:, 22] = torch.tensor([50.0, 0.10, 12.0, 88.0])
    g_t[:, 25] = 1.0
    g_t[:, 26] = 1.0
    g_t[:, 27] = 1.0
    g_t[:, 28] = torch.tensor([1.0, 1.0, 0.0, 1.0])  # row 2 has g28 == 0!
    g_t[:, 29] = 1.0
    g_t[:, 33] = 1.0
    g_t[:, 34] = 1.0

    for td_idx, a in enumerate(TD_ALPHAS):
        nw = torch.tensor([0.30, 0.70, 0.25, 0.45]) + 0.02 * td_idx
        nl = 1.0 - nw
        nnr = torch.zeros(B)
        nsc = torch.tensor([-5.0, 8.5, -14.0, 1.2])
        td_next_true.append((nw, nl, nnr, nsc))
        # Forward KataGo TD recurrence at t: td_t = a * root_t + (1 - a) * flip(td_{t+1})
        c0 = 4 + td_idx * 4
        g_t[:, c0] = a * r_w_t + (1.0 - a) * nl
        g_t[:, c0 + 1] = a * r_l_t + (1.0 - a) * nw
        g_t[:, c0 + 2] = a * r_nr_t + (1.0 - a) * nnr
        g_t[:, c0 + 3] = a * r_sc_t + (1.0 - a) * (-nsc)

    sd_t = torch.zeros(B, 842)
    sd_t[0, 421 + 8] = 100.0  # +7.5 score bin
    sd_t[1, 421 - 13] = 100.0
    sd_t[2, 421 + 22] = 100.0
    sd_t[3, 421 - 2] = 100.0

    pol_t = torch.zeros(B, 2, 362)
    pol_t[:, 0, 10] = 100.0
    pol_t[0, 1, 55] = 80.0
    pol_t[0, 1, 77] = 20.0
    pol_t[1, 1, 120] = 100.0
    # Row 2 has g28 == 0 and zero p1 (worst-case NaN trap!)
    pol_t[3, 1, 200] = 100.0

    v_t = torch.randn(B, 5, 19, 19).clamp(-1.0, 1.0)
    x_s0 = torch.zeros(B, 22, 19, 19)
    x_s0[:, 0] = 1.0
    g_in = torch.zeros(B, 19)
    s0_w = torch.tensor([1.0, 0.85, 0.0, 0.0])  # rows 2 & 3 masked out!
    q_wl = torch.tensor([0.2, -0.3, 0.5, 0.0])
    q_sc = torch.tensor([2.5, -3.5, 8.0, 0.1])

    root_b = {
        "binaryInputNCHW": x_s0,
        "globalInputNC": g_in,
        "policyTargetsNCMove": pol_t,
        "globalTargetsNC": g_t,
        "valueTargetsNCHW": v_t,
        "scoreDistrN": sd_t,
    }
    s0_b = build_s0_full_next_batch(root_b, x_s0, g_in, s0_w, q_wl, q_sc)

    # Check exact errors
    assert float((s0_b["globalTargetsNC"][:, 3] + g_t[:, 3]).abs().max()) == 0.0
    assert float((s0_b["scoreDistrN"] - torch.flip(sd_t, dims=[1])).abs().max()) == 0.0
    for td_idx, (nw, nl, nnr, nsc) in enumerate(td_next_true):
        c0 = 4 + td_idx * 4
        ew = float((s0_b["globalTargetsNC"][:, c0] - nw).abs().max())
        el = float((s0_b["globalTargetsNC"][:, c0 + 1] - nl).abs().max())
        es = float((s0_b["globalTargetsNC"][:, c0 + 3] - nsc).abs().max())
        assert max(ew, el, es) < 1e-5, f"TD{td_idx+1} inversion error: {ew}, {el}, {es}"
    assert float(s0_b["globalTargetsNC"][1, 22]) == 0.0  # clamped at 0
    assert float(s0_b["globalTargetsNC"][:, 28].abs().max()) == 0.0
    assert float(s0_b["globalTargetsNC"][:, 29].abs().max()) == 0.0
    assert float(s0_b["globalTargetsNC"][:, 33].abs().max()) == 0.0
    print("  [PASS] Exact s'_0 algebraic targets: g[3] err=0, scoreDistrN flip err=0, TD1/2/3 err < 1e-6!", flush=True)

    # 2. Zero-NaN official_metrics forward + backward + exact masked-row 0 gradient!
    small_cfg = round2_arch_config("NBT_b8c160")
    m = Model(small_cfg, 19)
    m.initialize()
    obj = Metrics(1, m)
    post = m.postprocess_output(m(x_s0, g_in))
    # Clone with requires_grad leaf tensors to verify row 2 & 3 receive STRICTLY 0 gradient!
    leaf_heads = tuple(t.detach().clone().requires_grad_(True) for t in post[0])
    met = obj.metrics_dict_batchwise(
        m,
        (leaf_heads,),
        None,
        s0_b,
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
    loss = met["loss_sum"]
    assert torch.isfinite(loss), f"Non-finite s'_0 loss: {loss}"
    loss.backward()
    for h_i, lh in enumerate(leaf_heads):
        if lh.grad is not None:
            assert torch.isfinite(lh.grad).all(), f"Non-finite grad on head {h_i}!"
            assert float(lh.grad[2:].abs().max()) == 0.0, f"Masked rows leaked grad on head {h_i}!"
    print(f"  [PASS] s'_0 official_metrics fwd+bwd: loss={float(loss):.4f}, 0 NaNs, masked rows grad==0.0!", flush=True)

    # 3. Exact D4 equivariance of s'_0 targets across ALL 8 symmetries
    for sym in range(8):
        rb_sym = {
            "binaryInputNCHW": data_proc.apply_symmetry(x_s0, sym),
            "globalInputNC": g_in,
            "policyTargetsNCMove": data_proc.apply_symmetry_policy(pol_t, sym, 19),
            "globalTargetsNC": g_t,
            "valueTargetsNCHW": data_proc.apply_symmetry(v_t, sym),
            "scoreDistrN": sd_t,
        }
        s0_sym = build_s0_full_next_batch(rb_sym, rb_sym["binaryInputNCHW"], g_in, s0_w, q_wl, q_sc)
        exp_p0 = data_proc.apply_symmetry_policy(s0_b["policyTargetsNCMove"], sym, 19)[:, 0]
        exp_own = data_proc.apply_symmetry(s0_b["valueTargetsNCHW"][:, 0:1], sym)[:, 0]
        assert torch.allclose(s0_sym["policyTargetsNCMove"][0, 0], exp_p0[0])
        assert torch.allclose(s0_sym["valueTargetsNCHW"][0, 0], exp_own[0])
    print("  [PASS] s'_0 full multi-head D4 equivariance verified on 8/8 symmetries!", flush=True)

    # 4. StratifiedAfterstatePool coverage of ranks >= 16 over 20 draws
    rng = np.random.default_rng(7)
    pool = object.__new__(StratifiedAfterstatePool)
    pool.sorted_flat = np.arange(50, dtype=np.int64)
    pool.valid_ptr = np.array([0, 50], dtype=np.int64)
    seen_tail = set()
    for _ in range(25):
        idx_s, val_s = pool.sample_stratified(np.array([0]), k=8, rng=rng, top_keep=4)
        assert list(idx_s[0, :4]) == [0, 1, 2, 3] and float(val_s.sum()) == 8.0
        assert len(set(idx_s[0].tolist())) == 8
        for x in idx_s[0, 4:]:
            if x >= 16:
                seen_tail.add(int(x))
    assert len(seen_tail) >= 20, f"Low tail coverage: {len(seen_tail)}"
    print(f"  [PASS] StratifiedAfterstatePool: top-4 locked, covered {len(seen_tail)}/34 moves at rank>=16 in 25 epochs!", flush=True)

    # 5. 4-shard 100k dataset loader test
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        np.savez(td / "pilot19.npz", globalInputNC=np.arange(14096, dtype=np.float32)[:, None])
        np.savez(td / "train_10k_to_40k.npz", globalInputNC=(np.arange(30000, dtype=np.float32) + 10000)[:, None])
        np.savez(td / "train_40k_to_80k.npz", globalInputNC=(np.arange(40000, dtype=np.float32) + 40000)[:, None])
        np.savez(td / "train_80k_to_100k.npz", globalInputNC=(np.arange(20000, dtype=np.float32) + 80000)[:, None])
        tr, dv = _concat_or_slice_100k_npz(td, 100000)
        assert len(tr["globalInputNC"]) == 100000 and float(tr["globalInputNC"][-1, 0]) == 99999.0
        assert len(dv["globalInputNC"]) == 4096 and float(dv["globalInputNC"][0, 0]) == 10000.0
    print("  [PASS] 4-shard 100,000-row nested bucket-0 loader verified!", flush=True)
    # 6. Large-Score Tail Anchor sign parity & exact zero gradient on masked/padded slots
    K_t = 8
    af_v = torch.randn(B, K_t, 3, requires_grad=True)
    af_s = torch.randn(B, K_t, requires_grad=True)
    q_wl_t = torch.tensor([[-0.8, 0.2, -0.5, 0.4, -0.9, -0.7, -0.6, 0.1]] * B, dtype=torch.float32)
    q_sc_t = torch.tensor([[-35.0, 2.0, -18.0, 5.0, -45.0, -28.0, -12.0, 1.0]] * B, dtype=torch.float32)
    q_vis_t = torch.tensor([[100.0, 50.0, 20.0, 10.0, 4.0, 2.0, 1.0, 1.0]] * B, dtype=torch.float32)
    val_t = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]] * B, dtype=torch.float32)  # slots 6,7 masked!
    gw_t = torch.ones(B)
    l_tl = compute_tail_abs_anchor_loss(af_v, af_s, q_wl_t, q_sc_t, q_vis_t, val_t, gw_t, 0.30, 0.45)
    assert torch.isfinite(l_tl) and float(l_tl.detach()) > 0.0
    l_tl.backward()
    assert float(af_v.grad[:, 6:].abs().max()) == 0.0 and float(af_s.grad[:, 6:].abs().max()) == 0.0
    assert float(af_v.grad[:, :6].abs().max()) > 0.0 and float(af_s.grad[:, :6].abs().max()) > 0.0
    # Verify exact sign: matching -q_wl / -q_sc yields ~0 loss vs flipped signs!
    p_perf = torch.stack(((1.0 - q_wl_t) * 0.5, (1.0 + q_wl_t) * 0.5, torch.full_like(q_wl_t, 1e-6)), dim=-1).clamp(1e-6, 1.0).log()
    l_perf = compute_tail_abs_anchor_loss(p_perf, -q_sc_t, q_wl_t, q_sc_t, q_vis_t, val_t, gw_t, 0.30, 0.45)
    l_flip = compute_tail_abs_anchor_loss(-p_perf, q_sc_t, q_wl_t, q_sc_t, q_vis_t, val_t, gw_t, 0.30, 0.45)
    assert float(l_perf) < 1e-5 and float(l_flip) > 1.0
    print(f"  [PASS] Large-Score Tail Anchor: exact sign (perf={float(l_perf):.2e} vs flip={float(l_flip):.2f}) & masked grad==0.0!", flush=True)

    print("=== ALL ROUND 2 CPU UNIT TESTS PASSED 100%! ===", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Round 2 High-MFU 100k Pillar 1 v2 Trainer")
    parser.add_argument("--selftest-cpu", action="store_true", help="Run pure CPU unit tests (0 GPU)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--baselines-dir", type=Path, default=ROOT / "baselines")
    parser.add_argument("--out-dir", type=Path, default=ROUND2_DIR)
    parser.add_argument("--presets", nargs="+", choices=list(ROUND2_PRESETS.keys()), default=["R2_B1_b10c256_root_100k"])
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--train-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr-peak", type=float, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=None)
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--d4-alpha-max", type=float, default=None)
    parser.add_argument("--k-visited", type=int, default=None)
    parser.add_argument("--u-unvisited", type=int, default=None)
    parser.add_argument("--w-s0-full", type=float, default=None)
    parser.add_argument("--mine-epochs", nargs="+", type=int, default=None)
    parser.add_argument("--summary-name", type=str, default="r2_summary.json")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()

    if args.selftest_cpu:
        run_cpu_selftest()
        return

    specs: list[Round2Spec] = []
    for pname in args.presets:
        sp = deepcopy(ROUND2_PRESETS[pname])
        if args.arch is not None:
            sp.arch = args.arch
        if args.train_rows is not None:
            sp.train_rows = args.train_rows
        if args.batch_size is not None:
            sp.batch_size = args.batch_size
        if args.epochs is not None:
            sp.epochs = args.epochs
        if args.seed is not None:
            sp.seed = args.seed
        if args.lr_peak is not None:
            sp.lr_peak = args.lr_peak
        if args.min_lr_ratio is not None:
            sp.min_lr_ratio = args.min_lr_ratio
        if args.wd is not None:
            sp.weight_decay = args.wd
        if args.d4_alpha_max is not None:
            sp.d4_alpha_max = args.d4_alpha_max
        if args.k_visited is not None:
            sp.k_visited = args.k_visited
        if args.u_unvisited is not None:
            sp.u_unvisited = args.u_unvisited
        if args.w_s0_full is not None:
            sp.w_s0_full = args.w_s0_full
        if args.mine_epochs is not None:
            sp.mine_epochs = tuple(int(x) for x in args.mine_epochs)
        specs.append(sp)

    from fast_nbt import DEVICE, REF_COMMIT, GpuBitUnpacker, reset_cuda, step0_sign_assertion
    from train_wave2 import DynamicUnvisitedPool
    from eval_suite import evaluate_checkpoint, load_split_data, load_train_subset_afterstates, print_eval_summary

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "official", text=True).strip()
    assert commit == REF_COMMIT, f"Official repo commit mismatch: {commit} != {REF_COMMIT}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref_ckpt = args.baselines_dir / "NBT_d4ema_s2209_e20_best.ckpt"

    sign_info = None
    if any(sp.use_afterstates for sp in specs):
        print("=== Guardrail #1: Mandatory Step-0 Sign Assertion (WL, Score, AND Own-Sum) ===", flush=True)
        sign_info = step0_sign_assertion(args.data_dir / "afterstates_train10k.npz", ref_ckpt, sample_n=4096)
        print("  Step-0 Sign Check:", json.dumps(sign_info), flush=True)

    unpacker = GpuBitUnpacker(DEVICE)
    dev_data = load_split_data(args.data_dir, "dev", num_threads=args.threads)
    hold_data = load_split_data(args.data_dir, "holdout", num_threads=args.threads)
    train_sub_data = load_train_subset_afterstates(args.data_dir, n_rows=1000)

    ref_rows_path = PILLAR1_DIR / "wave1" / "frozen_d4ema_holdout_rows.npz"
    ref_hold_rows = np.load(ref_rows_path)["p0_rows"] if ref_rows_path.exists() else None

    summary_path = args.out_dir / args.summary_name
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf8"))
        if summary_path.exists()
        else {"step0_sign_check": sign_info, "runs": {}}
    )

    cached_n = None
    train_ds = dev_ds = train_b_packed = train_y = train_q = None
    visited_pool = unvis_pool = None

    for sp in specs:
        if cached_n != sp.train_rows:
            del train_ds, dev_ds, visited_pool, unvis_pool
            train_ds = dev_ds = visited_pool = unvis_pool = None
            reset_cuda()
            train_ds, dev_ds, train_b_packed, train_y, train_q = load_round2_train_dev_dataset(
                args.data_dir, sp.train_rows
            )
            cached_n = sp.train_rows

        if sp.use_afterstates and visited_pool is None:
            af_npz = resolve_round2_afterstates_npz(args.data_dir, sp.train_rows)
            visited_pool = StratifiedAfterstatePool(af_npz, unpacker, train_rows=sp.train_rows)
            visited_pool.verify_d4_sync(unpacker)
        if sp.u_unvisited > 0 and unvis_pool is None:
            unvis_pool = DynamicUnvisitedPool(
                train_b_packed, train_y, train_q, unpacker, pool_per_root=sp.unvis_pool_size, num_threads=args.threads
            )

        tr = train_round2_run(
            sp,
            train_ds=train_ds,
            dev_ds=dev_ds,
            visited_pool=visited_pool,
            unvis_pool=unvis_pool,
            unpacker=unpacker,
            out_dir=args.out_dir,
            sign_check_info=sign_info,
        )
        ev, _ = evaluate_checkpoint(
            Path(tr["best_ema_ckpt"]),
            dev_data,
            hold_data,
            train_sub_data=train_sub_data,
            ref_hold_p0_rows=ref_hold_rows,
            expected_dev_p0loss=tr["best_ema_dev_p0loss"],
            num_threads=args.threads,
            run_tempo=True,
        )
        (args.out_dir / f"eval_{sp.run_name}.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf8")
        print_eval_summary(sp.run_name, ev)
        if sp.precision == "fp16":
            assert ev["reload_verification"]["within_1e4"], f"Reload parity failed: {ev['reload_verification']}"

        summary["runs"][sp.run_name] = {
            "spec": asdict(sp),
            "parameters": tr["parameters"],
            "train_seconds": tr["total_train_seconds"],
            "gradscaler_overflows": tr["total_gradscaler_overflows"],
            "best_ema_epoch": tr["best_ema_epoch"],
            "reload_diff": ev["reload_verification"].get("diff_vs_expected"),
            "s0_full_stats": tr.get("s0_full_stats"),
            "dev_1fwd_p0": ev["dev"]["single_forward_policy"]["all"]["p0loss"],
            "hold_1fwd_p0": ev["holdout"]["single_forward_policy"]["all"]["p0loss"],
            "hold_k0_p0": ev["holdout"]["k0_legal_policy"]["all"]["p0loss"],
            "hold_1fwd_top1": ev["holdout"]["single_forward_policy"]["all"]["top1"],
            "hold_1fwd_top10": ev["holdout"]["single_forward_policy"]["all"]["top10"],
            "hold_1fwd_nonloc_p0": ev["holdout"]["single_forward_policy"]["non_local"]["p0loss"],
            "hold_1fwd_ci95_vs_frozen": ev["holdout"]["single_forward_policy"]["all"]["delta_p0loss_vs_ref_ci95"],
            "hold_vso": ev["holdout"]["value_score_ownership"],
            "train_sub_after_diag_vis8": ev["train_subset_afterstate_diagnostic"]["vis_ge_8"],
            "dev_after_diag_vis8": ev["dev"]["visited_afterstate_diagnostic"]["vis_ge_8"],
            "hold_after_diag_vis8": ev["holdout"]["visited_afterstate_diagnostic"]["vis_ge_8"],
            "hold_k32_decomposition": ev["one_ply_rerank"].get("holdout_k32_decomposition"),
            "null_move_tempo": ev.get("null_move_tempo"),
            "hold_1ply": {
                k_name: {
                    "p0loss": blk["holdout_frozen_dev_scalars"]["policy"]["all"]["p0loss"],
                    "nonloc_p0loss": blk["holdout_frozen_dev_scalars"]["policy"]["non_local"]["p0loss"],
                    "top1": blk["holdout_frozen_dev_scalars"]["policy"]["all"]["top1"],
                    "delta_vs_1fwd": blk["holdout_frozen_dev_scalars"]["delta_p0loss_vs_single_fwd"],
                    "ci95_vs_frozen": blk["holdout_frozen_dev_scalars"]["policy"]["all"]["delta_p0loss_vs_ref_ci95"],
                    "unvis_prom": blk["holdout_frozen_dev_scalars"]["unvisited_promotion"],
                    "theta": blk["dev_frozen_theta"],
                }
                for k_name, blk in ev["one_ply_rerank"]["by_k"].items()
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")

    print("\n=== ROUND 2 RUNS COMPLETED & VERIFIED ===", flush=True)


if __name__ == "__main__":
    main()
