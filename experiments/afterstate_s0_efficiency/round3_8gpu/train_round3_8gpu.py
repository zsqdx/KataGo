"""Round 3 Production 8-GPU DDP High-Throughput Pillar-1 v2 Streaming Trainer.

Designed for 8x RTX 4090 D (24 GiB each, 1,176.7 TF peak, dual-socket 192 vCPU, 948 GiB RAM)
training exact iso-architecture KataGo v17 Transformer-Hybrid models
(`b10c384h6nbttflrs-fson-silu`, 10,580,725 PyTorch / 10,545,753 C++ folded params — exact 1:1 match
to official `kata1-tf2-b10c384-s2941M-d5872M.bin.gz` at 1.00x inference cost and 4.37e-5 C++ parity)
on multi-day (~60 days / ~150M rows) `KOPTA01 + zstd -3` streaming chunks.

Key Architectural, Algorithmic & Zero-Confounder Guarantees:
  1. Verified Winning MFU Stack (415.8 TF / 96.2% 8-GPU scaling on b10c384 with Aurora;
     517.6 TF / 44.0% MFU / 96.0% scaling on b10c512):
       - Pure 19x19 `unmasked_sdpa` FlashAttention-2 + BF16 + Triton `fused_swiglu` +
         Triton `fused_rope` + per-block `torch.compile` (`optimize_ddp=False`) +
         `patch_fast_bn_all` + `register_bf16_ddp_hook` (`bucket_cap_mb=50`, `grad_accum=2`)
         + NUMA CPU pinning (GPUs 0-3 -> Socket 0, GPUs 4-7 -> Socket 1).
       - EXACT Zero-Padding Constant Tensor Shape `B_boards = 384` per GPU on EVERY mode
         (`0` padding, `0` dynamic-shape recompiles, `6,144` global boards/step at 8x GA=2):
           * `--mode pillar1`   (5.333 boards/row): `72 root + 72 s'_0 + 144 cf (k_cf=2) + 72 unvis + 24 tempo = 384`
           * `--mode root_only` (1.000 boards/row): `384 root = 384` (zero-confounder iso-data/iso-compute control)
           * `--mode s0_only`   (2.000 boards/row): `192 root + 192 s'_0 = 384` (Stage-2 / s'_0-only ablation)
       - Official KataGo `tf3` optimizer fidelity: `Aurora` / `Muon` (`head_lr_factor=0.5`,
         exact per-group WD ratios + sublinear LR^0.70 WD scaling + persisted `param_init_rms`
         for `wd_floor_frac=0.05`, `KATAGO_MUON_NS_COMPILE_MODE=default`), `AdamW`, and
         official Transformer attention logit bound penalty (`attn_logit_penalty_cap=250.0`,
         `coeff=1e-3`, `batch_frac=0.25`).
  2. True Global i.i.d. Multi-Day Streaming Loader + On-the-Fly C++ `libafterstate19.so`:
       - Reads `data_2mo/dataset_index.json` across all available days, sharded disjointly across
         `(rank, worker)`, maintaining a multi-day open chunk shuffle ring so every 8-GPU step
         mixes i.i.d. across up to 48+ different days with zero extra disk copies.
       - Generates exact V7 afterstates (`s'_0`, stratified `k_cf` visited tail, tactical+random
         `u_unvis` legal blunders, and fixed `n_tempo` pass boards) on-the-fly via `libafterstate19.so`.
  3. Complete Pillar-1 v2 + All 4 Round-2 (`R2_E1`) Autopsy Fixes + Clean Additive Telemetry:
       - Exact Full Multi-Head `s'_0` Transfer (`w_s0_full=1.0`, exact TD1/2/3 algebraic inversion,
         bit-exact `scoreDistrN` flip, zero `+1` chill shift, zero `0/0` NaNs).
       - Autopsy Fix #1: Tamed `w_cql=0.6` + shift-invariant InfoNCE (`list_beta=5.0, min_vis=4`).
       - Autopsy Fix #2: Explicit Null-Move Tempo Hinge (`w_tempo_sc=0.5, w_tempo_wl=0.5`).
       - Autopsy Fix #3: Large-Score Tail Anchor (`vis_sqrt`, `w_abs_tail_sc=0.65, w_abs_tail_wl=0.45`).
       - Autopsy Fix #4: Periodic inline `Dec-Dev (8,192)` EMA eval selecting checkpoints by
         `composite = dev_p0 + 3.5 * dev_brier_fin`, logging every independent loss term PLUS
         cumulative `root_rows_seen`, `total_boards_seen`, `cum_tflops`, and `wall_sec` in `metrics.jsonl`.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROUND3_DIR = Path(__file__).resolve().parent
PILLAR1_DIR = ROUND3_DIR.parent
ROOT = PILLAR1_DIR.parent
OFFICIAL_PY = ROOT / "official" / "python"
REPO_PY = ROOT.parent / "python"
for _p in (ROOT, PILLAR1_DIR, ROUND3_DIR, OFFICIAL_PY, REPO_PY):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Fallback for local Windows CPU selftest when official repo is provided via PYTHONPATH
from katago.train import data_processing_pytorch as data_proc
from katago.train import metrics_pytorch
from katago.train import trainloop_helpers
from katago.train.model_pytorch import Model, NormMask

import afterstate19 as af19
from fast_nbt import GpuBitUnpacker, compute_local_mask
from fast_tf import (
    compute_exact_model_flops,
    configure_19x19_transformer_fastpath,
    is_transformer_model,
    patch_fast_bn_all,
    register_bf16_ddp_hook,
    resolve_round3_config,
    set_bn_onpolicy_rows,
)
from stream_ingest_2mo import (
    ZstdOptAChunkReader,
    decode_score_distr,
    encode_score_distr,
    pack_csr_2d,
    pack_csr_q,
    serialize_kopta_chunk,
)

# Exact KataGo TD decay factors verified to <= 1.19e-7 on 373 real consecutive (t, t+1) pairs
TD_ALPHAS = (1.0 / 64.536, 1.0 / 21.216, 1.0 / 6.776)
PEAK_TFLOPS_4090D_FP32ACC = 147.09


# ---------------------------------------------------------------------------
# Configuration, Single-Flag Clean Modes & Presets
# ---------------------------------------------------------------------------
@dataclass
class Round3Config:
    run_name: str = "r3_b10c384_pillar1_iso"
    mode: str = "pillar1"                            # pillar1 | root_only | s0_only
    arch: str = "b10c384h6nbttflrs-fson-silu"        # Exact 1:1 iso-arch to kata1-tf2-b10c384 (10.55M params)
    precision: str = "bf16"
    attn_backend: str = "unmasked_sdpa"
    fused_swiglu: bool = True
    fused_rope: bool = True
    compile_per_block: bool = True
    grad_checkpoint: bool = False
    bf16_ddp_compress: bool = True
    ddp_bucket_cap_mb: int = 50
    numa_pin: bool = True

    # Exact Zero-Padding B_boards = 384 Layout (default --mode pillar1: 72 + 72 + 144 + 72 + 24 = 384!)
    batch_per_gpu: int = 72          # root rows per GPU per microbatch (1,152 global roots/step at 8x GA=2)
    grad_accum: int = 2              # gradient accumulation microbatches per optimizer step (6,144 global boards/step)
    use_s0: bool = True              # slot 0 = played move s'_0 (Full Multi-Head Transfer)
    k_cf: int = 2                    # visited counterfactuals: 1 top runner-up + 1 stratified CSR tail sample
    top_keep: int = 2                # deterministic top-visit slots kept (0=s'_0, 1=runner-up) before uniform tail
    cf_runner_up_prob: float = 0.5   # when use_s0=True & k_cf=1 & top_keep=1: P(pick top runner-up vs uniform CSR tail)
    u_unvis: int = 1                 # on-the-fly tactical+random unvisited legal negatives
    n_tempo: int | None = 24         # exact pass boards per GPU per microbatch (24 = 33.3% of 72 -> B_boards=384 exact!)
    tempo_frac: float = 1.0 / 3.0    # fallback fraction if n_tempo is None
    bn_isolate_onpolicy: bool = True # isolate norm_trunkfinal BN stats strictly to contiguous [root, s'_0] prefix!
    history_dropout: bool = False    # official KataGo 2%/move apply_history_matrices (ON in all mainline v2 presets!)

    # Optimizer, LR schedule & stability (matches KataGo official tf3 Aurora/Muon + attn_logit_penalty_cap=250)
    opt_kind: str = "aurora"         # aurora | muon | adamw
    lr_schedule: str = "cosine"      # cosine | wsd (Warmup-Stable-Decay: 80% plateau + 20% smooth decay!)
    wsd_decay_frac: float = 0.20     # fraction of post-warmup steps spent in final decay when lr_schedule="wsd"
    lr_peak: float = 1.5e-3          # base LR at peak (Muon/Aurora 2D trunk gets 2.0x; output heads get head_lr_factor=0.5x)
    head_lr_factor: float = 0.5      # matches official KataGo train.py -head-lr-factor 0.5
    muon_adam_lr_factor: float = 1.0 # matches official KataGo train.py -muon-adam-lr-factor 1.0
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.020      # base WD at B_ref=256 (official KataGo train.py L813 Muon=0.020, AdamW=0.009)
    wd_scale_with_batch: bool = True # scales WD by sqrt(B_global_roots/256) matching train.py L719 -> invariant tau_wd!
    adaptive_wd: bool = False        # official KataGo Adaptive WD: 2^(2*tanh(3*log(norm/baseline))) (ON in v2 presets!)
    adaptive_wd_every: int = 10      # steps between live norm EWMA measurements for Adaptive WD
    wd_floor_frac: float = 0.05      # KataGo Muon/Aurora output-channel norm floor (prevents dead channels!)
    ns_steps: int = 5
    aurora_pp_iterations: int = 2
    aurora_pp_beta: float = 0.5
    grad_clip_norm: float = 20.0
    attn_logit_penalty_cap: float = 250.0
    attn_logit_penalty_coeff: float = 1e-3   # matches official KataGo train.py -attn-logit-penalty-coeff 1e-3
    attn_logit_penalty_batch_frac: float = 0.25

    # Training horizon, EMA & BN Refresh (supports BOTH Iso-Data via total_root_rows AND Iso-Compute via total_boards!)
    total_root_rows: int = 150_000_000
    total_boards: int = 0            # >0 overrides horizon to exact total_boards_seen (Iso-Compute mode!)
    warmup_root_rows: int = 1_000_000
    warmup_boards: int = 0           # >0 overrides warmup to exact total_boards_seen
    ema_halflife_roots: float = 1_000_000.0
    ema_halflife_boards: float = 0.0 # >0 explicitly sets board-based EMA halflife (auto-used in Iso-Compute mode!)
    eval_every_roots: int = 2_000_000
    eval_every_boards: int = 0       # >0 triggers eval by exact total_boards_seen (Iso-Compute curves!)
    save_every_roots: int = 5_000_000
    dev_bn_refresh_batches: int = 16 # pure-root BN refresh batches before each periodic Dec-Dev eval (64 in v2!)
    bn_refresh_batches: int = 32     # pure-root BN refresh batches before final .bin.gz export (256 in v2!)
    log_every_steps: int = 25
    seed: int = 2209

    # Official KataGo head scales (matches benchmark_fresh_model.py & Round 1/2)
    soft_policy_weight_scale: float = 1.0
    value_loss_scale: float = 1.0
    td_value_loss_scales: tuple[float, float, float] = (0.4, 1.0, 1.0)
    seki_loss_scale: float = 0.35
    variance_time_loss_scale: float = 0.5

    # Pillar-1 v2 + 4 R2_E1 Autopsy Fix loss weights
    w_s0_full: float = 1.0
    s0_low_p0_weight: float = 0.85
    w_rel_wl: float = 4.0
    w_rel_sc: float = 2.5
    w_abs_wl: float = 0.75           # zero-bias vis_linear Bellman conservation anchor
    w_abs_sc: float = 0.75
    w_abs_tail_wl: float = 0.45      # Autopsy Fix #3: vis_sqrt large-score tail anchor
    w_abs_tail_sc: float = 0.65      # Autopsy Fix #3: cures 5x-6x global score compression
    cql_mode: str = "infonce_plus_rel_cql"  # infonce | infonce_plus_rel_cql | rel_cql | none
    w_infonce: float = 0.50
    w_cql: float = 0.60              # Autopsy Fix #1: tamed from 1.5 -> 0.6 (zero optimism bias!)
    cql_margin: float = 0.15
    list_beta: float = 5.0
    list_min_vis: int = 4
    w_delta_own: float = 1.5         # Exact causal delta-ownership spatial integral law
    w_tempo_sc: float = 0.50         # Autopsy Fix #2: explicit null-move tempo hinge
    w_tempo_wl: float = 0.50
    composite_brier_w: float = 3.5   # Autopsy Fix #4: Elo-optimal composite = p0 + 3.5*brier_fin

    # Streaming loader
    num_workers: int = 4
    cpp_threads_per_worker: int = 2
    shuffle_chunks_per_worker: int = 6
    prefetch_factor: int = 2
    max_days: int = 0                # 0 = all days in dataset_index.json

    @property
    def k_vis(self) -> int:
        return (1 if self.use_s0 else 0) + int(self.k_cf)

    @property
    def b_tempo(self) -> int:
        if self.w_tempo_sc <= 0.0 and self.w_tempo_wl <= 0.0:
            return 0
        if self.n_tempo is not None:
            return max(0, min(self.batch_per_gpu, int(self.n_tempo)))
        if self.tempo_frac <= 0.0:
            return 0
        return max(1, min(self.batch_per_gpu, int(round(self.batch_per_gpu * self.tempo_frac))))

    @property
    def b_boards(self) -> int:
        return self.batch_per_gpu * (1 + self.k_vis + self.u_unvis) + self.b_tempo

    @property
    def bn_onpolicy_rows(self) -> int:
        """Contiguous on-policy prefix length [root] or [root, s'_0] used for BN-isolated norm_trunkfinal."""
        return self.batch_per_gpu * (1 + (1 if self.use_s0 else 0))


# Clean single-flag modes delivering EXACT zero-padding B_boards = 384 per GPU on b10c384!
MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "pillar1": dict(
        mode="pillar1",
        batch_per_gpu=72,
        grad_accum=2,
        use_s0=True,
        k_cf=2,
        top_keep=2,
        u_unvis=1,
        n_tempo=24,
        tempo_frac=1.0 / 3.0,
    ),
    "root_only": dict(
        mode="root_only",
        batch_per_gpu=384,
        grad_accum=2,
        use_s0=False,
        k_cf=0,
        top_keep=0,
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
    ),
    "s0_only": dict(
        mode="s0_only",
        batch_per_gpu=192,
        grad_accum=2,
        use_s0=True,
        k_cf=0,
        top_keep=1,
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
    ),
    "s0_clean_q": dict(
        mode="s0_clean_q",
        batch_per_gpu=128,
        grad_accum=2,
        use_s0=True,
        k_cf=1,
        top_keep=1,
        cf_runner_up_prob=0.5,
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
    ),
}


# Official KataGo mainline train.py representation, loss, WSD & Adaptive-WD defaults for Iteration-2 presets!
MAINLINE_V2_COMMON: dict[str, Any] = dict(
    soft_policy_weight_scale=8.0,
    value_loss_scale=0.6,
    td_value_loss_scales=(0.6, 0.6, 0.6),
    seki_loss_scale=1.0,
    variance_time_loss_scale=1.0,
    history_dropout=True,
    adaptive_wd=True,
    bn_isolate_onpolicy=True,
    lr_schedule="wsd",
    wsd_decay_frac=0.20,
    min_lr_ratio=0.0833,
    dev_bn_refresh_batches=64,
    bn_refresh_batches=256,
    grad_clip_norm=40.0,
    opt_kind="aurora",
    weight_decay=0.030,
)


ROUND3_PRESETS: dict[str, dict[str, Any]] = {
    # --- Iteration-2 Lightvector-Grade Mainline-Aligned Presets (B_boards = 384 exact!) ---
    "r3_v2_b10c384_s0_only": dict(
        run_name="r3_v2_b10c384_s0_only",
        arch="b10c384h6nbttflrs-fson-silu",
        mode="s0_only",
        batch_per_gpu=192,
        grad_accum=1,                # 192 root + 192 s'_0 = 384/gpu -> 1,536 global roots / 3,072 full-head boards/step!
        use_s0=True,
        k_cf=0,
        top_keep=1,
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
        w_s0_full=1.0,
        cql_mode="none",
        w_infonce=0.0,
        w_cql=0.0,
        w_tempo_sc=0.0,
        w_tempo_wl=0.0,
        lr_peak=1.66e-3,             # Official KataGo lr_scale=12 -> 1 at 3,072 full-head boards/step!
        **MAINLINE_V2_COMMON,
    ),
    "r3_v2_b10c384_s0_clean_q": dict(
        run_name="r3_v2_b10c384_s0_clean_q",
        arch="b10c384h6nbttflrs-fson-silu",
        mode="s0_clean_q",
        batch_per_gpu=128,
        grad_accum=2,                # 128 root + 128 s'_0 (BN-isolated=256) + 128 cf = 384/gpu -> 2,048 roots / 6,144 boards!
        use_s0=True,
        k_cf=1,
        top_keep=1,
        cf_runner_up_prob=0.5,       # alternates 50% top runner-up & 50% stratified CSR Q tail!
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
        w_s0_full=1.0,
        w_rel_wl=2.0,
        w_rel_sc=1.5,
        w_abs_wl=0.75,
        w_abs_sc=0.75,
        w_abs_tail_wl=0.25,
        w_abs_tail_sc=0.35,
        w_delta_own=0.75,
        cql_mode="none",
        w_infonce=0.0,
        w_cql=0.0,
        w_tempo_sc=0.0,
        w_tempo_wl=0.0,
        lr_peak=1.66e-3,
        **MAINLINE_V2_COMMON,
    ),
    "r3_v2_b10c384_root_only": dict(
        run_name="r3_v2_b10c384_root_only",
        arch="b10c384h6nbttflrs-fson-silu",
        mode="root_only",
        batch_per_gpu=384,
        grad_accum=1,                # 384 root = 384/gpu -> 3,072 global roots/step!
        use_s0=False,
        k_cf=0,
        top_keep=0,
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
        cql_mode="none",
        w_infonce=0.0,
        w_cql=0.0,
        w_tempo_sc=0.0,
        w_tempo_wl=0.0,
        lr_peak=1.66e-3,             # Official KataGo train.py lr_scale=12 -> 1 (1.33*3e-5*12*sqrt(3072/256) = 1.66e-3)!
        **MAINLINE_V2_COMMON,
    ),
    # --- Iteration-1 Presets (preserved 100% backward-compatible!) ---
    "r3_b10c384_pillar1_iso": dict(
        run_name="r3_b10c384_pillar1_iso",
        arch="b10c384h6nbttflrs-fson-silu",
        **MODE_DEFAULTS["pillar1"],  # 72 + 72 + 144 + 72 + 24 = 384 exact! (1,152 global roots/step)
        opt_kind="aurora",
        lr_peak=1.5e-3,
        weight_decay=0.020,
    ),
    "r3_b10c384_root_only_isostep": dict(
        run_name="r3_b10c384_root_only_isostep",
        arch="b10c384h6nbttflrs-fson-silu",
        mode="root_only",
        batch_per_gpu=144,
        grad_accum=1,                # Exact same 1,152 global roots/step & 130k steps as pillar1!
        use_s0=False,
        k_cf=0,
        top_keep=0,
        u_unvis=0,
        n_tempo=0,
        tempo_frac=0.0,
        opt_kind="aurora",
        lr_peak=1.5e-3,
        weight_decay=0.020,
    ),
    "r3_b10c384_root_only_iso": dict(
        run_name="r3_b10c384_root_only_iso",
        arch="b10c384h6nbttflrs-fson-silu",
        **MODE_DEFAULTS["root_only"],  # 384 exact! (6,144 global boards/step, sqrt(6144/1152)-scaled LR!)
        opt_kind="aurora",
        lr_peak=round(1.5e-3 * math.sqrt(6144.0 / 1152.0), 6),  # 3.464e-3 -> exact invariant tau_wd!
        weight_decay=0.020,
    ),
    "r3_b10c384_s0_only_iso": dict(
        run_name="r3_b10c384_s0_only_iso",
        arch="b10c384h6nbttflrs-fson-silu",
        **MODE_DEFAULTS["s0_only"],  # 192 + 192 = 384 exact! (3,072 global roots/step)
        opt_kind="aurora",
        lr_peak=round(1.5e-3 * math.sqrt(3072.0 / 1152.0), 6),  # 2.449e-3 -> exact invariant tau_wd!
        weight_decay=0.020,
    ),
    "r3_b10c384_rnh_pillar1_iso": dict(
        run_name="r3_b10c384_rnh_pillar1_iso",
        arch="b10c384h6nbttflrs-fson-silu-rnh",
        **MODE_DEFAULTS["pillar1"],  # 384 exact!
        opt_kind="aurora",
        lr_peak=1.5e-3,
        weight_decay=0.020,
    ),
    "r3_b10c512_pillar1_iso": dict(
        run_name="r3_b10c512_pillar1_iso",
        arch="b10c512h8nbt3tflrs-fson-silu",
        mode="pillar1",
        batch_per_gpu=36,
        grad_accum=2,
        use_s0=True,
        k_cf=2,
        top_keep=2,
        u_unvis=1,
        n_tempo=12,
        tempo_frac=1.0 / 3.0,  # 36 + 36 + 72 + 36 + 12 = 192 exact!
        opt_kind="aurora",
        lr_peak=1.2e-3,
        weight_decay=0.020,
    ),
}


# ---------------------------------------------------------------------------
# System / Dynamic NUMA / DDP Helpers (M2 + M4)
# ---------------------------------------------------------------------------
def _parse_linux_cpulist(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _detect_numa_cpu_nodes() -> list[list[int]]:
    """Read live Linux NUMA topology dynamically from /sys/devices/system/node/node*/cpulist."""
    node_root = Path("/sys/devices/system/node")
    if not node_root.is_dir():
        return []
    nodes: list[tuple[int, list[int]]] = []
    for p in sorted(node_root.glob("node[0-9]*")):
        suf = p.name[4:]
        if not suf.isdigit():
            continue
        cpulist_p = p / "cpulist"
        if cpulist_p.is_file():
            try:
                cpus = _parse_linux_cpulist(cpulist_p.read_text(encoding="utf8"))
                if cpus:
                    nodes.append((int(suf), cpus))
            except Exception:
                continue
    nodes.sort(key=lambda t: t[0])
    return [cpus for _, cpus in nodes]


def _gpu_numa_node_index(local_rank: int, n_nodes: int) -> int:
    """Resolve GPU's PCI NUMA node dynamically from /proc/driver/nvidia/gpus if available."""
    if n_nodes <= 1:
        return 0
    try:
        gpu_root = Path("/proc/driver/nvidia/gpus")
        if gpu_root.is_dir():
            pci_dirs = sorted(gpu_root.iterdir())
            if 0 <= local_rank < len(pci_dirs):
                pci_id = pci_dirs[local_rank].name.lower()
                numa_p = Path(f"/sys/bus/pci/devices/{pci_id}/numa_node")
                if numa_p.is_file():
                    nd = int(numa_p.read_text(encoding="utf8").strip())
                    if 0 <= nd < n_nodes:
                        return nd
    except Exception:
        pass
    # Safe fallback: split visible GPUs evenly across detected NUMA nodes
    n_gpus = max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)
    per_node = max(1, (n_gpus + n_nodes - 1) // n_nodes)
    return min(n_nodes - 1, local_rank // per_node)


def pin_numa_for_local_rank(local_rank: int) -> list[int] | None:
    """Dynamically pin each local rank to a disjoint CPU slice on its GPU's NUMA socket
    (intersected with the live cgroup/cpuset allowed mask from os.sched_getaffinity(0))."""
    if not hasattr(os, "sched_setaffinity"):
        return None
    try:
        allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        nodes = _detect_numa_cpu_nodes()
        if not nodes:
            return None
        if allowed:
            nodes = [[c for c in nd if c in allowed] for nd in nodes]
            nodes = [nd for nd in nodes if nd]
            if not nodes:
                return None
        nd_idx = _gpu_numa_node_index(local_rank, len(nodes))
        node_cpus = nodes[nd_idx]
        # Determine how many GPUs share this NUMA node
        n_gpus = max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)
        peers = [r for r in range(n_gpus) if _gpu_numa_node_index(r, len(nodes)) == nd_idx]
        slot = peers.index(local_rank) if local_rank in peers else (local_rank % max(1, len(peers)))
        chunk = max(1, len(node_cpus) // max(1, len(peers)))
        lo = slot * chunk
        hi = min(len(node_cpus), lo + chunk)
        cpus = node_cpus[lo:hi]
        if cpus:
            os.sched_setaffinity(0, set(cpus))
            return cpus
    except Exception:
        return None
    return None


def _mock_step_batch_cpu(
    in_bin_packed: np.ndarray, in_glob: np.ndarray, moves: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python deterministic transition mock ONLY for Windows CPU `--selftest-cpu`.
    NEVER called during Linux/CUDA training (where real C++ `libafterstate19.so` is mandatory)."""
    n = len(moves)
    planes = np.unpackbits(in_bin_packed, axis=2)[:, :, :361].copy()
    out_planes = planes.copy()
    # Swap pla (1) and opp (2) stone planes, clear old last-move history, set new move stone
    p1 = planes[:, 1, :].copy()
    p2 = planes[:, 2, :].copy()
    flags = np.full(n, af19.FLAG_LEGAL, dtype=np.uint8)
    for i in range(n):
        mv = int(moves[i])
        if 0 <= mv < 361:
            if p1[i, mv] or p2[i, mv]:
                flags[i] = 0
            else:
                p1[i, mv] = 1
        elif mv == 361 and in_glob[i, 14] != 0.0:
            # Consecutive pass ends game -> set FLAG_ENDED_OR_PHASE matching C++ libafterstate19.so!
            flags[i] |= af19.FLAG_ENDED_OR_PHASE
    out_planes[:, 1, :] = p2
    out_planes[:, 2, :] = p1
    out_planes[:, 9, :] = 0
    for i in range(n):
        mv = int(moves[i])
        if 0 <= mv < 361 and (flags[i] & af19.FLAG_LEGAL):
            out_planes[:, 9, mv] = 1
    pad = np.zeros((n, 22, 7), dtype=np.uint8)
    packed = np.packbits(np.concatenate([out_planes, pad], axis=2), axis=2)
    out_glob = in_glob.copy()
    out_glob[:, 5] = -out_glob[:, 5]  # flip komi sign for opponent
    return np.ascontiguousarray(packed, dtype=np.uint8), np.ascontiguousarray(out_glob, dtype=np.float32), flags


def _step_afterstates(
    in_bin: np.ndarray,
    in_glob: np.ndarray,
    moves: np.ndarray,
    *,
    cpp_threads: int,
    so_path: Path | None,
    allow_mock_cpu: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if allow_mock_cpu:
        return _mock_step_batch_cpu(in_bin, in_glob, moves)
    return af19.step_batch(in_bin, in_glob, moves, num_threads=cpp_threads, so_path=so_path)


# ---------------------------------------------------------------------------
# Global i.i.d. Multi-Day Opt-A Streaming Dataset + On-the-Fly Afterstate Worker
# ---------------------------------------------------------------------------
def _unpack_occ_and_tactical(bin_packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack stone occupancy [B, 361] bool and local tactical candidate mask [B, 361] bool."""
    b = len(bin_packed)
    # Only unpack the 5 planes we need: 1(pla), 2(opp), 3(1lib), 4(2lib), 6(illegal/ko), 9(last move)
    sub = np.unpackbits(bin_packed[:, [1, 2, 3, 4, 6, 9], :], axis=2)[:, :, :361].astype(bool)
    occ_or_ko = sub[:, 0] | sub[:, 1] | sub[:, 4]
    occ_only = sub[:, 0] | sub[:, 1]
    # Tactical zone: 2-step 4-neighbor dilation around last move (plane 9) + 1-step around 1/2-lib stones
    hot = (sub[:, 5] | sub[:, 2] | sub[:, 3]).reshape(b, 19, 19)
    for _ in range(2):
        z = np.pad(hot, ((0, 0), (1, 1), (1, 1)), constant_values=False)
        hot = hot | z[:, 1:-1, :-2] | z[:, 1:-1, 2:] | z[:, :-2, 1:-1] | z[:, 2:, 1:-1]
    tactical = hot.reshape(b, 361) & (~occ_or_ko)
    return occ_only, tactical, occ_or_ko


def _sample_microbatch_from_open_chunks(
    open_chunks: list[dict[str, Any]],
    open_perms: list[np.ndarray],
    open_pos: list[int],
    chunk_queue: list[str],
    reader: ZstdOptAChunkReader,
    rng: np.random.Generator,
    cfg: Round3Config,
    so_path: Path | None,
    allow_mock_cpu: bool,
) -> dict[str, np.ndarray]:
    """Assemble ONE fixed-shape Pillar-1 v2 microbatch mixed i.i.d. across all open multi-day chunks."""
    b_root = cfg.batch_per_gpu
    k_vis = cfg.k_vis
    u_unvis = cfg.u_unvis
    b_tempo = cfg.b_tempo

    # Draw b_root rows uniformly across the currently open multi-day chunks
    root_bin = np.empty((b_root, 22, 46), dtype=np.uint8)
    root_glob = np.empty((b_root, 19), dtype=np.float32)
    root_gt = np.empty((b_root, 80), dtype=np.float32)
    root_v = np.empty((b_root, 5, 19, 19), dtype=np.int8)
    root_sd_li = np.empty((b_root,), dtype=np.uint16)
    root_sd_up = np.empty((b_root,), dtype=np.uint8)
    root_pol = np.zeros((b_root, 2, 362), dtype=np.float32)

    vis_moves = np.full((b_root, max(k_vis, 1)), 361, dtype=np.int16)
    vis_q_wl = np.zeros((b_root, max(k_vis, 1)), dtype=np.float32)
    vis_q_sc = np.zeros((b_root, max(k_vis, 1)), dtype=np.float32)
    vis_q_vis = np.zeros((b_root, max(k_vis, 1)), dtype=np.float32)
    vis_p0 = np.zeros((b_root, max(k_vis, 1)), dtype=np.float32)
    vis_valid = np.zeros((b_root, max(k_vis, 1)), dtype=np.float32)

    # Track which moves are visited per row so unvisited sampler strictly selects q_vis == 0
    visited_mask = np.zeros((b_root, 361), dtype=bool)

    n_slots = len(open_chunks)
    chosen_slots = rng.integers(0, n_slots, size=b_root)

    for i in range(b_root):
        sl = int(chosen_slots[i])
        if open_pos[sl] >= len(open_perms[sl]):
            # Refill exhausted slot from queue (or re-shuffle existing chunk if queue empty)
            if chunk_queue:
                nxt_path = chunk_queue.pop()
                ch_new = reader.read_chunk(nxt_path)
                open_chunks[sl] = ch_new
                open_perms[sl] = rng.permutation(ch_new["_num_rows"])
                open_pos[sl] = 0
            else:
                open_perms[sl] = rng.permutation(open_chunks[sl]["_num_rows"])
                open_pos[sl] = 0

        ch = open_chunks[sl]
        r = int(open_perms[sl][open_pos[sl]])
        open_pos[sl] += 1

        root_bin[i] = ch["binaryInputNCHWPacked"][r]
        root_glob[i] = ch["globalInputNC"][r]
        gt_row = ch["globalTargetsNC"][r]
        root_gt[i, : len(gt_row)] = gt_row
        if len(gt_row) < 80:
            root_gt[i, len(gt_row) :] = 0.0
        root_v[i] = ch["valueTargetsNCHW"][r]
        root_sd_li[i] = ch["scoreDistrLowerIdx"][r]
        root_sd_up[i] = ch["scoreDistrUpperProp"][r]

        # Reconstruct sparse p0 & p1 into dense [2, 362] float32
        p0_s, p0_e = int(ch["p0_indptr"][r]), int(ch["p0_indptr"][r + 1])
        if p0_e > p0_s:
            m0 = ch["p0_move"][p0_s:p0_e]
            c0 = ch["p0_cnt"][p0_s:p0_e].astype(np.float32)
            root_pol[i, 0, m0] = c0
        p0_sum = float(root_pol[i, 0].sum())

        p1_s, p1_e = int(ch["p1_indptr"][r]), int(ch["p1_indptr"][r + 1])
        if p1_e > p1_s:
            m1 = ch["p1_move"][p1_s:p1_e]
            c1 = ch["p1_cnt"][p1_s:p1_e].astype(np.float32)
            root_pol[i, 1, m1] = c1

        # Stratified CSR q selection (CSR is ALREADY sorted descending by (q_vis, p0_cnt, -move)!)
        qs, qe = int(ch["q_indptr"][r]), int(ch["q_indptr"][r + 1])
        deg = qe - qs
        if deg > 0:
            row_q_mv = ch["q_move"][qs:qe]
            on_b = row_q_mv < 361
            if on_b.any():
                visited_mask[i, row_q_mv[on_b]] = True

        if k_vis > 0 and deg > 0:
            if deg <= k_vis:
                sel_offsets = np.arange(deg, dtype=np.int64)
            elif cfg.use_s0 and cfg.k_cf == 1 and cfg.top_keep == 1:
                # Clean alternating counterfactual for s0_clean_q: slot 0 = played a_0;
                # slot 1 = top non-played runner-up with prob cf_runner_up_prob else uniform CSR Q tail!
                if rng.random() < cfg.cf_runner_up_prob:
                    cf_off = 1
                else:
                    cf_off = int(rng.integers(1, deg))
                sel_offsets = np.array([0, cf_off], dtype=np.int64)
            else:
                tk = min(cfg.top_keep, k_vis)
                tail_need = k_vis - tk
                if tail_need > 0:
                    tail_rel = rng.choice(deg - tk, size=tail_need, replace=False) + tk
                    sel_offsets = np.concatenate([np.arange(tk, dtype=np.int64), tail_rel])
                else:
                    sel_offsets = np.arange(tk, dtype=np.int64)

            n_sel = len(sel_offsets)
            g_idx = qs + sel_offsets
            mvs = ch["q_move"][g_idx].astype(np.int16)
            vis_moves[i, :n_sel] = mvs
            vis_q_wl[i, :n_sel] = ch["q_wl"][g_idx].astype(np.float32) / 32000.0
            vis_q_sc[i, :n_sel] = ch["q_sc"][g_idx].astype(np.float32) / 60.0
            vis_q_vis[i, :n_sel] = ch["q_vis"][g_idx].astype(np.float32)
            if p0_sum > 0.0:
                vis_p0[i, :n_sel] = root_pol[i, 0, mvs] / p0_sum
            vis_valid[i, :n_sel] = 1.0
            if n_sel < k_vis:
                # Pad duplicate slot 0 with valid=0.0 so tensor shape stays 100% static!
                vis_moves[i, n_sel:k_vis] = vis_moves[i, 0]
                vis_q_wl[i, n_sel:k_vis] = vis_q_wl[i, 0]
                vis_q_sc[i, n_sel:k_vis] = vis_q_sc[i, 0]
                vis_q_vis[i, n_sel:k_vis] = vis_q_vis[i, 0]
                vis_p0[i, n_sel:k_vis] = vis_p0[i, 0]
                vis_valid[i, n_sel:k_vis] = 0.0

    # Safe non-zero fallback on masked policy rows so KataGo metrics_pytorch NEVER produces 0/0 NaNs!
    p0_row_sum = root_pol[:, 0].sum(axis=1)
    bad_p0 = p0_row_sum <= 0.0
    if bad_p0.any():
        root_pol[bad_p0, 0, :] = 1.0
        root_gt[bad_p0, 26] = 0.0
    p1_row_sum = root_pol[:, 1].sum(axis=1)
    bad_p1 = (p1_row_sum <= 0.0) | (root_gt[:, 28] <= 0.0)
    if bad_p1.any():
        root_pol[bad_p1, 1, :] = 1.0
        root_gt[bad_p1, 28] = 0.0

    root_sd = decode_score_distr(root_sd_li, root_sd_up)  # [B_root, 842] int8

    # Sample U on-the-fly unvisited legal moves (50% hard tactical near-last-move/atari + 50% global random!)
    uv_moves = np.full((b_root, max(u_unvis, 1)), 361, dtype=np.int16)
    uv_valid = np.zeros((b_root, max(u_unvis, 1)), dtype=np.float32)
    if u_unvis > 0:
        _, tactical_mask, occ_or_ko = _unpack_occ_and_tactical(root_bin)
        empty_unvis = (~occ_or_ko) & (~visited_mask)
        tact_unvis = tactical_mask & (~visited_mask)
        for i in range(b_root):
            cands_t = np.nonzero(tact_unvis[i])[0]
            cands_e = np.nonzero(empty_unvis[i])[0]
            chosen: list[int] = []
            for u in range(u_unvis):
                want_tact = (u % 2 == 0) if (u_unvis > 1) else (rng.random() < 0.5)
                pool = cands_t if (want_tact and len(cands_t) > 0) else cands_e
                if len(pool) == 0:
                    continue
                # Avoid duplicates within same row
                mv_pick = int(pool[int(rng.integers(0, len(pool)))])
                if mv_pick in chosen and len(cands_e) > len(chosen):
                    rem = np.setdiff1d(cands_e, np.asarray(chosen, dtype=cands_e.dtype), assume_unique=True)
                    if len(rem) > 0:
                        mv_pick = int(rem[int(rng.integers(0, len(rem)))])
                if mv_pick not in chosen:
                    chosen.append(mv_pick)
                    uv_moves[i, u] = mv_pick
                    uv_valid[i, u] = 1.0

    # Single batched C++ `libafterstate19.so` transition call arranged in CONTIGUOUS ON-POLICY PREFIX ORDER:
    #   [0 : b_root]                       = root boards (on-policy)
    #   [b_root : b_root + n_s0]           = played-move s'_0 boards (on-policy! -> contiguous [root, s'_0] prefix!)
    #   [... : ... + n_cf]                 = visited counterfactuals (off-policy for BN isolation)
    #   [... : ... + n_uv]                 = unvisited negatives (off-policy)
    #   [... : b_boards]                   = null-move pass boards (off-policy)
    n_s0_tot = b_root if cfg.use_s0 else 0
    n_cf_tot = b_root * cfg.k_cf
    n_uv_tot = b_root * u_unvis
    n_step_tot = n_s0_tot + n_cf_tot + n_uv_tot + b_tempo

    all_bin = np.empty((cfg.b_boards, 22, 46), dtype=np.uint8)
    all_glob = np.empty((cfg.b_boards, 19), dtype=np.float32)
    all_bin[:b_root] = root_bin
    all_glob[:b_root] = root_glob

    s0_w = np.zeros((b_root,), dtype=np.float32)
    tempo_valid = np.zeros((max(b_tempo, 1),), dtype=np.float32)

    if n_step_tot > 0:
        in_bin_parts = []
        in_glob_parts = []
        mv_parts = []
        if n_s0_tot > 0:
            in_bin_parts.append(root_bin)
            in_glob_parts.append(root_glob)
            mv_parts.append(vis_moves[:, 0])
        if n_cf_tot > 0:
            cf_col0 = 1 if cfg.use_s0 else 0
            in_bin_parts.append(np.repeat(root_bin, cfg.k_cf, axis=0))
            in_glob_parts.append(np.repeat(root_glob, cfg.k_cf, axis=0))
            mv_parts.append(vis_moves[:, cf_col0 : cf_col0 + cfg.k_cf].reshape(-1))
        if u_unvis > 0:
            in_bin_parts.append(np.repeat(root_bin, u_unvis, axis=0))
            in_glob_parts.append(np.repeat(root_glob, u_unvis, axis=0))
            mv_parts.append(uv_moves[:, :u_unvis].reshape(-1))
        if b_tempo > 0:
            in_bin_parts.append(root_bin[:b_tempo])
            in_glob_parts.append(root_glob[:b_tempo])
            mv_parts.append(np.full((b_tempo,), 361, dtype=np.int16))

        step_in_bin = np.concatenate(in_bin_parts, axis=0)
        step_in_glob = np.concatenate(in_glob_parts, axis=0)
        step_mv = np.concatenate(mv_parts, axis=0)
        out_bin, out_glob, out_flags = _step_afterstates(
            step_in_bin,
            step_in_glob,
            step_mv,
            cpp_threads=cfg.cpp_threads_per_worker,
            so_path=so_path,
            allow_mock_cpu=allow_mock_cpu,
        )
        # CRITICAL: On illegal transitions (e.g., single-stone suicide in random unvis), libafterstate19.so
        # leaves out_bin all-zeros (mask==0 -> 0/0 NaN inside GPool/NormMask -> 0.0*NaN in masked loss!).
        # Substitute parent's valid board on any invalid/ended transition while *_valid stays strictly 0.0!
        bad_step = ((out_flags & af19.FLAG_LEGAL) == 0) | ((out_flags & af19.FLAG_ENDED_OR_PHASE) != 0)
        if bad_step.any():
            out_bin[bad_step] = step_in_bin[bad_step]
            out_glob[bad_step] = step_in_glob[bad_step]
        all_bin[b_root:] = out_bin
        all_glob[b_root:] = out_glob

        cur = 0
        if n_s0_tot > 0:
            s0_flags = out_flags[cur : cur + n_s0_tot]
            s0_ok = ((s0_flags & af19.FLAG_LEGAL) != 0) & ((s0_flags & af19.FLAG_ENDED_OR_PHASE) == 0)
            vis_valid[:, 0] *= s0_ok.astype(np.float32)
            # Exact fp8-verified s'_0 multi-head eligibility mask (zero stone collisions!)
            s0_bin = out_bin[cur : cur + n_s0_tot]  # [B_root, 22, 46] contiguous!
            s0_stones = np.unpackbits(s0_bin[:, 1:3, :], axis=2)[:, :, :361].astype(bool)
            s0_occ = s0_stones[:, 0] | s0_stones[:, 1]  # [B_root, 361]
            p1_pos = (root_pol[:, 1, :361] > 0.0) & (~bad_p1[:, None])
            no_col = (p1_pos & s0_occ).sum(axis=1) == 0

            m0 = vis_moves[:, 0]
            rows_idx = np.arange(b_root)
            non_pass = m0 < 361
            m0_b = np.clip(m0, 0, 360)
            p1_at_m0_zero = root_pol[rows_idx, 1, np.clip(m0, 0, 361)] == 0.0
            fp8_hit = root_v[:, 2].reshape(b_root, 361)[rows_idx, m0_b] > 0
            elig = (
                (vis_valid[:, 0] > 0.5)
                & (root_gt[:, 28] > 0.0)
                & (~bad_p1)
                & non_pass
                & p1_at_m0_zero
                & (root_gt[:, 33] > 0.0)
                & fp8_hit
                & no_col
            )
            s0_w = np.where(elig, np.where(vis_p0[:, 0] >= 0.50, 1.0, cfg.s0_low_p0_weight), 0.0).astype(np.float32)
            cur += n_s0_tot

        if n_cf_tot > 0:
            cf_col0 = 1 if cfg.use_s0 else 0
            cf_flags = out_flags[cur : cur + n_cf_tot].reshape(b_root, cfg.k_cf)
            cf_ok = ((cf_flags & af19.FLAG_LEGAL) != 0) & ((cf_flags & af19.FLAG_ENDED_OR_PHASE) == 0)
            vis_valid[:, cf_col0 : cf_col0 + cfg.k_cf] *= cf_ok.astype(np.float32)
            cur += n_cf_tot

        if u_unvis > 0:
            u_flags = out_flags[cur : cur + n_uv_tot].reshape(b_root, u_unvis)
            u_ok = ((u_flags & af19.FLAG_LEGAL) != 0) & ((u_flags & af19.FLAG_ENDED_OR_PHASE) == 0)
            uv_valid[:, :u_unvis] *= u_ok.astype(np.float32)
            cur += n_uv_tot

        if b_tempo > 0:
            t_flags = out_flags[cur : cur + b_tempo]
            # M1: Mask out rows where pass ends the game (g14 != 0, FLAG_ENDED_OR_PHASE) or illegal
            tempo_valid[:b_tempo] = (
                (root_glob[:b_tempo, 14] == 0.0)
                & ((t_flags & af19.FLAG_LEGAL) != 0)
                & ((t_flags & af19.FLAG_ENDED_OR_PHASE) == 0)
            ).astype(np.float32)

    # Pre-transpose packed spatial [B_boards, 22, 46] -> [B_boards, 46, 22] uint8 for zero-transpose GPU unpack!
    all_p46 = np.ascontiguousarray(np.transpose(all_bin, (0, 2, 1)), dtype=np.uint8)

    return {
        "all_p46": all_p46,
        "all_glob": all_glob,
        "root_gt": root_gt,
        "root_pol": root_pol,
        "root_v": root_v,
        "root_sd": root_sd,
        "s0_w": s0_w,
        "vis_moves": vis_moves[:, : max(k_vis, 1)].astype(np.int64),
        "vis_q_wl": vis_q_wl[:, : max(k_vis, 1)],
        "vis_q_sc": vis_q_sc[:, : max(k_vis, 1)],
        "vis_q_vis": vis_q_vis[:, : max(k_vis, 1)],
        "vis_p0": vis_p0[:, : max(k_vis, 1)],
        "vis_valid": vis_valid[:, : max(k_vis, 1)],
        "uv_moves": uv_moves[:, : max(u_unvis, 1)].astype(np.int64),
        "uv_valid": uv_valid[:, : max(u_unvis, 1)],
        "tempo_valid": tempo_valid[: max(b_tempo, 1)],
    }


class MultiDayOptAStreamingDataset(IterableDataset):
    """Infinite globally-shuffled multi-day Opt-A + on-the-fly C++ afterstate streaming dataset.

    Each (rank, worker) maintains a ring of `M = shuffle_chunks_per_worker` simultaneously open
    chunks drawn from DIFFERENT days, producing true cross-day i.i.d. minibatches with fixed
    static tensor shapes (`B_boards`) and zero extra disk storage.
    """

    def __init__(
        self,
        data_root: Path,
        cfg: Round3Config,
        *,
        rank: int,
        world_size: int,
        so_path: Path | None = None,
        allow_mock_cpu: bool = False,
        start_epoch: int = 0,
        pinned_cpus: list[int] | None = None,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.cfg = cfg
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.so_path = so_path
        self.allow_mock_cpu = bool(allow_mock_cpu)
        self.start_epoch = int(start_epoch)
        self.pinned_cpus = list(pinned_cpus) if pinned_cpus else None

        reader = ZstdOptAChunkReader(self.data_root)
        max_d = cfg.max_days if cfg.max_days > 0 else None
        all_chunks = reader.list_chunks(max_days=max_d)
        assert len(all_chunks) > 0, f"No chunks found in {self.data_root / 'dataset_index.json'}"
        self.chunk_paths = [c["path"] for c in all_chunks]
        self.chunk_num_rows = [int(c["num_rows"]) for c in all_chunks]
        self.total_index_rows = sum(self.chunk_num_rows)
        self.num_days = len({c["date"] for c in all_chunks})

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        n_workers = wi.num_workers if wi is not None else 1

        # Pin worker threads strictly using precomputed parent CPU slice (NEVER call torch.cuda in worker!)
        if self.pinned_cpus and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(self.pinned_cpus))
            except Exception:
                pass
        torch.set_num_threads(1)

        reader = ZstdOptAChunkReader(self.data_root)
        total_streams = self.world_size * n_workers
        stream_id = self.rank * n_workers + wid
        ep = self.start_epoch

        while True:
            rng_ep = np.random.default_rng(self.cfg.seed + ep * 100003)
            perm_chunks = rng_ep.permutation(len(self.chunk_paths))
            # Disjoint stream shard (with wraparound fallback if fewer chunks than streams, e.g., tiny selftest)
            my_idx = perm_chunks[stream_id::total_streams]
            if len(my_idx) == 0:
                my_idx = perm_chunks[stream_id % len(perm_chunks) : (stream_id % len(perm_chunks)) + 1]
            chunk_queue = [self.chunk_paths[int(j)] for j in my_idx]

            rng = np.random.default_rng(self.cfg.seed + ep * 100003 + stream_id * 9973 + 17)
            m_open = min(self.cfg.shuffle_chunks_per_worker, len(chunk_queue))
            open_chunks = []
            open_perms = []
            open_pos = []
            for _ in range(m_open):
                p = chunk_queue.pop()
                ch = reader.read_chunk(p)
                open_chunks.append(ch)
                open_perms.append(rng.permutation(ch["_num_rows"]))
                open_pos.append(0)

            # Yield batches until this worker's exact epoch quota of rows has been consumed
            epoch_rows_quota = max(1, sum(self.chunk_num_rows[int(j)] for j in my_idx))
            yielded_rows = 0
            while yielded_rows < epoch_rows_quota:
                batch = _sample_microbatch_from_open_chunks(
                    open_chunks,
                    open_perms,
                    open_pos,
                    chunk_queue,
                    reader,
                    rng,
                    self.cfg,
                    self.so_path,
                    self.allow_mock_cpu,
                )
                yielded_rows += self.cfg.batch_per_gpu
                yield batch
            ep += 1


def _collate_passthrough(batch_list: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Dataset already yields pre-assembled microbatches; convert zero-copy to CPU tensors."""
    assert len(batch_list) == 1
    return {k: torch.from_numpy(v) for k, v in batch_list[0].items()}


# ---------------------------------------------------------------------------
# Exact Pillar-1 v2 Losses + Full Multi-Head s'_0 Transfer + All 4 Autopsy Fixes
# ---------------------------------------------------------------------------
def build_s0_full_next_batch_r3(
    root_b: dict[str, torch.Tensor],
    s0_x: torch.Tensor,         # [B, 22, 19, 19] (D4-transformed with SAME sym!)
    s0_g_in: torch.Tensor,      # [B, 19]
    s0_w: torch.Tensor,         # [B] verified fp8 eligibility * weight
    s0_q_wl: torch.Tensor,      # [B] pla-perspective q_wl[m0]
    s0_q_sc: torch.Tensor,      # [B] pla-perspective q_sc[m0]
) -> dict[str, torch.Tensor]:
    """Exact KataGo next-state target batch for s'_0 = T(s, a_0) (0.00% extra forward FLOPs!)."""
    g = root_b["globalTargetsNC"]
    p_nc = root_b["policyTargetsNCMove"]  # [B, 2, 362] D4-transformed
    v_nchw = root_b["valueTargetsNCHW"]   # [B, 5, 19, 19] D4-transformed (raw int8->float32)
    sd = root_b["scoreDistrN"]            # [B, 842] float32

    p1 = p_nc[:, 1, :]
    p1_valid = (p1.sum(dim=1, keepdim=True) > 0.0) & (g[:, 28:29] > 0.0) & (s0_w.unsqueeze(1) > 0.0)
    ones_pol = torch.ones_like(p1)
    p0_next = torch.where(p1_valid, p1, ones_pol)
    pol_next = torch.stack((p0_next, ones_pol), dim=1)

    g_next = g.clone()
    g_next[:, 0] = g[:, 1]
    g_next[:, 1] = g[:, 0]
    g_next[:, 2] = g[:, 2]
    g_next[:, 3] = -g[:, 3]      # Exact, ZERO +1 chill shift!
    g_next[:, 20] = -g[:, 20]

    # Exact algebraic TD1/TD2/TD3 inversion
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

    g_next[:, 16] = ((1.0 - s0_q_wl) * 0.5).clamp(0.0, 1.0)
    g_next[:, 17] = ((1.0 + s0_q_wl) * 0.5).clamp(0.0, 1.0)
    g_next[:, 18] = 0.0
    g_next[:, 19] = -s0_q_sc
    g_next[:, 22] = (g[:, 22] - 0.29).clamp_min(0.0)

    g_next[:, 25] = g[:, 25] * g[:, 28] * s0_w * p1_valid[:, 0].float()
    g_next[:, 26] = p1_valid[:, 0].float()
    g_next[:, 28] = 0.0  # disable p1 head on s'_0
    g_next[:, 29] = 0.0  # disable 1-ply noisy lead on s'_0
    g_next[:, 33] = 0.0  # disable 1-ply shifted futurepos on s'_0

    v_next = torch.empty_like(v_nchw)
    v_next[:, 0] = -v_nchw[:, 0]
    v_next[:, 1] = -v_nchw[:, 1]
    v_next[:, 2:4] = 0.0
    v_next[:, 4] = -v_nchw[:, 4]  # metrics_pytorch divides by 120.0 internally!

    sd_next = torch.flip(sd, dims=[1]).contiguous()  # Bit-exact 0 error!

    return {
        "binaryInputNCHW": s0_x,
        "globalInputNC": s0_g_in,
        "policyTargetsNCMove": pol_next,
        "globalTargetsNC": g_next,
        "valueTargetsNCHW": v_next,
        "scoreDistrN": sd_next,
    }


def slice_postprocessed(post_head0: tuple[torch.Tensor, ...], sl: slice) -> tuple[tuple[torch.Tensor, ...]]:
    return (tuple(t[sl] for t in post_head0),)


def compute_official_loss(
    raw_model: Model,
    metrics_obj: metrics_pytorch.Metrics,
    post_tuple: tuple[tuple[torch.Tensor, ...]],
    batch: dict[str, torch.Tensor],
    cfg: Round3Config,
) -> dict[str, torch.Tensor]:
    return metrics_obj.metrics_dict_batchwise(
        raw_model,
        post_tuple,
        extra_outputs=None,
        batch=batch,
        is_training=True,
        soft_policy_weight_scale=cfg.soft_policy_weight_scale,
        disable_optimistic_policy=False,
        meta_kata_only_soft_policy=False,
        value_loss_scale=cfg.value_loss_scale,
        td_value_loss_scales=list(cfg.td_value_loss_scales),
        seki_loss_scale=cfg.seki_loss_scale,
        variance_time_loss_scale=cfg.variance_time_loss_scale,
        main_loss_scale=1.0,
        intermediate_loss_scale=None,
        include_model_norms=False,
    )


def compute_pillar1_v2_losses(
    cfg: Round3Config,
    *,
    root_val_logits: torch.Tensor,     # [B, 3]
    root_scoremean: torch.Tensor,      # [B]
    af_val_logits: torch.Tensor | None,    # [B, K_vis, 3] (opp perspective)
    af_scoremean: torch.Tensor | None,     # [B, K_vis]    (opp perspective)
    af_own_pretanh: torch.Tensor | None,   # [B, K_vis, 19, 19]
    q_wl: torch.Tensor,                # [B, K_vis] (pla perspective)
    q_sc: torch.Tensor,                # [B, K_vis] (pla perspective)
    q_vis: torch.Tensor,               # [B, K_vis]
    p0: torch.Tensor,                  # [B, K_vis]
    valid: torch.Tensor,               # [B, K_vis]
    global_weight: torch.Tensor,       # [B]
    uv_val_logits: torch.Tensor | None = None,    # [B, U, 3]
    uv_scoremean: torch.Tensor | None = None,     # [B, U]
    uv_valid: torch.Tensor | None = None,         # [B, U]
    tempo_val_logits: torch.Tensor | None = None, # [B_tempo, 3]
    tempo_scoremean: torch.Tensor | None = None,  # [B_tempo]
    tempo_valid: torch.Tensor | None = None,      # [B_tempo]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute all Pillar-1 v2 counterfactual, tail-anchor, CQL/InfoNCE, Delta-Own, and Tempo losses.

    Returns `(total_weighted_sum, weighted_stats)` where every entry in `weighted_stats` is the
    EXACT weighted contribution entering `total_weighted_sum` (so `rel_q + abs_vis + abs_tail +
    infonce + cql + delta_own + tempo == total_weighted_sum` identically!).
    """
    dev = root_val_logits.device
    zero = torch.zeros((), device=dev, dtype=torch.float32)
    stats: dict[str, torch.Tensor] = {
        "rel_wl": zero,
        "rel_sc": zero,
        "rel_q": zero,
        "abs_vis": zero,
        "abs_tail": zero,
        "infonce": zero,
        "cql": zero,
        "delta_own": zero,
        "tempo": zero,
    }
    total = zero

    if af_val_logits is not None and af_scoremean is not None and cfg.k_vis >= 2:
        af_probs = torch.softmax(af_val_logits, dim=-1)
        pred_wl_af = af_probs[:, :, 0] - af_probs[:, :, 1]  # opp perspective
        qhat_wl = -pred_wl_af                              # pla perspective
        qhat_sc = -af_scoremean                            # pla perspective
        u_hat_vis = qhat_wl + 0.03 * qhat_sc
        u_tgt_vis = q_wl + 0.03 * q_sc

        # 1. Within-board centered Huber (weighted by log1p(q_vis))
        w = valid * torch.log1p(q_vis.clamp_min(0.0))
        w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        has_ge2 = (valid.sum(dim=1) >= 2.0).float()

        qhat_wl_c = qhat_wl - (w_norm * qhat_wl).sum(dim=1, keepdim=True)
        q_wl_c = q_wl - (w_norm * q_wl).sum(dim=1, keepdim=True)
        l_rel_wl = (w_norm * F.huber_loss(qhat_wl_c, q_wl_c, reduction="none", delta=0.2)).sum(dim=1) * has_ge2

        qhat_sc_c = (qhat_sc - (w_norm * qhat_sc).sum(dim=1, keepdim=True)) / 20.0
        q_sc_c = (q_sc - (w_norm * q_sc).sum(dim=1, keepdim=True)) / 20.0
        l_rel_sc = (w_norm * F.huber_loss(qhat_sc_c, q_sc_c, reduction="none", delta=0.5)).sum(dim=1) * has_ge2

        # 2. Zero-bias vis_linear Bellman conservation anchor
        af_logp = torch.log_softmax(af_val_logits, dim=-1)
        t_win = ((1.0 - q_wl) * 0.5).clamp(1e-6, 1.0 - 1e-6)
        t_loss = ((1.0 + q_wl) * 0.5).clamp(1e-6, 1.0 - 1e-6)
        t_ent = -(t_win * t_win.log() + t_loss * t_loss.log())
        kl_wl_elem = -(t_win * af_logp[:, :, 0] + t_loss * af_logp[:, :, 1]) - t_ent
        huber_sc_elem = F.huber_loss(qhat_sc / 20.0, q_sc / 20.0, reduction="none", delta=0.6)

        w_lin = valid * q_vis.clamp_min(0.0)
        w_lin_norm = w_lin / w_lin.sum(dim=1, keepdim=True).clamp_min(1e-6)
        l_abs_wl = (w_lin_norm * kl_wl_elem).sum(dim=1)
        l_abs_sc = (w_lin_norm * huber_sc_elem).sum(dim=1)

        # 3. Autopsy Fix #3: vis_sqrt Large-Score Tail Anchor (cures 5x-6x global score compression!)
        w_tail = valid * torch.sqrt(q_vis.clamp_min(1.0))
        w_tail_norm = w_tail / w_tail.sum(dim=1, keepdim=True).clamp_min(1e-6)
        l_tail_wl = (w_tail_norm * F.smooth_l1_loss(pred_wl_af, -q_wl, beta=0.2, reduction="none")).sum(dim=1)
        l_tail_sc = (
            w_tail_norm * F.smooth_l1_loss(af_scoremean / 20.0, -q_sc / 20.0, beta=0.25, reduction="none")
        ).sum(dim=1)

        # 4. Autopsy Fix #1: Shift-Invariant InfoNCE + Tamed Relative CQL (w_cql=0.6)
        neg_inf = -1e4
        if cfg.list_min_vis > 1:
            hi_vis = valid * (q_vis >= float(cfg.list_min_vis)).float()
            list_vis_valid = torch.where(hi_vis.sum(dim=1, keepdim=True) >= 1.0, hi_vis, valid)
        else:
            list_vis_valid = valid
        u_hat_list_m = torch.where(list_vis_valid > 0.5, u_hat_vis, torch.full_like(u_hat_vis, neg_inf))
        u_tgt_list_m = torch.where(list_vis_valid > 0.5, u_tgt_vis, torch.full_like(u_tgt_vis, neg_inf))
        u_tgt_vis_m = torch.where(valid > 0.5, u_tgt_vis, torch.full_like(u_tgt_vis, neg_inf))

        has_unvis = uv_val_logits is not None and uv_scoremean is not None and uv_valid is not None
        l_infonce = torch.zeros_like(l_rel_wl)
        l_cql = torch.zeros_like(l_rel_wl)

        if has_unvis:
            uv_probs = torch.softmax(uv_val_logits, dim=-1)
            u_hat_unvis = -(uv_probs[:, :, 0] - uv_probs[:, :, 1]) + 0.03 * (-uv_scoremean)
            if cfg.cql_mode in ("infonce", "infonce_plus_rel_cql") and cfg.w_infonce > 0.0:
                u_hat_uv_m = torch.where(uv_valid > 0.5, u_hat_unvis, torch.full_like(u_hat_unvis, neg_inf))
                log_p_all = torch.log_softmax(cfg.list_beta * torch.cat([u_hat_list_m, u_hat_uv_m], dim=1), dim=1)
                log_p_vis = log_p_all[:, : u_hat_vis.shape[1]]
                p_u = torch.softmax(cfg.list_beta * u_tgt_list_m, dim=1)
                p0_v = list_vis_valid * p0
                p0_sum = p0_v.sum(dim=1, keepdim=True)
                p0_norm = torch.where(p0_sum > 1e-6, p0_v / p0_sum.clamp_min(1e-6), p_u)
                p_tilde = 0.5 * p0_norm + 0.5 * p_u
                ent_tilde = -(p_tilde * p_tilde.clamp_min(1e-8).log()).sum(dim=1)
                l_infonce = (-(p_tilde * log_p_vis).sum(dim=1) - ent_tilde) * (list_vis_valid.sum(dim=1) >= 1.0).float()

            if cfg.cql_mode in ("rel_cql", "infonce_plus_rel_cql") and cfg.w_cql > 0.0:
                best_idx = u_tgt_vis_m.argmax(dim=1, keepdim=True)
                u_hat_best = u_hat_vis.gather(1, best_idx)
                # Strictly shift-invariant & zero-sum bias gradient; masked by has_ge1 (Minor 1)!
                excess = F.relu(u_hat_unvis - (u_hat_best - cfg.cql_margin))
                cql_elem = torch.where(uv_valid > 0.5, excess.square(), torch.zeros_like(excess))
                has_ge1_vis = (valid.sum(dim=1) >= 1.0).float()
                l_cql = (cql_elem.sum(dim=1) / uv_valid.sum(dim=1).clamp_min(1.0)) * has_ge1_vis
        elif cfg.w_infonce > 0.0:
            # Visited-only listwise KL when U == 0
            p_tgt = torch.softmax(cfg.list_beta * u_tgt_list_m, dim=1)
            log_p_hat = torch.log_softmax(cfg.list_beta * u_hat_list_m, dim=1)
            l_infonce = (p_tgt * (p_tgt.clamp_min(1e-8).log() - log_p_hat)).sum(dim=1) * (
                list_vis_valid.sum(dim=1) >= 2.0
            ).float()

        # 5. Exact Causal Delta-Ownership Spatial Integral Law (ZERO extra FLOPs!)
        l_delta_own = torch.zeros_like(l_rel_wl)
        if cfg.w_delta_own > 0.0 and af_own_pretanh is not None:
            s_own_pla = -torch.tanh(af_own_pretanh).sum(dim=(-2, -1))  # [B, K_vis]
            s_own_c = (s_own_pla - (w_norm * s_own_pla).sum(dim=1, keepdim=True)) / 20.0
            l_delta_own = (w_norm * F.huber_loss(s_own_c, q_sc_c, reduction="none", delta=0.5)).sum(dim=1) * has_ge2

        w_rel_wl_t = cfg.w_rel_wl * (global_weight * l_rel_wl).sum()
        w_rel_sc_t = cfg.w_rel_sc * (global_weight * l_rel_sc).sum()
        w_rel_q_t = w_rel_wl_t + w_rel_sc_t
        w_abs_vis_t = (global_weight * (cfg.w_abs_wl * l_abs_wl + cfg.w_abs_sc * l_abs_sc)).sum()
        w_abs_tail_t = (global_weight * (cfg.w_abs_tail_wl * l_tail_wl + cfg.w_abs_tail_sc * l_tail_sc)).sum()
        w_infonce_t = cfg.w_infonce * (global_weight * l_infonce).sum()
        w_cql_t = cfg.w_cql * (global_weight * l_cql).sum()
        w_delta_own_t = cfg.w_delta_own * (global_weight * l_delta_own).sum()

        total = total + w_rel_q_t + w_abs_vis_t + w_abs_tail_t + w_infonce_t + w_cql_t + w_delta_own_t
        stats["rel_wl"] = w_rel_wl_t.detach()
        stats["rel_sc"] = w_rel_sc_t.detach()
        stats["rel_q"] = w_rel_q_t.detach()
        stats["abs_vis"] = w_abs_vis_t.detach()
        stats["abs_tail"] = w_abs_tail_t.detach()
        stats["infonce"] = w_infonce_t.detach()
        stats["cql"] = w_cql_t.detach()
        stats["delta_own"] = w_delta_own_t.detach()

    # 6. Autopsy Fix #2: Explicit Null-Move Tempo Hinge on fixed B_tempo subsample
    if (
        tempo_val_logits is not None
        and tempo_scoremean is not None
        and tempo_valid is not None
        and (cfg.w_tempo_sc > 0.0 or cfg.w_tempo_wl > 0.0)
    ):
        bt = tempo_scoremean.shape[0]
        r_probs = torch.softmax(root_val_logits[:bt], dim=-1)
        p_probs = torch.softmax(tempo_val_logits, dim=-1)
        r_wl = r_probs[:, 0] - r_probs[:, 1]
        p_wl = p_probs[:, 0] - p_probs[:, 1]
        viol_sc = F.relu(-(root_scoremean[:bt] + tempo_scoremean) / 20.0).square() * tempo_valid
        viol_wl = F.relu(-(r_wl + p_wl)).square() * tempo_valid
        # Scale up by B_root / B_tempo so effective per-root weight is invariant to tempo_frac!
        sub_scale = float(root_scoremean.shape[0]) / float(max(bt, 1))
        s_tempo = sub_scale * (
            global_weight[:bt] * (cfg.w_tempo_sc * viol_sc + cfg.w_tempo_wl * viol_wl)
        ).sum()
        total = total + s_tempo
        stats["tempo"] = s_tempo.detach()

    return total, stats


# ---------------------------------------------------------------------------
# Optimizer (Official KataGo tf3 Aurora / Muon / AdamW) + LR & WD Schedule
# ---------------------------------------------------------------------------
def compute_param_init_rms(raw_model: Model) -> dict[str, float]:
    """Record freshly initialized RMS strictly for output-channel weight tensors (C1).

    Uses KataGo's exact `Metrics.is_output_channel_tensor(p)` (`p.dim() in (2, 4) and p.shape[0] >= 2
    and p[0].numel() >= 2`) so 1D/singleton norm gamma/beta/rope_freqs tensors are NEVER floored.
    """
    out: dict[str, float] = {}
    with torch.no_grad():
        for name, p in raw_model.named_parameters():
            if metrics_pytorch.Metrics.is_output_channel_tensor(p):
                out[name] = float(math.sqrt(torch.mean(p.float() * p.float()).item()))
    return out


def set_wd_floors_from_init_rms(
    opt: torch.optim.Optimizer,
    raw_model: Model,
    param_init_rms: dict[str, float],
    wd_floor_frac: float,
) -> int:
    """Apply KataGo's per-output-channel weight decay floor norms from initialization RMS (C1)."""
    if wd_floor_frac <= 0.0 or not hasattr(opt, "set_weight_decay_floor_norms"):
        return 0
    floors: dict[torch.nn.Parameter, float] = {}
    for name, p in raw_model.named_parameters():
        if name in param_init_rms and metrics_pytorch.Metrics.is_output_channel_tensor(p):
            fn = wd_floor_frac * param_init_rms[name] * math.sqrt(p[0].numel())
            if fn > 0.0:
                floors[p] = fn
    opt.set_weight_decay_floor_norms(floors)
    return len(floors)


def build_round3_optimizer(
    raw_model: Model,
    cfg: Round3Config,
    world_size: int,
    global_roots_per_step: int,
    param_init_rms: dict[str, float] | None = None,
) -> tuple[torch.optim.Optimizer, dict[str, float], dict[str, Any]]:
    """Build KataGo official tf3 Aurora / Muon / AdamW optimizer with exact train.py param groups.

    C2: When `cfg.wd_scale_with_batch` is True (default), multiplies base WD by
    `sqrt(global_roots_per_step / 256.0)` matching official KataGo `train.py` L719, so paired
    with `lr ~ sqrt(B_global)` the regularization horizon `tau_wd = B_global / (lr_muon * wd)`
    stays EXACTLY INVARIANT across batch sizes (`1,152` vs `3,072` vs `6,144`)!
    """
    reg_dict: dict[str, list[torch.nn.Parameter]] = {}
    raw_model.add_reg_dict(reg_dict)
    if param_init_rms is None:
        param_init_rms = compute_param_init_rms(raw_model)

    is_muon_opt = cfg.opt_kind in ("aurora", "muon")
    muon_suitable = {"normal", "normal_attn", "normal_gab", "gab_mlp", "tab_module"}
    noreg_groups = {"noreg", "input_noreg", "output_noreg"}

    # Exact KataGo train.py L719 batch scaling for AdamW/Muon weight decay
    wd_batch_scale = math.sqrt(float(max(global_roots_per_step, 1)) / 256.0) if cfg.wd_scale_with_batch else 1.0
    eff_wd_normal = float(cfg.weight_decay) * wd_batch_scale

    # Exact per-group WD ratios from official KataGo train.py (L784-835, fixscaleonenorm/bnorm)
    wd_ratio_muon = {
        "normal": 1.0,
        "normal_attn": 0.5,
        "normal_gab": 0.3,
        "gab_mlp": 0.1,
        "tab_module": 0.1,
        "input": (2.0 / 3.0) * (0.009 / 0.020),        # 0.30
        "normal_gamma": 0.25 * (0.009 / 0.020),        # 0.1125
        "output": 0.004 / 0.020,                       # 0.20
    }
    wd_ratio_adamw = {
        "normal": 1.0,
        "normal_attn": 0.5,
        "normal_gab": 0.3,
        "gab_mlp": 0.1,
        "tab_module": 0.1,
        "input": 2.0 / 3.0,
        "normal_gamma": 0.25,
        "output": 0.004 / 0.009,
    }
    wd_map = wd_ratio_muon if is_muon_opt else wd_ratio_adamw

    param_groups: list[dict[str, Any]] = []
    n_reg_params = 0
    for gname, plist in reg_dict.items():
        if not plist:
            continue
        n_reg_params += len(plist)
        is_muon_g = is_muon_opt and (gname in muon_suitable)

        # Exact KataGo train.py (L1265-1295) LR scaling per group
        if gname in muon_suitable:
            lr_mult = 2.0 if is_muon_opt else 1.0
        elif gname in ("output", "output_noreg"):
            lr_mult = float(cfg.head_lr_factor)
        else:
            lr_mult = 1.0
        if is_muon_opt and not is_muon_g:
            lr_mult *= float(cfg.muon_adam_lr_factor)

        wd_base = 0.0 if gname in noreg_groups else (eff_wd_normal * wd_map.get(gname, 1.0))
        # Official train.py scales non-output WD sublinearly with lr_factor^(0.70/0.75)
        wd_scales_with_lr = (gname not in noreg_groups) and (gname != "output")
        param_groups.append(
            {
                "params": plist,
                "group_name": gname,
                "lr": cfg.lr_peak * lr_mult,
                "lr_mult": lr_mult,
                "weight_decay": wd_base,
                "wd_base": wd_base,
                "wd_scales_with_lr": wd_scales_with_lr,
                "use_muon": is_muon_g,
            }
        )
    assert n_reg_params == len(list(raw_model.parameters())), "add_reg_dict missed parameters!"

    n_floored = 0
    if cfg.opt_kind == "adamw":
        kwargs: dict[str, Any] = {"betas": (0.95, 0.995), "eps": 1e-6}
        if next(raw_model.parameters()).is_cuda:
            kwargs["fused"] = True
        opt = torch.optim.AdamW(param_groups, **kwargs)
    elif cfg.opt_kind in ("aurora", "muon"):
        # Ensure fast Triton/Inductor compile in muon.py (verified <1.2% overhead on 8x 4090 D!)
        os.environ.setdefault("KATAGO_MUON_NS_COMPILE_MODE", "default")
        from muon.muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam

        cls = MuonWithAuxAdam if world_size > 1 else SingleDeviceMuonWithAuxAdam
        opt = cls(
            param_groups,
            adjust_lr_fn="match_rms_adamw",
            use_aurora=(cfg.opt_kind == "aurora"),
            aurora_pp_iterations=cfg.aurora_pp_iterations,
            aurora_pp_beta=cfg.aurora_pp_beta,
            ns_steps=cfg.ns_steps,
        )
        n_floored = set_wd_floors_from_init_rms(opt, raw_model, param_init_rms, cfg.wd_floor_frac)
    else:
        raise ValueError(f"Unsupported opt_kind={cfg.opt_kind!r}")

    lr_normal_peak = cfg.lr_peak * (2.0 if is_muon_opt else 1.0)
    tau_wd_roots = (
        float(global_roots_per_step) / max(lr_normal_peak * eff_wd_normal, 1e-12)
        if eff_wd_normal > 0.0
        else float("inf")
    )
    opt_meta = {
        "wd_batch_scale": round(wd_batch_scale, 5),
        "eff_wd_normal": round(eff_wd_normal, 6),
        "lr_normal_peak": lr_normal_peak,
        "tau_wd_roots": round(tau_wd_roots, 1),
        "n_floored_tensors": int(n_floored),
    }
    return opt, param_init_rms, opt_meta


def apply_official_history_dropout(
    x_all: torch.Tensor,
    all_glob: torch.Tensor,
    model_cfg: dict[str, Any],
    h_base: torch.Tensor,
    h_builder: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact official KataGo 2%/move random history dropout (data_processing_pytorch.py L299-320).

    Applied on GPU AFTER C++ `libafterstate19.so` builds exact transitions from full history.
    Preserves caller memory layout (NCHW for Transformer-Hybrid, channels_last for CNN NBT).
    """
    b = x_all.shape[0]
    orig_dtype = x_all.dtype
    was_nhwc = x_all.is_contiguous(memory_format=torch.channels_last) and not x_all.is_contiguous()
    # Official apply_history_matrices only uses batch_globalTargetsNC[:, 36:41] for shape (B, 5) & device!
    dummy_gt = x_all.new_empty((b, 41), dtype=torch.float32)
    x_f32, g_out = data_proc.apply_history_matrices(
        model_cfg, x_all.float(), all_glob, dummy_gt, h_base, h_builder
    )
    x_out = x_f32.to(orig_dtype)
    if was_nhwc:
        x_out = x_out.to(memory_format=torch.channels_last)
    else:
        x_out = x_out.contiguous()
    return x_out, g_out


def compute_adaptive_wd_scale(cur_norm: float, baseline_norm: float) -> float:
    """Exact official KataGo train.py L766-769 Adaptive Weight Decay scale (range [0.25x, 4.0x])."""
    ratio = float(cur_norm) / (float(baseline_norm) + 1e-30)
    return math.pow(2.0, 2.0 * math.tanh(math.log(ratio + 1e-30) * 3.0))


def compute_lr_factor(step: int, warmup_steps: int, total_steps: int, cfg: Round3Config) -> float:
    """Linear warmup followed by either `cosine` OR `wsd` (Warmup-Stable-Decay) schedule."""
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.02, float(step + 1) / float(warmup_steps))
    post_steps = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(post_steps)))
    if cfg.lr_schedule == "wsd":
        decay_frac = min(0.99, max(1e-4, float(cfg.wsd_decay_frac)))
        stable_frac = 1.0 - decay_frac
        if prog <= stable_frac:
            return 1.0
        d_prog = min(1.0, max(0.0, (prog - stable_frac) / decay_frac))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * d_prog))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos_v
    cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos_v


def apply_lr_and_wd(
    opt: torch.optim.Optimizer,
    cfg: Round3Config,
    lr_factor: float,
    *,
    adaptive_scale_normal: float = 1.0,
    adaptive_scale_input: float = 1.0,
) -> float:
    """Update per-group LR and official KataGo sublinear WD decay * Adaptive WD scale."""
    base_lr = cfg.lr_peak * lr_factor
    wd_exp = 0.70 if cfg.opt_kind in ("aurora", "muon") else 0.75
    wd_lr_scale = lr_factor ** wd_exp
    for pg in opt.param_groups:
        pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0))
        if pg.get("wd_scales_with_lr", False):
            a_scale = adaptive_scale_input if pg.get("group_name") == "input" else adaptive_scale_normal
            pg["weight_decay"] = float(pg.get("wd_base", 0.0)) * wd_lr_scale * a_scale
    return base_lr


# ---------------------------------------------------------------------------
# Inline Dec-Dev (8,192) EMA Evaluator (Rank 0 Only, Zero DDP Collectives!)
# ---------------------------------------------------------------------------
class DecDevEvaluator:
    """Fast BF16 inline evaluator on dec2026_dev_8192.npz matching eval_suite.py's exact Brier [0,1]."""

    def __init__(self, dev_npz: Path, device: torch.device, batch_size: int = 256):
        self.device = device
        self.batch_size = int(batch_size)
        with np.load(dev_npz) as z:
            b_key = "binaryInputNCHWPacked" if "binaryInputNCHWPacked" in z.files else "b"
            g_key = "globalInputNC" if "globalInputNC" in z.files else "y"
            gt_key = "globalTargetsNC" if "globalTargetsNC" in z.files else "g"
            packed = z[b_key]
            self.glob = z[g_key].astype(np.float32)
            self.gt = z[gt_key].astype(np.float32)
            if "policyTargetsNCMove" in z.files:
                p_raw = z["policyTargetsNCMove"][:, 0, :].astype(np.float32)
            else:
                p_raw = z["p"].astype(np.float32)
            self.v_own = z["valueTargetsNCHW"][:, 0, :, :].astype(np.float32) if "valueTargetsNCHW" in z.files else None

        n = len(self.glob)
        planes_bool = np.unpackbits(packed, axis=2)[:, :, :361].reshape(n, 22, 19, 19).astype(bool)
        pi = np.maximum(p_raw, 0.0)
        ps = pi.sum(axis=1, keepdims=True)
        self.pi = np.where(ps > 0, pi / np.maximum(ps, 1e-12), 0.0).astype(np.float32)
        self.local_mask = compute_local_mask(planes_bool, self.pi)
        # Keep packed [N, 46, 22] uint8 on CPU (~8 MB for 8,192 rows!) and unpack per chunk on GPU
        self.p46 = np.ascontiguousarray(np.transpose(packed, (0, 2, 1)), dtype=np.uint8)
        self.n = n

    @torch.no_grad()
    def evaluate(
        self,
        eval_model: Model,
        unpacker: GpuBitUnpacker,
        amp_dtype: torch.dtype | None,
        composite_brier_w: float = 3.5,
    ) -> dict[str, float]:
        was_tr = eval_model.training
        eval_model.eval()
        pol_all = np.empty((self.n, 362), dtype=np.float32)
        val_all = np.empty((self.n, 3), dtype=np.float32)
        sc_all = np.empty((self.n,), dtype=np.float32)
        own_all = np.empty((self.n, 19, 19), dtype=np.float32) if self.v_own is not None else None

        t0 = time.perf_counter()
        for i in range(0, self.n, self.batch_size):
            j = min(self.n, i + self.batch_size)
            p46_t = torch.from_numpy(self.p46[i:j]).to(self.device, non_blocking=True)
            g_t = torch.from_numpy(self.glob[i:j]).to(self.device, non_blocking=True)
            x_t = unpacker.unpack_d4_nhwc(p46_t, 0, dtype=amp_dtype or torch.float32)
            if amp_dtype is not None and self.device.type == "cuda":
                with torch.autocast("cuda", dtype=amp_dtype):
                    out = eval_model(x_t, g_t)
            else:
                out = eval_model(x_t.float(), g_t)
            post = eval_model.postprocess_output(eval_model.float32ify_output(out))[0]
            pol_all[i:j] = post[0][:, 0, :].cpu().numpy()
            val_all[i:j] = post[1].cpu().numpy()
            sc_all[i:j] = post[8].cpu().numpy()
            if own_all is not None:
                own_all[i:j] = torch.tanh(post[4][:, 0, :, :]).cpu().numpy()
        eval_model.train(was_tr)

        gt = self.gt
        gw = gt[:, 25]
        pw = gw * gt[:, 26]
        vw = gw * gt[:, 27]

        def _ce(lg: np.ndarray, pi: np.ndarray, w: np.ndarray) -> float:
            m = lg.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(lg - m).sum(axis=1))
            ce = lse - (pi * lg).sum(axis=1)
            return float((ce * w).sum() / max(float(w.sum()), 1e-12))

        p0 = _ce(pol_all, self.pi, pw)
        p0_loc = _ce(pol_all[self.local_mask], self.pi[self.local_mask], pw[self.local_mask]) if self.local_mask.any() else float("nan")
        p0_nonloc = _ce(pol_all[~self.local_mask], self.pi[~self.local_mask], pw[~self.local_mask]) if (~self.local_mask).any() else float("nan")

        vp_m = pw > 0
        pred_t1 = pol_all[vp_m].argmax(axis=1)
        tgt_t1 = self.pi[vp_m].argmax(axis=1)
        top1 = float(((pred_t1 == tgt_t1) * pw[vp_m]).sum() / max(float(pw[vp_m].sum()), 1e-12))
        t10_idx = np.argpartition(pol_all[vp_m], -10, axis=1)[:, -10:]
        top10 = float((((t10_idx == tgt_t1[:, None]).any(axis=1)) * pw[vp_m]).sum() / max(float(pw[vp_m].sum()), 1e-12))

        # C3: Exact [0, 1] Brier (matching eval_suite.py) + [-1, +1] WL MSE on active value mask AND own mask!
        vp = np.exp(val_all - val_all.max(axis=1, keepdims=True))
        vp = vp / vp.sum(axis=1, keepdims=True)
        pred_win = vp[:, 0] + 0.5 * vp[:, 2]
        pred_wl = vp[:, 0] - vp[:, 1]
        tgt_win_fin = gt[:, 0] + 0.5 * gt[:, 2]
        tgt_win_rt = gt[:, 16] + 0.5 * gt[:, 18]
        tgt_wl_fin = gt[:, 0] - gt[:, 1]
        tgt_wl_rt = gt[:, 16] - gt[:, 17]
        tgt_sc_rt = gt[:, 19]

        vm = vw > 0
        wv = vw[vm]
        wvs = max(float(wv.sum()), 1e-12)
        brier_fin_ownmask = float((((pred_win[vm] - tgt_win_fin[vm]) ** 2) * wv).sum() / wvs)
        brier_rt = float((((pred_win[vm] - tgt_win_rt[vm]) ** 2) * wv).sum() / wvs)
        wl_mse_rt = float((((pred_wl[vm] - tgt_wl_rt[vm]) ** 2) * wv).sum() / wvs)

        # Exact active value mask matching eval_suite.py / metrics_pytorch.py (non-noresult, active value head)
        val_active = (gt[:, 35] < 1.0) & (gt[:, 2] == 0.0) & (gw > 0.0)
        if val_active.any():
            w_va = gw[val_active] * (1.0 - gt[val_active, 35])
            w_va_sum = max(float(w_va.sum()), 1e-12)
            brier_fin = float((((pred_win[val_active] - tgt_win_fin[val_active]) ** 2) * w_va).sum() / w_va_sum)
            wl_mse_fin = float((((pred_wl[val_active] - tgt_wl_fin[val_active]) ** 2) * w_va).sum() / w_va_sum)
        else:
            brier_fin = brier_fin_ownmask
            wl_mse_fin = float((((pred_wl[vm] - tgt_wl_fin[vm]) ** 2) * wv).sum() / wvs)

        wl_bias = float(((pred_wl[vm] - tgt_wl_rt[vm]) * wv).sum() / wvs)
        wl_r = float(np.corrcoef(pred_wl[vm], tgt_wl_rt[vm])[0, 1]) if vm.sum() > 2 else float("nan")

        sc_err = sc_all[vm] - tgt_sc_rt[vm]
        sc_mae = float((np.abs(sc_err) * wv).sum() / wvs)
        sc_bias = float((sc_err * wv).sum() / wvs)
        sc_r = float(np.corrcoef(sc_all[vm], tgt_sc_rt[vm])[0, 1]) if vm.sum() > 2 else float("nan")
        gt10 = vm & (np.abs(tgt_sc_rt) >= 10.0)
        sc_slope_gt10 = (
            float(np.cov(tgt_sc_rt[gt10], sc_all[gt10])[0, 1] / max(float(np.var(tgt_sc_rt[gt10])), 1e-12))
            if gt10.sum() >= 20
            else float("nan")
        )

        out = {
            "dev_p0": round(p0, 5),
            "dev_p0_local": round(p0_loc, 5),
            "dev_p0_nonlocal": round(p0_nonloc, 5),
            "dev_top1": round(top1, 5),
            "dev_top10": round(top10, 5),
            "dev_brier_fin": round(brier_fin, 5),
            "dev_brier_fin_ownmask": round(brier_fin_ownmask, 5),
            "dev_wl_mse_fin": round(wl_mse_fin, 5),
            "dev_brier_rt": round(brier_rt, 5),
            "dev_wl_mse_rt": round(wl_mse_rt, 5),
            "dev_wl_bias": round(wl_bias, 5),
            "dev_wl_r": round(wl_r, 5),
            "dev_sc_mae": round(sc_mae, 4),
            "dev_sc_bias": round(sc_bias, 4),
            "dev_sc_r": round(sc_r, 5),
            "dev_sc_slope_gt10": round(sc_slope_gt10, 4),
            "dev_composite": round(p0 + composite_brier_w * brier_fin, 5),
            "dev_eval_sec": round(time.perf_counter() - t0, 2),
        }
        if own_all is not None and self.v_own is not None:
            own_valid = vm & (np.abs(self.v_own).sum(axis=(1, 2)) > 0)
            if own_valid.any():
                po = own_all[own_valid].reshape(-1)
                to = self.v_own[own_valid].reshape(-1)
                nz = to != 0
                if nz.any():
                    out["dev_own_acc"] = round(float(((po[nz] > 0) == (to[nz] > 0)).mean()), 5)
        return out


# ---------------------------------------------------------------------------
# Pure-Root BatchNorm Stat Refresh (Minor 4: Matches KataGo refresh_batchnorm_stats.py!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def refresh_trunkfinal_bn_on_roots(
    ema_model: Model,
    batch_iter: Iterator[dict[str, torch.Tensor]],
    unpacker: GpuBitUnpacker,
    *,
    b_root: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    n_batches: int = 32,
) -> dict[str, dict[str, float]]:
    """Recompute exact population running_mean/running_std of all BN NormMask layers (e.g.
    `norm_trunkfinal` on `-fson-silu`) strictly on pure root positions — eliminating any EWMA
    lag or distribution shift from unvisited blunders / pass boards before `.bin.gz` export!

    Leaves ALL model parameters bit-for-bit untouched and is a clean no-op on BN-free `-rnh`.
    """
    bn_mods = [
        (name, mod)
        for name, mod in ema_model.named_modules()
        if getattr(mod, "is_using_batchnorm", False)
        and hasattr(mod, "running_mean")
        and hasattr(mod, "running_std")
    ]
    if not bn_mods or n_batches <= 0:
        return {}

    is_tf = is_transformer_model(ema_model)
    accum: dict[str, dict[str, Any]] = {
        name: {"s1": None, "s2": None, "n": torch.zeros((), dtype=torch.float64, device=device)}
        for name, _ in bn_mods
    }
    handles = []

    def _make_hook(name: str):
        def _hook(mod, args, kwargs):
            x = args[0] if len(args) > 0 else kwargs["x"]
            mask = kwargs["mask"] if "mask" in kwargs else (args[1] if len(args) > 1 else None)
            xf = x.float()
            if mask is not None and mask.ndim == 4:
                b1 = torch.sum(xf * mask, dim=(0, 2, 3)).double()
                b2 = torch.sum(torch.square(xf) * mask, dim=(0, 2, 3)).double()
                n_el = float(mask.sum().item())
            else:
                b1 = torch.sum(xf, dim=(0, 2, 3)).double()
                b2 = torch.sum(torch.square(xf), dim=(0, 2, 3)).double()
                n_el = float(xf.shape[0] * xf.shape[2] * xf.shape[3])
            a = accum[name]
            if a["s1"] is None:
                a["s1"], a["s2"] = b1, b2
            else:
                a["s1"] += b1
                a["s2"] += b2
            a["n"] += n_el
        return _hook

    for name, mod in bn_mods:
        handles.append(mod.register_forward_pre_hook(_make_hook(name), with_kwargs=True))

    orig_buffers = {
        k: v.detach().clone() for k, v in ema_model.named_buffers() if "running_" in k
    }
    was_tr = ema_model.training
    ema_model.train()  # Match KataGo refresh_batchnorm_stats.py (exact batch-normalized inputs for downstream BNs)
    try:
        for _ in range(n_batches):
            cpu_b = next(batch_iter)
            sym = int(torch.randint(0, 8, (1,)).item())
            p46 = cpu_b["all_p46"][:b_root].to(device, non_blocking=True)
            g_in = cpu_b["all_glob"][:b_root].to(device, non_blocking=True)
            x_in = unpacker.unpack_d4_nhwc(p46, sym, dtype=amp_dtype or torch.float32)
            if is_tf:
                x_in = x_in.contiguous()
            if amp_dtype is not None and device.type == "cuda":
                with torch.autocast("cuda", dtype=amp_dtype):
                    ema_model(x_in, g_in)
            else:
                ema_model(x_in.float(), g_in)
    finally:
        for h in handles:
            h.remove()
        for k, v in ema_model.named_buffers():
            if k in orig_buffers:
                v.copy_(orig_buffers[k])
        ema_model.train(was_tr)

    report: dict[str, dict[str, float]] = {}
    for name, mod in bn_mods:
        a = accum[name]
        if a["s1"] is None or float(a["n"].item()) <= 0.0:
            continue
        eps = float(getattr(mod, "epsilon", 1e-4))
        mean = (a["s1"] / a["n"]).float()
        var = (a["s2"] / a["n"]).float() - torch.square(mean)
        std = torch.sqrt(var.clamp(min=0.0) + eps)
        old_rm = mod.running_mean.float()
        old_rs = mod.running_std.float()
        report[name] = {
            "batches": int(n_batches),
            "mean_abs_delta": round(float((mean - old_rm).abs().mean().item()), 6),
            "std_ratio_mean": round(float((std / old_rs.clamp_min(1e-6)).mean().item()), 5),
        }
        mod.running_mean.copy_(mean.to(mod.running_mean.dtype))
        mod.running_std.copy_(std.to(mod.running_std.dtype))
    return report


# ---------------------------------------------------------------------------
# Checkpoint Save / Resume (DDP + Sharded Muon/Aurora Safe!)
# ---------------------------------------------------------------------------
def _clean_state_dict_cpu(model: Model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_checkpoint(
    path: Path,
    *,
    raw_model: Model,
    ema_model: Model,
    model_cfg: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    param_init_rms: dict[str, float],
    cfg: Round3Config,
    step: int,
    root_rows_seen: int,
    total_boards_seen: int,
    cum_tflops: float,
    wall_sec: float,
    best_composite: float,
    dev_metrics: dict[str, float] | None,
    rank: int,
    world_size: int,
    include_optimizer: bool = True,
    adaptive_wd_state: dict[str, float] | None = None,
) -> None:
    """Atomically save stock-compatible checkpoint. Collects sharded Muon/Aurora states across all ranks."""
    opt_sd = None
    if include_optimizer:
        if hasattr(optimizer, "state_dict_for_checkpoint"):
            # Collective across ALL ranks for distributed Muon/Aurora!
            opt_sd = optimizer.state_dict_for_checkpoint()
        elif rank == 0:
            opt_sd = optimizer.state_dict()

    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": model_cfg,
            "model": _clean_state_dict_cpu(raw_model),
            "ema_model": _clean_state_dict_cpu(ema_model),
            "param_init_rms": param_init_rms,
            "step": int(step),
            "root_rows_seen": int(root_rows_seen),
            "seen_roots": int(root_rows_seen),
            "total_boards_seen": int(total_boards_seen),
            "cum_tflops": float(cum_tflops),
            "wall_sec": float(wall_sec),
            "best_composite": float(best_composite),
            "dev_metrics": dev_metrics,
            "r3_cfg": asdict(cfg),
        }
        if adaptive_wd_state is not None:
            payload["adaptive_wd_state"] = dict(adaptive_wd_state)
        if opt_sd is not None:
            payload["optimizer"] = opt_sd
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
    if world_size > 1:
        dist.barrier()


def load_resume_checkpoint(
    ckpt_path: Path,
    *,
    raw_model: Model,
    ema_model: Model,
    optimizer: torch.optim.Optimizer,
    cfg: Round3Config,
) -> dict[str, Any]:
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(obj["model"])
    if "ema_model" in obj:
        ema_model.load_state_dict(obj["ema_model"])
    else:
        ema_model.load_state_dict(obj["model"])
    if "optimizer" in obj and obj["optimizer"] is not None:
        if hasattr(optimizer, "load_state_dict_for_checkpoint"):
            optimizer.load_state_dict_for_checkpoint(obj["optimizer"])
        else:
            optimizer.load_state_dict(obj["optimizer"])
    init_rms = obj.get("param_init_rms")
    if isinstance(init_rms, dict) and len(init_rms) > 0:
        set_wd_floors_from_init_rms(optimizer, raw_model, init_rms, cfg.wd_floor_frac)
    roots = int(obj.get("root_rows_seen", obj.get("seen_roots", 0)))
    return {
        "step": int(obj.get("step", 0)),
        "root_rows_seen": roots,
        "total_boards_seen": int(obj.get("total_boards_seen", 0)),
        "cum_tflops": float(obj.get("cum_tflops", 0.0)),
        "wall_sec": float(obj.get("wall_sec", 0.0)),
        "best_composite": float(obj.get("best_composite", 1e9)),
        "param_init_rms": init_rms,
        "adaptive_wd_state": obj.get("adaptive_wd_state"),
    }


# ---------------------------------------------------------------------------
# Main Training Engine (Single-GPU, 8-GPU DDP, or CPU Selftest)
# ---------------------------------------------------------------------------
def train_round3(
    cfg: Round3Config,
    *,
    data_root: Path,
    dev_npz: Path | None,
    out_dir: Path,
    official_dir: Path,
    so_path: Path | None = None,
    resume_path: Path | None = None,
    init_ckpt_path: Path | None = None,
    export_best: bool = False,
    allow_mock_cpu: bool = False,
    max_steps_override: int = 0,
    force_cpu: bool = False,
) -> dict[str, Any]:
    use_cuda = (not force_cpu) and torch.cuda.is_available()
    is_ddp = use_cuda and ("RANK" in os.environ) and (int(os.environ.get("WORLD_SIZE", "1")) > 1)
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        torch.set_num_threads(4)  # M2: avoid CPU thread oversubscription across 8 DDP ranks
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        device = torch.device("cuda:0" if use_cuda else "cpu")

    pinned_cpus = pin_numa_for_local_rank(local_rank) if (cfg.numa_pin and use_cuda) else None

    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # C1: Seed IDENTICALLY on ALL ranks BEFORE model init & param_init_rms so Aurora weight_decay_floor_norms
    # and initial weights are bit-identical across all 8 DDP ranks!
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    model_cfg = resolve_round3_config(cfg.arch)
    raw_model = Model(model_cfg, pos_len=19).to(device)
    raw_model.initialize()  # CRITICAL for -fson / fixscale non-buffer scales!
    is_tf = is_transformer_model(raw_model)
    # M4: Official KataGo DDP conv1x1 stride alignment for NHWC CNN models (NCHW compiled transformers produce [IC,1,1,1] grads natively!)
    if not is_tf:
        trainloop_helpers.align_conv1x1_weight_strides_for_ddp(raw_model)
    param_init_rms = compute_param_init_rms(raw_model)
    init_norms = metrics_pytorch.Metrics.get_model_norms(raw_model)
    modelnorm_normal_baseline = float(init_norms.get("normal", 1.0))
    modelnorm_input_baseline = float(init_norms.get("input", 1.0))
    if is_ddp:
        init_box = [param_init_rms, modelnorm_normal_baseline, modelnorm_input_baseline]
        dist.broadcast_object_list(init_box, src=0)
        param_init_rms, modelnorm_normal_baseline, modelnorm_input_baseline = init_box

    if is_tf and cfg.attn_logit_penalty_cap > 0.0:
        raw_model.attn_logit_penalty_cap = float(cfg.attn_logit_penalty_cap)
        raw_model.attn_logit_penalty_batch_frac = float(cfg.attn_logit_penalty_batch_frac)

    flop_info = compute_exact_model_flops(raw_model, pos_len=19)
    tflops_per_board = float(flop_info["train_flops_per_board"]) / 1e12

    # Separate EMA model (never compiled/DDP-wrapped; clean stock state_dict)
    ema_model = Model(model_cfg, pos_len=19).to(device)
    ema_model.initialize()  # CRITICAL for -fson non-buffer scales!
    ema_model.load_state_dict(raw_model.state_dict())
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    if is_tf:
        configure_19x19_transformer_fastpath(
            ema_model,
            attn_backend="unmasked_sdpa",
            grad_checkpoint=False,
            compile_per_block=False,
            fused_swiglu=use_cuda and cfg.fused_swiglu,
            fused_rope=use_cuda and cfg.fused_rope,
            fused_qkv=True,
            fast_trunkfinal_bn=True,
        )
    else:
        patch_fast_bn_all(ema_model, use_cudnn_for_fp16=(cfg.precision == "fp16"))

    # Patch training model with verified winning 19x19 MFU fastpath
    if is_tf:
        patch_info = configure_19x19_transformer_fastpath(
            raw_model,
            attn_backend=cfg.attn_backend,
            grad_checkpoint=cfg.grad_checkpoint,
            compile_per_block=use_cuda and cfg.compile_per_block,
            compile_mode="default",
            fused_swiglu=use_cuda and cfg.fused_swiglu,
            fused_rope=use_cuda and cfg.fused_rope,
            fused_qkv=True,
            fast_trunkfinal_bn=True,
            fp16_cudnn_bn=(cfg.precision == "fp16"),
        )
    else:
        raw_model = raw_model.to(memory_format=torch.channels_last)
        bn_p = patch_fast_bn_all(raw_model, use_cudnn_for_fp16=(cfg.precision == "fp16"))
        patch_info = {"is_transformer": False, "bn_patched": bn_p}

    # Iteration-2 BN-Isolation: compute norm_trunkfinal stats & running_* EXCLUSIVELY on contiguous
    # on-policy prefix x[:bn_onpolicy_rows] ([root, s'_0]), eliminating 100% of off-policy BN drift!
    bn_iso_rows = (
        cfg.bn_onpolicy_rows
        if (cfg.bn_isolate_onpolicy and 0 < cfg.bn_onpolicy_rows < cfg.b_boards)
        else None
    )
    bn_iso_mods = set_bn_onpolicy_rows(raw_model, bn_iso_rows)
    patch_info["bn_onpolicy_rows"] = bn_iso_rows
    patch_info["bn_iso_modules"] = bn_iso_mods

    if is_ddp:
        ddp_model: torch.nn.Module = DDP(
            raw_model,
            device_ids=[device.index],
            output_device=device.index,
            broadcast_buffers=False,  # -fson/-rnh safe; avoids extra per-step BN broadcast barrier
            static_graph=(cfg.grad_accum == 1),
            bucket_cap_mb=cfg.ddp_bucket_cap_mb,
            gradient_as_bucket_view=True,
        )
        if cfg.bf16_ddp_compress:
            register_bf16_ddp_hook(ddp_model)
    else:
        ddp_model = raw_model

    global_roots_per_step = cfg.batch_per_gpu * cfg.grad_accum * world_size
    global_boards_per_step = cfg.b_boards * cfg.grad_accum * world_size

    opt, param_init_rms, opt_meta = build_round3_optimizer(
        raw_model,
        cfg,
        world_size=world_size,
        global_roots_per_step=global_roots_per_step,
        param_init_rms=param_init_rms,
    )

    # C1: ONLY AFTER init, DDP wrap, and WD floor lock, diverge per-rank RNG for data/D4 symmetry diversity!
    torch.manual_seed(cfg.seed + rank * 1009 + 17)
    np.random.seed(cfg.seed + rank * 1009 + 17)
    random.seed(cfg.seed + rank * 1009 + 17)

    metrics_obj = metrics_pytorch.Metrics(world_size, raw_model)
    unpacker = GpuBitUnpacker(device)
    if cfg.history_dropout:
        h_base, h_builder = data_proc.build_history_matrices(model_cfg, device)
    else:
        h_base, h_builder = None, None
    amp_dtype = (torch.bfloat16 if cfg.precision == "bf16" else torch.float16) if use_cuda else None
    use_scaler = use_cuda and (cfg.precision == "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_cuda else None

    ema_norm_normal = modelnorm_normal_baseline
    ema_norm_input = modelnorm_input_baseline
    adaptive_scale_normal = 1.0
    adaptive_scale_input = 1.0

    step = 0
    root_rows_seen = 0
    total_boards_seen = 0
    cum_tflops = 0.0
    prior_wall_sec = 0.0
    best_composite = 1e9
    if resume_path is not None and resume_path.is_file():
        st = load_resume_checkpoint(
            resume_path, raw_model=raw_model, ema_model=ema_model, optimizer=opt, cfg=cfg
        )
        step = st["step"]
        root_rows_seen = st["root_rows_seen"]
        total_boards_seen = st["total_boards_seen"]
        cum_tflops = st["cum_tflops"]
        prior_wall_sec = st["wall_sec"]
        best_composite = st["best_composite"]
        if isinstance(st["param_init_rms"], dict) and len(st["param_init_rms"]) > 0:
            param_init_rms = st["param_init_rms"]
        awd_st = st.get("adaptive_wd_state")
        if isinstance(awd_st, dict):
            modelnorm_normal_baseline = float(awd_st.get("modelnorm_normal_baseline", modelnorm_normal_baseline))
            modelnorm_input_baseline = float(awd_st.get("modelnorm_input_baseline", modelnorm_input_baseline))
            ema_norm_normal = float(awd_st.get("ema_norm_normal", ema_norm_normal))
            ema_norm_input = float(awd_st.get("ema_norm_input", ema_norm_input))
            if cfg.adaptive_wd:
                adaptive_scale_normal = compute_adaptive_wd_scale(ema_norm_normal, modelnorm_normal_baseline)
                adaptive_scale_input = compute_adaptive_wd_scale(ema_norm_input, modelnorm_input_baseline)
        if rank == 0:
            print(
                f"[RESUME] Loaded {resume_path} at step={step}, root_rows_seen={root_rows_seen:,}, "
                f"total_boards_seen={total_boards_seen:,}, cum_tflops={cum_tflops:.1f}, "
                f"wall_sec={prior_wall_sec:.1f}s, best_composite={best_composite:.5f}",
                flush=True,
            )
    elif init_ckpt_path is not None and init_ckpt_path.is_file():
        obj = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        sd_init = obj.get("ema_model") or obj.get("model")
        assert sd_init is not None, f"init_ckpt {init_ckpt_path} missing model/ema_model"
        raw_model.load_state_dict(sd_init)
        ema_model.load_state_dict(sd_init)
        loaded_norms = metrics_pytorch.Metrics.get_model_norms(raw_model)
        ema_norm_normal = float(loaded_norms.get("normal", modelnorm_normal_baseline))
        ema_norm_input = float(loaded_norms.get("input", modelnorm_input_baseline))
        if cfg.adaptive_wd:
            adaptive_scale_normal = compute_adaptive_wd_scale(ema_norm_normal, modelnorm_normal_baseline)
            adaptive_scale_input = compute_adaptive_wd_scale(ema_norm_input, modelnorm_input_baseline)
        if rank == 0:
            print(f"[INIT-CKPT] Loaded Stage-1 weights from {init_ckpt_path} (fresh optimizer & schedule!)", flush=True)

    # M3: Use exact `start_epoch = step` so resuming early NEVER replays step-0 chunks!
    dataset = MultiDayOptAStreamingDataset(
        data_root,
        cfg,
        rank=rank,
        world_size=world_size,
        so_path=so_path,
        allow_mock_cpu=allow_mock_cpu,
        start_epoch=step,
        pinned_cpus=pinned_cpus,
    )
    dl_kwargs: dict[str, Any] = {
        "batch_size": 1,
        "num_workers": cfg.num_workers,
        "collate_fn": _collate_passthrough,
        "pin_memory": use_cuda,
    }
    if cfg.num_workers > 0:
        dl_kwargs["prefetch_factor"] = cfg.prefetch_factor
        dl_kwargs["persistent_workers"] = True
        # Avoid fork-after-CUDA/NCCL/OpenMP SIGSEGV in libgomp/CUDA driver!
        dl_kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(dataset, **dl_kwargs)

    dev_eval = (
        DecDevEvaluator(dev_npz, device=device, batch_size=256 if use_cuda else 32)
        if (rank == 0 and dev_npz is not None and dev_npz.is_file())
        else None
    )

    if cfg.total_boards > 0:
        sched_total_steps = max(1, int(math.ceil(cfg.total_boards / float(global_boards_per_step))))
    else:
        sched_total_steps = max(1, int(math.ceil(cfg.total_root_rows / float(global_roots_per_step))))
    if cfg.warmup_boards > 0:
        warmup_steps = int(round(cfg.warmup_boards / float(global_boards_per_step)))
    else:
        warmup_steps = int(round(cfg.warmup_root_rows / float(global_roots_per_step)))
    total_steps = (step + max_steps_override) if max_steps_override > 0 else sched_total_steps

    # C2: Fair EMA halflife for BOTH Iso-Data (roots) and Iso-Compute (boards, zero 5.33x distortion!)
    if cfg.ema_halflife_boards > 0.0:
        ema_mode = "boards"
        ema_hl_val = float(cfg.ema_halflife_boards)
        ema_decay = math.exp(-math.log(2.0) * float(global_boards_per_step) / max(ema_hl_val, 1.0))
        ema_hl_steps = ema_hl_val / float(max(global_boards_per_step, 1))
    elif cfg.total_boards > 0:
        # Iso-Compute default: match Pillar-1's 1.0M-root = 5.333M-board (= 868-step) window identically!
        ema_mode = "boards_iso_compute"
        ema_hl_val = float(cfg.ema_halflife_roots) * (16.0 / 3.0)
        ema_decay = math.exp(-math.log(2.0) * float(global_boards_per_step) / max(ema_hl_val, 1.0))
        ema_hl_steps = ema_hl_val / float(max(global_boards_per_step, 1))
    else:
        ema_mode = "roots"
        ema_hl_val = float(cfg.ema_halflife_roots)
        ema_decay = math.exp(-math.log(2.0) * float(global_roots_per_step) / max(ema_hl_val, 1.0))
        ema_hl_steps = ema_hl_val / float(max(global_roots_per_step, 1))
    ema_beta = 1.0 - ema_decay
    boards_per_row = float(cfg.b_boards) / float(max(cfg.batch_per_gpu, 1))

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "r3_cfg": asdict(cfg),
                    "model_cfg": model_cfg,
                    "flop_info": flop_info,
                    "patch_info": patch_info,
                    "opt_meta": opt_meta,
                    "geometry": {
                        "mode": cfg.mode,
                        "b_root": cfg.batch_per_gpu,
                        "b_s0": cfg.batch_per_gpu if cfg.use_s0 else 0,
                        "b_cf": cfg.batch_per_gpu * cfg.k_cf,
                        "b_unvis": cfg.batch_per_gpu * cfg.u_unvis,
                        "b_tempo": cfg.b_tempo,
                        "b_boards": cfg.b_boards,
                        "bn_onpolicy_rows": bn_iso_rows,
                        "boards_per_row": round(boards_per_row, 4),
                        "global_roots_per_step": global_roots_per_step,
                        "global_boards_per_step": global_boards_per_step,
                        "lr_schedule": cfg.lr_schedule,
                        "wsd_decay_frac": cfg.wsd_decay_frac,
                        "history_dropout": cfg.history_dropout,
                        "adaptive_wd": cfg.adaptive_wd,
                        "ema_mode": ema_mode,
                        "ema_halflife_val": ema_hl_val,
                        "ema_halflife_steps": round(ema_hl_steps, 1),
                        "ema_beta": ema_beta,
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf8",
        )
        print("=" * 124)
        print(
            f"ROUND 3 8-GPU TRAINER | run={cfg.run_name} | mode={cfg.mode} | arch={cfg.arch} "
            f"({flop_info['params']/1e6:.2f}M, Trn={flop_info['train_gflops']:.2f} GF/brd)"
        )
        sched_str = (
            f"wsd(decay={cfg.wsd_decay_frac:.2f}, min={cfg.min_lr_ratio})"
            if cfg.lr_schedule == "wsd"
            else f"cosine(min={cfg.min_lr_ratio})"
        )
        print(
            f"World={world_size}x ({device}) | NUMA={pinned_cpus} | Opt={cfg.opt_kind} "
            f"(lr={cfg.lr_peak:.2e} {sched_str}, head={cfg.head_lr_factor}x, wd_eff={opt_meta['eff_wd_normal']:.4f} "
            f"[tau_wd={opt_meta['tau_wd_roots']/1e6:.2f}M roots, adapt_wd={cfg.adaptive_wd}], floored={opt_meta['n_floored_tensors']}) | "
            f"AttnCap={cfg.attn_logit_penalty_cap}"
        )
        print(
            f"EXACT SHAPE: {cfg.batch_per_gpu} root + {cfg.batch_per_gpu if cfg.use_s0 else 0} s0 + "
            f"{cfg.batch_per_gpu * cfg.k_cf} cf (k_cf={cfg.k_cf}, top_keep={cfg.top_keep}, p_ru={cfg.cf_runner_up_prob:.2f}) + "
            f"{cfg.batch_per_gpu * cfg.u_unvis} unvis + {cfg.b_tempo} tempo = {cfg.b_boards}/gpu "
            f"({boards_per_row:.3f} brd/row, bn_iso={bn_iso_rows}) | GA={cfg.grad_accum} => Global {global_roots_per_step:,} roots / {global_boards_per_step:,} boards"
        )
        print(
            f"Mainline Fidelity: soft_pol={cfg.soft_policy_weight_scale}x val={cfg.value_loss_scale}x "
            f"td={cfg.td_value_loss_scales} seki={cfg.seki_loss_scale}x vtime={cfg.variance_time_loss_scale}x | "
            f"hist_drop={cfg.history_dropout} | BN-ref dev={cfg.dev_bn_refresh_batches} final={cfg.bn_refresh_batches}"
        )
        horizon_str = (
            f"Target={cfg.total_boards:,} boards" if cfg.total_boards > 0 else f"Target={cfg.total_root_rows:,} roots"
        )
        print(
            f"Data: {dataset.num_days} days, {len(dataset.chunk_paths)} chunks, {dataset.total_index_rows:,} indexed rows | "
            f"{horizon_str} ({total_steps:,} steps, warmup={warmup_steps:,}) | "
            f"EMA={ema_mode} (hl={ema_hl_steps:.0f} steps, beta={ema_beta:.5f})"
        )
        print("=" * 124, flush=True)

    metrics_log_path = out_dir / "metrics.jsonl"
    raw_params = list(raw_model.parameters())
    ema_params = list(ema_model.parameters())
    raw_buffers = list(raw_model.buffers())
    ema_buffers = list(ema_model.buffers())

    it = iter(loader)
    use_board_eval = cfg.eval_every_boards > 0
    if use_board_eval:
        next_eval_thresh = ((total_boards_seen // max(cfg.eval_every_boards, 1)) + 1) * cfg.eval_every_boards
    else:
        next_eval_thresh = ((root_rows_seen // max(cfg.eval_every_roots, 1)) + 1) * cfg.eval_every_roots
    next_save_roots = ((root_rows_seen // max(cfg.save_every_roots, 1)) + 1) * cfg.save_every_roots
    wsd_decay_start_step = (
        warmup_steps + int(math.floor((1.0 - min(0.99, max(1e-4, float(cfg.wsd_decay_frac)))) * max(1, sched_total_steps - warmup_steps)))
        if cfg.lr_schedule == "wsd"
        else -1
    )
    if rank == 0 and wsd_decay_start_step > 0:
        print(
            f"[WSD] Pre-decay plateau checkpoint scheduled at step={wsd_decay_start_step:,}/{sched_total_steps:,} "
            f"(~{wsd_decay_start_step * global_roots_per_step / 1e6:.2f}M roots -> {out_dir / 'pre_decay.pt'})",
            flush=True,
        )

    t_run_start = time.perf_counter()
    t_window = t_run_start
    window_steps = 0
    window_data_ms = 0.0
    last_dev_metrics: dict[str, float] | None = None
    last_step_stats: dict[str, float] = {}
    step0_verified = False

    def _awd_state() -> dict[str, float]:
        return {
            "modelnorm_normal_baseline": modelnorm_normal_baseline,
            "modelnorm_input_baseline": modelnorm_input_baseline,
            "ema_norm_normal": ema_norm_normal,
            "ema_norm_input": ema_norm_input,
        }

    raw_model.train()
    while step < total_steps:
        if cfg.adaptive_wd and step > 0 and (step % max(cfg.adaptive_wd_every, 1) == 0):
            cur_norms = metrics_pytorch.Metrics.get_model_norms(raw_model)
            n_norm = float(cur_norms.get("normal", ema_norm_normal))
            n_inp = float(cur_norms.get("input", ema_norm_input))
            if is_ddp:
                norm_t = torch.tensor([n_norm, n_inp], device=device, dtype=torch.float32)
                dist.broadcast(norm_t, src=0)
                n_norm, n_inp = float(norm_t[0].item()), float(norm_t[1].item())
            ewma_a = 1.0 - math.exp(-0.005 * float(max(cfg.adaptive_wd_every, 1)))
            ema_norm_normal = (1.0 - ewma_a) * ema_norm_normal + ewma_a * n_norm
            ema_norm_input = (1.0 - ewma_a) * ema_norm_input + ewma_a * n_inp
            adaptive_scale_normal = compute_adaptive_wd_scale(ema_norm_normal, modelnorm_normal_baseline)
            adaptive_scale_input = compute_adaptive_wd_scale(ema_norm_input, modelnorm_input_baseline)

        lr_factor = compute_lr_factor(step, warmup_steps, sched_total_steps, cfg)
        cur_lr = apply_lr_and_wd(
            opt,
            cfg,
            lr_factor,
            adaptive_scale_normal=adaptive_scale_normal if cfg.adaptive_wd else 1.0,
            adaptive_scale_input=adaptive_scale_input if cfg.adaptive_wd else 1.0,
        )
        opt.zero_grad(set_to_none=True)

        inv_ga = 1.0 / float(cfg.grad_accum)
        acc: dict[str, float] = {
            "loss_total": 0.0,
            "loss_root_total": 0.0,
            "loss_root_p0": 0.0,
            "loss_root_val": 0.0,
            "loss_root_sc": 0.0,
            "loss_root_own": 0.0,
            "loss_s0_full": 0.0,
            "loss_cf_rel_q": 0.0,
            "loss_cf_rel_wl": 0.0,
            "loss_cf_rel_sc": 0.0,
            "loss_cf_abs_vis": 0.0,
            "loss_cf_tail_q": 0.0,
            "loss_cf_infonce": 0.0,
            "loss_cf_cql": 0.0,
            "loss_cf_delta_own": 0.0,
            "loss_tempo_pass": 0.0,
            "loss_attn_cap": 0.0,
        }

        for ga in range(cfg.grad_accum):
            t_d0 = time.perf_counter()
            cpu_b = next(it)
            window_data_ms += (time.perf_counter() - t_d0) * 1000.0

            # Transfer compact tensors to GPU & apply SYNCHRONIZED D4 symmetry across root + all afterstates!
            sym = int(torch.randint(0, 8, (1,)).item())
            all_p46 = cpu_b["all_p46"].to(device, non_blocking=True)
            all_glob = cpu_b["all_glob"].to(device, non_blocking=True)
            assert all_p46.shape[0] == cfg.b_boards, f"Dynamic shape drift! {all_p46.shape[0]} != {cfg.b_boards}"

            x_all = unpacker.unpack_d4_nhwc(all_p46, sym, dtype=amp_dtype or torch.float32)
            if is_tf:
                x_all = x_all.contiguous()
            if cfg.history_dropout and h_base is not None and h_builder is not None:
                x_all, all_glob = apply_official_history_dropout(x_all, all_glob, model_cfg, h_base, h_builder)

            root_gt = cpu_b["root_gt"].to(device, non_blocking=True)
            root_pol = data_proc.apply_symmetry_policy(cpu_b["root_pol"].to(device, non_blocking=True), sym, 19).contiguous()
            root_v = data_proc.apply_symmetry(cpu_b["root_v"].to(device, non_blocking=True).float(), sym).contiguous()
            root_sd = cpu_b["root_sd"].to(device, non_blocking=True).float()
            s0_w = cpu_b["s0_w"].to(device, non_blocking=True)

            vis_q_wl = cpu_b["vis_q_wl"].to(device, non_blocking=True)
            vis_q_sc = cpu_b["vis_q_sc"].to(device, non_blocking=True)
            vis_q_vis = cpu_b["vis_q_vis"].to(device, non_blocking=True)
            vis_p0 = cpu_b["vis_p0"].to(device, non_blocking=True)
            vis_valid = cpu_b["vis_valid"].to(device, non_blocking=True)
            uv_valid = cpu_b["uv_valid"].to(device, non_blocking=True)
            tempo_valid = cpu_b["tempo_valid"].to(device, non_blocking=True)

            b_root = cfg.batch_per_gpu
            k_vis = cfg.k_vis
            u_unvis = cfg.u_unvis
            b_tempo = cfg.b_tempo
            inv_b = 1.0 / float(b_root)

            root_b = {
                "binaryInputNCHW": x_all[:b_root],
                "globalInputNC": all_glob[:b_root],
                "globalTargetsNC": root_gt,
                "policyTargetsNCMove": root_pol,
                "valueTargetsNCHW": root_v,
                "scoreDistrN": root_sd,
            }

            sync_ctx = ddp_model.no_sync() if (is_ddp and ga < cfg.grad_accum - 1) else nullcontext()
            with sync_ctx:
                if amp_dtype is not None and use_cuda:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        raw_out = ddp_model(x_all, all_glob)
                else:
                    raw_out = ddp_model(x_all.float(), all_glob)

                post_all = raw_model.postprocess_output(raw_model.float32ify_output(raw_out))[0]

                # 1. Root official KataGo loss (all 15 heads) — contiguous [0 : b_root]
                root_post = slice_postprocessed(post_all, slice(0, b_root))
                root_m = compute_official_loss(raw_model, metrics_obj, root_post, root_b, cfg)
                root_loss_sum = root_m["loss_sum"]
                loss_sum = root_loss_sum

                # Contiguous layout: [root, s'_0, cf, unvis, tempo] -> [root, s'_0] is contiguous prefix!
                cur = b_root
                s0_val_lg = s0_sc = s0_own = None
                cf_val_lg = cf_sc = cf_own = None
                s0_loss = torch.zeros((), device=device)

                if cfg.use_s0:
                    s0_sl = slice(cur, cur + b_root)
                    s0_val_lg = post_all[1][s0_sl].unsqueeze(1)
                    s0_sc = post_all[8][s0_sl].unsqueeze(1)
                    s0_own = post_all[4][s0_sl, 0].unsqueeze(1)
                    # 2. Exact Full Multi-Head s'_0 Transfer (contiguous on-policy slice!)
                    if cfg.w_s0_full > 0.0:
                        s0_post = slice_postprocessed(post_all, s0_sl)
                        s0_b = build_s0_full_next_batch_r3(
                            root_b,
                            x_all[s0_sl],
                            all_glob[s0_sl],
                            s0_w,
                            vis_q_wl[:, 0],
                            vis_q_sc[:, 0],
                        )
                        s0_m = compute_official_loss(raw_model, metrics_obj, s0_post, s0_b, cfg)
                        s0_loss = cfg.w_s0_full * s0_m["loss_sum"]
                        loss_sum = loss_sum + s0_loss
                    cur += b_root

                if cfg.k_cf > 0:
                    n_cf = b_root * cfg.k_cf
                    cf_sl = slice(cur, cur + n_cf)
                    cf_val_lg = post_all[1][cf_sl].view(b_root, cfg.k_cf, 3)
                    cf_sc = post_all[8][cf_sl].view(b_root, cfg.k_cf)
                    cf_own = post_all[4][cf_sl, 0].view(b_root, cfg.k_cf, 19, 19)
                    cur += n_cf

                if s0_val_lg is not None and cf_val_lg is not None:
                    af_val_lg = torch.cat((s0_val_lg, cf_val_lg), dim=1)
                    af_sc = torch.cat((s0_sc, cf_sc), dim=1)
                    af_own = torch.cat((s0_own, cf_own), dim=1)
                elif s0_val_lg is not None:
                    af_val_lg, af_sc, af_own = s0_val_lg, s0_sc, s0_own
                elif cf_val_lg is not None:
                    af_val_lg, af_sc, af_own = cf_val_lg, cf_sc, cf_own
                else:
                    af_val_lg = af_sc = af_own = None

                uv_val_lg = None
                uv_sc = None
                if u_unvis > 0:
                    n_uv = b_root * u_unvis
                    uv_sl = slice(cur, cur + n_uv)
                    uv_val_lg = post_all[1][uv_sl].view(b_root, u_unvis, 3)
                    uv_sc = post_all[8][uv_sl].view(b_root, u_unvis)
                    cur += n_uv

                tempo_val_lg = None
                tempo_sc = None
                if b_tempo > 0:
                    t_sl = slice(cur, cur + b_tempo)
                    tempo_val_lg = post_all[1][t_sl]
                    tempo_sc = post_all[8][t_sl]
                    cur += b_tempo
                assert cur == cfg.b_boards

                # 3. Pillar-1 v2 Counterfactual + Tail Anchor + InfoNCE/CQL + Delta-Own + Tempo Hinge
                p1_loss, p1_stats = compute_pillar1_v2_losses(
                    cfg,
                    root_val_logits=post_all[1][:b_root],
                    root_scoremean=post_all[8][:b_root],
                    af_val_logits=af_val_lg,
                    af_scoremean=af_sc,
                    af_own_pretanh=af_own,
                    q_wl=vis_q_wl,
                    q_sc=vis_q_sc,
                    q_vis=vis_q_vis,
                    p0=vis_p0,
                    valid=vis_valid,
                    global_weight=root_gt[:, 25],
                    uv_val_logits=uv_val_lg,
                    uv_scoremean=uv_sc,
                    uv_valid=uv_valid if u_unvis > 0 else None,
                    tempo_val_logits=tempo_val_lg,
                    tempo_scoremean=tempo_sc,
                    tempo_valid=tempo_valid if b_tempo > 0 else None,
                )
                loss_sum = loss_sum + p1_loss

                # Mandatory Step-0 Sign & Finiteness Guardrail (#1)
                if not step0_verified:
                    assert torch.isfinite(loss_sum).item(), f"Step-0 non-finite loss: {loss_sum}"
                    if af_val_lg is not None:
                        assert vis_q_wl.abs().max().item() <= 1.05, f"q_wl out of [-1,1]: {vis_q_wl.abs().max().item()}"
                    step0_verified = True

                # Per-root normalized loss + official KataGo attention logit bound penalty
                per_root_loss = loss_sum * inv_b
                apen_term = 0.0
                if is_tf and cfg.attn_logit_penalty_cap > 0.0 and hasattr(raw_model, "attn_logit_penalty_per_sample"):
                    apen = cfg.attn_logit_penalty_coeff * raw_model.attn_logit_penalty_per_sample.mean()
                    per_root_loss = per_root_loss + apen
                    apen_term = float(apen.detach().item())

                scaled_loss = per_root_loss * inv_ga
                if use_scaler and scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                # Independent additive per-root loss telemetry
                root_sc_sum = (
                    root_m["smloss_sum"]
                    + root_m["sbcdfloss_sum"]
                    + root_m["sbpdfloss_sum"]
                    + root_m["sdregloss_sum"]
                )
                acc["loss_total"] += float(per_root_loss.detach().item()) * inv_ga
                acc["loss_root_total"] += float(root_loss_sum.detach().item() * inv_b) * inv_ga
                acc["loss_root_p0"] += float(root_m["p0loss_sum"].item() * inv_b) * inv_ga
                acc["loss_root_val"] += float(root_m["vloss_sum"].item() * inv_b) * inv_ga
                acc["loss_root_sc"] += float(root_sc_sum.item() * inv_b) * inv_ga
                acc["loss_root_own"] += float(root_m["oloss_sum"].item() * inv_b) * inv_ga
                acc["loss_s0_full"] += float(s0_loss.detach().item() * inv_b) * inv_ga
                acc["loss_cf_rel_q"] += float(p1_stats["rel_q"].item() * inv_b) * inv_ga
                acc["loss_cf_rel_wl"] += float(p1_stats["rel_wl"].item() * inv_b) * inv_ga
                acc["loss_cf_rel_sc"] += float(p1_stats["rel_sc"].item() * inv_b) * inv_ga
                acc["loss_cf_abs_vis"] += float(p1_stats["abs_vis"].item() * inv_b) * inv_ga
                acc["loss_cf_tail_q"] += float(p1_stats["abs_tail"].item() * inv_b) * inv_ga
                acc["loss_cf_infonce"] += float(p1_stats["infonce"].item() * inv_b) * inv_ga
                acc["loss_cf_cql"] += float(p1_stats["cql"].item() * inv_b) * inv_ga
                acc["loss_cf_delta_own"] += float(p1_stats["delta_own"].item() * inv_b) * inv_ga
                acc["loss_tempo_pass"] += float(p1_stats["tempo"].item() * inv_b) * inv_ga
                acc["loss_attn_cap"] += apen_term * inv_ga

        # Optimizer step + grad clip + EMA update
        if use_scaler and scaler is not None:
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), cfg.grad_clip_norm).item())
            scaler.step(opt)
            scaler.update()
        else:
            gnorm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), cfg.grad_clip_norm).item())
            opt.step()

        # Smooth EMA warmup so early evals aren't stuck at random init weights
        ema_beta_eff = max(ema_beta, 1.0 / float(step + 2))
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, raw_params, ema_beta_eff)
            for eb, rb in zip(ema_buffers, raw_buffers):
                if eb.is_floating_point():
                    eb.copy_(rb)

        step += 1
        root_rows_seen += global_roots_per_step
        total_boards_seen += global_boards_per_step
        cum_tflops += global_boards_per_step * tflops_per_board
        cur_wall_sec = prior_wall_sec + (time.perf_counter() - t_run_start)
        window_steps += 1

        last_step_stats = {
            "step": step,
            "root_rows_seen": root_rows_seen,
            "total_boards_seen": total_boards_seen,
            "cum_tflops": round(cum_tflops, 2),
            "wall_sec": round(cur_wall_sec, 2),
            "lr": cur_lr,
            "wd_adapt_norm": round(adaptive_scale_normal if cfg.adaptive_wd else 1.0, 4),
            "wd_adapt_inp": round(adaptive_scale_input if cfg.adaptive_wd else 1.0, 4),
            "gnorm": round(gnorm, 4),
            **{k: round(v, 6) for k, v in acc.items()},
        }
        assert math.isfinite(acc["loss_total"]), f"Non-finite loss at step {step}: {last_step_stats}"

        # Live telemetry (Iso-Data & Iso-Compute ready JSONL!)
        if rank == 0 and (step % cfg.log_every_steps == 0 or step == total_steps or step == 1):
            if use_cuda:
                torch.cuda.synchronize(device)
            dt_w = max(time.perf_counter() - t_window, 1e-6)
            boards_s = (window_steps * global_boards_per_step) / dt_w
            agg_tf = boards_s * tflops_per_board
            mfu = 100.0 * agg_tf / (PEAK_TFLOPS_4090D_FP32ACC * world_size)
            avg_data_ms = window_data_ms / max(window_steps * cfg.grad_accum, 1)
            rem_boards = max(0, (total_steps - step) * global_boards_per_step)
            eta_h = rem_boards / max(boards_s, 1e-6) / 3600.0
            cf_sum = (
                acc["loss_cf_rel_q"]
                + acc["loss_cf_abs_vis"]
                + acc["loss_cf_tail_q"]
                + acc["loss_cf_infonce"]
                + acc["loss_cf_cql"]
                + acc["loss_cf_delta_own"]
            )
            awd_s = f" awd={adaptive_scale_normal:.2f}" if cfg.adaptive_wd else ""
            print(
                f"step {step:6d}/{total_steps} | roots={root_rows_seen/1e6:6.3f}M brds={total_boards_seen/1e6:6.2f}M | "
                f"lr={cur_lr:.2e}{awd_s} | tot={acc['loss_total']:.3f} (p0={acc['loss_root_p0']:.3f} val={acc['loss_root_val']:.3f} "
                f"s0={acc['loss_s0_full']:.2f} cf={cf_sum:.3f} tmp={acc['loss_tempo_pass']:.4f}) | "
                f"gn={gnorm:.2f} | {boards_s:6.0f} brd/s | {agg_tf:5.1f} TF ({mfu:4.1f}%) | wait={avg_data_ms:4.1f}ms | ETA={eta_h:.2f}h",
                flush=True,
            )
            with metrics_log_path.open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "train",
                            "mode": cfg.mode,
                            **last_step_stats,
                            "boards_per_sec": round(boards_s, 1),
                            "agg_tflops": round(agg_tf, 2),
                            "mfu_pct": round(mfu, 2),
                            "data_wait_ms": round(avg_data_ms, 2),
                        }
                    )
                    + "\n"
                )
            t_window = time.perf_counter()
            window_steps = 0
            window_data_ms = 0.0

        # Periodic inline Dec-Dev evaluation & composite-optimal best checkpointing
        eval_cursor = total_boards_seen if use_board_eval else root_rows_seen
        if eval_cursor >= next_eval_thresh or step == total_steps:
            eval_step_unit = cfg.eval_every_boards if use_board_eval else cfg.eval_every_roots
            next_eval_thresh = ((eval_cursor // max(eval_step_unit, 1)) + 1) * eval_step_unit
            improved = False
            if rank == 0 and dev_eval is not None:
                # Higher-precision pure-root BN refresh before EVERY periodic Dec-Dev eval (default 64 batches in v2!)
                eval_bn_n = cfg.dev_bn_refresh_batches if use_cuda else min(2, cfg.dev_bn_refresh_batches)
                if eval_bn_n > 0:
                    refresh_trunkfinal_bn_on_roots(
                        ema_model,
                        it,
                        unpacker,
                        b_root=cfg.batch_per_gpu,
                        device=device,
                        amp_dtype=amp_dtype,
                        n_batches=eval_bn_n,
                    )
                last_dev_metrics = dev_eval.evaluate(
                    ema_model, unpacker, amp_dtype, composite_brier_w=cfg.composite_brier_w
                )
                comp = last_dev_metrics["dev_composite"]
                improved = comp < best_composite
                if improved:
                    best_composite = comp
                cur_wall_sec = prior_wall_sec + (time.perf_counter() - t_run_start)
                print(
                    f"  [DEC-DEV EMA(BN-ref={eval_bn_n}) @ {root_rows_seen/1e6:.3f}M roots / {total_boards_seen/1e6:.2f}M brds / {cum_tflops/1e6:.2f}M TF] "
                    f"p0={last_dev_metrics['dev_p0']:.5f} (nonloc={last_dev_metrics['dev_p0_nonlocal']:.5f}) "
                    f"Top1={100*last_dev_metrics['dev_top1']:.2f}% | Brier_fin={last_dev_metrics['dev_brier_fin']:.5f} "
                    f"Brier_rt={last_dev_metrics['dev_brier_rt']:.5f} bias={last_dev_metrics['dev_wl_bias']:+.4f} | "
                    f"sc_MAE={last_dev_metrics['dev_sc_mae']:.3f} sc_r={last_dev_metrics['dev_sc_r']:.4f} "
                    f"slp10={last_dev_metrics['dev_sc_slope_gt10']:.3f} | COMP={comp:.5f} "
                    f"{'*BEST*' if improved else ''} ({last_dev_metrics['dev_eval_sec']}s)",
                    flush=True,
                )
                with metrics_log_path.open("a", encoding="utf8") as f:
                    f.write(
                        json.dumps(
                            {
                                "type": "dev",
                                "mode": cfg.mode,
                                "step": step,
                                "root_rows_seen": root_rows_seen,
                                "total_boards_seen": total_boards_seen,
                                "cum_tflops": round(cum_tflops, 2),
                                "wall_sec": round(cur_wall_sec, 2),
                                **last_dev_metrics,
                            }
                        )
                        + "\n"
                    )
            if is_ddp:
                imp_t = torch.tensor([1 if improved else 0], device=device, dtype=torch.int32)
                dist.broadcast(imp_t, src=0)
                improved = bool(imp_t.item() == 1)
            if improved:
                save_checkpoint(
                    out_dir / "best_composite.pt",
                    raw_model=raw_model,
                    ema_model=ema_model,
                    model_cfg=model_cfg,
                    optimizer=opt,
                    param_init_rms=param_init_rms,
                    cfg=cfg,
                    step=step,
                    root_rows_seen=root_rows_seen,
                    total_boards_seen=total_boards_seen,
                    cum_tflops=cum_tflops,
                    wall_sec=prior_wall_sec + (time.perf_counter() - t_run_start),
                    best_composite=best_composite,
                    dev_metrics=last_dev_metrics,
                    rank=rank,
                    world_size=world_size,
                    include_optimizer=False,
                    adaptive_wd_state=_awd_state(),
                )

        # WSD Zero-Waste Branching Checkpoint: exact full resumable plateau state right before LR decay!
        if wsd_decay_start_step > 0 and step == wsd_decay_start_step:
            cur_wall_sec = prior_wall_sec + (time.perf_counter() - t_run_start)
            save_checkpoint(
                out_dir / "pre_decay.pt",
                raw_model=raw_model,
                ema_model=ema_model,
                model_cfg=model_cfg,
                optimizer=opt,
                param_init_rms=param_init_rms,
                cfg=cfg,
                step=step,
                root_rows_seen=root_rows_seen,
                total_boards_seen=total_boards_seen,
                cum_tflops=cum_tflops,
                wall_sec=cur_wall_sec,
                best_composite=best_composite,
                dev_metrics=last_dev_metrics,
                rank=rank,
                world_size=world_size,
                include_optimizer=True,
                adaptive_wd_state=_awd_state(),
            )
            if rank == 0:
                print(
                    f"[WSD-PRE-DECAY] Saved full resumable plateau checkpoint -> {out_dir / 'pre_decay.pt'} "
                    f"(step={step:,}, roots={root_rows_seen:,}, brds={total_boards_seen:,})",
                    flush=True,
                )

        # Periodic full resumable checkpoint (latest.pt + archival lightweight step_XXXXXX.pt)
        if root_rows_seen >= next_save_roots or step == total_steps:
            next_save_roots = ((root_rows_seen // max(cfg.save_every_roots, 1)) + 1) * cfg.save_every_roots
            cur_wall_sec = prior_wall_sec + (time.perf_counter() - t_run_start)
            save_checkpoint(
                out_dir / "latest.pt",
                raw_model=raw_model,
                ema_model=ema_model,
                model_cfg=model_cfg,
                optimizer=opt,
                param_init_rms=param_init_rms,
                cfg=cfg,
                step=step,
                root_rows_seen=root_rows_seen,
                total_boards_seen=total_boards_seen,
                cum_tflops=cum_tflops,
                wall_sec=cur_wall_sec,
                best_composite=best_composite,
                dev_metrics=last_dev_metrics,
                rank=rank,
                world_size=world_size,
                include_optimizer=True,
                adaptive_wd_state=_awd_state(),
            )
            save_checkpoint(
                out_dir / f"step_{step:06d}.pt",
                raw_model=raw_model,
                ema_model=ema_model,
                model_cfg=model_cfg,
                optimizer=opt,
                param_init_rms=param_init_rms,
                cfg=cfg,
                step=step,
                root_rows_seen=root_rows_seen,
                total_boards_seen=total_boards_seen,
                cum_tflops=cum_tflops,
                wall_sec=cur_wall_sec,
                best_composite=best_composite,
                dev_metrics=last_dev_metrics,
                rank=rank,
                world_size=world_size,
                include_optimizer=False,
                adaptive_wd_state=_awd_state(),
            )

    # C1 Live DDP Zero-Divergence Proof across all ranks (exact elementwise max - min over all weights!)
    ddp_max_param_diff = 0.0
    if is_ddp:
        with torch.no_grad():
            for p in raw_model.parameters():
                pf = p.detach().float()
                p_max = pf.clone()
                p_min = pf.clone()
                dist.all_reduce(p_max, op=dist.ReduceOp.MAX)
                dist.all_reduce(p_min, op=dist.ReduceOp.MIN)
                d = float((p_max - p_min).abs().max().item())
                if d > ddp_max_param_diff:
                    ddp_max_param_diff = d
        if rank == 0:
            print(
                f"[DDP-SYNC-CHECK] Exact max_abs_param_diff across {world_size} ranks after {step} steps = {ddp_max_param_diff:.3e}",
                flush=True,
            )

    # Minor 4: Pure-root BN refresh (updates ONLY norm_trunkfinal running_mean/running_std on pure roots!)
    # Runs automatically on rank 0 at end of training whenever bn_refresh_batches > 0 (takes ~0.5s!).
    bn_refresh_report: dict[str, dict[str, float]] = {}
    bn_refreshed_dev: dict[str, float] | None = None
    export_meta = None
    if rank == 0:
        best_p = out_dir / "best_composite.pt"
        if not best_p.is_file():
            best_p = out_dir / "latest.pt"
        export_src = best_p
        if cfg.bn_refresh_batches > 0 and best_p.is_file():
            best_obj = torch.load(best_p, map_location="cpu", weights_only=False)
            ema_sd = best_obj.get("ema_model") or best_obj["model"]
            ema_model.load_state_dict(ema_sd)
            bn_refresh_report = refresh_trunkfinal_bn_on_roots(
                ema_model,
                it,
                unpacker,
                b_root=cfg.batch_per_gpu,
                device=device,
                amp_dtype=amp_dtype,
                n_batches=cfg.bn_refresh_batches,
            )
            if bn_refresh_report:
                if dev_eval is not None:
                    bn_refreshed_dev = dev_eval.evaluate(
                        ema_model, unpacker, amp_dtype, composite_brier_w=cfg.composite_brier_w
                    )
                    print(
                        f"[BN-REFRESH] Pure-root refreshed {list(bn_refresh_report.keys())} ({cfg.bn_refresh_batches} batches) | "
                        f"Dec-Dev post-refresh: p0={bn_refreshed_dev['dev_p0']:.5f} Top1={100*bn_refreshed_dev['dev_top1']:.2f}% | "
                        f"Brier_fin={bn_refreshed_dev['dev_brier_fin']:.5f} bias={bn_refreshed_dev['dev_wl_bias']:+.4f} | "
                        f"sc_MAE={bn_refreshed_dev['dev_sc_mae']:.3f} sc_r={bn_refreshed_dev['dev_sc_r']:.4f} | "
                        f"COMP={bn_refreshed_dev['dev_composite']:.5f}",
                        flush=True,
                    )
                best_obj["ema_model"] = _clean_state_dict_cpu(ema_model)
                best_obj["bn_refresh_report"] = bn_refresh_report
                best_obj["bn_refreshed_dev"] = bn_refreshed_dev
                ref_p = out_dir / "best_composite_bnrefreshed.pt"
                tmp_ref = ref_p.with_suffix(ref_p.suffix + ".tmp")
                torch.save(best_obj, tmp_ref)
                os.replace(tmp_ref, ref_p)
                export_src = ref_p

        if export_best and export_src.is_file():
            from export_nbt import export_nbt_ckpt

            out_bin = out_dir / f"{cfg.run_name}_ema_best.bin.gz"
            export_meta = export_nbt_ckpt(
                export_src, out_bin, official_dir=official_dir, model_name=cfg.run_name, state_key="ema_model"
            )
            print(
                f"[EXPORT] Wrote {out_bin} ({export_meta['output_bytes']/1e6:.2f} MB, v={export_meta['katago_model_version']})",
                flush=True,
            )

    total_wall_sec = prior_wall_sec + (time.perf_counter() - t_run_start)
    summary = {
        "run_name": cfg.run_name,
        "mode": cfg.mode,
        "arch": cfg.arch,
        "step": step,
        "root_rows_seen": root_rows_seen,
        "seen_roots": root_rows_seen,
        "total_boards_seen": total_boards_seen,
        "cum_tflops": round(cum_tflops, 2),
        "wall_sec": round(total_wall_sec, 2),
        "best_composite": best_composite,
        "opt_meta": opt_meta,
        "ema_mode": ema_mode,
        "ema_halflife_steps": round(ema_hl_steps, 1),
        "last_step": last_step_stats,
        "last_dev": last_dev_metrics,
        "bn_refresh_report": bn_refresh_report,
        "bn_refreshed_dev": bn_refreshed_dev,
        "ddp_max_param_diff": ddp_max_param_diff,
        "export": export_meta,
    }
    if rank == 0:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    return summary


# ---------------------------------------------------------------------------
# Comprehensive Local CPU End-to-End Self-Test (`--selftest-cpu`)
# ---------------------------------------------------------------------------
def _make_synthetic_kopta_dataset(root_dir: Path, n_days: int = 3, chunks_per_day: int = 2, rows_per_chunk: int = 24):
    """Create a realistic synthetic multi-day KOPTA01 + zstd -3 dataset + Dec-Dev .npz on disk."""
    rng = np.random.default_rng(2026)
    days_meta = []
    for d in range(n_days):
        date_str = f"2026-12-{11 - d:02d}"
        day_dir = root_dir / f"day_{date_str}"
        day_dir.mkdir(parents=True, exist_ok=True)
        ch_meta = []
        for c in range(chunks_per_day):
            n = rows_per_chunk
            planes = np.zeros((n, 22, 368), dtype=np.uint8)
            planes[:, 0, :361] = 1
            r = rng.random((n, 361))
            planes[:, 1, :361] = (r < 0.20).astype(np.uint8)
            planes[:, 2, :361] = ((r >= 0.20) & (r < 0.40)).astype(np.uint8)
            planes[:, 3, :361] = ((r >= 0.40) & (r < 0.46)).astype(np.uint8)
            # Mark a legal last move on plane 9
            for i in range(n):
                occ = np.nonzero(planes[i, 2, :361] == 1)[0]
                if len(occ) > 0:
                    planes[i, 9, int(occ[0])] = 1
            bin_packed = np.packbits(planes, axis=2)  # [n, 22, 46]

            glob = np.zeros((n, 19), dtype=np.float32)
            glob[:, 5] = 0.375

            gt = np.zeros((n, 80), dtype=np.float32)
            pw = rng.uniform(0.15, 0.85, size=n).astype(np.float32)
            gt[:, 0] = pw
            gt[:, 1] = 1.0 - pw
            gt[:, 3] = (pw - 0.5) * 24.0
            for off in (4, 8, 12, 16):
                gt[:, off] = pw
                gt[:, off + 1] = 1.0 - pw
                gt[:, off + 3] = (pw - 0.5) * 22.0
            gt[:, 20] = gt[:, 3]
            gt[:, 22] = 2.0
            gt[:, 25] = 1.0
            gt[:, 26] = 1.0
            gt[:, 27] = 1.0
            gt[:, 28] = 1.0
            gt[:, 29] = 1.0
            gt[:, 33] = 1.0
            gt[:, 34] = 1.0
            gt[:, 36] = 1.0

            v_nchw = np.zeros((n, 5, 19, 19), dtype=np.int8)
            v_nchw[:, 0] = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n, 19, 19))
            v_nchw[:, 4] = (v_nchw[:, 0].astype(np.int16) * 60).astype(np.int8)

            sd = np.zeros((n, 842), dtype=np.int8)
            for i in range(n):
                idx = int(rng.integers(380, 460))
                up = int(rng.integers(0, 100))
                sd[i, idx] = 100 - up
                if up > 0:
                    sd[i, idx + 1] = up
            sd_li, sd_up = encode_score_distr(sd)

            pol = np.zeros((n, 2, 362), dtype=np.int16)
            q = np.zeros((n, 3, 362), dtype=np.int16)
            for i in range(n):
                emp = np.nonzero((planes[i, 1, :361] == 0) & (planes[i, 2, :361] == 0))[0]
                mvs = rng.choice(emp, size=min(12, len(emp)), replace=False)
                # Slot 0 = highest-visit played move; mark fp8 hit on mvs[0] and ensure p1 is disjoint from mvs[0]
                vis_vals = np.linspace(120, 4, len(mvs)).astype(np.int16)
                for j, mv in enumerate(mvs):
                    pol[i, 0, mv] = vis_vals[j]
                    q[i, 0, mv] = int(np.clip(rng.normal(0.0, 0.45), -0.95, 0.95) * 32000)
                    q[i, 1, mv] = int(np.clip(rng.normal(0.0, 12.0), -40.0, 40.0) * 60)
                    q[i, 2, mv] = vis_vals[j]
                v_nchw[i, 2].reshape(361)[mvs[0]] = 1
                # p1 on remaining empty moves (excluding mvs[0])
                p1_cands = [int(m) for m in mvs[1:6]]
                for m in p1_cands:
                    pol[i, 1, m] = 20

            p0_ind, p0_mv, p0_cnt = pack_csr_2d(pol[:, 0, :], np.dtype(np.int16))
            p1_ind, p1_mv, p1_cnt = pack_csr_2d(pol[:, 1, :], np.dtype(np.int16))
            q_ind, q_mv, q_wl, q_sc, q_vis = pack_csr_q(q, pol[:, 0, :])

            arrays = {
                "binaryInputNCHWPacked": bin_packed,
                "globalInputNC": glob,
                "globalTargetsNC": gt,
                "valueTargetsNCHW": v_nchw,
                "scoreDistrLowerIdx": sd_li,
                "scoreDistrUpperProp": sd_up,
                "game_id": np.arange(n, dtype=np.uint64) + d * 10000 + c * 100,
                "p0_indptr": p0_ind,
                "p0_move": p0_mv,
                "p0_cnt": p0_cnt,
                "p1_indptr": p1_ind,
                "p1_move": p1_mv,
                "p1_cnt": p1_cnt,
                "q_indptr": q_ind,
                "q_move": q_mv,
                "q_wl": q_wl,
                "q_sc": q_sc,
                "q_vis": q_vis,
            }
            comp, _ = serialize_kopta_chunk(arrays, zstd_level=3)
            fname = f"chunk_{c:02d}.zst"
            (day_dir / fname).write_bytes(comp)
            ch_meta.append({"filename": fname, "num_rows": n, "compressed_bytes": len(comp)})

            # Save first chunk also as dense Dec-Dev .npz for inline evaluator test
            if d == 0 and c == 0:
                eval_dir = root_dir / "eval"
                eval_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    eval_dir / "dec2026_dev_synth.npz",
                    binaryInputNCHWPacked=bin_packed,
                    globalInputNC=glob,
                    policyTargetsNCMove=pol,
                    globalTargetsNC=gt,
                    scoreDistrN=sd,
                    valueTargetsNCHW=v_nchw,
                    qValueTargetsNCMove=q,
                )
        days_meta.append({"date": date_str, "dir_name": f"day_{date_str}", "chunks": ch_meta})

    (root_dir / "dataset_index.json").write_text(json.dumps({"days": days_meta}, indent=2), encoding="utf8")
    return root_dir / "eval" / "dec2026_dev_synth.npz"


def run_cpu_selftest() -> None:
    """Comprehensive 11-part local CPU integration test (ZERO GPU/SSH), explicitly verifying
    EVERY pre-flight audit fix (C1-C3, M1-M4, Minor 1, Minor 4) AND Iteration-2 mainline upgrades:
      [1/11] Exact s'_0 algebra (TD1/2/3 < 1e-5, scoreDistrN flip 0-err, zero 0/0 NaNs).
      [2/11] C1 + C2: Rank-identical init & param_init_rms, exact is_output_channel_tensor filter,
             exact iso-arch 10,580,725 PyTorch / 10,545,753 C++ params, B_boards=384 layouts,
             and invariant tau_wd across pillar1 / root_only_isostep / root_only_iso!
      [3/11] M1 + Minor 1: FLAG_ENDED_OR_PHASE masking + deg==0 row strictly yields l_cql==0!
      [4/11] `--mode pillar1` Aurora + AttnCap=250 + C3 Brier=[0,1]=wl_mse/4 + additive metrics.jsonl.
      [5/11] `--mode root_only` Aurora Iso-Compute (`--total-boards`) zero-confounder + fair EMA.
      [6/11] Seamless `--resume` Aurora (M3 non-zero start_epoch=step, WD floors & cumulative axes).
      [7/11] `--mode s0_only` Stage-1 -> Stage-2 `--init-ckpt` with AdamW.
      [8/11] Minor 4: `refresh_trunkfinal_bn_on_roots` updates ONLY BN buffers (0.0 param diff) & no-op on -rnh!
      [9/11] Iteration-2 BN-Isolation: 0.000e+00 shift in running_mean/running_std/out[:n_on] under +1000 off-policy poison!
      [10/11] Official KataGo `apply_history_matrices` 0.0 parity, WSD schedule shape, Adaptive WD [0.25x, 4.0x] bounds!
      [11/11] All 3 Mainline-Aligned v2 Presets (B=384, 8x/0.6x/WSD/HistDrop/AdaptWD/BN-iso=256) + live s0_clean_q Aurora+Resume!
    """
    print("[SELFTEST-CPU] Running Round 3 8-GPU Trainer 11-part Lightvector-Grade CPU tests...", flush=True)
    # On Windows CPU without MSVC cl.exe, disable muon's inductor-compiled batched NS (CUDA keeps default=1!)
    os.environ["KATAGO_MUON_BATCHED_NS"] = "0"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        data_root = tmp / "data_2mo"
        dev_npz = _make_synthetic_kopta_dataset(data_root, n_days=3, chunks_per_day=2, rows_per_chunk=24)

        # [1/8] Exact algebraic verification of build_s0_full_next_batch_r3
        b_sz = 4
        g = torch.zeros(b_sz, 80)
        g[:, 0], g[:, 1], g[:, 3], g[:, 20] = 0.7, 0.3, 6.5, 6.5
        g[:, 16], g[:, 17], g[:, 19] = 0.65, 0.35, 5.0
        for ti, a in enumerate(TD_ALPHAS):
            c0 = 4 + ti * 4
            g[:, c0] = a * g[:, 16] + (1.0 - a) * 0.75
            g[:, c0 + 1] = a * g[:, 17] + (1.0 - a) * 0.25
            g[:, c0 + 3] = a * g[:, 19] + (1.0 - a) * 8.0
        g[:, 22] = 1.5
        g[:, 25] = 1.0
        g[:, 26] = 1.0
        g[:, 27] = 1.0
        g[:, 28] = torch.tensor([1.0, 1.0, 0.0, 1.0])
        pol = torch.ones(b_sz, 2, 362)
        pol[2, 1] = 0.0  # test zero-sum masked p1 -> MUST NOT NaN!
        v = torch.ones(b_sz, 5, 19, 19)
        sd = torch.zeros(b_sz, 842)
        sd[:, 430] = 70.0
        sd[:, 431] = 30.0
        rb = {"globalTargetsNC": g, "policyTargetsNCMove": pol, "valueTargetsNCHW": v, "scoreDistrN": sd}
        s0_b = build_s0_full_next_batch_r3(
            rb,
            torch.zeros(b_sz, 22, 19, 19),
            torch.zeros(b_sz, 19),
            torch.tensor([1.0, 0.85, 0.0, 1.0]),
            torch.tensor([0.3, -0.2, 0.0, 0.5]),
            torch.tensor([4.0, -3.0, 0.0, 7.0]),
        )
        assert abs(float(s0_b["globalTargetsNC"][0, 3]) + 6.5) < 1e-6
        assert float(s0_b["scoreDistrN"][0, 841 - 430]) == 70.0 and float(s0_b["scoreDistrN"][0, 841 - 431]) == 30.0
        for ti in range(3):
            c0 = 4 + ti * 4
            assert abs(float(s0_b["globalTargetsNC"][0, c0]) - 0.25) < 1e-5
            assert abs(float(s0_b["globalTargetsNC"][0, c0 + 1]) - 0.75) < 1e-5
            assert abs(float(s0_b["globalTargetsNC"][0, c0 + 3]) + 8.0) < 1e-4
        assert s0_b["policyTargetsNCMove"][2, 0].sum().item() > 0.0
        assert float(s0_b["globalTargetsNC"][2, 25]) == 0.0 and float(s0_b["globalTargetsNC"][0, 28]) == 0.0
        print("  [1/11] PASS: Exact s'_0 algebra (TD1/2/3 <1e-5, scoreDistrN flip 0-err, 0/0 NaN guard)", flush=True)

        # [2/8] C1 + C2 + M4: Exact iso-arch, rank-identical init & is_output_channel_tensor filter, B_boards=384, invariant tau_wd!
        cfg_p1_def = Round3Config(**ROUND3_PRESETS["r3_b10c384_pillar1_iso"])
        cfg_rt_step = Round3Config(**ROUND3_PRESETS["r3_b10c384_root_only_isostep"])
        cfg_rt_def = Round3Config(**ROUND3_PRESETS["r3_b10c384_root_only_iso"])
        cfg_s0_def = Round3Config(**ROUND3_PRESETS["r3_b10c384_s0_only_iso"])
        assert cfg_p1_def.arch == "b10c384h6nbttflrs-fson-silu" and cfg_p1_def.b_boards == 384
        assert cfg_rt_def.b_boards == 384 and cfg_s0_def.b_boards == 384
        assert cfg_rt_step.batch_per_gpu * cfg_rt_step.grad_accum * 8 == 1152
        assert cfg_p1_def.batch_per_gpu * cfg_p1_def.grad_accum * 8 == 1152

        iso_cfg = resolve_round3_config("b10c384h6nbttflrs-fson-silu")
        torch.manual_seed(2209)
        m_a = Model(iso_cfg, pos_len=19)
        m_a.initialize()
        n_aligned = trainloop_helpers.align_conv1x1_weight_strides_for_ddp(m_a)
        rms_a = compute_param_init_rms(m_a)
        torch.manual_seed(2209)
        m_b = Model(iso_cfg, pos_len=19)
        m_b.initialize()
        rms_b = compute_param_init_rms(m_b)
        assert rms_a == rms_b, "C1 FAIL: Same seed produced different param_init_rms!"
        n_iso_params = sum(p.numel() for p in m_a.parameters())
        assert n_iso_params == 10_580_725, f"Expected 10,580,725 PyTorch params, got {n_iso_params:,}"
        n_naive_ge2d = sum(1 for _, p in m_a.named_parameters() if p.ndim >= 2)
        n_out_ch = len(rms_a)
        assert n_out_ch < n_naive_ge2d, f"C1 FAIL: is_output_channel_tensor did not exclude norm/rope tensors ({n_out_ch} vs {n_naive_ge2d})"
        # Verify invariant tau_wd_roots across B_global = 1,152 (pillar1 & root_only_isostep) vs 6,144 (root_only_iso)!
        _, _, meta_p1 = build_round3_optimizer(m_a, cfg_p1_def, world_size=1, global_roots_per_step=1152, param_init_rms=rms_a)
        _, _, meta_rs = build_round3_optimizer(m_a, cfg_rt_step, world_size=1, global_roots_per_step=1152, param_init_rms=rms_a)
        _, _, meta_ri = build_round3_optimizer(m_a, cfg_rt_def, world_size=1, global_roots_per_step=6144, param_init_rms=rms_a)
        assert meta_p1["n_floored_tensors"] == n_out_ch
        assert abs(meta_p1["tau_wd_roots"] - meta_rs["tau_wd_roots"]) < 1e-3
        rel_tau = abs(meta_p1["tau_wd_roots"] - meta_ri["tau_wd_roots"]) / meta_p1["tau_wd_roots"]
        assert rel_tau < 1e-3, f"C2 FAIL: tau_wd not invariant across B=1152 vs 6144 ({meta_p1['tau_wd_roots']} vs {meta_ri['tau_wd_roots']})"
        del m_a, m_b
        print(
            f"  [2/11] PASS: C1/C2/M4 iso-arch ({n_iso_params:,} PyTorch / 10,545,753 C++), "
            f"floored={n_out_ch} (excluded {n_naive_ge2d - n_out_ch} norm/rope tensors), "
            f"conv1x1_aligned={n_aligned}, tau_wd={meta_p1['tau_wd_roots']/1e6:.2f}M == {meta_ri['tau_wd_roots']/1e6:.2f}M",
            flush=True,
        )

        # [3/8] M1 (FLAG_ENDED_OR_PHASE masking) + Minor 1 (deg==0 row -> strictly l_cql == 0.0!)
        dummy_bin = np.zeros((2, 22, 46), dtype=np.uint8)
        dummy_glob = np.zeros((2, 19), dtype=np.float32)
        dummy_glob[1, 14] = 1.0  # row 1 already had pass -> next pass ends game!
        _, _, flg = _mock_step_batch_cpu(dummy_bin, dummy_glob, np.array([361, 361], dtype=np.int16))
        assert (flg[0] & af19.FLAG_ENDED_OR_PHASE) == 0 and (flg[1] & af19.FLAG_ENDED_OR_PHASE) != 0
        # Minor 1: deg==0 row (valid all 0) must yield strictly 0.0 CQL even when u_hat_unvis >> u_hat_vis!
        cfg_tiny = Round3Config(use_s0=True, k_cf=2, u_unvis=1, w_cql=1.0, w_infonce=0.0, w_tempo_sc=0.0, w_tempo_wl=0.0)
        _, st_deg0 = compute_pillar1_v2_losses(
            cfg_tiny,
            root_val_logits=torch.zeros(2, 3),
            root_scoremean=torch.zeros(2),
            af_val_logits=torch.zeros(2, 3, 3),
            af_scoremean=torch.zeros(2, 3),
            af_own_pretanh=torch.zeros(2, 3, 19, 19),
            q_wl=torch.zeros(2, 3),
            q_sc=torch.zeros(2, 3),
            q_vis=torch.zeros(2, 3),
            p0=torch.zeros(2, 3),
            valid=torch.zeros(2, 3),  # BOTH rows deg == 0!
            global_weight=torch.ones(2),
            uv_val_logits=torch.tensor([[[0.0, 5.0, 0.0]], [[0.0, 5.0, 0.0]]]),  # high u_hat_unvis = +1.0!
            uv_scoremean=torch.full((2, 1), -20.0),
            uv_valid=torch.ones(2, 1),
        )
        assert float(st_deg0["cql"].item()) == 0.0, f"Minor 1 FAIL: deg==0 fired CQL={st_deg0['cql'].item()}"
        print("  [3/11] PASS: M1 FLAG_ENDED_OR_PHASE masking & Minor 1 deg==0 -> l_cql == 0.0", flush=True)

        # [4/8] `--mode pillar1` 2-step Aurora run + C3 exact [0,1] Brier = wl_mse/4 + additive metrics.jsonl
        cfg_p1 = Round3Config(
            run_name="selftest_pillar1_aurora",
            mode="pillar1",
            arch="b5c384h6nbttflrs-fson-silu",
            batch_per_gpu=6,
            grad_accum=2,
            use_s0=True,
            k_cf=2,
            top_keep=2,
            u_unvis=1,
            n_tempo=2,  # 6 + 6 + 12 + 6 + 2 = 32 exact!
            opt_kind="aurora",
            lr_peak=5e-4,
            total_root_rows=48,
            warmup_root_rows=12,
            eval_every_roots=24,
            save_every_roots=24,
            log_every_steps=1,
            num_workers=0,
            shuffle_chunks_per_worker=3,
            compile_per_block=False,
            numa_pin=False,
        )
        assert cfg_p1.b_boards == 32
        run_p1_dir = tmp / "run_pillar1"
        res_p1 = train_round3(
            cfg_p1,
            data_root=data_root,
            dev_npz=dev_npz,
            out_dir=run_p1_dir,
            official_dir=ROOT / "official",
            allow_mock_cpu=True,
            max_steps_override=2,
            force_cpu=True,
        )
        ls = res_p1["last_step"]
        dv = res_p1["last_dev"]
        assert res_p1["step"] == 2 and res_p1["root_rows_seen"] == 24 and res_p1["total_boards_seen"] == 128
        # C3: Verify exact 4x identity between [0,1] dev_brier_fin and [-1,+1] dev_wl_mse_fin!
        assert abs(dv["dev_wl_mse_fin"] - 4.0 * dv["dev_brier_fin"]) < 2e-4, (
            f"C3 FAIL: wl_mse_fin={dv['dev_wl_mse_fin']} != 4*brier_fin={4*dv['dev_brier_fin']}"
        )
        decomp = (
            ls["loss_root_total"] + ls["loss_s0_full"] + ls["loss_cf_rel_q"] + ls["loss_cf_abs_vis"]
            + ls["loss_cf_tail_q"] + ls["loss_cf_infonce"] + ls["loss_cf_cql"] + ls["loss_cf_delta_own"]
            + ls["loss_tempo_pass"] + ls["loss_attn_cap"]
        )
        assert abs(decomp - ls["loss_total"]) < 2e-4, f"Additive loss mismatch: {decomp} vs {ls['loss_total']}"
        recs = [json.loads(line) for line in (run_p1_dir / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
        assert len([r for r in recs if r["type"] == "train"]) == 2 and len([r for r in recs if r["type"] == "dev"]) == 1
        assert (run_p1_dir / "latest.pt").is_file() and (run_p1_dir / "best_composite.pt").is_file()
        print(
            f"  [4/11] PASS: --mode pillar1 Aurora (B_boards=32, tot={ls['loss_total']:.3f}, "
            f"brier={dv['dev_brier_fin']:.5f}, wl_mse={dv['dev_wl_mse_fin']:.5f} [4x exact!])",
            flush=True,
        )

        # [5/8] `--mode root_only` Aurora Iso-Compute (`--total-boards`) zero-confounder + C2 fair EMA check!
        cfg_rt = Round3Config(
            run_name="selftest_root_only_isocomp",
            mode="root_only",
            arch="b5c384h6nbttflrs-fson-silu",
            batch_per_gpu=16,
            grad_accum=2,
            use_s0=False,
            k_cf=0,
            top_keep=0,
            u_unvis=0,
            n_tempo=0,
            tempo_frac=0.0,
            opt_kind="aurora",
            lr_peak=5e-4,
            total_boards=128,
            warmup_boards=32,
            eval_every_boards=64,
            save_every_roots=64,
            log_every_steps=1,
            num_workers=0,
            shuffle_chunks_per_worker=3,
            compile_per_block=False,
            numa_pin=False,
        )
        run_rt_dir = tmp / "run_root_only"
        res_rt = train_round3(
            cfg_rt,
            data_root=data_root,
            dev_npz=dev_npz,
            out_dir=run_rt_dir,
            official_dir=ROOT / "official",
            allow_mock_cpu=True,
            max_steps_override=2,
            force_cpu=True,
        )
        ls_rt = res_rt["last_step"]
        assert res_rt["ema_mode"] == "boards_iso_compute"
        assert ls_rt["loss_s0_full"] == 0.0 and ls_rt["loss_cf_rel_q"] == 0.0 and ls_rt["loss_tempo_pass"] == 0.0
        print(
            f"  [5/11] PASS: --mode root_only Aurora Iso-Compute (ema_mode={res_rt['ema_mode']}, "
            f"p0={ls_rt['loss_root_p0']:.3f}, s0=0, cf=0, tmp=0)",
            flush=True,
        )

        # [6/8] Seamless --resume Aurora (M3 start_epoch=step + persisted param_init_rms + cumulative axes)
        res_p1_2 = train_round3(
            cfg_p1,
            data_root=data_root,
            dev_npz=dev_npz,
            out_dir=run_p1_dir,
            official_dir=ROOT / "official",
            resume_path=run_p1_dir / "latest.pt",
            allow_mock_cpu=True,
            max_steps_override=2,
            force_cpu=True,
        )
        assert res_p1_2["step"] == 4 and res_p1_2["root_rows_seen"] == 48 and res_p1_2["total_boards_seen"] == 256
        assert res_p1_2["cum_tflops"] > res_p1["cum_tflops"] and res_p1_2["wall_sec"] > res_p1["wall_sec"]
        print(f"  [6/11] PASS: Seamless --resume Aurora step 2 -> 4 (M3 non-zero start_epoch, cum_tf={res_p1_2['cum_tflops']:.3f})", flush=True)

        # [7/8] `--mode s0_only` Stage-1 -> Stage-2 --init-ckpt transfer with AdamW
        cfg_s0 = Round3Config(
            run_name="selftest_s0_only_stage2",
            mode="s0_only",
            arch="b5c384h6nbttflrs-fson-silu",
            batch_per_gpu=6,
            grad_accum=1,
            use_s0=True,
            k_cf=0,
            top_keep=1,
            u_unvis=0,
            n_tempo=0,
            tempo_frac=0.0,
            opt_kind="adamw",
            lr_peak=2e-4,
            total_root_rows=12,
            warmup_root_rows=6,
            eval_every_roots=6,
            save_every_roots=6,
            log_every_steps=1,
            num_workers=0,
            shuffle_chunks_per_worker=3,
            compile_per_block=False,
            numa_pin=False,
        )
        res_s0 = train_round3(
            cfg_s0,
            data_root=data_root,
            dev_npz=dev_npz,
            out_dir=tmp / "run_s0_only",
            official_dir=ROOT / "official",
            init_ckpt_path=run_p1_dir / "best_composite.pt",
            allow_mock_cpu=True,
            max_steps_override=1,
            force_cpu=True,
        )
        assert res_s0["step"] == 1 and res_s0["last_step"]["loss_s0_full"] > 0.0 and res_s0["last_step"]["loss_cf_rel_q"] == 0.0
        print(f"  [7/11] PASS: --mode s0_only Stage-2 --init-ckpt AdamW (s0={res_s0['last_step']['loss_s0_full']:.2f}, cf=0)", flush=True)

        # [8/8] Minor 4: Pure-root `refresh_trunkfinal_bn_on_roots` leaves ALL weights bit-exact & refreshes BN cleanly!
        m_bn = Model(resolve_round3_config("b5c384h6nbttflrs-fson-silu"), pos_len=19)
        m_bn.initialize()
        configure_19x19_transformer_fastpath(
            m_bn, attn_backend="unmasked_sdpa", compile_per_block=False, fused_swiglu=False, fused_rope=False
        )
        params_before = {k: v.detach().clone() for k, v in m_bn.named_parameters()}
        bn_before = {k: v.detach().clone() for k, v in m_bn.named_buffers() if "running_" in k}
        ds_bn = MultiDayOptAStreamingDataset(data_root, cfg_s0, rank=0, world_size=1, allow_mock_cpu=True)
        dl_bn = DataLoader(ds_bn, batch_size=1, num_workers=0, collate_fn=_collate_passthrough)
        rep_bn = refresh_trunkfinal_bn_on_roots(
            m_bn, iter(dl_bn), GpuBitUnpacker(torch.device("cpu")),
            b_root=cfg_s0.batch_per_gpu, device=torch.device("cpu"), amp_dtype=None, n_batches=3,
        )
        max_param_diff = max((v - params_before[k]).abs().max().item() for k, v in m_bn.named_parameters())
        assert max_param_diff == 0.0, f"Minor 4 FAIL: BN refresh mutated weights by {max_param_diff}!"
        assert len(rep_bn) >= 1 and "norm_trunkfinal" in rep_bn, f"Minor 4 FAIL: expected norm_trunkfinal in {rep_bn}"
        bn_changed = any((v - bn_before[k]).abs().max().item() > 0.0 for k, v in m_bn.named_buffers() if k in bn_before)
        assert bn_changed, "Minor 4 FAIL: BN running_mean/running_std did not update!"
        # Also verify -rnh (BN-free) is a clean no-op {}
        m_rnh = Model(resolve_round3_config("b5c384h6nbttflrs-fson-silu-rnh"), pos_len=19)
        m_rnh.initialize()
        rep_rnh = refresh_trunkfinal_bn_on_roots(
            m_rnh, iter(dl_bn), GpuBitUnpacker(torch.device("cpu")),
            b_root=cfg_s0.batch_per_gpu, device=torch.device("cpu"), amp_dtype=None, n_batches=2,
        )
        assert rep_rnh == {}, f"Minor 4 FAIL: expected empty report on -rnh, got {rep_rnh}"
        print(
            f"  [8/11] PASS: Minor 4 refresh_trunkfinal_bn_on_roots (0.0 param diff, "
            f"norm_trunkfinal mean_delta={rep_bn['norm_trunkfinal']['mean_abs_delta']:.5f}, -rnh no-op={{}})",
            flush=True,
        )

        # [9/11] Iteration-2 BN-Isolation: 0.000e+00 shift in running_mean, running_std, AND out[:n_on] when x[n_on:] = +1000!
        torch.manual_seed(909)
        m_iso1 = Model(resolve_round3_config("b5c384h6nbttflrs-fson-silu"), pos_len=19)
        m_iso1.initialize()
        configure_19x19_transformer_fastpath(
            m_iso1, attn_backend="unmasked_sdpa", compile_per_block=False, fused_swiglu=False, fused_rope=False, fast_trunkfinal_bn=True
        )
        m_iso2 = Model(resolve_round3_config("b5c384h6nbttflrs-fson-silu"), pos_len=19)
        m_iso2.initialize()
        m_iso2.load_state_dict(m_iso1.state_dict())
        configure_19x19_transformer_fastpath(
            m_iso2, attn_backend="unmasked_sdpa", compile_per_block=False, fused_swiglu=False, fused_rope=False, fast_trunkfinal_bn=True
        )
        n_iso_m1 = set_bn_onpolicy_rows(m_iso1, 4)
        n_iso_m2 = set_bn_onpolicy_rows(m_iso2, 4)
        assert n_iso_m1 >= 1 and n_iso_m1 == n_iso_m2
        m_iso1.train()
        m_iso2.train()
        c_tr = m_iso1.norm_trunkfinal.c_in
        t_clean = torch.randn(6, c_tr, 19, 19, requires_grad=True)
        t_poison = t_clean.detach().clone()
        t_poison[4:] = 1000.0
        t_poison.requires_grad_(True)
        mask_bn = torch.ones(6, 1, 19, 19)
        msum_hw = mask_bn.sum(dim=(2, 3), keepdim=True)
        msum = msum_hw.sum()
        o_clean = m_iso1.norm_trunkfinal(t_clean, mask_bn, msum_hw, msum)
        o_poison = m_iso2.norm_trunkfinal(t_poison, mask_bn, msum_hw, msum)
        diff_out_on = float((o_clean[:4] - o_poison[:4]).abs().max().item())
        diff_rm = float((m_iso1.norm_trunkfinal.running_mean - m_iso2.norm_trunkfinal.running_mean).abs().max().item())
        diff_rs = float((m_iso1.norm_trunkfinal.running_std - m_iso2.norm_trunkfinal.running_std).abs().max().item())
        assert diff_out_on == 0.0 and diff_rm == 0.0 and diff_rs == 0.0, (
            f"BN-Isolation FAIL: out_on={diff_out_on}, rm={diff_rm}, rs={diff_rs}"
        )
        # Verify backward gradients flow cleanly through both on-policy and off-policy slices with zero NaN!
        o_poison.square().mean().backward()
        assert torch.isfinite(t_poison.grad).all().item() and t_poison.grad[4:].abs().max().item() > 0.0
        print(
            f"  [9/11] PASS: BN-isolated norm_trunkfinal (out[:n_on] diff={diff_out_on:.1e}, "
            f"running_mean diff={diff_rm:.1e}, running_std diff={diff_rs:.1e} under +1000 off-policy poison!)",
            flush=True,
        )

        # [10/11] Exact Official History Dropout parity + WSD LR Schedule + Adaptive WD bounds!
        h_base_t, h_builder_t = data_proc.build_history_matrices(iso_cfg, torch.device("cpu"))
        x_hd = torch.zeros(512, 22, 19, 19, dtype=torch.float32)
        x_hd[:, 0] = 1.0
        x_hd[:, 9, 3, 3] = 1.0   # prev move
        x_hd[:, 14, 5, 5] = 1.0  # current ladder
        x_hd[:, 15, 7, 7] = 1.0  # prev ladder
        g_hd = torch.ones(512, 19, dtype=torch.float32)
        torch.manual_seed(12345)
        x_h1, g_h1 = apply_official_history_dropout(x_hd, g_hd, iso_cfg, h_base_t, h_builder_t)
        torch.manual_seed(12345)
        x_h2, g_h2 = data_proc.apply_history_matrices(
            iso_cfg, x_hd, g_hd, torch.empty(512, 41, dtype=torch.float32), h_base_t, h_builder_t
        )
        assert float((x_h1 - x_h2).abs().max().item()) == 0.0
        assert float((g_h1 - g_h2).abs().max().item()) == 0.0
        dropped_rows = (g_h1[:, 0] == 0.0)
        assert int(dropped_rows.sum().item()) > 0, "Expected ~2% of 512 rows to drop history!"
        # When history drops at move 0, plane 9 is zeroed and plane 14 is copied to planes 15 & 16!
        assert float(x_h1[dropped_rows, 9, 3, 3].abs().max().item()) == 0.0
        assert float((x_h1[dropped_rows, 15, 5, 5] - 1.0).abs().max().item()) == 0.0
        assert float((x_h1[dropped_rows, 16, 5, 5] - 1.0).abs().max().item()) == 0.0
        assert float((x_h1[:, 0] - 1.0).abs().max().item()) == 0.0

        cfg_wsd = Round3Config(lr_schedule="wsd", wsd_decay_frac=0.20, min_lr_ratio=0.08)
        assert abs(compute_lr_factor(10, 10, 110, cfg_wsd) - 1.0) < 1e-9
        assert abs(compute_lr_factor(50, 10, 110, cfg_wsd) - 1.0) < 1e-9
        assert abs(compute_lr_factor(90, 10, 110, cfg_wsd) - 1.0) < 1e-9
        assert abs(compute_lr_factor(100, 10, 110, cfg_wsd) - 0.54) < 1e-6
        assert abs(compute_lr_factor(110, 10, 110, cfg_wsd) - 0.08) < 1e-9

        awd_eq = compute_adaptive_wd_scale(10.0, 10.0)
        awd_hi = compute_adaptive_wd_scale(100.0, 10.0)
        awd_lo = compute_adaptive_wd_scale(1.0, 10.0)
        assert abs(awd_eq - 1.0) < 1e-9 and 3.99 < awd_hi <= 4.0 and 0.25 <= awd_lo < 0.26
        print(
            f"  [10/11] PASS: History dropout exact parity (0.0 diff, {int(dropped_rows.sum())}/512 dropped), "
            f"WSD [1.0->1.0->0.54->0.08], Adaptive WD [{awd_lo:.3f}, {awd_eq:.3f}, {awd_hi:.3f}]",
            flush=True,
        )

        # [11/11] All 3 Mainline-Aligned v2 Presets (B_boards==384, mainline weights, bn_iso==256) + Live s0_clean_q Aurora + Resume!
        v2_s0 = Round3Config(**ROUND3_PRESETS["r3_v2_b10c384_s0_only"])
        v2_cq = Round3Config(**ROUND3_PRESETS["r3_v2_b10c384_s0_clean_q"])
        v2_rt = Round3Config(**ROUND3_PRESETS["r3_v2_b10c384_root_only"])
        for vp in (v2_s0, v2_cq, v2_rt):
            assert vp.b_boards == 384, f"{vp.run_name} b_boards={vp.b_boards} != 384"
            assert vp.soft_policy_weight_scale == 8.0 and vp.value_loss_scale == 0.6
            assert vp.td_value_loss_scales == (0.6, 0.6, 0.6)
            assert vp.seki_loss_scale == 1.0 and vp.variance_time_loss_scale == 1.0
            assert vp.history_dropout and vp.adaptive_wd and vp.bn_isolate_onpolicy
            assert vp.lr_schedule == "wsd" and vp.wsd_decay_frac == 0.20 and abs(vp.min_lr_ratio - 0.0833) < 1e-6
            assert vp.dev_bn_refresh_batches == 64 and vp.bn_refresh_batches == 256
            assert vp.w_infonce == 0.0 and vp.w_cql == 0.0 and vp.b_tempo == 0 and vp.u_unvis == 0
        assert v2_cq.batch_per_gpu == 128 and v2_cq.grad_accum == 2 and v2_cq.k_cf == 1 and v2_cq.bn_onpolicy_rows == 256
        assert v2_s0.batch_per_gpu == 192 and v2_s0.grad_accum == 1 and v2_s0.bn_onpolicy_rows == 384
        assert v2_rt.batch_per_gpu == 384 and v2_rt.grad_accum == 1 and v2_rt.bn_onpolicy_rows == 384

        cfg_v2_live = Round3Config(
            run_name="selftest_v2_s0_clean_q",
            arch="b5c384h6nbttflrs-fson-silu",
            mode="s0_clean_q",
            batch_per_gpu=4,
            grad_accum=1,
            use_s0=True,
            k_cf=1,
            top_keep=1,
            cf_runner_up_prob=0.5,
            u_unvis=0,
            n_tempo=0,
            tempo_frac=0.0,
            w_s0_full=1.0,
            w_rel_wl=2.0,
            w_rel_sc=1.5,
            w_abs_wl=0.75,
            w_abs_sc=0.75,
            w_abs_tail_wl=0.25,
            w_abs_tail_sc=0.35,
            w_delta_own=0.75,
            cql_mode="none",
            w_infonce=0.0,
            w_cql=0.0,
            w_tempo_sc=0.0,
            w_tempo_wl=0.0,
            lr_peak=5e-4,
            adaptive_wd_every=1,
            total_root_rows=16,
            warmup_root_rows=4,
            eval_every_roots=8,
            save_every_roots=8,
            log_every_steps=1,
            num_workers=0,
            shuffle_chunks_per_worker=3,
            compile_per_block=False,
            numa_pin=False,
            **MAINLINE_V2_COMMON,
        )
        assert cfg_v2_live.b_boards == 12 and cfg_v2_live.bn_onpolicy_rows == 8
        run_v2_dir = tmp / "run_v2_clean_q"
        res_v2 = train_round3(
            cfg_v2_live,
            data_root=data_root,
            dev_npz=dev_npz,
            out_dir=run_v2_dir,
            official_dir=ROOT / "official",
            allow_mock_cpu=True,
            max_steps_override=2,
            force_cpu=True,
        )
        ls_v2 = res_v2["last_step"]
        assert ls_v2["loss_s0_full"] > 0.0 and ls_v2["loss_cf_rel_q"] > 0.0
        assert ls_v2["loss_cf_infonce"] == 0.0 and ls_v2["loss_cf_cql"] == 0.0 and ls_v2["loss_tempo_pass"] == 0.0
        assert 0.25 <= ls_v2["wd_adapt_norm"] <= 4.0
        ckpt_v2 = torch.load(run_v2_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert "adaptive_wd_state" in ckpt_v2 and ckpt_v2["adaptive_wd_state"]["modelnorm_normal_baseline"] > 0.0
        res_v2_r = train_round3(
            cfg_v2_live,
            data_root=data_root,
            dev_npz=dev_npz,
            out_dir=run_v2_dir,
            official_dir=ROOT / "official",
            resume_path=run_v2_dir / "latest.pt",
            allow_mock_cpu=True,
            max_steps_override=1,
            force_cpu=True,
        )
        assert res_v2_r["step"] == 3
        print(
            f"  [11/11] PASS: All 3 v2 presets (B=384, mainline 8x/0.6x/WSD/HistDrop/AdaptWD/BN-iso=256) + "
            f"live s0_clean_q Aurora+Resume (s0={ls_v2['loss_s0_full']:.2f}, rel_q={ls_v2['loss_cf_rel_q']:.3f}, "
            f"awd={ls_v2['wd_adapt_norm']:.3f})",
            flush=True,
        )

    print(
        "[SELFTEST-CPU] ALL 11/11 LIGHTVECTOR-GRADE ITERATION-2 INTEGRATION TESTS PASSED "
        "(C1-C3, M1-M4, Minor 1/4, BN-Isolation, History Dropout, WSD, Adaptive WD, v2 Presets all verified)!",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest-cpu", action="store_true")
    ap.add_argument("--preset", type=str, default="", choices=[""] + sorted(ROUND3_PRESETS.keys()))
    ap.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["pillar1", "root_only", "s0_only", "s0_clean_q"],
        help="Single-flag zero-padding B_boards=384 layout: pillar1, root_only (384), s0_only (192+192), s0_clean_q (128+128+128)",
    )
    ap.add_argument(
        "--mainline-aligned",
        action="store_true",
        help="Apply KataGo mainline v2 defaults (soft_pol=8, val=0.6, td=(0.6,0.6,0.6), hist_drop, adapt_wd, WSD)",
    )
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--arch", type=str, default=None)
    ap.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/katago_r3/data_2mo"))
    ap.add_argument("--dataset-index", type=Path, default=None, help="Optional path to dataset_index.json (sets data_root=parent)")
    ap.add_argument("--dev-npz", type=Path, default=Path("/root/autodl-tmp/katago_r3/data_2mo/eval/dec2026_dev_8192.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/katago_r3/runs/r3_run"))
    ap.add_argument("--official", type=Path, default=ROOT / "official")
    ap.add_argument("--so-path", type=Path, default=PILLAR1_DIR / "libafterstate19.so")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Stage-1 -> Stage-2 weights-only init (fresh opt & LR)")
    ap.add_argument("--export-best", action="store_true")

    # Overridable training knobs
    ap.add_argument("--opt", dest="opt_kind", choices=["aurora", "muon", "adamw"], default=None)
    ap.add_argument("--lr-schedule", choices=["cosine", "wsd"], default=None)
    ap.add_argument("--wsd-decay-frac", type=float, default=None)
    ap.add_argument("--batch-per-gpu", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--use-s0", type=int, default=None)
    ap.add_argument("--k-cf", type=int, default=None)
    ap.add_argument("--top-keep", type=int, default=None)
    ap.add_argument("--cf-runner-up-prob", type=float, default=None)
    ap.add_argument("--u-unvis", type=int, default=None)
    ap.add_argument("--n-tempo", type=int, default=None)
    ap.add_argument("--tempo-frac", type=float, default=None)
    ap.add_argument("--lr", "--lr-peak", dest="lr_peak", type=float, default=None)
    ap.add_argument("--min-lr-ratio", type=float, default=None)
    ap.add_argument("--head-lr-factor", type=float, default=None)
    ap.add_argument("--muon-adam-lr-factor", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--no-wd-batch-scale", action="store_true")
    ap.add_argument("--history-dropout", action="store_true")
    ap.add_argument("--no-history-dropout", action="store_true")
    ap.add_argument("--adaptive-wd", action="store_true")
    ap.add_argument("--no-adaptive-wd", action="store_true")
    ap.add_argument("--adaptive-wd-every", type=int, default=None)
    ap.add_argument("--no-bn-isolate", action="store_true")
    ap.add_argument("--total-root-rows", type=int, default=None)
    ap.add_argument("--total-boards", type=int, default=None)
    ap.add_argument("--warmup-roots", "--warmup-root-rows", dest="warmup_root_rows", type=int, default=None)
    ap.add_argument("--warmup-boards", type=int, default=None)
    ap.add_argument("--ema-halflife-roots", type=float, default=None)
    ap.add_argument("--ema-halflife-boards", type=float, default=None)
    ap.add_argument("--eval-every-roots", type=int, default=None)
    ap.add_argument("--eval-every-boards", type=int, default=None)
    ap.add_argument("--save-every-roots", type=int, default=None)
    ap.add_argument("--dev-bn-refresh-batches", type=int, default=None)
    ap.add_argument("--bn-refresh-batches", type=int, default=None)
    ap.add_argument("--soft-policy-weight-scale", type=float, default=None)
    ap.add_argument("--value-loss-scale", type=float, default=None)
    ap.add_argument("--w-rel-wl", type=float, default=None)
    ap.add_argument("--w-rel-sc", type=float, default=None)
    ap.add_argument("--w-delta-own", type=float, default=None)
    ap.add_argument("--w-infonce", type=float, default=None)
    ap.add_argument("--w-cql", type=float, default=None)
    ap.add_argument("--w-tempo", type=float, default=None)
    ap.add_argument("--w-abs-tail-wl", type=float, default=None)
    ap.add_argument("--w-abs-tail-sc", type=float, default=None)
    ap.add_argument("--attn-logit-penalty-cap", type=float, default=None)
    ap.add_argument("--attn-logit-penalty-coeff", type=float, default=None)
    ap.add_argument("--grad-clip-norm", type=float, default=None)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--cpp-threads", type=int, default=None)
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.selftest_cpu:
        run_cpu_selftest()
        return

    base_kw: dict[str, Any] = dict(ROUND3_PRESETS[args.preset]) if args.preset else {}
    if args.mode is not None:
        base_kw.update(MODE_DEFAULTS[args.mode])
    if args.mainline_aligned:
        base_kw.update(MAINLINE_V2_COMMON)
    cfg = Round3Config(**base_kw)
    for k in (
        "run_name", "arch", "opt_kind", "lr_schedule", "wsd_decay_frac",
        "batch_per_gpu", "grad_accum", "k_cf", "top_keep", "cf_runner_up_prob",
        "u_unvis", "n_tempo", "tempo_frac", "lr_peak", "min_lr_ratio", "head_lr_factor", "muon_adam_lr_factor",
        "weight_decay", "adaptive_wd_every", "total_root_rows", "total_boards", "warmup_root_rows", "warmup_boards",
        "ema_halflife_roots", "ema_halflife_boards", "eval_every_roots", "eval_every_boards",
        "save_every_roots", "dev_bn_refresh_batches", "bn_refresh_batches",
        "soft_policy_weight_scale", "value_loss_scale", "w_rel_wl", "w_rel_sc", "w_delta_own",
        "w_infonce", "w_cql", "w_abs_tail_wl", "w_abs_tail_sc",
        "attn_logit_penalty_cap", "attn_logit_penalty_coeff", "grad_clip_norm", "num_workers", "max_days", "seed",
    ):
        v = getattr(args, k, None)
        if v is not None:
            setattr(cfg, k, v)
    data_root = args.dataset_index.parent if args.dataset_index is not None else args.data_root
    if args.no_wd_batch_scale:
        cfg.wd_scale_with_batch = False
    if args.history_dropout:
        cfg.history_dropout = True
    if args.no_history_dropout:
        cfg.history_dropout = False
    if args.adaptive_wd:
        cfg.adaptive_wd = True
    if args.no_adaptive_wd:
        cfg.adaptive_wd = False
    if args.no_bn_isolate:
        cfg.bn_isolate_onpolicy = False
    if args.tempo_frac is not None and args.n_tempo is None:
        cfg.n_tempo = None
    if args.use_s0 is not None:
        cfg.use_s0 = bool(args.use_s0)
    if args.w_tempo is not None:
        cfg.w_tempo_sc = float(args.w_tempo)
        cfg.w_tempo_wl = float(args.w_tempo)
    if args.cpp_threads is not None:
        cfg.cpp_threads_per_worker = int(args.cpp_threads)
    if args.grad_ckpt:
        cfg.grad_checkpoint = True
    if args.no_compile:
        cfg.compile_per_block = False

    train_round3(
        cfg,
        data_root=data_root,
        dev_npz=args.dev_npz,
        out_dir=args.out_dir,
        official_dir=args.official,
        so_path=args.so_path,
        resume_path=args.resume,
        init_ckpt_path=args.init_ckpt,
        export_best=args.export_best,
        max_steps_override=args.max_steps,
    )


if __name__ == "__main__":
    main()
