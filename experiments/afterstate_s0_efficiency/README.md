# Afterstate `s'_0` & Counterfactual Transition Sample-Efficiency Experiments

Self-contained experimental code, C++ V7 transition engine, MFU benchmarks, 8-GPU DDP streaming trainer, C++ CUDA evaluation/match harnesses, and audited JSON results for Go sample-efficiency research on KataGo v17 (`b10c384h6nbttflrs-fson-silu` / `b10c512h8nbt3tflrs-fson-silu` / `NBT`).

**Zero invasive changes to stock KataGo**: `cpp/` and `python/katago/` are completely untouched (`git diff master -- cpp/ python/` is empty). All trained checkpoints export cleanly to standard native KataGo v17 `.bin.gz` files with `0` extra inference parameters and `1.00x` inference cost (`4.37e-5` FP32 / `2.51e-4` FP16 C++ CUDA parity).

---

## What Changed vs Official KataGo (`python/train.py`)

### 1. Exact V7 Go Transition Operator $T(s, a)$ (`afterstate19.cpp` / `afterstate19.py`)
- Standalone OpenMP C++ library (`libafterstate19.so`, ~`1.45M transitions/s` aggregate across 8 DDP ranks, zero afterstate disk cache).
- Independently verified on **`42,470` real consecutive `(t, t+1)` pairs** (`20,890` Area + `21,580` Territory) from `2026-12-11npzs.tgz`:
  - `100.000%` legal, `100.000%` exact board planes `0..5` & area `18..19`, `100.000%` exact global rules `5..18`, `99.9914%` exact across all 22 spatial planes on unmasked-history pairs.

### 2. Flag-Free Antithetic 1-Ply Continuation $s'_0 = T(s, a_0)$ (`train_round3_8gpu.py`)
- Pairs every root board `s` in the same minibatch with its exact 1-ply played-move afterstate $s'_0 = T(s, a_0)$ (opposite side-to-move, **no extra input feature**, **full `p1` policy supervision including `soft_policy=8.0`**).
- Exact algebraic next-state targets (verified bit-exact on all `42,470` real Area + Territory pairs):
  - `val_next = [g1, g0, g2]` (`max_err = 0.0`)
  - `score_next = -g[3]` (**no** Territory `+1` chill shift, `max_err = 0.0`)
  - `scoreDistrN_next = flip(scoreDistrN, dim=1)` (`max_err = 0`, 100.000% bit-exact)
  - Exact algebraic `TD1/2/3` inversion with $\alpha_k \in \{1/64.536, 1/21.216, 1/6.776\}$ (`max_err <= 1.19e-7`)
  - `own_next = -v0`, `seki_next = -v1`, `scoring_next = -v4` (divided by `120` in `metrics_pytorch.py`), `p0_next = p1`, `g_next[28] = 0` (with non-zero dummy `p1` NaN guard).
- Covers **`83.43%`** of `19x19` rows (`fp8`-verified `98.85%` purity), expanding `144.4M` rows to `~265M` unique full-head boards with zero extra selfplay.

### 3. Pure `19x19` Transformer-Hybrid MFU Fastpath & BN Isolation (`round3_8gpu/fast_tf.py`)
- **`unmasked_sdpa` (`KATAGO_PACKED_TOKENS=0`)**: Eliminates per-step `.nonzero()` GPU->CPU sync and additive `-inf` masks on pure `19x19` data, routing directly to native Ada `sm_89` FlashAttention-2 / cuDNN FMHA (`< 1.5e-6` FP32 fwd+bwd parity, `1.000000` BF16 grad cosine sim, **`+10.6%` to `+11.7%` faster** than KataGo's default `packed_tokens` on RTX 4090 D; works on PyTorch `2.5.1` + Triton `3.1.0` where `flex_attention` and `board_attention` crash).
- **8-GPU PCIe DDP Scaling (`96.2%–97.2%` without NVLink)**: Per-block `torch.compile`, `torch._dynamo.config.optimize_ddp = False` (preventing silent gradient corruption), `model.initialize()` before `load_state_dict()` (preventing `-fson` non-buffer `scale` drift), `register_bf16_ddp_hook(bucket_cap_mb=50)`, and dynamic Linux NUMA CPU pinning.
- **BN-Isolated `FastNormMask` (`set_bn_onpolicy_rows`)**: When off-policy counterfactual boards share a batch with on-policy `root + s'_0` boards, computes `norm_trunkfinal` BN stats and running EWMA strictly over `x[:n_onpolicy]` (`0.000e+00` shift even under `+1000.0` off-policy poison).

### 4. Official KataGo Mainline-v2 Alignment + WSD Zero-Waste Branching (`round3_8gpu/train_round3_8gpu.py`)
- Single-flag zero-padding constant-shape (`B_boards = 384/GPU`) modes: `--mode root_only`, `--mode s0_only`, `--mode s0_clean_q`, `--mode pillar1`.
- Exact mainline-v2 fidelity (`r3_v2_*` presets): `soft_policy_weight_scale = 8.0`, `value_loss_scale = 0.6`, `td_value_loss_scales = (0.6, 0.6, 0.6)`, `seki = 1.0`, `variance_time = 1.0`, official `apply_history_matrices` (2%/move history dropout on GPU after `libafterstate19.so`), official Adaptive Weight Decay (`2^(2*tanh(3*log(norm/baseline)))` DDP-synced), official Aurora/Muon with identical rank-0 `param_init_rms` broadcast & `Metrics.is_output_channel_tensor` filtering (`178` tensors floored, `69` norm/rope tensors excluded), `attn_logit_penalty_cap = 250.0`.
- **WSD LR Schedule (`lr_scale 12 -> 1`)**: Holds stable high LR for `80%` of training, saves full resumable `pre_decay.pt` before the final `20%` decay, and runs pure-root FP64 BN stat refresh (`refresh_trunkfinal_bn_on_roots`) prior to `.bin.gz` export.

### 5. Lossless 60-Day `tf3` Streaming Pipeline & 8-GPU Paired Match Harness
- `stream_ingest_2mo.py` & `download_only_2mo.py` (`14.4 MB` RSS OOM-proof downloader for low-RAM No-GPU boxes): packs 60 days (`2026-10-13`..`2026-12-11`, `144,417,037` exact `19x19` rows, `2.14M` games, `4.45B` `vis>=1` Q-transitions, `100.0%` `kata1-tf3-b11c768`) into lossless `KOPTA01 + zstd -3` shards (`106.1 GiB`, `4.75x` compression, `0` game/board leaks vs chronological `Dec-Dev 8,192` & `Dec-Holdout 16,384`).
- `katago_paired_match.cpp` + `run_match_8gpu.py`: Shards unique openings across 8 GPUs (`temp=0.0`, B/W color swap) with global opening ID remapping, Wilson/bootstrap 95% CIs, and exact McNemar p-values (`200` `v64` games in `~25s`, `100` `v400` games in `~64s`).
- `round2_100k/katago_nn_eval.cpp`: Fast C++ CUDA FP16/FP32 batch neural evaluator.

---

## Summary of Verified Results

### Round 1 & 2 (Low-Data Regime, `10k–100k` rows — Complete & Audited)
- **Round 1 (`10k–40k`, 9,404 C++ CUDA games)**: Unified 22-edge `v64` BT MLE proved **`2.10x–2.50x`** real-Elo sample efficiency (`P1_20k` beat `Base_40k` by `+81.4 Elo`).
- **Round 2 (`100k` pure single-stage SL, `b14c256`)**: Beat matched `9.2M` root-only by **`+424.3 Elo` (`92-8`)** and beat official `26.8M`-row `kata1-b6c96-s175395328-d26788732` at `v64` (`103-97`, `+10.4 Elo`), reaching statistical parity at `v1200` (`22-28`, `p=0.54`).

### Round 3 (`b10c384h6nbttflrs-fson-silu`, `144.4M` `tf3-b11c768` rows, `8x RTX 4090 D`)
- **8-GPU MFU & Export Gate (`results/mfu_8gpu_gate.json`, `results/cpp_export_gate.json`)**:
  - `b10c384h6nbttflrs-fson-silu`: **`419.5 TF`** (`35.6% MFU`, **`97.0%` 8-GPU scaling**, Aurora `415.8 TF` / `96.2%`).
  - `b10c512h8nbt3tflrs-fson-silu`: **`523.9 TF`** (`44.5% MFU`, **`97.2%` 8-GPU scaling**, Aurora `517.6 TF` / `96.0%`).
  - 4/4 variants (`-fson-silu` & BN-free `-fson-silu-rnh`) passed v17 `.bin.gz` export & C++ CUDA parity (`4.37e-5` to `3.32e-4`).
- **V1 `Pillar-1` (`16.9h`, `770M` boards) vs Mainline-v2 `Root-Only` (`3.2h`, `144M` boards) vs `kata1-tf2-b10c384-s2941M-d5872M` (`5.87B` rows)**:
  - `V1 Pillar-1` beat `Mainline-v2 Root-Only` head-to-head by **`+96.2 Elo`** (`127-73-0`, `p=0.00036` @ `v64`) at iso-data (`144.4M` rows), confirming transition-physics lift survives at `144M` scale.
  - However, our 300-SGF + `metrics.jsonl` autopsy (`results/autopsy_r3_p1v2_144M.json`) caught why `V1 Pillar-1` trailed `5.87B`-row `tf2-b10c384` (`-576` @ `v64`, `-798` @ `v400`): `62.5%` off-policy boards shifted `norm_trunkfinal` BN by `0.125 sigma`, `loss_cf_infonce` corrupted `Af_Sc_MAE` (`2.16x`), `soft_policy_weight_scale` was `1.0` instead of `8.0`, and cosine LR starved the final `25M` roots.
  - `Mainline-v2 Root-Only` (`3.2h`, `5.3x` less compute) fixed `T=0.999`, `wl_bias=+0.0323`, `sc_MAE=2.236` (vs `2.348`), and gained `+122 Elo` over `V1 Pillar-1` at `v400` (`-676` vs `-798` vs `tf2`).
- **Mainline-v2 Zero-Hack `s0_only` (`192 root + 192 s'_0`, antithetic `(s, T(s, a_0))` pairing — reached `89.8M` roots before GPU pause)**:
  - **Side-to-move bias annihilation**: dropped `wl_bias` from `+0.032` (same as `V2RO` & official `tf2-b10c384`'s `+0.034`) to **`-0.009` to `-0.015`** via exact antithetic `(s, T(s, a_0))` pairing.
  - **Iso-compute value/score lift with half the data**: at `90M–110M` board evals (using `45M–55M` root rows vs `90M–110M` for `V2RO`), slightly beat `2x`-data `V2RO` on `Brier_rt` (`0.0501` vs `0.0508`) and `sc_MAE` (`2.903` vs `2.942`).
  - **Iso-data (`85M` roots)**: beat `V2RO` across every metric (`p0: 2.1812 vs 2.1894`, `Brier_fin: 0.1571 vs 0.1604`, `Brier_rt: 0.0491 vs 0.0527`, `sc_MAE: 2.862 vs 3.086`, `wl_bias: -0.0151 vs +0.0295`).
  - *Next upon GPU resume*: finish `85M -> 144.4M` WSD decay, run paired `v64/v400` matches, and run lightvector's 1-step Black->White gradient generalization probe on `V2RO` vs `V2_s0_only`.

---

## Directory Layout

```text
experiments/afterstate_s0_efficiency/
├── README.md                       # This changelog & summary
├── afterstate19.cpp / .py          # Exact V7 19x19 Go afterstate C++ library (OpenMP)
├── fast_nbt.py                     # NHWC FastNormMask + GPU bit-unpacker + D4 helpers
├── export_nbt.py                   # Native KataGo v15/v17 .bin.gz exporter
├── katago_paired_match.cpp         # Strict-paired (temp=0, B/W swap) C++ CUDA match binary
├── eval_suite.py / elo_match.py    # Round 1/2 evaluation & match runners
├── train_round2_100k.py            # Round 2 100k single-stage trainer
├── round2_100k/
│   └── katago_nn_eval.cpp          # Fast C++ CUDA FP16/FP32 batch neural evaluator
├── round3_8gpu/
│   ├── fast_tf.py                  # 19x19 unmasked_sdpa + BN-isolated FastNormMask + DDP hooks
│   ├── train_round3_8gpu.py        # Mainline-v2 8-GPU DDP trainer (root_only/s0_only/s0_clean_q/pillar1)
│   ├── bench_mfu_8gpu.py           # Single-GPU + 8-GPU DDP MFU roofline & C++ export parity gate
│   ├── stream_ingest_2mo.py        # 60-day lossless KOPTA01+zstd-3 ingestion & parallel local packer
│   ├── download_only_2mo.py        # <15MB RSS resumable downloader for No-GPU mode
│   ├── pack_dec2026_shards.py      # Initial dense/sparse shard prototype
│   ├── run_match_8gpu.py           # 8-GPU parallel sharded strict-paired match harness
│   ├── eval_tf2_baseline.py        # C++ katago_nn_eval holdout scorecard runner
│   ├── eval_tactical_compare.py    # Afterstate Q-geometry & Null-Move Tempo benchmark
│   ├── audit_dec2026.py            # 42,470-pair algebraic s'_0 & TD1/2/3 verification script
│   ├── run_autopsy_144M.py         # 300-SGF + metrics.jsonl autopsy script
│   ├── start_nogpu_download.sh     # No-GPU mode downloader launcher
│   └── pack_all_local.sh           # 16-worker parallel local packer launcher
├── results/                        # Audited JSON benchmarks, match summaries & autopsies
├── LEDGER.zh-CN.md                 # Round 1/2 audited experiment ledger
└── FINAL_REPORT.zh-CN.md           # Round 1 audited final report
```

---

## Quickstart

```bash
# 1. Build libafterstate19.so (from repo root)
g++ -O3 -march=native -fopenmp -shared -fPIC \
  experiments/afterstate_s0_efficiency/afterstate19.cpp \
  -o experiments/afterstate_s0_efficiency/libafterstate19.so

# 2. Run 11/11 local CPU self-tests (s'_0 algebra, BN isolation, HistoryDrop, WSD, Adaptive WD, presets)
python experiments/afterstate_s0_efficiency/round3_8gpu/train_round3_8gpu.py --selftest-cpu

# 3. Train 8-GPU Mainline-v2 zero-hack s'_0 (b10c384h6nbttflrs-fson-silu, B=384/GPU exact)
torchrun --standalone --nproc_per_node=8 \
  experiments/afterstate_s0_efficiency/round3_8gpu/train_round3_8gpu.py \
  --preset r3_v2_b10c384_s0_only \
  --dataset-index /path/to/data_2mo/dataset_index.json \
  --lr 1.60e-3 --lr-schedule wsd --wsd-decay-frac 0.20 --min-lr-ratio 0.0833 \
  --total-root-rows 144417037 --out-dir runs/r3_v2_s0_only --export-best
```
