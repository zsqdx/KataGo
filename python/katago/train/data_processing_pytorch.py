from __future__ import annotations

import ast
import contextlib
from dataclasses import dataclass
import logging
import os
import struct
import zipfile
from typing import Optional

import numpy as np
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional

from ..train import modelconfigs

try:
    from isal import isal_zlib as _isal_zlib
except ImportError:
    _isal_zlib = None


def _fast_load_npz_selected(npz_file: str, keys: set[str]) -> dict[str, np.ndarray] | None:
    """Bit-exact AVX-512 isal_zlib .npz reader for selected keys (~3x faster than stdlib np.load)."""
    if _isal_zlib is None or os.environ.get("KATAGO_FAST_ISAL_NPZ", "1") == "0":
        return None
    try:
        out: dict[str, np.ndarray] = {}
        with open(npz_file, "rb") as raw_f:
            with zipfile.ZipFile(raw_f, "r") as zf:
                for info in zf.infolist():
                    name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
                    if name not in keys:
                        continue
                    if info.compress_type == zipfile.ZIP_DEFLATED:
                        raw_f.seek(info.header_offset + 26)
                        fn_len, ex_len = struct.unpack("<HH", raw_f.read(4))
                        raw_f.seek(info.header_offset + 30 + fn_len + ex_len)
                        raw = _isal_zlib.decompress(raw_f.read(info.compress_size), -15)
                        if len(raw) != info.file_size or (_isal_zlib.crc32(raw) & 0xFFFFFFFF) != info.CRC:
                            return None
                    elif info.compress_type == zipfile.ZIP_STORED:
                        raw = zf.read(info)
                        if len(raw) != info.file_size:
                            return None
                    else:
                        return None
                    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
                        return None
                    ver = raw[6]
                    if ver == 1:
                        hlen = struct.unpack_from("<H", raw, 8)[0]
                        off = 10 + hlen
                        hdr = raw[10:off].decode("latin1")
                    elif ver == 2:
                        hlen = struct.unpack_from("<I", raw, 8)[0]
                        off = 12 + hlen
                        hdr = raw[12:off].decode("latin1")
                    elif ver == 3:
                        hlen = struct.unpack_from("<I", raw, 8)[0]
                        off = 12 + hlen
                        hdr = raw[12:off].decode("utf-8")
                    else:
                        return None
                    d = ast.literal_eval(hdr)
                    if d.get("fortran_order", False):
                        return None
                    out[name] = np.frombuffer(raw, dtype=np.dtype(d["descr"]), offset=off).reshape(d["shape"])
        if not keys.issubset(out.keys()):
            return None
        return out
    except Exception:
        return None

# Needs to be kept in sync with GLOBAL_TARGET_NUM_CHANNELS in trainingwrite.cpp C++ code among other places.
# Data format version 2 files (recorded in channel 63 of each row) had only 64 channels; they are zero-padded
# up to this width when loading, which correctly encodes "not reanalyzed" for the version 3 channels.
GLOBAL_TARGETS_NC_CHANNELS = 80

def pad_global_targets_nc(globalTargetsNC: np.ndarray) -> np.ndarray:
    """Zero-pad older-format globalTargetsNC rows up to the current channel count."""
    num_channels = globalTargetsNC.shape[1]
    if num_channels == GLOBAL_TARGETS_NC_CHANNELS:
        return globalTargetsNC
    assert num_channels < GLOBAL_TARGETS_NC_CHANNELS, f"globalTargetsNC has {num_channels} channels, more than the expected {GLOBAL_TARGETS_NC_CHANNELS}"
    padded = np.zeros((globalTargetsNC.shape[0], GLOBAL_TARGETS_NC_CHANNELS), dtype=globalTargetsNC.dtype)
    padded[:, :num_channels] = globalTargetsNC
    return padded

@dataclass(frozen=True)
class ColorFlipConfig:
    mode: str = "off"                # "off" | "plane8"
    policy_mode: str = "disable"     # "disable" | "keep_no_opt"

    def __post_init__(self):
        if self.mode not in ("off", "plane8"):
            raise ValueError(f"Unsupported color_flip mode: {self.mode!r}")
        if self.policy_mode not in ("disable", "keep_no_opt"):
            raise ValueError(f"Unsupported color_flip policy_mode: {self.policy_mode!r}")

    def is_enabled(self) -> bool:
        return self.mode != "off"


# V7 Color-Flip + Flag (plane 8) constants:
# binaryInputNCHW: swap 1<->2 (stones), 18<->19 (pass-alive area), 20<->21 (second encore),
#                  and set plane 8 = plane 0 (on-board mask, 0 off-board).
_COLOR_FLIP_BIN_PERM = (
    0, 2, 1, 3, 4, 5, 6, 7, 0,
    9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 18, 21, 20,
)
# globalInputNC: negate 5 (selfKomi/20), 16 (0.5*PDA), 18 (komi parity wave).
_COLOR_FLIP_GLOB_NEG_IDX = (5, 16, 18)
# globalTargetsNC: swap win<->loss pairs and negate score/lead channels.
_COLOR_FLIP_GTGT_SWAP_PAIRS = ((0, 1), (4, 5), (8, 9), (12, 13), (16, 17))
_COLOR_FLIP_GTGT_NEG_IDX = (3, 7, 11, 15, 19, 20, 21, 47, 57, 58, 61)


def _build_color_flip_tensors(
    config: ColorFlipConfig, device
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    bin_perm = torch.tensor(_COLOR_FLIP_BIN_PERM, dtype=torch.long, device=device)
    glob_mult = torch.ones(19, dtype=torch.float32, device=device)
    for idx in _COLOR_FLIP_GLOB_NEG_IDX:
        glob_mult[idx] = -1.0
    gtgt_perm_list = list(range(GLOBAL_TARGETS_NC_CHANNELS))
    for a, b in _COLOR_FLIP_GTGT_SWAP_PAIRS:
        gtgt_perm_list[a], gtgt_perm_list[b] = b, a
    gtgt_perm = torch.tensor(gtgt_perm_list, dtype=torch.long, device=device)
    gtgt_flip_mult = torch.ones(GLOBAL_TARGETS_NC_CHANNELS, dtype=torch.float32, device=device)
    for idx in _COLOR_FLIP_GTGT_NEG_IDX:
        gtgt_flip_mult[idx] = -1.0
    gtgt_orig_mult: Optional[torch.Tensor] = None
    if config.policy_mode == "disable":
        # Preserve exact 1.0x Value:Policy loss ratio, policy gradient scale, optimistic policy
        # weights, and logged p0loss/p1loss/pacc1/ptentr when policy is disabled on the flipped half.
        gtgt_orig_mult = torch.ones(GLOBAL_TARGETS_NC_CHANNELS, dtype=torch.float32, device=device)
        gtgt_orig_mult[26] = 2.0
        gtgt_orig_mult[28] = 2.0
        gtgt_flip_mult[26] = 0.0
        gtgt_flip_mult[28] = 0.0
    return bin_perm, glob_mult, gtgt_orig_mult, gtgt_perm, gtgt_flip_mult


def _interleave_pairs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack((a, b), dim=1).reshape(a.shape[0] * 2, *a.shape[1:])


def apply_color_flip_batch(
    binary_nchw: torch.Tensor,
    global_nc: torch.Tensor,
    policy_ncmove: torch.Tensor,
    global_targets_nc: torch.Tensor,
    score_distr_n: torch.Tensor,
    value_targets_nchw: torch.Tensor,
    qvalue_ncmove: Optional[torch.Tensor],
    config: ColorFlipConfig,
    color_flip_tensors: Optional[
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]
    ] = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Emit exact interleaved pairs (s_i, flip(s_i)) on the tensors' device.

    Runs after unpackbits, apply_history_matrices, and apply_symmetry so each pair shares the exact
    same symmetry and history-dropout mask. Sets unused V7 binary plane 8 to plane 0 (on-board mask,
    0 off-board) on flipped rows, keeping v17 export 100% compatible (plane 8 is always 0 at inference).
    """
    assert config.mode == "plane8", f"Expected color_flip mode='plane8', got {config.mode!r}"
    assert binary_nchw.shape[1] == 22, f"Expected 22 binary features, got {binary_nchw.shape[1]}"
    assert global_nc.shape[1] == 19, f"Expected 19 global features, got {global_nc.shape[1]}"
    assert global_targets_nc.shape[1] == GLOBAL_TARGETS_NC_CHANNELS, (
        f"Expected {GLOBAL_TARGETS_NC_CHANNELS} global targets, got {global_targets_nc.shape[1]}"
    )

    if color_flip_tensors is None:
        color_flip_tensors = _build_color_flip_tensors(config, binary_nchw.device)
    bin_perm, glob_mult, gtgt_orig_mult, gtgt_perm, gtgt_flip_mult = color_flip_tensors

    bin_flip = binary_nchw.index_select(1, bin_perm)
    glob_flip = global_nc * glob_mult
    # Out-of-place multiply so the caller's global_targets_nc tensor is never mutated in place.
    gtgt_orig = global_targets_nc * gtgt_orig_mult if gtgt_orig_mult is not None else global_targets_nc
    gtgt_flip = global_targets_nc.index_select(1, gtgt_perm) * gtgt_flip_mult
    score_distr_flip = torch.flip(score_distr_n, dims=[1])
    value_targets_flip = -value_targets_nchw

    out_bin = _interleave_pairs(binary_nchw, bin_flip)
    out_glob = _interleave_pairs(global_nc, glob_flip)
    out_pol = _interleave_pairs(policy_ncmove, policy_ncmove)
    out_gtgt = _interleave_pairs(gtgt_orig, gtgt_flip)
    out_sd = _interleave_pairs(score_distr_n, score_distr_flip)
    out_val = _interleave_pairs(value_targets_nchw, value_targets_flip)
    if qvalue_ncmove is not None:
        out_q = _interleave_pairs(qvalue_ncmove, torch.zeros_like(qvalue_ncmove))
    else:
        out_q = None
    return out_bin, out_glob, out_pol, out_gtgt, out_sd, out_val, out_q


def read_npz_training_data(
    npz_files,
    batch_size: int,
    world_size: int,
    rank: int,
    pos_len: int,
    device,
    randomize_symmetries: bool,
    include_meta: bool,
    model_config: modelconfigs.ModelConfig,
    prefetch_depth: int = 1,
    afterstate_s0_config=None,
    color_flip_config: Optional[ColorFlipConfig] = None,
):
    num_bin_features = modelconfigs.get_num_bin_input_features(model_config)
    num_global_features = modelconfigs.get_num_global_input_features(model_config)

    use_color_flip = color_flip_config is not None and color_flip_config.is_enabled()
    if use_color_flip:
        assert afterstate_s0_config is None, "color_flip_config and afterstate_s0_config are mutually exclusive"
        assert not include_meta, "color_flip_config is not supported together with metadata_encoder"
        assert batch_size % 2 == 0, f"color_flip_config requires even batch_size, got {batch_size}"
        assert num_bin_features == 22, f"color_flip_config requires 22 binary features, got {num_bin_features}"
        assert num_global_features == 19, f"color_flip_config requires 19 global features, got {num_global_features}"

    if not npz_files:
        return

    rand = np.random.default_rng(seed=list(os.urandom(12)))
    from . import perf_config
    from .trainloop_helpers import is_async_prefetch_worker
    use_async_stream = is_async_prefetch_worker() and torch.device(device).type == "cuda"
    prefetch_stream = torch.cuda.Stream(device=device) if use_async_stream else None
    num_pin_slots = 4
    pinned_slots = [{} for _ in range(num_pin_slots)] if use_async_stream else None
    slot_h2d_events = [None] * num_pin_slots if use_async_stream else None
    slot_idx = 0

    def transfer(slot_dict, key: str, np_arr):
        src = torch.from_numpy(np_arr)
        if not use_async_stream:
            return src.to(device)
        buf = slot_dict.get(key)
        if buf is None or buf.shape != src.shape or buf.dtype != src.dtype:
            buf = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
            slot_dict[key] = buf
        buf.copy_(src)
        return buf.to(device, non_blocking=True)

    def transfer_varlen(slot_dict, key: str, np_arr, max_len: int):
        src = torch.from_numpy(np_arr)
        if not use_async_stream:
            return src.to(device)
        buf = slot_dict.get(key)
        if buf is None or buf.numel() < max_len or buf.dtype != src.dtype:
            buf = torch.empty(max_len, dtype=src.dtype, pin_memory=True)
            slot_dict[key] = buf
        view = buf[:src.numel()]
        view.copy_(src)
        return view.to(device, non_blocking=True)

    precompute_packed_tokens = (
        torch.device(device).type == "cuda"
        and perf_config.get_setting("KATAGO_PACKED_TOKENS") != "0"
    )
    seq_len_full = pos_len * pos_len

    # Version 16 always predicts q values; version 17+ does so only when configured.
    include_qvalues = model_config["version"] == 16 or (
        model_config["version"] >= 17 and bool(model_config.get("predict_q_values"))
    )

    use_gpu_unpackbits = (
        torch.device(device).type == "cuda"
        and os.environ.get("KATAGO_GPU_UNPACKBITS", "1") != "0"
    )

    def load_npz_file(npz_file):
        # Select only THIS rank's rows up front, while the arrays are still in
        # their compact on-disk dtypes (packed bits / int8 / int16), so the
        # expensive unpackbits + float32 expansion runs on 1/world_size of the
        # data rather than the whole shard in every rank.
        need_q_for_s0 = afterstate_s0_config is not None
        needed_keys = {
            "binaryInputNCHWPacked",
            "globalInputNC",
            "policyTargetsNCMove",
            "globalTargetsNC",
            "scoreDistrN",
            "valueTargetsNCHW",
        }
        if include_meta:
            needed_keys.add("metadataInputNC")
        if include_qvalues or need_q_for_s0:
            needed_keys.add("qValueTargetsNCMove")

        fast_npz = _fast_load_npz_selected(npz_file, needed_keys)
        if fast_npz is None and _isal_zlib is None and os.environ.get("KATAGO_FAST_ISAL_NPZ", "1") != "0":
            logging.warning("KATAGO_FAST_ISAL_NPZ is enabled but python-isal is not installed; falling back to slow stdlib np.load")
        with (contextlib.nullcontext(fast_npz) if fast_npz is not None else np.load(npz_file)) as npz:
            raw_batch_size = batch_size // 2 if (afterstate_s0_config is not None or use_color_flip) else batch_size
            num_samples = npz["globalInputNC"].shape[0]
            num_whole_steps = num_samples // (raw_batch_size * world_size)
            used = num_whole_steps * world_size * raw_batch_size

            def select_rank_rows(arr):
                arr = arr[:used]
                rest = arr.shape[1:]
                arr = arr.reshape(num_whole_steps, world_size, raw_batch_size, *rest)
                arr = arr[:, rank]
                out = np.ascontiguousarray(arr.reshape(num_whole_steps * raw_batch_size, *rest))
                if not out.flags.writeable:
                    out = out.copy()
                return out

            binaryInputNCHWPacked = select_rank_rows(npz["binaryInputNCHWPacked"])
            globalInputNC = select_rank_rows(npz["globalInputNC"])
            if use_gpu_unpackbits:
                policyTargetsNCMove = select_rank_rows(npz["policyTargetsNCMove"])
                globalTargetsNC = pad_global_targets_nc(select_rank_rows(npz["globalTargetsNC"]))
                scoreDistrN = select_rank_rows(npz["scoreDistrN"])
                valueTargetsNCHW = select_rank_rows(npz["valueTargetsNCHW"])
            else:
                policyTargetsNCMove = select_rank_rows(npz["policyTargetsNCMove"]).astype(np.float32)
                globalTargetsNC = pad_global_targets_nc(select_rank_rows(npz["globalTargetsNC"]))
                scoreDistrN = select_rank_rows(npz["scoreDistrN"]).astype(np.float32)
                valueTargetsNCHW = select_rank_rows(npz["valueTargetsNCHW"]).astype(np.float32)
            if include_meta:
                metadataInputNC = select_rank_rows(npz["metadataInputNC"]).astype(np.float32)
            else:
                metadataInputNC = None
            if include_qvalues or need_q_for_s0:
                qValueTargetsRaw = select_rank_rows(npz["qValueTargetsNCMove"])
                qValueTargetsNCMove = qValueTargetsRaw.astype(np.float32) if (include_qvalues and not need_q_for_s0) else None
            else:
                qValueTargetsRaw = None
                qValueTargetsNCMove = None
        del fast_npz, npz

        if afterstate_s0_config is not None:
            assert not include_meta, "afterstate_s0_config is not supported together with metadata_encoder"
            assert pos_len == 19, f"afterstate_s0_config requires pos_len == 19, got {pos_len}"
            assert batch_size % 2 == 0, f"afterstate_s0_config requires even batch_size, got {batch_size}"
            from . import afterstate_s0
            (
                binaryInputNCHWPacked,
                globalInputNC,
                policyTargetsNCMove,
                globalTargetsNC,
                scoreDistrN,
                valueTargetsNCHW,
                qValueTargetsNCMove,
            ) = afterstate_s0.augment_shard_with_s0(
                binaryInputNCHWPacked,
                globalInputNC,
                policyTargetsNCMove,
                globalTargetsNC,
                scoreDistrN,
                valueTargetsNCHW,
                qValueTargetsRaw,
                include_qvalues=include_qvalues,
                config=afterstate_s0_config,
                rand=np.random.default_rng(seed=list(os.urandom(12))),
            )
        del qValueTargetsRaw

        if use_gpu_unpackbits:
            assert binaryInputNCHWPacked.ndim == 3
            assert binaryInputNCHWPacked.shape[1] == num_bin_features
            assert binaryInputNCHWPacked.shape[2] == (pos_len * pos_len + 7) // 8
            assert globalInputNC.shape[1] == num_global_features
            return (npz_file, binaryInputNCHWPacked, globalInputNC, policyTargetsNCMove, globalTargetsNC, scoreDistrN, valueTargetsNCHW, metadataInputNC, qValueTargetsNCMove)

        binaryInputNCHW = np.unpackbits(binaryInputNCHWPacked,axis=2)
        assert len(binaryInputNCHW.shape) == 3
        assert binaryInputNCHW.shape[2] == ((pos_len * pos_len + 7) // 8) * 8
        binaryInputNCHW = binaryInputNCHW[:,:,:pos_len*pos_len]
        binaryInputNCHW = np.reshape(binaryInputNCHW, (
            binaryInputNCHW.shape[0], binaryInputNCHW.shape[1], pos_len, pos_len
        )).astype(np.float32)

        assert binaryInputNCHW.shape[1] == num_bin_features
        assert globalInputNC.shape[1] == num_global_features
        return (npz_file, binaryInputNCHW, globalInputNC, policyTargetsNCMove, globalTargetsNC, scoreDistrN, valueTargetsNCHW, metadataInputNC, qValueTargetsNCMove)

    # Prefetch up to prefetch_depth files *ahead* of the one currently being
    # consumed, so the GPU does not stall at a file boundary waiting on disk +
    # decompress + unpackbits for the next shard.
    # Each in-flight file holds its full expanded (float32) arrays in RAM,
    # so memory scales linearly with prefetch_depth
    # (times world_size, since every rank loads each file).
    prefetch_depth = max(1, prefetch_depth)
    try:
        with (torch.cuda.stream(prefetch_stream) if use_async_stream else contextlib.nullcontext()):
            (h_base, h_builder) = build_history_matrices(model_config, device)
            gpu_bit_shifts = (
                torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=device)
                if use_gpu_unpackbits
                else None
            )
            color_flip_tensors = (
                _build_color_flip_tensors(color_flip_config, device)
                if use_color_flip
                else None
            )
        with ThreadPoolExecutor(max_workers=prefetch_depth) as executor:
            # Keep a queue of in-flight loads: the head is the file being consumed,
            # and up to prefetch_depth more are loading/loaded behind it.
            pending = deque()
            next_index = 0
            while next_index < len(npz_files) and len(pending) <= prefetch_depth:
                pending.append(executor.submit(load_npz_file, npz_files[next_index]))
                next_index += 1

            while pending:
                future = pending.popleft()
                (npz_file, binaryInputNCHW, globalInputNC, policyTargetsNCMove, globalTargetsNC, scoreDistrN, valueTargetsNCHW, metadataInputNC, qValueTargetsNCMove) = future.result()

                # The arrays already hold only this rank's rows (selected in load_npz_file).
                # For color_flip, each raw batch of batch_size // 2 is doubled on device into batch_size.
                step_read_batch_size = batch_size // 2 if use_color_flip else batch_size
                num_whole_steps = binaryInputNCHW.shape[0] // step_read_batch_size

                logging.info(f"Beginning {npz_file} with {num_whole_steps * world_size} usable batches, my rank is {rank}")

                # Top the pipeline back up so prefetch_depth files stay in flight.
                if next_index < len(npz_files):
                    logging.info(f"Preloading {npz_files[next_index]} while processing this file")
                    pending.append(executor.submit(load_npz_file, npz_files[next_index]))
                    next_index += 1

                for n in range(num_whole_steps):
                    start = n * step_read_batch_size
                    end = start + step_read_batch_size

                    symm = int(rand.integers(0, 8)) if randomize_symmetries else 0
                    packed_index_np = None
                    cu_seqlens_np = None
                    if precompute_packed_tokens:
                        if use_gpu_unpackbits:
                            mask_nhw = np.unpackbits(
                                binaryInputNCHW[start:end, 0, :], axis=1
                            )[:, :seq_len_full].reshape(step_read_batch_size, pos_len, pos_len)
                        else:
                            mask_nhw = binaryInputNCHW[start:end, 0] > 0.5
                        if use_color_flip:
                            mask_nhw = np.repeat(mask_nhw, 2, axis=0)
                        packed_index_np, cu_seqlens_np = _compute_packed_layout_np(mask_nhw, symm)

                    slot_dict = None
                    if use_async_stream:
                        slot = slot_idx % num_pin_slots
                        ev_prev = slot_h2d_events[slot]
                        if ev_prev is not None:
                            ev_prev.synchronize()
                        slot_dict = pinned_slots[slot]

                    with (torch.cuda.stream(prefetch_stream) if use_async_stream else contextlib.nullcontext()):
                        batch_binaryInputNCHW = transfer(slot_dict, "bin", binaryInputNCHW[start:end])
                        batch_globalInputNC = transfer(slot_dict, "glob", globalInputNC[start:end])
                        batch_policyTargetsNCMove = transfer(slot_dict, "pol", policyTargetsNCMove[start:end])
                        batch_globalTargetsNC = transfer(slot_dict, "gtgt", globalTargetsNC[start:end])
                        batch_scoreDistrN = transfer(slot_dict, "sdist", scoreDistrN[start:end])
                        batch_valueTargetsNCHW = transfer(slot_dict, "vtgt", valueTargetsNCHW[start:end])
                        if include_meta:
                            batch_metadataInputNC = transfer(slot_dict, "meta", metadataInputNC[start:end])
                        if include_qvalues:
                            batch_qValueTargetsNCMove = transfer(slot_dict, "qval", qValueTargetsNCMove[start:end])
                        if precompute_packed_tokens:
                            batch_packedIndex = transfer_varlen(
                                slot_dict, "pidx", packed_index_np, batch_size * seq_len_full
                            )
                            batch_packedCuSeqlens = transfer(slot_dict, "pcu", cu_seqlens_np)
                        if use_async_stream:
                            slot_h2d_events[slot] = prefetch_stream.record_event()
                            slot_idx += 1

                        if use_gpu_unpackbits:
                            b_sz, c_bin, _ = batch_binaryInputNCHW.shape
                            batch_binaryInputNCHW = (
                                ((batch_binaryInputNCHW.unsqueeze(-1) >> gpu_bit_shifts) & 1)
                                .reshape(b_sz, c_bin, -1)[:, :, : pos_len * pos_len]
                                .reshape(b_sz, c_bin, pos_len, pos_len)
                                .to(torch.float32)
                            )

                        (batch_binaryInputNCHW, batch_globalInputNC) = apply_history_matrices(
                            model_config, batch_binaryInputNCHW, batch_globalInputNC, batch_globalTargetsNC, h_base, h_builder
                        )

                        if randomize_symmetries:
                            batch_binaryInputNCHW = apply_symmetry(batch_binaryInputNCHW, symm)
                            batch_policyTargetsNCMove = apply_symmetry_policy(batch_policyTargetsNCMove, symm, pos_len)
                            batch_valueTargetsNCHW = apply_symmetry(batch_valueTargetsNCHW, symm)
                            if include_qvalues:
                                batch_qValueTargetsNCMove = apply_symmetry_policy(batch_qValueTargetsNCMove, symm, pos_len)

                        batch_policyTargetsNCMove = batch_policyTargetsNCMove.to(torch.float32)
                        batch_scoreDistrN = batch_scoreDistrN.to(torch.float32)
                        batch_valueTargetsNCHW = batch_valueTargetsNCHW.to(torch.float32)

                        if use_color_flip:
                            (
                                batch_binaryInputNCHW,
                                batch_globalInputNC,
                                batch_policyTargetsNCMove,
                                batch_globalTargetsNC,
                                batch_scoreDistrN,
                                batch_valueTargetsNCHW,
                                batch_qValueTargetsNCMove,
                            ) = apply_color_flip_batch(
                                batch_binaryInputNCHW,
                                batch_globalInputNC,
                                batch_policyTargetsNCMove,
                                batch_globalTargetsNC,
                                batch_scoreDistrN,
                                batch_valueTargetsNCHW,
                                batch_qValueTargetsNCMove if include_qvalues else None,
                                color_flip_config,
                                color_flip_tensors=color_flip_tensors,
                            )

                        if precompute_packed_tokens:
                            batch_packedPos = torch.stack(
                                [batch_packedIndex % seq_len_full, batch_packedIndex // seq_len_full]
                            ).to(torch.int32)

                        batch_binaryInputNCHW = batch_binaryInputNCHW.contiguous()
                        batch_policyTargetsNCMove = batch_policyTargetsNCMove.contiguous()
                        batch_scoreDistrN = batch_scoreDistrN.contiguous()
                        batch_valueTargetsNCHW = batch_valueTargetsNCHW.contiguous()
                        if include_qvalues:
                            batch_qValueTargetsNCMove = batch_qValueTargetsNCMove.contiguous()
                        ready_ev = prefetch_stream.record_event() if use_async_stream else None

                    batch = dict(
                        binaryInputNCHW = batch_binaryInputNCHW,
                        globalInputNC = batch_globalInputNC,
                        policyTargetsNCMove = batch_policyTargetsNCMove,
                        globalTargetsNC = batch_globalTargetsNC,
                        scoreDistrN = batch_scoreDistrN,
                        valueTargetsNCHW = batch_valueTargetsNCHW,
                    )
                    if precompute_packed_tokens:
                        batch["packedIndex"] = batch_packedIndex
                        batch["packedPos"] = batch_packedPos
                        batch["packedCuSeqlens"] = batch_packedCuSeqlens
                    if include_meta:
                        batch["metadataInputNC"] = batch_metadataInputNC
                    if include_qvalues:
                        batch["qValueTargetsNCMove"] = batch_qValueTargetsNCMove
                    if ready_ev is not None:
                        batch["_katago_ready_event"] = ready_ev

                    yield batch
    finally:
        if prefetch_stream is not None:
            prefetch_stream.synchronize()
        if slot_h2d_events is not None:
            for ev in slot_h2d_events:
                if ev is not None:
                    ev.synchronize()


def _apply_symmetry_np(arr: np.ndarray, symm: int) -> np.ndarray:
    """NumPy equivalent of apply_symmetry for (..., W, W) arrays."""
    if symm == 0:
        return arr
    if symm == 1:
        return np.flip(arr.swapaxes(-2, -1), axis=-2)
    if symm == 2:
        return np.flip(arr, axis=(-1, -2))
    if symm == 3:
        return np.flip(arr.swapaxes(-2, -1), axis=-1)
    if symm == 4:
        return arr.swapaxes(-2, -1)
    if symm == 5:
        return np.flip(arr, axis=-1)
    if symm == 6:
        return np.flip(arr.swapaxes(-2, -1), axis=(-1, -2))
    if symm == 7:
        return np.flip(arr, axis=-2)
    raise ValueError(f"Invalid symm: {symm}")


def _compute_packed_layout_np(mask_nhw: np.ndarray, symm: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute on-board token indices and cu_seqlens on CPU without GPU nonzero() sync."""
    B, H, W = mask_nhw.shape
    S = H * W
    m = np.ascontiguousarray(_apply_symmetry_np(mask_nhw, symm)).reshape(B, S)
    packed_index = np.flatnonzero(m.reshape(-1)).astype(np.int64)
    cu_seqlens = np.empty(B + 1, dtype=np.int32)
    cu_seqlens[0] = 0
    np.cumsum(m.sum(axis=1, dtype=np.int32), out=cu_seqlens[1:])
    return packed_index, cu_seqlens


def apply_symmetry_policy(tensor, symm, pos_len):
    """Same as apply_symmetry but also handles the pass index"""
    batch_size = tensor.shape[0]
    channels = tensor.shape[1]
    tensor_without_pass = tensor[:,:,:-1].view((batch_size, channels, pos_len, pos_len))
    tensor_transformed = apply_symmetry(tensor_without_pass, symm)
    return torch.cat((
        tensor_transformed.reshape(batch_size, channels, pos_len*pos_len),
        tensor[:,:,-1:]
    ), dim=2)

def apply_symmetry(tensor, symm):
    """
    Apply a symmetry operation to the given tensor.

    Args:
        tensor (torch.Tensor): Tensor to be rotated. (..., W, W)
        symm (int):
            0, 1, 2, 3: Rotation by symm * pi / 2 radians.
            4, 5, 6, 7: Mirror symmetry on top of rotation.
    """
    assert tensor.shape[-1] == tensor.shape[-2]

    if symm == 0:
        return tensor
    if symm == 1:
        return tensor.transpose(-2, -1).flip(-2)
    if symm == 2:
        return tensor.flip(-1).flip(-2)
    if symm == 3:
        return tensor.transpose(-2, -1).flip(-1)
    if symm == 4:
        return tensor.transpose(-2, -1)
    if symm == 5:
        return tensor.flip(-1)
    if symm == 6:
        return tensor.transpose(-2, -1).flip(-1).flip(-2)
    if symm == 7:
        return tensor.flip(-2)


def build_history_matrices(model_config: modelconfigs.ModelConfig, device):
    num_bin_features = modelconfigs.get_num_bin_input_features(model_config)
    assert num_bin_features == 22, "Currently this code is hardcoded for this many features"

    h_base = torch.diag(
        torch.tensor(
            [
                1.0,  # 0
                1.0,  # 1
                1.0,  # 2
                1.0,  # 3
                1.0,  # 4
                1.0,  # 5
                1.0,  # 6
                1.0,  # 7
                1.0,  # 8
                0.0,  # 9   Location of move 1 turn ago
                0.0,  # 10  Location of move 2 turns ago
                0.0,  # 11  Location of move 3 turns ago
                0.0,  # 12  Location of move 4 turns ago
                0.0,  # 13  Location of move 5 turns ago
                1.0,  # 14  Ladder-threatened stone
                0.0,  # 15  Ladder-threatened stone, 1 turn ago
                0.0,  # 16  Ladder-threatened stone, 2 turns ago
                1.0,  # 17
                1.0,  # 18
                1.0,  # 19
                1.0,  # 20
                1.0,  # 21
            ],
            device=device,
            requires_grad=False,
        )
    )
    # Because we have ladder features that express past states rather than past diffs,
    # the most natural encoding when we have no history is that they were always the
    # same, rather than that they were all zero. So rather than zeroing them we have no
    # history, we add entries in the matrix to copy them over.
    # By default, without history, the ladder features 15 and 16 just copy over from 14.
    h_base[14, 15] = 1.0
    h_base[14, 16] = 1.0

    h0 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    # When have the prev move, we enable feature 9 and 15
    h0[9, 9] = 1.0  # Enable 9 -> 9
    h0[14, 15] = -1.0  # Stop copying 14 -> 15
    h0[14, 16] = -1.0  # Stop copying 14 -> 16
    h0[15, 15] = 1.0  # Enable 15 -> 15
    h0[15, 16] = 1.0  # Start copying 15 -> 16

    h1 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    # When have the prevprev move, we enable feature 10 and 16
    h1[10, 10] = 1.0  # Enable 10 -> 10
    h1[15, 16] = -1.0  # Stop copying 15 -> 16
    h1[16, 16] = 1.0  # Enable 16 -> 16

    h2 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    h2[11, 11] = 1.0

    h3 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    h3[12, 12] = 1.0

    h4 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    h4[13, 13] = 1.0

    # (1, n_bin, n_bin)
    h_base = h_base.reshape((1, num_bin_features, num_bin_features))
    # (5, n_bin, n_bin)
    h_builder = torch.stack((h0, h1, h2, h3, h4), dim=0)

    return (h_base, h_builder)


def apply_history_matrices(model_config, batch_binaryInputNCHW, batch_globalInputNC, batch_globalTargetsNC, h_base, h_builder):
    num_global_features = modelconfigs.get_num_global_input_features(model_config)
    # include_history = batch_globalTargetsNC[:,36:41]
    should_stop_history = torch.rand_like(batch_globalTargetsNC[:,36:41]) >= 0.98
    include_history = (torch.cumsum(should_stop_history,axis=1,dtype=torch.float32) <= 0.1).to(torch.float32)

    # include_history: (N, 5)
    # bi * ijk -> bjk, (N, 5) * (5, n_bin, n_bin) -> (N, n_bin, n_bin)
    h_matrix = h_base + torch.einsum("bi,ijk->bjk", include_history, h_builder)


    # batch_binaryInputNCHW: (N, n_bin_in, 19, 19)
    # h_matrix: (N, n_bin_in, n_bin_out)
    # Result: (N, n_bin_out, 19, 19)
    batch_binaryInputNCHW = torch.einsum("bijk,bil->bljk", batch_binaryInputNCHW, h_matrix)

    # First 5 global input features exactly correspond to include_history, pointwise multiply to
    # enable/disable them
    batch_globalInputNC = batch_globalInputNC * torch.nn.functional.pad(
        include_history, ((0, num_global_features - include_history.shape[1])), value=1.0
    )
    return batch_binaryInputNCHW, batch_globalInputNC
