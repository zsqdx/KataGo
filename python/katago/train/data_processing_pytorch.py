import ast
import contextlib
import logging
import os
import struct
import zipfile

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
                    elif info.compress_type == zipfile.ZIP_STORED:
                        raw = zf.read(info)
                    else:
                        return None
                    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
                        return None
                    ver = raw[6]
                    if ver == 1:
                        hlen = struct.unpack_from("<H", raw, 8)[0]
                        off = 10 + hlen
                        hdr = raw[10:off].decode("latin1")
                    elif ver in (2, 3):
                        hlen = struct.unpack_from("<I", raw, 8)[0]
                        off = 12 + hlen
                        hdr = raw[12:off].decode("latin1")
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
):
    rand = np.random.default_rng(seed=list(os.urandom(12)))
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
        and os.environ.get("KATAGO_PACKED_TOKENS", "1") != "0"
    )
    seq_len_full = pos_len * pos_len

    num_bin_features = modelconfigs.get_num_bin_input_features(model_config)
    num_global_features = modelconfigs.get_num_global_input_features(model_config)
    with (torch.cuda.stream(prefetch_stream) if use_async_stream else contextlib.nullcontext()):
        (h_base,h_builder) = build_history_matrices(model_config, device)

    # Version 16 always predicts q values; version 17+ does so only when configured.
    include_qvalues = model_config["version"] == 16 or (
        model_config["version"] >= 17 and bool(model_config.get("predict_q_values"))
    )

    use_gpu_unpackbits = (
        torch.device(device).type == "cuda"
        and os.environ.get("KATAGO_GPU_UNPACKBITS", "1") != "0"
    )
    gpu_bit_shifts = (
        torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=device)
        if use_gpu_unpackbits
        else None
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
            raw_batch_size = batch_size // 2 if afterstate_s0_config is not None else batch_size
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

    if not npz_files:
        return

    # Prefetch up to prefetch_depth files *ahead* of the one currently being
    # consumed, so the GPU does not stall at a file boundary waiting on disk +
    # decompress + unpackbits for the next shard.
    # Each in-flight file holds its full expanded (float32) arrays in RAM,
    # so memory scales linearly with prefetch_depth
    # (times world_size, since every rank loads each file).
    prefetch_depth = max(1, prefetch_depth)
    try:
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

                # The arrays already hold only this rank's rows (selected in load_npz_file),
                # so the first dim is num_whole_steps * batch_size.
                num_whole_steps = binaryInputNCHW.shape[0] // batch_size

                logging.info(f"Beginning {npz_file} with {num_whole_steps * world_size} usable batches, my rank is {rank}")

                # Top the pipeline back up so prefetch_depth files stay in flight.
                if next_index < len(npz_files):
                    logging.info(f"Preloading {npz_files[next_index]} while processing this file")
                    pending.append(executor.submit(load_npz_file, npz_files[next_index]))
                    next_index += 1

                for n in range(num_whole_steps):
                    start = n * batch_size
                    end = start + batch_size

                    symm = int(rand.integers(0, 8)) if randomize_symmetries else 0
                    packed_index_np = None
                    cu_seqlens_np = None
                    if precompute_packed_tokens:
                        if use_gpu_unpackbits:
                            mask_nhw = np.unpackbits(
                                binaryInputNCHW[start:end, 0, :], axis=1
                            )[:, :seq_len_full].reshape(batch_size, pos_len, pos_len)
                        else:
                            mask_nhw = binaryInputNCHW[start:end, 0] > 0.5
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

                        if precompute_packed_tokens:
                            batch_packedPos = torch.stack(
                                [batch_packedIndex % seq_len_full, batch_packedIndex // seq_len_full]
                            ).to(torch.int32)

                        batch_binaryInputNCHW = batch_binaryInputNCHW.contiguous()
                        batch_policyTargetsNCMove = batch_policyTargetsNCMove.to(torch.float32, memory_format=torch.contiguous_format)
                        batch_scoreDistrN = batch_scoreDistrN.to(torch.float32, memory_format=torch.contiguous_format)
                        batch_valueTargetsNCHW = batch_valueTargetsNCHW.to(torch.float32, memory_format=torch.contiguous_format)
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
