#!/usr/bin/env python3
"""Load an official KataGo .bin / .bin.gz model into PyTorch Model and evaluate on .npz datasets.

Supports KataGo v11-v17 binary (and ASCII) models, including:
  - Nested bottleneck transformer blocks (b10c384h6nbttflrs-fson-silu, etc.) with dynamic
    per-block pruned FFN widths (-prune-dead-ffn-channels)
  - Standard transformer blocks (attnrope, ffnsg, ffng), MHA & GQA, learnable & fixed RoPE
  - Conv / gpool / nested bottleneck residual blocks
  - BatchNorm (NormMask with fixscale/fixup/fixscaleonenorm/bnorm/brenorm), BiasMask, and
    trunk-final RMSNormMask (non-spatial and spatial)
  - Policy head 1/2/4 exported output channels ([0], [0, 5], or [0, 5, 6, 7])
  - Value head 6-channel misc split (linear_miscvaluehead[0:4] + linear_moremiscvaluehead[0:2])
  - Optional SGF metadata encoder

Evaluates on KataGo .npz validation/holdout datasets using KataGo's exact Metrics formulas,
clearly distinguishing exact exported-head metrics from training-only auxiliary heads that are
not present in .bin.gz files.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure repo's python/ directory is on sys.path regardless of CWD.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PYTHON_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "python"))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

import torch
import torch.nn
import torch.nn.functional
from torch.amp import autocast

from katago.train import data_processing_pytorch
from katago.train import modelconfigs
from katago.train.metrics_pytorch import Metrics, huber_loss
from katago.train.model_pytorch import (
    BiasMask,
    Model,
    NestedBottleneckResBlock,
    NestedBottleneckTransformerBlock,
    NormActConv,
    NormMask,
    PolicyHead,
    ResBlock,
    RMSNormMask,
    TransformerAttentionBlock,
    TransformerFFNBlock,
    ValueHead,
    precompute_freqs_cos_sin_2d,
)


# -----------------------------------------------------------------------------
# Activation mapping
# -----------------------------------------------------------------------------

ACTIVATION_KIND_TO_NAME = {
    "ACTIVATION_IDENTITY": "identity",
    "ACTIVATION_RELU": "relu",
    "ACTIVATION_MISH": "mish",
    "ACTIVATION_SILU": "silu",
}

ACTIVATION_KIND_TO_CLS = {
    "ACTIVATION_IDENTITY": torch.nn.Identity,
    "ACTIVATION_RELU": torch.nn.ReLU,
    "ACTIVATION_MISH": torch.nn.Mish,
    "ACTIVATION_SILU": torch.nn.SiLU,
}


# -----------------------------------------------------------------------------
# Parsed .bin / .bin.gz descriptors (mirroring cpp/neuralnet/desc.cpp)
# -----------------------------------------------------------------------------

@dataclass
class ConvDesc:
    name: str
    diamy: int
    diamx: int
    in_channels: int
    out_channels: int
    dilation_y: int
    dilation_x: int
    weight: np.ndarray  # (out_channels, in_channels, diamy, diamx) float32


@dataclass
class BNDesc:
    name: str
    num_channels: int
    epsilon: float
    has_scale: bool
    has_bias: bool
    mean: np.ndarray      # (C,) float32
    variance: np.ndarray  # (C,) float32
    scale: np.ndarray     # (C,) float32
    bias: np.ndarray      # (C,) float32


@dataclass
class ActivationDesc:
    name: str
    kind: str  # ACTIVATION_IDENTITY / ACTIVATION_RELU / ACTIVATION_MISH / ACTIVATION_SILU


@dataclass
class MatMulDesc:
    name: str
    in_channels: int
    out_channels: int
    weight: np.ndarray  # (out_channels, in_channels) float32


@dataclass
class MatBiasDesc:
    name: str
    num_channels: int
    bias: np.ndarray  # (out_channels,) float32


@dataclass
class RMSNormDesc:
    name: str
    num_channels: int
    epsilon: float
    spatial: bool
    cgroup_size: int
    gamma: np.ndarray  # (C,) float32
    beta: np.ndarray   # (C,) float32


@dataclass
class TransformerRMSNormDesc:
    name: str
    num_channels: int
    epsilon: float
    weight: np.ndarray  # (C,) float32


@dataclass
class MetadataEncoderDesc:
    name: str
    c_input: int
    mul1: MatMulDesc
    bias1: MatBiasDesc
    act1: ActivationDesc
    mul2: MatMulDesc
    bias2: MatBiasDesc
    act2: ActivationDesc
    mul3: MatMulDesc


@dataclass
class OrdinaryBlockDesc:
    name: str
    pre_bn: BNDesc
    pre_act: ActivationDesc
    reg_conv: ConvDesc
    mid_bn: BNDesc
    mid_act: ActivationDesc
    final_conv: ConvDesc
    kind: str = "ordinary_block"


@dataclass
class GPoolBlockDesc:
    name: str
    pre_bn: BNDesc
    pre_act: ActivationDesc
    reg_conv: ConvDesc
    gpool_conv: ConvDesc
    gpool_bn: BNDesc
    gpool_act: ActivationDesc
    gpool_linear: MatMulDesc
    mid_bn: BNDesc
    mid_act: ActivationDesc
    final_conv: ConvDesc
    kind: str = "gpool_block"


@dataclass
class NestedBottleneckBlockDesc:
    name: str
    num_blocks: int
    pre_bn: BNDesc
    pre_act: ActivationDesc
    pre_conv: ConvDesc
    blocks: List[Any]
    post_bn: BNDesc
    post_act: ActivationDesc
    post_conv: ConvDesc
    kind: str = "nested_bottleneck_block"


@dataclass
class TransformerAttentionDesc:
    name: str
    num_heads: int
    num_kv_heads: int
    q_head_dim: int
    v_head_dim: int
    use_rope: bool
    learnable_rope: bool
    pre_ln: TransformerRMSNormDesc
    q_proj: MatMulDesc
    k_proj: MatMulDesc
    v_proj: MatMulDesc
    out_proj: MatMulDesc
    rope_freqs: Optional[np.ndarray]  # (num_kv_heads, q_head_dim // 2, 2) float32
    rope_theta: Optional[float]
    use_qk_norm: bool = False
    q_norm: Optional[TransformerRMSNormDesc] = None
    k_norm: Optional[TransformerRMSNormDesc] = None
    kind: str = "transformer_attention_block"


@dataclass
class TransformerFFNDesc:
    name: str
    num_channels: int
    ffn_channels: int
    use_swiglu: bool
    pre_ln: TransformerRMSNormDesc
    linear1: MatMulDesc
    linear_gate: Optional[MatMulDesc]
    linear2: MatMulDesc
    kind: str = "transformer_ffn_block"


@dataclass
class TrunkDesc:
    name: str
    num_blocks: int
    trunk_num_channels: int
    mid_num_channels: int
    regular_num_channels: int
    dilated_num_channels: int
    gpool_num_channels: int
    trunk_norm_kind: int  # 0 = standard BN/BiasMask, 1 = RMSNorm
    initial_conv: ConvDesc
    initial_matmul: MatMulDesc
    sgf_metadata_encoder: Optional[MetadataEncoderDesc]
    blocks: List[Any]
    trunk_tip_bn: Optional[BNDesc]
    trunk_tip_rmsnorm: Optional[RMSNormDesc]
    trunk_tip_act: ActivationDesc


@dataclass
class PolicyHeadDesc:
    name: str
    policy_out_channels: int
    p1_conv: ConvDesc
    g1_conv: ConvDesc
    g1_bn: BNDesc
    g1_act: ActivationDesc
    gpool_to_bias_mul: MatMulDesc
    p1_bn: BNDesc
    p1_act: ActivationDesc
    p2_conv: ConvDesc
    gpool_to_pass_mul: MatMulDesc
    gpool_to_pass_bias: Optional[MatBiasDesc]
    pass_act: Optional[ActivationDesc]
    gpool_to_pass_mul2: Optional[MatMulDesc]


@dataclass
class ValueHeadDesc:
    name: str
    v1_conv: ConvDesc
    v1_bn: BNDesc
    v1_act: ActivationDesc
    v2_mul: MatMulDesc
    v2_bias: MatBiasDesc
    v2_act: ActivationDesc
    v3_mul: MatMulDesc
    v3_bias: MatBiasDesc
    sv3_mul: MatMulDesc
    sv3_bias: MatBiasDesc
    v_ownership_conv: ConvDesc


@dataclass
class ModelDesc:
    name: str
    version: int
    num_bin_features: int
    num_global_features: int
    td_score_multiplier: float
    scoremean_multiplier: float
    scorestdev_multiplier: float
    lead_multiplier: float
    variance_time_multiplier: float
    shortterm_value_error_multiplier: float
    shortterm_score_error_multiplier: float
    meta_encoder_version: int
    prefer_pass_alive_under_suicide_rules: bool
    prefer_exclude_territory_adjacent_to_atari: bool
    trunk: TrunkDesc
    policy_head: PolicyHeadDesc
    value_head: ValueHeadDesc


# -----------------------------------------------------------------------------
# Binary / ASCII KataGo model stream reader
# -----------------------------------------------------------------------------

_WS_BYTES = frozenset((9, 10, 11, 12, 13, 32))  # \t \n \v \f \r ' '


class BinaryModelReader:
    """Sequential reader matching C++ istream >> + KataGo @BIN@ float32 blocks."""

    def __init__(self, data: bytes):
        self._buf = data
        self._len = len(data)
        self._pos = 0

    def _skip_ws(self) -> None:
        buf = self._buf
        n = self._len
        pos = self._pos
        ws = _WS_BYTES
        while pos < n and buf[pos] in ws:
            pos += 1
        self._pos = pos

    def read_token(self) -> str:
        self._skip_ws()
        buf = self._buf
        n = self._len
        pos = self._pos
        if pos >= n:
            raise EOFError("Unexpected EOF while reading token from model file")
        start = pos
        ws = _WS_BYTES
        while pos < n and buf[pos] not in ws:
            pos += 1
        self._pos = pos
        return buf[start:pos].decode("ascii")

    def read_int(self) -> int:
        tok = self.read_token()
        return int(tok)

    def read_float(self) -> float:
        tok = self.read_token()
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float header value: {tok!r}")
        return val

    def read_floats(self, count: int, context: str) -> np.ndarray:
        if count < 0:
            raise ValueError(f"{context}: negative float count {count}")
        self._skip_ws()
        pos = self._pos
        if self._buf[pos:pos + 5] == b"@BIN@":
            pos += 5
            nbytes = count * 4
            if pos + nbytes > self._len:
                raise EOFError(
                    f"{context}: expected {nbytes} bytes ({count} float32s) at offset {pos}, "
                    f"only {self._len - pos} bytes remain"
                )
            arr = np.frombuffer(self._buf, dtype="<f4", count=count, offset=pos).copy()
            self._pos = pos + nbytes
        else:
            # ASCII .txt / .txt.gz fallback
            arr = np.empty(count, dtype=np.float32)
            for i in range(count):
                arr[i] = float(self.read_token())
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{context}: NaN or Inf found in weights")
        return arr

    def assert_eof(self) -> None:
        self._skip_ws()
        if self._pos != self._len:
            rem = self._len - self._pos
            preview = self._buf[self._pos:self._pos + 64]
            raise ValueError(
                f"Expected EOF after parsing model, but {rem} trailing bytes remain: {preview!r}"
            )


def _read_model_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(path, "rb") as gz:
            return gz.read()
    with open(path, "rb") as f:
        return f.read()


def _parse_conv(reader: BinaryModelReader) -> ConvDesc:
    name = reader.read_token()
    diamy = reader.read_int()
    diamx = reader.read_int()
    in_channels = reader.read_int()
    out_channels = reader.read_int()
    dilation_y = reader.read_int()
    dilation_x = reader.read_int()
    if diamy <= 0 or diamx <= 0 or in_channels <= 0 or out_channels <= 0:
        raise ValueError(
            f"{name}: invalid conv dimensions ({diamy}, {diamx}, {in_channels}, {out_channels})"
        )
    if dilation_y != 1 or dilation_x != 1:
        raise ValueError(f"{name}: unsupported conv dilation ({dilation_y}, {dilation_x})")
    num_weights = diamy * diamx * in_channels * out_channels
    raw = reader.read_floats(num_weights, name)
    # File order: (y, x, ic, oc) -> PyTorch Conv2d order: (oc, ic, y, x)
    weight = np.ascontiguousarray(
        raw.reshape(diamy, diamx, in_channels, out_channels).transpose(3, 2, 0, 1)
    )
    return ConvDesc(
        name=name,
        diamy=diamy,
        diamx=diamx,
        in_channels=in_channels,
        out_channels=out_channels,
        dilation_y=dilation_y,
        dilation_x=dilation_x,
        weight=weight,
    )


def _parse_bn(reader: BinaryModelReader) -> BNDesc:
    name = reader.read_token()
    num_channels = reader.read_int()
    epsilon = reader.read_float()
    has_scale = reader.read_int() != 0
    has_bias = reader.read_int() != 0
    if num_channels < 1 or not (epsilon > 0.0):
        raise ValueError(f"{name}: invalid BN params num_channels={num_channels}, eps={epsilon}")
    mean = reader.read_floats(num_channels, name + ".mean")
    variance = reader.read_floats(num_channels, name + ".variance")
    if has_scale:
        scale = reader.read_floats(num_channels, name + ".scale")
    else:
        scale = np.ones(num_channels, dtype=np.float32)
    if has_bias:
        bias = reader.read_floats(num_channels, name + ".bias")
    else:
        bias = np.zeros(num_channels, dtype=np.float32)
    return BNDesc(
        name=name,
        num_channels=num_channels,
        epsilon=epsilon,
        has_scale=has_scale,
        has_bias=has_bias,
        mean=mean,
        variance=variance,
        scale=scale,
        bias=bias,
    )


def _parse_activation(reader: BinaryModelReader, version: int) -> ActivationDesc:
    name = reader.read_token()
    if version >= 11:
        kind = reader.read_token()
    else:
        kind = "ACTIVATION_RELU"
    if kind not in ACTIVATION_KIND_TO_NAME:
        raise ValueError(f"{name}: unknown activation kind {kind!r}")
    return ActivationDesc(name=name, kind=kind)


def _parse_matmul(reader: BinaryModelReader) -> MatMulDesc:
    name = reader.read_token()
    in_channels = reader.read_int()
    out_channels = reader.read_int()
    if in_channels <= 0 or out_channels <= 0:
        raise ValueError(f"{name}: invalid matmul shape ({in_channels}, {out_channels})")
    raw = reader.read_floats(in_channels * out_channels, name)
    # File order: (ic, oc) -> PyTorch Linear order: (oc, ic)
    weight = np.ascontiguousarray(raw.reshape(in_channels, out_channels).transpose(1, 0))
    return MatMulDesc(
        name=name,
        in_channels=in_channels,
        out_channels=out_channels,
        weight=weight,
    )


def _parse_matbias(reader: BinaryModelReader) -> MatBiasDesc:
    name = reader.read_token()
    num_channels = reader.read_int()
    if num_channels <= 0:
        raise ValueError(f"{name}: invalid matbias num_channels={num_channels}")
    bias = reader.read_floats(num_channels, name)
    return MatBiasDesc(name=name, num_channels=num_channels, bias=bias)


def _parse_rmsnorm(reader: BinaryModelReader) -> RMSNormDesc:
    name = reader.read_token()
    num_channels = reader.read_int()
    epsilon = reader.read_float()
    spatial = reader.read_int() != 0
    cgroup_size = reader.read_int()
    if num_channels < 1 or not (epsilon > 0.0):
        raise ValueError(f"{name}: invalid RMSNorm params c={num_channels}, eps={epsilon}")
    gamma = reader.read_floats(num_channels, name + ".gamma")
    beta = reader.read_floats(num_channels, name + ".beta")
    return RMSNormDesc(
        name=name,
        num_channels=num_channels,
        epsilon=epsilon,
        spatial=spatial,
        cgroup_size=cgroup_size,
        gamma=gamma,
        beta=beta,
    )


def _parse_transformer_norm(reader: BinaryModelReader) -> TransformerRMSNormDesc:
    name = reader.read_token()
    num_channels = reader.read_int()
    epsilon = reader.read_float()
    if num_channels < 1 or not (epsilon > 0.0):
        raise ValueError(f"{name}: invalid transformer RMSNorm params c={num_channels}, eps={epsilon}")
    weight = reader.read_floats(num_channels, name + ".weight")
    return TransformerRMSNormDesc(
        name=name,
        num_channels=num_channels,
        epsilon=epsilon,
        weight=weight,
    )


def _parse_metadata_encoder(reader: BinaryModelReader, version: int) -> MetadataEncoderDesc:
    name = reader.read_token()
    c_input = reader.read_int()
    mul1 = _parse_matmul(reader)
    bias1 = _parse_matbias(reader)
    act1 = _parse_activation(reader, version)
    mul2 = _parse_matmul(reader)
    bias2 = _parse_matbias(reader)
    act2 = _parse_activation(reader, version)
    mul3 = _parse_matmul(reader)
    return MetadataEncoderDesc(
        name=name,
        c_input=c_input,
        mul1=mul1,
        bias1=bias1,
        act1=act1,
        mul2=mul2,
        bias2=bias2,
        act2=act2,
        mul3=mul3,
    )


def _parse_block(reader: BinaryModelReader, version: int) -> Any:
    kind = reader.read_token()
    if kind == "ordinary_block":
        name = reader.read_token()
        pre_bn = _parse_bn(reader)
        pre_act = _parse_activation(reader, version)
        reg_conv = _parse_conv(reader)
        mid_bn = _parse_bn(reader)
        mid_act = _parse_activation(reader, version)
        final_conv = _parse_conv(reader)
        return OrdinaryBlockDesc(
            name=name,
            pre_bn=pre_bn,
            pre_act=pre_act,
            reg_conv=reg_conv,
            mid_bn=mid_bn,
            mid_act=mid_act,
            final_conv=final_conv,
        )
    if kind == "gpool_block":
        name = reader.read_token()
        pre_bn = _parse_bn(reader)
        pre_act = _parse_activation(reader, version)
        reg_conv = _parse_conv(reader)
        gpool_conv = _parse_conv(reader)
        gpool_bn = _parse_bn(reader)
        gpool_act = _parse_activation(reader, version)
        gpool_linear = _parse_matmul(reader)
        mid_bn = _parse_bn(reader)
        mid_act = _parse_activation(reader, version)
        final_conv = _parse_conv(reader)
        return GPoolBlockDesc(
            name=name,
            pre_bn=pre_bn,
            pre_act=pre_act,
            reg_conv=reg_conv,
            gpool_conv=gpool_conv,
            gpool_bn=gpool_bn,
            gpool_act=gpool_act,
            gpool_linear=gpool_linear,
            mid_bn=mid_bn,
            mid_act=mid_act,
            final_conv=final_conv,
        )
    if kind == "nested_bottleneck_block":
        name = reader.read_token()
        num_blocks = reader.read_int()
        if num_blocks < 1:
            raise ValueError(f"{name}: nested_bottleneck_block num_blocks={num_blocks} < 1")
        pre_bn = _parse_bn(reader)
        pre_act = _parse_activation(reader, version)
        pre_conv = _parse_conv(reader)
        blocks = [_parse_block(reader, version) for _ in range(num_blocks)]
        post_bn = _parse_bn(reader)
        post_act = _parse_activation(reader, version)
        post_conv = _parse_conv(reader)
        return NestedBottleneckBlockDesc(
            name=name,
            num_blocks=num_blocks,
            pre_bn=pre_bn,
            pre_act=pre_act,
            pre_conv=pre_conv,
            blocks=blocks,
            post_bn=post_bn,
            post_act=post_act,
            post_conv=post_conv,
        )
    if kind in ("transformer_attention_block", "transformer_attention_qkn_block"):
        use_qk_norm = (kind == "transformer_attention_qkn_block")
        name = reader.read_token()
        num_heads = reader.read_int()
        num_kv_heads = reader.read_int()
        q_head_dim = reader.read_int()
        v_head_dim = reader.read_int()
        use_rope = reader.read_int() != 0
        learnable_rope = reader.read_int() != 0
        pre_ln = _parse_transformer_norm(reader)
        q_proj = _parse_matmul(reader)
        k_proj = _parse_matmul(reader)
        v_proj = _parse_matmul(reader)
        out_proj = _parse_matmul(reader)
        rope_freqs = None
        rope_theta = None
        if use_rope:
            if learnable_rope:
                rope_name = reader.read_token()
                d0 = reader.read_int()
                d1 = reader.read_int()
                d2 = reader.read_int()
                if d0 != num_kv_heads or d1 != q_head_dim // 2 or d2 != 2:
                    raise ValueError(
                        f"{rope_name}: unexpected rope_freqs dims ({d0}, {d1}, {d2}) "
                        f"vs expected ({num_kv_heads}, {q_head_dim // 2}, 2)"
                    )
                raw = reader.read_floats(d0 * d1 * d2, rope_name)
                rope_freqs = np.ascontiguousarray(raw.reshape(d0, d1, d2))
            else:
                _rope_theta_name = reader.read_token()
                rope_theta = reader.read_float()
        q_norm = None
        k_norm = None
        if use_qk_norm:
            q_norm = _parse_transformer_norm(reader)
            k_norm = _parse_transformer_norm(reader)
            if q_norm.num_channels != q_head_dim or k_norm.num_channels != q_head_dim:
                raise ValueError(
                    f"{name}: q_norm/k_norm num_channels ({q_norm.num_channels}, {k_norm.num_channels}) "
                    f"!= q_head_dim ({q_head_dim})"
                )
        return TransformerAttentionDesc(
            name=name,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            q_head_dim=q_head_dim,
            v_head_dim=v_head_dim,
            use_rope=use_rope,
            learnable_rope=learnable_rope,
            pre_ln=pre_ln,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            out_proj=out_proj,
            rope_freqs=rope_freqs,
            rope_theta=rope_theta,
            use_qk_norm=use_qk_norm,
            q_norm=q_norm,
            k_norm=k_norm,
            kind=kind,
        )
    if kind == "transformer_ffn_block":
        name = reader.read_token()
        num_channels = reader.read_int()
        ffn_channels = reader.read_int()
        use_swiglu = reader.read_int() != 0
        pre_ln = _parse_transformer_norm(reader)
        linear1 = _parse_matmul(reader)
        linear_gate = _parse_matmul(reader) if use_swiglu else None
        linear2 = _parse_matmul(reader)
        return TransformerFFNDesc(
            name=name,
            num_channels=num_channels,
            ffn_channels=ffn_channels,
            use_swiglu=use_swiglu,
            pre_ln=pre_ln,
            linear1=linear1,
            linear_gate=linear_gate,
            linear2=linear2,
        )
    raise ValueError(f"Unknown block kind in model file: {kind!r}")


def parse_bin_gz_model(path: str) -> ModelDesc:
    """Parse a KataGo .bin / .bin.gz (or .txt / .txt.gz) model into a ModelDesc."""
    raw_bytes = _read_model_bytes(path)
    reader = BinaryModelReader(raw_bytes)

    model_name = reader.read_token()
    version = reader.read_int()
    num_bin_features = reader.read_int()
    num_global_features = reader.read_int()

    if version <= 12:
        td_score_mult = 20.0
        scoremean_mult = 20.0
        scorestdev_mult = 20.0
        lead_mult = 20.0
        variance_time_mult = 40.0
        shortterm_value_err_mult = 0.25
        shortterm_score_err_mult = 30.0
    else:
        td_score_mult = reader.read_float()
        scoremean_mult = reader.read_float()
        scorestdev_mult = reader.read_float()
        lead_mult = reader.read_float()
        variance_time_mult = reader.read_float()
        shortterm_value_err_mult = reader.read_float()
        shortterm_score_err_mult = reader.read_float()

    if version >= 15:
        meta_encoder_version = reader.read_int()
        prefer_pass_alive = reader.read_int() != 0
        prefer_excl_atari = reader.read_int() != 0
        for opt_label in ("D", "E", "F", "G", "H"):
            unused = reader.read_int()
            if unused != 0:
                raise ValueError(f"{model_name}: unsupported model option {opt_label}={unused}")
    else:
        meta_encoder_version = 0
        prefer_pass_alive = False
        prefer_excl_atari = False

    # Trunk
    trunk_name = reader.read_token()
    num_blocks = reader.read_int()
    trunk_num_channels = reader.read_int()
    mid_num_channels = reader.read_int()
    regular_num_channels = reader.read_int()
    dilated_num_channels = reader.read_int()
    gpool_num_channels = reader.read_int()

    if version >= 15:
        trunk_norm_kind = reader.read_int()
        for opt_label in ("B", "C", "D", "E", "F"):
            unused = reader.read_int()
            if unused != 0:
                raise ValueError(f"{trunk_name}: unsupported trunk option {opt_label}={unused}")
    else:
        trunk_norm_kind = 0

    initial_conv = _parse_conv(reader)
    initial_matmul = _parse_matmul(reader)
    sgf_metadata_encoder = (
        _parse_metadata_encoder(reader, version) if meta_encoder_version > 0 else None
    )
    blocks = [_parse_block(reader, version) for _ in range(num_blocks)]
    if trunk_norm_kind == 0:
        trunk_tip_bn = _parse_bn(reader)
        trunk_tip_rmsnorm = None
    elif trunk_norm_kind == 1:
        trunk_tip_bn = None
        trunk_tip_rmsnorm = _parse_rmsnorm(reader)
    else:
        raise ValueError(f"{trunk_name}: unsupported trunk_norm_kind={trunk_norm_kind}")
    trunk_tip_act = _parse_activation(reader, version)

    trunk = TrunkDesc(
        name=trunk_name,
        num_blocks=num_blocks,
        trunk_num_channels=trunk_num_channels,
        mid_num_channels=mid_num_channels,
        regular_num_channels=regular_num_channels,
        dilated_num_channels=dilated_num_channels,
        gpool_num_channels=gpool_num_channels,
        trunk_norm_kind=trunk_norm_kind,
        initial_conv=initial_conv,
        initial_matmul=initial_matmul,
        sgf_metadata_encoder=sgf_metadata_encoder,
        blocks=blocks,
        trunk_tip_bn=trunk_tip_bn,
        trunk_tip_rmsnorm=trunk_tip_rmsnorm,
        trunk_tip_act=trunk_tip_act,
    )

    # Policy head
    ph_name = reader.read_token()
    if version >= 17:
        policy_out_channels = reader.read_int()
        if policy_out_channels not in (2, 4):
            raise ValueError(f"{ph_name}: invalid v17 policy_out_channels={policy_out_channels}")
        for opt_label in ("A", "B", "C"):
            unused = reader.read_int()
            if unused != 0:
                raise ValueError(f"{ph_name}: unsupported policy option {opt_label}={unused}")
    elif version == 16:
        policy_out_channels = 4
    elif version >= 12:
        policy_out_channels = 2
    else:
        policy_out_channels = 1

    p1_conv = _parse_conv(reader)
    g1_conv = _parse_conv(reader)
    g1_bn = _parse_bn(reader)
    g1_act = _parse_activation(reader, version)
    gpool_to_bias_mul = _parse_matmul(reader)
    p1_bn = _parse_bn(reader)
    p1_act = _parse_activation(reader, version)
    p2_conv = _parse_conv(reader)
    gpool_to_pass_mul = _parse_matmul(reader)
    if version >= 15:
        gpool_to_pass_bias = _parse_matbias(reader)
        pass_act = _parse_activation(reader, version)
        gpool_to_pass_mul2 = _parse_matmul(reader)
    else:
        gpool_to_pass_bias = None
        pass_act = None
        gpool_to_pass_mul2 = None

    policy_head = PolicyHeadDesc(
        name=ph_name,
        policy_out_channels=policy_out_channels,
        p1_conv=p1_conv,
        g1_conv=g1_conv,
        g1_bn=g1_bn,
        g1_act=g1_act,
        gpool_to_bias_mul=gpool_to_bias_mul,
        p1_bn=p1_bn,
        p1_act=p1_act,
        p2_conv=p2_conv,
        gpool_to_pass_mul=gpool_to_pass_mul,
        gpool_to_pass_bias=gpool_to_pass_bias,
        pass_act=pass_act,
        gpool_to_pass_mul2=gpool_to_pass_mul2,
    )

    # Value head
    vh_name = reader.read_token()
    if version >= 17:
        for opt_label in ("A", "B", "C"):
            unused = reader.read_int()
            if unused != 0:
                raise ValueError(f"{vh_name}: unsupported value option {opt_label}={unused}")

    v1_conv = _parse_conv(reader)
    v1_bn = _parse_bn(reader)
    v1_act = _parse_activation(reader, version)
    v2_mul = _parse_matmul(reader)
    v2_bias = _parse_matbias(reader)
    v2_act = _parse_activation(reader, version)
    v3_mul = _parse_matmul(reader)
    v3_bias = _parse_matbias(reader)
    sv3_mul = _parse_matmul(reader)
    sv3_bias = _parse_matbias(reader)
    v_ownership_conv = _parse_conv(reader)

    value_head = ValueHeadDesc(
        name=vh_name,
        v1_conv=v1_conv,
        v1_bn=v1_bn,
        v1_act=v1_act,
        v2_mul=v2_mul,
        v2_bias=v2_bias,
        v2_act=v2_act,
        v3_mul=v3_mul,
        v3_bias=v3_bias,
        sv3_mul=sv3_mul,
        sv3_bias=sv3_bias,
        v_ownership_conv=v_ownership_conv,
    )

    reader.assert_eof()

    return ModelDesc(
        name=model_name,
        version=version,
        num_bin_features=num_bin_features,
        num_global_features=num_global_features,
        td_score_multiplier=td_score_mult,
        scoremean_multiplier=scoremean_mult,
        scorestdev_multiplier=scorestdev_mult,
        lead_multiplier=lead_mult,
        variance_time_multiplier=variance_time_mult,
        shortterm_value_error_multiplier=shortterm_value_err_mult,
        shortterm_score_error_multiplier=shortterm_score_err_mult,
        meta_encoder_version=meta_encoder_version,
        prefer_pass_alive_under_suicide_rules=prefer_pass_alive,
        prefer_exclude_territory_adjacent_to_atari=prefer_excl_atari,
        trunk=trunk,
        policy_head=policy_head,
        value_head=value_head,
    )


# -----------------------------------------------------------------------------
# Config inference / reconciliation & weight loading into PyTorch Model
# -----------------------------------------------------------------------------

def _collect_transformer_blocks(
    blocks: Sequence[Any],
) -> Tuple[List[TransformerAttentionDesc], List[TransformerFFNDesc]]:
    attns: List[TransformerAttentionDesc] = []
    ffns: List[TransformerFFNDesc] = []
    for blk in blocks:
        if isinstance(blk, TransformerAttentionDesc):
            attns.append(blk)
        elif isinstance(blk, TransformerFFNDesc):
            ffns.append(blk)
        elif isinstance(blk, NestedBottleneckBlockDesc):
            sub_a, sub_f = _collect_transformer_blocks(blk.blocks)
            attns.extend(sub_a)
            ffns.extend(sub_f)
    return attns, ffns


def _infer_block_kind_entry(idx: int, blk: Any) -> List[str]:
    if isinstance(blk, OrdinaryBlockDesc):
        return [f"block{idx + 1}", "regular"]
    if isinstance(blk, GPoolBlockDesc):
        return [f"block{idx + 1}", "regulargpool"]
    if isinstance(blk, TransformerAttentionDesc):
        if not blk.use_rope:
            raise ValueError(f"Block {blk.name}: non-RoPE top-level attention block is not supported")
        return [f"attn{idx + 1}", "attnrope"]
    if isinstance(blk, TransformerFFNDesc):
        return [f"ffn{idx + 1}", "ffnsg" if blk.use_swiglu else "ffng"]
    if isinstance(blk, NestedBottleneckBlockDesc):
        subs = blk.blocks
        if all(isinstance(s, (OrdinaryBlockDesc, GPoolBlockDesc)) for s in subs):
            n = len(subs)
            if n not in (2, 3):
                raise ValueError(f"Block {blk.name}: unsupported nested resblock length {n}")
            has_gpool = isinstance(subs[0], GPoolBlockDesc)
            kind_str = f"bottlenest{n}" + ("gpool" if has_gpool else "")
            return [f"rconv{idx + 1}", kind_str]
        if (
            len(subs) % 2 == 0
            and all(isinstance(subs[j], TransformerAttentionDesc) for j in range(0, len(subs), 2))
            and all(isinstance(subs[j], TransformerFFNDesc) for j in range(1, len(subs), 2))
        ):
            n = len(subs) // 2
            use_swiglu = subs[1].use_swiglu
            use_rope = subs[0].use_rope
            if not use_rope:
                raise ValueError(f"Block {blk.name}: nested transformer without RoPE is not supported")
            if use_swiglu and n == 2:
                kind_str = "bottlenest2transformerropesg"
            elif use_swiglu and n == 3:
                kind_str = "bottlenest3transformerropesg"
            elif (not use_swiglu) and n == 2:
                kind_str = "bottlenest2transformerrope"
            else:
                raise ValueError(
                    f"Block {blk.name}: unsupported nested transformer length={n}, swiglu={use_swiglu}"
                )
            return [f"block{idx + 1}", kind_str]
        raise ValueError(f"Block {blk.name}: unrecognized nested_bottleneck_block subblock pattern")
    raise ValueError(f"Unsupported block descriptor type: {type(blk)}")


def reconcile_model_config(
    desc: ModelDesc,
    model_kind: Optional[str],
) -> Tuple[Dict[str, Any], List[str]]:
    """Build a ModelConfig guaranteed to match desc, logging any differences from model_kind."""
    notes: List[str] = []
    if model_kind is not None and model_kind != "auto":
        if model_kind not in modelconfigs.config_of_name:
            raise KeyError(
                f"Unknown --model-kind {model_kind!r}. Pass 'auto' or a valid name from modelconfigs.config_of_name."
            )
        cfg = copy.deepcopy(modelconfigs.config_of_name[model_kind])
    else:
        cfg = {
            "version": desc.version,
            "norm_kind": "fixscaleonenorm",
            "bnorm_epsilon": 1e-4,
            "bnorm_running_avg_momentum": 0.001,
            "bnorm_use_gamma": True,
            "gamma_weight_decay_center_1": True,
            "sbv2_num_channels": 96,
            "num_scorebeliefs": 8,
        }

    def set_field(key: str, value: Any) -> None:
        old = cfg.get(key, "<unset>")
        if old != value:
            if model_kind is not None and model_kind != "auto":
                notes.append(f"config[{key!r}]: {old!r} -> {value!r} (from .bin.gz)")
            cfg[key] = value

    set_field("version", desc.version)
    set_field("initial_conv_1x1", desc.trunk.initial_conv.diamy == 1 and desc.trunk.initial_conv.diamx == 1)
    set_field("trunk_num_channels", desc.trunk.trunk_num_channels)
    set_field("mid_num_channels", desc.trunk.mid_num_channels)
    set_field("gpool_num_channels", desc.trunk.gpool_num_channels)
    set_field("activation", ACTIVATION_KIND_TO_NAME[desc.trunk.trunk_tip_act.kind])
    set_field("p1_num_channels", desc.policy_head.p1_conv.out_channels)
    set_field("g1_num_channels", desc.policy_head.g1_conv.out_channels)
    set_field("v1_num_channels", desc.value_head.v1_conv.out_channels)
    set_field("v2_size", desc.value_head.v2_mul.out_channels)

    inferred_blocks = [_infer_block_kind_entry(i, b) for i, b in enumerate(desc.trunk.blocks)]
    existing_blocks = cfg.get("block_kind")
    if existing_blocks is None or [x[1] for x in existing_blocks] != [x[1] for x in inferred_blocks]:
        set_field("block_kind", inferred_blocks)

    attns, ffns = _collect_transformer_blocks(desc.trunk.blocks)
    if attns:
        a0 = attns[0]
        a0_c_main = a0.q_proj.in_channels
        set_field("transformer_heads", a0.num_heads)
        set_field("transformer_kv_heads", a0.num_kv_heads)
        if a0.q_head_dim != a0_c_main // a0.num_heads or "attention_query_head_dim" in cfg:
            set_field("attention_query_head_dim", a0.q_head_dim)
        if a0.v_head_dim != a0_c_main // a0.num_heads or "attention_value_head_dim" in cfg:
            set_field("attention_value_head_dim", a0.v_head_dim)
        set_field("learnable_rope", a0.learnable_rope)
        if a0.use_rope and not a0.learnable_rope and a0.rope_theta is not None:
            set_field("rope_theta", float(a0.rope_theta))
        qk_flags = {a.use_qk_norm for a in attns}
        if len(qk_flags) != 1:
            raise ValueError("Mixed use_qk_norm across transformer attention blocks is not supported in PyTorch Model")
        if a0.use_qk_norm:
            set_field("attention_qk_norm", True)
        elif cfg.get("attention_qk_norm", False):
            set_field("attention_qk_norm", False)
    if ffns:
        max_ffn = max(f.ffn_channels for f in ffns)
        set_field("transformer_ffn_channels", max_ffn)

    if desc.version >= 17:
        set_field("predict_q_values", desc.policy_head.policy_out_channels == 4)

    if desc.trunk.trunk_norm_kind == 1:
        assert desc.trunk.trunk_tip_rmsnorm is not None
        set_field("trunk_final_rmsnorm", True)
        set_field("trunk_rmsnorm_spatial", desc.trunk.trunk_tip_rmsnorm.spatial)
        if desc.trunk.trunk_tip_rmsnorm.cgroup_size != 0:
            set_field("rmsnorm_spatial_cgroup_size", desc.trunk.trunk_tip_rmsnorm.cgroup_size)
        else:
            cfg.pop("rmsnorm_spatial_cgroup_size", None)
        if cfg.get("trunk_normless", False):
            set_field("trunk_normless", False)
    else:
        if cfg.get("trunk_final_rmsnorm", False):
            set_field("trunk_final_rmsnorm", False)
        if cfg.get("trunk_rmsnorm_spatial", False):
            set_field("trunk_rmsnorm_spatial", False)
        # If the config had trunk_normless=True (BiasMask) but the file's trunk tip BN has
        # non-trivial mean/variance, switch to NormMask so it represents BN stats cleanly.
        bn = desc.trunk.trunk_tip_bn
        assert bn is not None
        bn_std = np.sqrt(bn.variance.astype(np.float64) + np.float64(bn.epsilon))
        is_trivial_bn = (
            np.allclose(bn.mean, 0.0, atol=1e-7)
            and np.allclose(bn_std, 1.0, atol=1e-6)
        )
        if cfg.get("trunk_normless", False) and not is_trivial_bn:
            set_field("trunk_normless", False)

    # .bin.gz never exports intermediate heads, repvgg conv1x1 (already merged), or non-exportable blocks
    if cfg.get("has_intermediate_head", False):
        set_field("has_intermediate_head", False)
    if cfg.get("use_repvgg_linear", False):
        set_field("use_repvgg_linear", False)
    for unsupported_flag in (
        "use_trunk_channel_gate",
        "use_trunk_residual_backout",
        "inline_registers",
        "transformer_ffn_depthwise_conv",
    ):
        if cfg.get(unsupported_flag, False):
            set_field(unsupported_flag, False)
    if cfg.get("attention_num_rw_registers", 0) != 0:
        set_field("attention_num_rw_registers", 0)

    if desc.meta_encoder_version > 0:
        assert desc.trunk.sgf_metadata_encoder is not None
        meta_cfg = {
            "meta_encoder_version": desc.meta_encoder_version,
            "internal_num_channels": desc.trunk.sgf_metadata_encoder.mul1.out_channels,
        }
        set_field("metadata_encoder", meta_cfg)
    else:
        if cfg.get("metadata_encoder") is not None:
            set_field("metadata_encoder", None)

    if desc.prefer_pass_alive_under_suicide_rules:
        set_field("always_compute_pass_alive_under_suicide_rules", True)
    if desc.prefer_exclude_territory_adjacent_to_atari:
        set_field("exclude_territory_adjacent_to_atari", True)

    return cfg, notes


def _assert_activation_matches(act_mod: torch.nn.Module, act_desc: ActivationDesc) -> None:
    expected_cls = ACTIVATION_KIND_TO_CLS[act_desc.kind]
    if not isinstance(act_mod, expected_cls):
        raise ValueError(
            f"Activation mismatch at {act_desc.name}: model has {type(act_mod).__name__}, "
            f".bin.gz has {act_desc.kind}"
        )


def _copy_tensor_checked(param: torch.Tensor, arr: np.ndarray, name: str) -> None:
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    if tuple(param.shape) != tuple(t.shape):
        raise ValueError(
            f"Shape mismatch at {name}: target PyTorch tensor has {tuple(param.shape)}, "
            f".bin.gz has {tuple(t.shape)}"
        )
    param.copy_(t)


def _load_bn_into_normmask(normmask: NormMask, bn_desc: BNDesc) -> None:
    c_in = normmask.c_in
    if bn_desc.num_channels != c_in:
        raise ValueError(
            f"Channel mismatch at {bn_desc.name}: NormMask c_in={c_in}, .bin.gz={bn_desc.num_channels}"
        )

    std = np.sqrt(bn_desc.variance.astype(np.float64) + np.float64(bn_desc.epsilon))
    eff_scale = bn_desc.scale.astype(np.float64)
    eff_mean = bn_desc.mean.astype(np.float64)
    eff_bias = bn_desc.bias.astype(np.float64)

    if normmask.is_using_batchnorm:
        # Eval mode forward: ((x - running_mean) / running_std) * (gamma_eff) + beta
        _copy_tensor_checked(normmask.running_mean, eff_mean.astype(np.float32), bn_desc.name + ".running_mean")
        _copy_tensor_checked(normmask.running_std, std.astype(np.float32), bn_desc.name + ".running_std")
        target_scale = eff_scale
        target_bias = eff_bias
    else:
        # Non-BN NormMask forward: x * (gamma_eff) + beta.
        # Fold mean/std into scale/bias (exact identity when mean=0, std=1; also exact if file had BN stats).
        target_scale = eff_scale / std
        target_bias = eff_bias - target_scale * eff_mean

    if normmask.gamma is not None:
        # export_model_pytorch.py already multiplied normmask.scale into the written scale weights.
        normmask.set_scale(None)
        if normmask.gamma_weight_decay_center_1:
            gamma_vals = (target_scale - 1.0).astype(np.float32).reshape(1, c_in, 1, 1)
        else:
            gamma_vals = target_scale.astype(np.float32).reshape(1, c_in, 1, 1)
        _copy_tensor_checked(normmask.gamma, gamma_vals, bn_desc.name + ".gamma")
    else:
        if not bn_desc.has_scale and np.allclose(target_scale, 1.0, rtol=0.0, atol=1e-7):
            normmask.set_scale(None)
        elif np.allclose(target_scale, target_scale[0], rtol=0.0, atol=1e-7):
            normmask.set_scale(float(target_scale[0]))
        else:
            # Per-channel scale when NormMask had gamma=None: attach a Parameter gamma cleanly.
            normmask.set_scale(None)
            gamma_vals = (
                (target_scale - 1.0) if normmask.gamma_weight_decay_center_1 else target_scale
            ).astype(np.float32).reshape(1, c_in, 1, 1)
            normmask.gamma = torch.nn.Parameter(torch.from_numpy(gamma_vals))

    _copy_tensor_checked(
        normmask.beta,
        target_bias.astype(np.float32).reshape(1, c_in, 1, 1),
        bn_desc.name + ".beta",
    )


def _load_bn_into_biasmask(biasmask: BiasMask, bn_desc: BNDesc) -> None:
    c_in = biasmask.c_in
    if bn_desc.num_channels != c_in:
        raise ValueError(
            f"Channel mismatch at {bn_desc.name}: BiasMask c_in={c_in}, .bin.gz={bn_desc.num_channels}"
        )

    std = np.sqrt(bn_desc.variance.astype(np.float64) + np.float64(bn_desc.epsilon))
    merged_scale = bn_desc.scale.astype(np.float64) / std
    merged_bias = bn_desc.bias.astype(np.float64) - merged_scale * bn_desc.mean.astype(np.float64)

    if not bn_desc.has_scale and np.allclose(merged_scale, 1.0, rtol=0.0, atol=1e-6):
        biasmask.set_scale(None)
    elif np.allclose(merged_scale, merged_scale[0], rtol=0.0, atol=1e-6):
        biasmask.set_scale(float(merged_scale[0]))
    else:
        # Non-uniform per-channel scale: register buffer so .to(device) moves it automatically.
        if "scale" in biasmask.__dict__:
            del biasmask.__dict__["scale"]
        biasmask.register_buffer(
            "scale",
            torch.from_numpy(merged_scale.astype(np.float32).reshape(1, c_in, 1, 1)),
        )

    _copy_tensor_checked(
        biasmask.beta,
        merged_bias.astype(np.float32).reshape(1, c_in, 1, 1),
        bn_desc.name + ".beta",
    )


def _load_rmsnorm_into_rmsnormmask(rmsnormmask: RMSNormMask, desc: RMSNormDesc) -> None:
    if desc.num_channels != rmsnormmask.c_in:
        raise ValueError(
            f"Channel mismatch at {desc.name}: RMSNormMask c_in={rmsnormmask.c_in}, .bin.gz={desc.num_channels}"
        )
    if desc.spatial != rmsnormmask.spatial:
        raise ValueError(
            f"Spatial flag mismatch at {desc.name}: RMSNormMask spatial={rmsnormmask.spatial}, "
            f".bin.gz spatial={desc.spatial}"
        )
    expected_cgroup = rmsnormmask.cgroup_size if rmsnormmask.cgroup_size is not None else 0
    if desc.cgroup_size != expected_cgroup:
        raise ValueError(
            f"cgroup_size mismatch at {desc.name}: RMSNormMask={expected_cgroup}, .bin.gz={desc.cgroup_size}"
        )
    rmsnormmask.eps = float(desc.epsilon)
    if not rmsnormmask.spatial:
        assert rmsnormmask.norm is not None
        rmsnormmask.norm.eps = float(desc.epsilon)
        _copy_tensor_checked(rmsnormmask.norm.weight, desc.gamma, desc.name + ".weight")
    else:
        _copy_tensor_checked(rmsnormmask.gamma, desc.gamma, desc.name + ".gamma")
    _copy_tensor_checked(rmsnormmask.beta, desc.beta, desc.name + ".beta")


def _load_transformer_norm(rmsnorm: torch.nn.RMSNorm, desc: TransformerRMSNormDesc) -> None:
    rmsnorm.eps = float(desc.epsilon)
    _copy_tensor_checked(rmsnorm.weight, desc.weight, desc.name)


def _load_normactconv_plain(
    nac: NormActConv,
    bn_desc: BNDesc,
    act_desc: ActivationDesc,
    conv_desc: ConvDesc,
) -> None:
    assert nac.convpool is None and nac.conv is not None
    _load_bn_into_normmask(nac.norm, bn_desc)
    _assert_activation_matches(nac.act, act_desc)
    _copy_tensor_checked(nac.conv.weight, conv_desc.weight, conv_desc.name)
    if nac.conv1x1 is not None:
        nac.conv1x1.weight.zero_()


def _load_block(
    block: torch.nn.Module,
    bdesc: Any,
    pos_len: int,
    ffn_widths_out: List[Tuple[str, int]],
) -> None:
    if isinstance(bdesc, OrdinaryBlockDesc):
        if not isinstance(block, ResBlock) or block.normactconv1.c_gpool is not None:
            raise ValueError(f"Expected plain ResBlock for {bdesc.name}, got {type(block).__name__}")
        _load_normactconv_plain(block.normactconv1, bdesc.pre_bn, bdesc.pre_act, bdesc.reg_conv)
        _load_normactconv_plain(block.normactconv2, bdesc.mid_bn, bdesc.mid_act, bdesc.final_conv)
        return

    if isinstance(bdesc, GPoolBlockDesc):
        if not isinstance(block, ResBlock) or block.normactconv1.convpool is None:
            raise ValueError(f"Expected gpool ResBlock for {bdesc.name}, got {type(block).__name__}")
        nac1 = block.normactconv1
        cp = nac1.convpool
        _load_bn_into_normmask(nac1.norm, bdesc.pre_bn)
        _assert_activation_matches(nac1.act, bdesc.pre_act)
        _copy_tensor_checked(cp.conv1r.weight, bdesc.reg_conv.weight, bdesc.reg_conv.name)
        _copy_tensor_checked(cp.conv1g.weight, bdesc.gpool_conv.weight, bdesc.gpool_conv.name)
        _load_bn_into_normmask(cp.normg, bdesc.gpool_bn)
        _assert_activation_matches(cp.actg, bdesc.gpool_act)
        _copy_tensor_checked(cp.linear_g.weight, bdesc.gpool_linear.weight, bdesc.gpool_linear.name)
        _load_normactconv_plain(block.normactconv2, bdesc.mid_bn, bdesc.mid_act, bdesc.final_conv)
        return

    if isinstance(bdesc, NestedBottleneckBlockDesc):
        if not isinstance(block, (NestedBottleneckResBlock, NestedBottleneckTransformerBlock)):
            raise ValueError(
                f"Expected NestedBottleneck block for {bdesc.name}, got {type(block).__name__}"
            )
        if len(block.blockstack) != len(bdesc.blocks):
            raise ValueError(
                f"Nested blockstack length mismatch at {bdesc.name}: "
                f"model={len(block.blockstack)}, .bin.gz={len(bdesc.blocks)}"
            )
        _load_normactconv_plain(block.normactconvp, bdesc.pre_bn, bdesc.pre_act, bdesc.pre_conv)
        for sub_mod, sub_desc in zip(block.blockstack, bdesc.blocks):
            _load_block(sub_mod, sub_desc, pos_len, ffn_widths_out)
        _load_normactconv_plain(block.normactconvq, bdesc.post_bn, bdesc.post_act, bdesc.post_conv)
        return

    if isinstance(bdesc, TransformerAttentionDesc):
        if not isinstance(block, TransformerAttentionBlock):
            raise ValueError(
                f"Expected TransformerAttentionBlock for {bdesc.name}, got {type(block).__name__}"
            )
        if (
            block.num_heads != bdesc.num_heads
            or block.num_kv_heads != bdesc.num_kv_heads
            or block.q_head_dim != bdesc.q_head_dim
            or block.v_head_dim != bdesc.v_head_dim
            or block.use_rope != bdesc.use_rope
            or block.learnable_rope != bdesc.learnable_rope
            or block.use_qk_norm != bdesc.use_qk_norm
        ):
            raise ValueError(
                f"Attention config mismatch at {bdesc.name}: "
                f"model=(H={block.num_heads}, KV={block.num_kv_heads}, dq={block.q_head_dim}, "
                f"dv={block.v_head_dim}, rope={block.use_rope}, lrope={block.learnable_rope}, "
                f"qkn={block.use_qk_norm}) vs "
                f".bin.gz=(H={bdesc.num_heads}, KV={bdesc.num_kv_heads}, dq={bdesc.q_head_dim}, "
                f"dv={bdesc.v_head_dim}, rope={bdesc.use_rope}, lrope={bdesc.learnable_rope}, "
                f"qkn={bdesc.use_qk_norm})"
            )
        _load_transformer_norm(block.norm1, bdesc.pre_ln)
        _copy_tensor_checked(block.q_proj.weight, bdesc.q_proj.weight, bdesc.q_proj.name)
        _copy_tensor_checked(block.k_proj.weight, bdesc.k_proj.weight, bdesc.k_proj.name)
        _copy_tensor_checked(block.v_proj.weight, bdesc.v_proj.weight, bdesc.v_proj.name)
        _copy_tensor_checked(block.out_proj.weight, bdesc.out_proj.weight, bdesc.out_proj.name)
        if bdesc.use_rope:
            if bdesc.learnable_rope:
                assert bdesc.rope_freqs is not None
                _copy_tensor_checked(block.rope_freqs, bdesc.rope_freqs, bdesc.name + ".rope_freqs")
            else:
                assert bdesc.rope_theta is not None
                block.rope_theta = float(bdesc.rope_theta)
                cos_cached, sin_cached = precompute_freqs_cos_sin_2d(
                    block.q_head_dim, pos_len, block.rope_theta
                )
                block.cos_cached.copy_(cos_cached)
                block.sin_cached.copy_(sin_cached)
        if bdesc.use_qk_norm:
            assert bdesc.q_norm is not None and bdesc.k_norm is not None
            _load_transformer_norm(block.q_norm, bdesc.q_norm)
            _load_transformer_norm(block.k_norm, bdesc.k_norm)
        return

    if isinstance(bdesc, TransformerFFNDesc):
        if not isinstance(block, TransformerFFNBlock):
            raise ValueError(
                f"Expected TransformerFFNBlock for {bdesc.name}, got {type(block).__name__}"
            )
        if block.c_main != bdesc.num_channels or block.use_swiglu != bdesc.use_swiglu:
            raise ValueError(
                f"FFN config mismatch at {bdesc.name}: "
                f"model=(c={block.c_main}, swiglu={block.use_swiglu}) vs "
                f".bin.gz=(c={bdesc.num_channels}, swiglu={bdesc.use_swiglu})"
            )
        _load_transformer_norm(block.norm, bdesc.pre_ln)

        # Dynamically resize FFN projections to match pruned widths in .bin.gz!
        ffn_dim = bdesc.ffn_channels
        ffn_widths_out.append((bdesc.name, ffn_dim))

        w1 = torch.from_numpy(np.ascontiguousarray(bdesc.linear1.weight, dtype=np.float32))
        if tuple(w1.shape) != (ffn_dim, block.c_main):
            raise ValueError(f"{bdesc.linear1.name}: expected ({ffn_dim}, {block.c_main}), got {tuple(w1.shape)}")
        block.ffn_linear1.weight = torch.nn.Parameter(w1)
        block.ffn_linear1.out_features = ffn_dim

        if block.use_swiglu:
            assert bdesc.linear_gate is not None
            wg = torch.from_numpy(np.ascontiguousarray(bdesc.linear_gate.weight, dtype=np.float32))
            if tuple(wg.shape) != (ffn_dim, block.c_main):
                raise ValueError(
                    f"{bdesc.linear_gate.name}: expected ({ffn_dim}, {block.c_main}), got {tuple(wg.shape)}"
                )
            block.ffn_linear_gate.weight = torch.nn.Parameter(wg)
            block.ffn_linear_gate.out_features = ffn_dim

        w2 = torch.from_numpy(np.ascontiguousarray(bdesc.linear2.weight, dtype=np.float32))
        if tuple(w2.shape) != (block.c_main, ffn_dim):
            raise ValueError(f"{bdesc.linear2.name}: expected ({block.c_main}, {ffn_dim}), got {tuple(w2.shape)}")
        block.ffn_linear2.weight = torch.nn.Parameter(w2)
        block.ffn_linear2.in_features = ffn_dim

        block.ffn_dim = ffn_dim
        if getattr(block, "fused_swiglu_kernel", False):
            from katago.train.fused_swiglu import is_supported_shape
            block.fused_swiglu_kernel = is_supported_shape(block.c_main, ffn_dim)
        return

    raise ValueError(f"Unsupported block descriptor: {type(bdesc)}")


def _load_policy_head(ph: PolicyHead, ph_desc: PolicyHeadDesc, version: int) -> List[int]:
    _copy_tensor_checked(ph.conv1p.weight, ph_desc.p1_conv.weight, ph_desc.p1_conv.name)
    _copy_tensor_checked(ph.conv1g.weight, ph_desc.g1_conv.weight, ph_desc.g1_conv.name)
    _load_bn_into_biasmask(ph.biasg, ph_desc.g1_bn)
    _assert_activation_matches(ph.actg, ph_desc.g1_act)
    _copy_tensor_checked(ph.linear_g.weight, ph_desc.gpool_to_bias_mul.weight, ph_desc.gpool_to_bias_mul.name)
    _load_bn_into_biasmask(ph.bias2, ph_desc.p1_bn)
    _assert_activation_matches(ph.act2, ph_desc.p1_act)

    if ph_desc.policy_out_channels == 1:
        channel_map = [0]
    elif ph_desc.policy_out_channels == 2:
        channel_map = [0, 5]
    elif ph_desc.policy_out_channels == 4:
        channel_map = [0, 5, 6, 7]
    else:
        raise ValueError(f"Unsupported policy_out_channels={ph_desc.policy_out_channels}")

    if ph.conv2p.weight.shape[0] <= max(channel_map):
        raise ValueError(
            f"PolicyHead has {ph.conv2p.weight.shape[0]} channels, cannot populate {channel_map}"
        )

    # Zero all channels first so unused auxiliary channels ([1, 2, 3, 4]) are deterministically 0.
    ph.conv2p.weight.zero_()
    p2_w = torch.from_numpy(np.ascontiguousarray(ph_desc.p2_conv.weight, dtype=np.float32))
    if tuple(p2_w.shape) != (len(channel_map), ph.conv2p.weight.shape[1], 1, 1):
        raise ValueError(
            f"{ph_desc.p2_conv.name}: shape {tuple(p2_w.shape)} incompatible with "
            f"conv2p {tuple(ph.conv2p.weight.shape)} and channel_map {channel_map}"
        )
    for src_c, dst_c in enumerate(channel_map):
        ph.conv2p.weight[dst_c].copy_(p2_w[src_c])

    if version >= 15:
        assert ph_desc.gpool_to_pass_bias is not None
        assert ph_desc.pass_act is not None
        assert ph_desc.gpool_to_pass_mul2 is not None
        _copy_tensor_checked(ph.linear_pass.weight, ph_desc.gpool_to_pass_mul.weight, ph_desc.gpool_to_pass_mul.name)
        _copy_tensor_checked(ph.linear_pass.bias, ph_desc.gpool_to_pass_bias.bias, ph_desc.gpool_to_pass_bias.name)
        if ph_desc.pass_act.kind == "ACTIVATION_IDENTITY" and not isinstance(ph.act_pass, torch.nn.Identity):
            # Handles v14 checkpoints exported with -export-14-as-15.
            ph.act_pass = torch.nn.Identity()
        else:
            _assert_activation_matches(ph.act_pass, ph_desc.pass_act)
        ph.linear_pass2.weight.zero_()
        lp2_w = torch.from_numpy(np.ascontiguousarray(ph_desc.gpool_to_pass_mul2.weight, dtype=np.float32))
        if tuple(lp2_w.shape) != (len(channel_map), ph.linear_pass2.weight.shape[1]):
            raise ValueError(
                f"{ph_desc.gpool_to_pass_mul2.name}: shape {tuple(lp2_w.shape)} incompatible with "
                f"linear_pass2 {tuple(ph.linear_pass2.weight.shape)}"
            )
        for src_c, dst_c in enumerate(channel_map):
            ph.linear_pass2.weight[dst_c].copy_(lp2_w[src_c])
    else:
        ph.linear_pass.weight.zero_()
        lp_w = torch.from_numpy(np.ascontiguousarray(ph_desc.gpool_to_pass_mul.weight, dtype=np.float32))
        if tuple(lp_w.shape) != (len(channel_map), ph.linear_pass.weight.shape[1]):
            raise ValueError(
                f"{ph_desc.gpool_to_pass_mul.name}: shape {tuple(lp_w.shape)} incompatible with "
                f"linear_pass {tuple(ph.linear_pass.weight.shape)}"
            )
        for src_c, dst_c in enumerate(channel_map):
            ph.linear_pass.weight[dst_c].copy_(lp_w[src_c])

    return channel_map


def _load_value_head(vh: ValueHead, vh_desc: ValueHeadDesc) -> None:
    _copy_tensor_checked(vh.conv1.weight, vh_desc.v1_conv.weight, vh_desc.v1_conv.name)
    _load_bn_into_biasmask(vh.bias1, vh_desc.v1_bn)
    _assert_activation_matches(vh.act1, vh_desc.v1_act)
    _copy_tensor_checked(vh.linear2.weight, vh_desc.v2_mul.weight, vh_desc.v2_mul.name)
    _copy_tensor_checked(vh.linear2.bias, vh_desc.v2_bias.bias, vh_desc.v2_bias.name)
    _assert_activation_matches(vh.act2, vh_desc.v2_act)
    _copy_tensor_checked(vh.linear_valuehead.weight, vh_desc.v3_mul.weight, vh_desc.v3_mul.name)
    _copy_tensor_checked(vh.linear_valuehead.bias, vh_desc.v3_bias.bias, vh_desc.v3_bias.name)

    # Split exported 6-channel misc head into linear_miscvaluehead[0:4] + linear_moremiscvaluehead[0:2].
    n_sv = vh_desc.sv3_mul.out_channels
    if n_sv != vh_desc.sv3_bias.num_channels:
        raise ValueError(
            f"sv3 weight/bias channel mismatch: {n_sv} vs {vh_desc.sv3_bias.num_channels}"
        )
    n_misc = min(n_sv, 4)
    vh.linear_miscvaluehead.weight.zero_()
    vh.linear_miscvaluehead.bias.zero_()
    _copy_tensor_checked(
        vh.linear_miscvaluehead.weight[:n_misc],
        vh_desc.sv3_mul.weight[:n_misc],
        vh_desc.sv3_mul.name + "[0:4]",
    )
    _copy_tensor_checked(
        vh.linear_miscvaluehead.bias[:n_misc],
        vh_desc.sv3_bias.bias[:n_misc],
        vh_desc.sv3_bias.name + "[0:4]",
    )

    vh.linear_moremiscvaluehead.weight.zero_()
    vh.linear_moremiscvaluehead.bias.zero_()
    if n_sv > 4:
        n_more = n_sv - 4
        if n_more != 2:
            raise ValueError(f"Expected 6 sv3 channels (4+2), got {n_sv}")
        _copy_tensor_checked(
            vh.linear_moremiscvaluehead.weight[:n_more],
            vh_desc.sv3_mul.weight[4:4 + n_more],
            vh_desc.sv3_mul.name + "[4:6]",
        )
        _copy_tensor_checked(
            vh.linear_moremiscvaluehead.bias[:n_more],
            vh_desc.sv3_bias.bias[4:4 + n_more],
            vh_desc.sv3_bias.name + "[4:6]",
        )

    _copy_tensor_checked(vh.conv_ownership.weight, vh_desc.v_ownership_conv.weight, vh_desc.v_ownership_conv.name)

    # Zero non-exported auxiliary value subheads so outputs are deterministic.
    vh.conv_scoring.weight.zero_()
    vh.conv_futurepos.weight.zero_()
    vh.conv_seki.weight.zero_()
    vh.linear_s2.weight.zero_()
    vh.linear_s2.bias.zero_()
    vh.linear_s2off.weight.zero_()
    vh.linear_s2par.weight.zero_()
    vh.linear_s3.weight.zero_()
    vh.linear_s3.bias.zero_()
    vh.linear_smix.weight.zero_()
    vh.linear_smix.bias.zero_()


def load_bin_gz_model(
    path: str,
    model_kind: Optional[str] = "b10c384h6nbttflrs-fson-silu",
    pos_len: int = 19,
    device: Union[str, torch.device] = "cpu",
    use_flex_attention: bool = False,
) -> Tuple[Model, ModelDesc, Dict[str, Any]]:
    """Load a KataGo .bin / .bin.gz model directly into a PyTorch Model in eval mode."""
    desc = parse_bin_gz_model(path)
    model_config, config_notes = reconcile_model_config(desc, model_kind)

    model = Model(model_config, pos_len=pos_len)
    model.initialize()

    # Copy exact postprocess multipliers from .bin.gz header
    model.td_score_multiplier = desc.td_score_multiplier
    model.scoremean_multiplier = desc.scoremean_multiplier
    model.scorestdev_multiplier = desc.scorestdev_multiplier
    model.lead_multiplier = desc.lead_multiplier
    model.variance_time_multiplier = desc.variance_time_multiplier
    model.shortterm_value_error_multiplier = desc.shortterm_value_error_multiplier
    model.shortterm_score_error_multiplier = desc.shortterm_score_error_multiplier

    ffn_widths: List[Tuple[str, int]] = []
    with torch.no_grad():
        # Input stem
        _copy_tensor_checked(
            model.conv_spatial.weight,
            desc.trunk.initial_conv.weight,
            desc.trunk.initial_conv.name,
        )
        _copy_tensor_checked(
            model.linear_global.weight,
            desc.trunk.initial_matmul.weight,
            desc.trunk.initial_matmul.name,
        )

        # Optional metadata encoder
        if desc.trunk.sgf_metadata_encoder is not None:
            assert model.metadata_encoder is not None
            me = model.metadata_encoder
            med = desc.trunk.sgf_metadata_encoder
            _copy_tensor_checked(me.linear1.weight, med.mul1.weight, med.mul1.name)
            _copy_tensor_checked(me.linear1.bias, med.bias1.bias, med.bias1.name)
            _assert_activation_matches(me.act1, med.act1)
            _copy_tensor_checked(me.linear2.weight, med.mul2.weight, med.mul2.name)
            _copy_tensor_checked(me.linear2.bias, med.bias2.bias, med.bias2.name)
            _assert_activation_matches(me.act2, med.act2)
            # export_model_pytorch.py folds me.out_scale into mul3.
            me.out_scale = 1.0
            _copy_tensor_checked(me.linear_output_to_trunk.weight, med.mul3.weight, med.mul3.name)

        # Trunk blocks
        if len(model.blocks) != len(desc.trunk.blocks):
            raise ValueError(
                f"Trunk block count mismatch: model={len(model.blocks)}, .bin.gz={len(desc.trunk.blocks)}"
            )
        for block_mod, block_desc in zip(model.blocks, desc.trunk.blocks):
            _load_block(block_mod, block_desc, pos_len, ffn_widths)

        # Trunk final norm & activation
        if desc.trunk.trunk_norm_kind == 1:
            assert isinstance(model.norm_trunkfinal, RMSNormMask)
            assert desc.trunk.trunk_tip_rmsnorm is not None
            _load_rmsnorm_into_rmsnormmask(model.norm_trunkfinal, desc.trunk.trunk_tip_rmsnorm)
        else:
            assert desc.trunk.trunk_tip_bn is not None
            if isinstance(model.norm_trunkfinal, NormMask):
                _load_bn_into_normmask(model.norm_trunkfinal, desc.trunk.trunk_tip_bn)
            elif isinstance(model.norm_trunkfinal, BiasMask):
                _load_bn_into_biasmask(model.norm_trunkfinal, desc.trunk.trunk_tip_bn)
            else:
                raise ValueError(f"Unexpected norm_trunkfinal type: {type(model.norm_trunkfinal).__name__}")
        _assert_activation_matches(model.act_trunkfinal, desc.trunk.trunk_tip_act)

        # Heads
        policy_channel_map = _load_policy_head(model.policy_head, desc.policy_head, desc.version)
        _load_value_head(model.value_head, desc.value_head)

    model.use_flex_attention = bool(use_flex_attention)
    model.to(device)
    model.eval()

    info = {
        "bin_model_name": desc.name,
        "version": desc.version,
        "num_bin_features": desc.num_bin_features,
        "num_global_features": desc.num_global_features,
        "trunk_num_channels": desc.trunk.trunk_num_channels,
        "mid_num_channels": desc.trunk.mid_num_channels,
        "num_blocks": desc.trunk.num_blocks,
        "trunk_norm_kind": "rmsnorm" if desc.trunk.trunk_norm_kind == 1 else "bn_or_biasmask",
        "trunk_rmsnorm_spatial": (
            desc.trunk.trunk_tip_rmsnorm.spatial if desc.trunk.trunk_tip_rmsnorm is not None else None
        ),
        "activation": model_config["activation"],
        "policy_out_channels": desc.policy_head.policy_out_channels,
        "policy_channel_map": policy_channel_map,
        "predict_q_values": bool(model_config.get("predict_q_values", False)),
        "meta_encoder_version": desc.meta_encoder_version,
        "ffn_widths": [w for _, w in ffn_widths],
        "ffn_widths_by_block": {n: w for n, w in ffn_widths},
        "distinct_ffn_widths": sorted(set(w for _, w in ffn_widths)),
        "config_notes": config_notes,
        "multipliers": {
            "td_score_multiplier": desc.td_score_multiplier,
            "scoremean_multiplier": desc.scoremean_multiplier,
            "scorestdev_multiplier": desc.scorestdev_multiplier,
            "lead_multiplier": desc.lead_multiplier,
            "variance_time_multiplier": desc.variance_time_multiplier,
            "shortterm_value_error_multiplier": desc.shortterm_value_error_multiplier,
            "shortterm_score_error_multiplier": desc.shortterm_score_error_multiplier,
        },
    }
    return model, desc, info


# -----------------------------------------------------------------------------
# Evaluation on KataGo .npz validation/holdout datasets
# -----------------------------------------------------------------------------

def collect_npz_files(npz_paths: Sequence[str]) -> List[str]:
    files: List[str] = []
    expanded: List[str] = []
    for raw in npz_paths:
        for part in raw.split(","):
            part = part.strip()
            if part:
                expanded.append(part)

    for p in expanded:
        if os.path.isfile(p):
            if p.endswith(".npz"):
                files.append(p)
            else:
                raise ValueError(f"Expected .npz file or directory, got: {p}")
        elif os.path.isdir(p):
            direct = sorted(
                os.path.join(p, fn) for fn in os.listdir(p) if fn.endswith(".npz")
            )
            if direct:
                files.extend(direct)
            else:
                # Fall back to recursive search if directory contains subdirectories of .npz shards.
                sub_files: List[str] = []
                for root, _dirs, fns in os.walk(p):
                    for fn in fns:
                        if fn.endswith(".npz"):
                            sub_files.append(os.path.join(root, fn))
                files.extend(sorted(sub_files))
        else:
            raise FileNotFoundError(f"NPZ path does not exist: {p}")

    # Deduplicate while preserving deterministic order.
    deduped = list(dict.fromkeys(files))
    if not deduped:
        raise FileNotFoundError(f"No .npz files found under: {npz_paths}")
    return deduped


def _peek_npz_keys(npz_path: str) -> set:
    with zipfile.ZipFile(npz_path, "r") as zf:
        return {
            (name[:-4] if name.endswith(".npy") else name)
            for name in zf.namelist()
        }


def _topk_accuracy_sum(
    pred_logits: torch.Tensor,
    target_probs: torch.Tensor,
    weight: torch.Tensor,
    global_weight: torch.Tensor,
    k: int,
) -> torch.Tensor:
    target_top1 = torch.argmax(target_probs, dim=1, keepdim=True)
    if k == 1:
        hit = (torch.argmax(pred_logits, dim=1, keepdim=True) == target_top1).squeeze(1)
    else:
        pred_topk = torch.topk(pred_logits, k=k, dim=1).indices
        hit = (pred_topk == target_top1).any(dim=1)
    return torch.sum(global_weight * weight * hit.to(global_weight.dtype))


def _slice_batch(batch: Dict[str, Any], n: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if k in ("packedIndex", "packedPos", "packedCuSeqlens", "_katago_ready_event"):
            continue
        if isinstance(v, torch.Tensor):
            out[k] = v[:n]
        else:
            out[k] = v
    return out


def evaluate_model_on_npzs(
    model: Model,
    model_info: Dict[str, Any],
    npz_files: Sequence[str],
    batch_size: int,
    pos_len: int,
    device: torch.device,
    max_samples: Optional[int] = None,
    amp_mode: str = "none",
    seed: int = 0,
    log_interval: int = 10,
) -> Dict[str, Any]:
    """Evaluate a loaded Model on KataGo .npz files using exact KataGo Metrics formulas."""
    first_keys = _peek_npz_keys(npz_files[0])
    has_meta = model.get_has_metadata_encoder()
    if has_meta and "metadataInputNC" not in first_keys:
        raise ValueError(
            f"Model has metadata_encoder (v{model_info['meta_encoder_version']}), "
            f"but {npz_files[0]} does not contain 'metadataInputNC'"
        )

    eval_config = copy.deepcopy(model.config)
    eval_has_qvalues = bool(eval_config.get("predict_q_values", False)) or eval_config["version"] == 16
    if eval_has_qvalues and "qValueTargetsNCMove" not in first_keys:
        logging.warning(
            "Model exports Q-value policy channels, but %s lacks 'qValueTargetsNCMove'; "
            "skipping qwlloss/qscloss.",
            npz_files[0],
        )
        eval_has_qvalues = False
        eval_config["predict_q_values"] = False
        if eval_config["version"] == 16:
            eval_config["version"] = 17

    # Temporarily align model.config["predict_q_values"] if dataset lacks qValueTargetsNCMove
    orig_model_config = model.config
    model.config = eval_config

    metrics_obj = Metrics(world_size=1, raw_model=model)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    use_amp = amp_mode in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16

    # Disable packed-token CPU precomputation inside read_npz_training_data since eval uses unpacked path.
    prev_packed_env = os.environ.get("KATAGO_PACKED_TOKENS")
    os.environ["KATAGO_PACKED_TOKENS"] = "0"

    metric_sums: Dict[str, float] = defaultdict(float)
    extra_sums: Dict[str, float] = defaultdict(float)
    total_samples = 0
    num_batches = 0
    t_start = time.perf_counter()

    batch_iter = None
    try:
        with torch.no_grad():
            model.eval()
            batch_iter = data_processing_pytorch.read_npz_training_data(
                list(npz_files),
                batch_size=batch_size,
                world_size=1,
                rank=0,
                pos_len=pos_len,
                device=device,
                randomize_symmetries=False,
                include_meta=has_meta,
                model_config=eval_config,
            )
            for batch in batch_iter:
                if max_samples is not None:
                    remaining = max_samples - total_samples
                    if remaining <= 0:
                        break
                    cur_n = int(batch["globalInputNC"].shape[0])
                    if cur_n > remaining:
                        batch = _slice_batch(batch, remaining)

                cur_n = int(batch["globalInputNC"].shape[0])
                input_meta = batch["metadataInputNC"] if has_meta else None

                if use_amp:
                    with autocast("cuda", dtype=amp_dtype):
                        model_outputs = model(
                            batch["binaryInputNCHW"],
                            batch["globalInputNC"],
                            input_meta=input_meta,
                        )
                else:
                    model_outputs = model(
                        batch["binaryInputNCHW"],
                        batch["globalInputNC"],
                        input_meta=input_meta,
                    )

                model_outputs = model.float32ify_output(model_outputs)
                postprocessed = model.postprocess_output(model_outputs)

                # KataGo's exact Metrics computation
                batch_metrics = metrics_obj.metrics_dict_batchwise(
                    model,
                    postprocessed,
                    extra_outputs=None,
                    batch=batch,
                    is_training=False,
                    soft_policy_weight_scale=1.0,
                    disable_optimistic_policy=False,
                    meta_kata_only_soft_policy=False,
                    value_loss_scale=1.0,
                    td_value_loss_scales=[0.4, 0.4, 0.4],
                    seki_loss_scale=1.0,
                    variance_time_loss_scale=1.0,
                    main_loss_scale=1.0,
                    intermediate_loss_scale=None,
                    include_model_norms=False,
                )

                for k, v in batch_metrics.items():
                    val = float(v.detach().cpu().item()) if isinstance(v, torch.Tensor) else float(v)
                    metric_sums[k] += val

                # Additional exact exported-head metrics + proxy metrics for heads whose KataGo
                # training loss references a non-exported auxiliary head (TD value / TD score).
                (
                    policy_logits,
                    value_logits,
                    _td_value_logits,
                    _pred_td_score,
                    _ownership_pretanh,
                    _pred_scoring,
                    _futurepos_pretanh,
                    _seki_logits,
                    pred_scoremean,
                    pred_scorestdev,
                    _pred_lead,
                    _pred_variance_time,
                    pred_shortterm_value_error,
                    pred_shortterm_score_error,
                    _scorebelief_logits,
                ) = postprocessed[0]

                input_binary_nchw = batch["binaryInputNCHW"]
                target_policy_ncmove = batch["policyTargetsNCMove"]
                target_global_nc = batch["globalTargetsNC"]

                mask = input_binary_nchw[:, 0, :, :].contiguous()
                h, w = int(input_binary_nchw.shape[2]), int(input_binary_nchw.shape[3])
                policymask = torch.cat((mask.view(cur_n, h * w), mask.new_ones((cur_n, 1))), dim=1)

                target_policy_player = target_policy_ncmove[:, 0, :]
                target_policy_player = target_policy_player / torch.sum(target_policy_player, dim=1, keepdim=True)
                target_policy_player_soft = (target_policy_player + 1e-7) * policymask
                target_policy_player_soft = torch.pow(target_policy_player_soft, 0.25)
                target_policy_player_soft = target_policy_player_soft / torch.sum(
                    target_policy_player_soft, dim=1, keepdim=True
                )

                global_weight = target_global_nc[:, 25]
                w_p0 = target_global_nc[:, 26]
                w_own = target_global_nc[:, 27]
                w_lead = target_global_nc[:, 29]
                w_val = 1.0 - target_global_nc[:, 35]

                p0_logits = policy_logits[:, 0, :]
                p0acc1 = _topk_accuracy_sum(p0_logits, target_policy_player, w_p0, global_weight, 1)
                p0acc2 = _topk_accuracy_sum(p0_logits, target_policy_player, w_p0, global_weight, 2)
                p0acc4 = _topk_accuracy_sum(p0_logits, target_policy_player, w_p0, global_weight, 4)

                # Derived soft policy loss using exported ch 0 scaled by temperature 4 (0.25)
                p0soft_from_p0_temp4 = metrics_obj.loss_policy_player_samplewise(
                    p0_logits * 0.25, target_policy_player_soft, w_p0, global_weight
                ).sum()

                extra_sums["p0acc1_sum"] += float(p0acc1.item())
                extra_sums["p0acc2_sum"] += float(p0acc2.item())
                extra_sums["p0acc4_sum"] += float(p0acc4.item())
                extra_sums["p0softloss_from_p0_temp4_sum"] += float(p0soft_from_p0_temp4.item())
                extra_sums["p0wsum"] += float((global_weight * w_p0).sum().item())
                extra_sums["vwsum"] += float((global_weight * w_val).sum().item())
                extra_sums["owsum"] += float((global_weight * w_own).sum().item())
                extra_sums["leadwsum"] += float((global_weight * w_lead).sum().item())

                # Exported short-term optimistic policy (ch 5, present when policy_out_channels >= 2)
                has_opt_policy = 5 in model_info["policy_channel_map"]
                if has_opt_policy:
                    popt_logits = policy_logits[:, 5, :]
                    p0_opt_loss = metrics_obj.loss_policy_player_samplewise(
                        popt_logits, target_policy_player, w_p0, global_weight
                    ).sum()
                    p0_opt_acc1 = _topk_accuracy_sum(popt_logits, target_policy_player, w_p0, global_weight, 1)
                    p0_opt_acc2 = _topk_accuracy_sum(popt_logits, target_policy_player, w_p0, global_weight, 2)
                    p0_opt_acc4 = _topk_accuracy_sum(popt_logits, target_policy_player, w_p0, global_weight, 4)
                    extra_sums["p0_opt_loss_sum"] += float(p0_opt_loss.item())
                    extra_sums["p0_opt_acc1_sum"] += float(p0_opt_acc1.item())
                    extra_sums["p0_opt_acc2_sum"] += float(p0_opt_acc2.item())
                    extra_sums["p0_opt_acc4_sum"] += float(p0_opt_acc4.item())

                # Proxy metrics for short-term value/score error & short-term optimistic weighting:
                # KataGo's training loss compares pred_shortterm_{value,score}_error against the
                # non-exported td_value[:,2] and pred_td_score[:,2] heads. Using the exported
                # value_logits and pred_scoremean as proxies yields meaningful error evaluation.
                v_probs = torch.softmax(value_logits, dim=1)
                v_proxy = v_probs[:, 0] - v_probs[:, 1]
                st_val_actual = target_global_nc[:, 12] - target_global_nc[:, 13]
                st_score_actual = target_global_nc[:, 15]

                sqerr_v_proxy = torch.square(v_proxy - st_val_actual) + 1.0e-8
                stverr_vproxy = (
                    2.0 * global_weight * w_own * huber_loss(pred_shortterm_value_error, sqerr_v_proxy, delta=0.4)
                ).sum()

                sqerr_s_proxy = torch.square(pred_scoremean - st_score_actual) + 1.0e-4
                stserr_smproxy = (
                    0.00002 * global_weight * w_own * huber_loss(pred_shortterm_score_error, sqerr_s_proxy, delta=100.0)
                ).sum()

                extra_sums["stverrloss_vproxy_sum"] += float(stverr_vproxy.item())
                extra_sums["stserrloss_smproxy_sum"] += float(stserr_smproxy.item())
                extra_sums["pred_scorestdev_sum"] += float((global_weight * w_own * pred_scorestdev).sum().item())
                extra_sums["pred_stverr_sum"] += float((global_weight * w_own * pred_shortterm_value_error).sum().item())
                extra_sums["pred_stserr_sum"] += float((global_weight * w_own * pred_shortterm_score_error).sum().item())

                if has_opt_policy:
                    stv_excess = (st_val_actual - v_proxy) / torch.sqrt(pred_shortterm_value_error + 0.0001)
                    sts_excess = (st_score_actual - pred_scoremean) / torch.sqrt(pred_shortterm_score_error + 0.25)
                    w_sopt_proxy = (
                        torch.clamp(
                            torch.sigmoid((stv_excess - 1.5) * 3.0)
                            + torch.sigmoid((sts_excess - 1.5) * 3.0),
                            min=0.0,
                            max=1.0,
                        )
                        * w_p0
                        * w_own
                    )
                    p0sopt_proxy = metrics_obj.loss_policy_player_samplewise(
                        policy_logits[:, 5, :], target_policy_player, w_sopt_proxy, global_weight
                    ).sum()
                    extra_sums["p0sopt_proxy_sum"] += float(p0sopt_proxy.item())
                    extra_sums["p0soptw_proxy_sum"] += float((global_weight * w_sopt_proxy).sum().item())

                total_samples += cur_n
                num_batches += 1

                if log_interval > 0 and num_batches % log_interval == 0:
                    elapsed = time.perf_counter() - t_start
                    p0l = metric_sums["p0loss_sum"] / total_samples
                    pa1 = extra_sums["p0acc1_sum"] / total_samples
                    vl = metric_sums["vloss_sum"] / total_samples
                    ol = metric_sums["oloss_sum"] / total_samples
                    sml = metric_sums["smloss_sum"] / total_samples
                    logging.info(
                        "[batch %d | %d samples | %.1f samp/s] "
                        "p0loss=%.5f p0acc1=%.4f vloss=%.5f oloss=%.5f smloss=%.5f",
                        num_batches,
                        total_samples,
                        total_samples / max(elapsed, 1e-6),
                        p0l,
                        pa1,
                        vl,
                        ol,
                        sml,
                    )

                if max_samples is not None and total_samples >= max_samples:
                    break
    finally:
        if batch_iter is not None:
            batch_iter.close()
        model.config = orig_model_config
        if prev_packed_env is None:
            os.environ.pop("KATAGO_PACKED_TOKENS", None)
        else:
            os.environ["KATAGO_PACKED_TOKENS"] = prev_packed_env

    elapsed = time.perf_counter() - t_start
    if total_samples == 0:
        raise RuntimeError(
            f"0 samples evaluated (npz files may have fewer rows than --batch-size={batch_size})."
        )

    # Exact KataGo per-sample averages (sum / nsamp), matching train.py & test.py!
    nsamp = float(total_samples)
    katago_all: Dict[str, float] = {}
    for k, v in metric_sums.items():
        if k.endswith("_sum"):
            katago_all[k[:-4]] = v / nsamp
        else:
            katago_all[k] = v

    exported_metrics: Dict[str, float] = {
        "p0loss": katago_all["p0loss"],
        "ptentr": katago_all["ptentr"],
        "p0_kl": katago_all["p0loss"] - katago_all["ptentr"],
        "p0acc1": extra_sums["p0acc1_sum"] / nsamp,
        "pacc1": katago_all["pacc1"],
        "p0acc2": extra_sums["p0acc2_sum"] / nsamp,
        "p0acc4": extra_sums["p0acc4_sum"] / nsamp,
        "vloss": katago_all["vloss"],
        "vloss_unscaled": katago_all["vloss"] / 1.20,
        "vsquare": katago_all["vsquare"],
        "oloss": katago_all["oloss"],
        "smloss": katago_all["smloss"],
        "leadloss": katago_all["leadloss"],
        "vtimeloss": katago_all["vtimeloss"],
    }
    if 5 in model_info["policy_channel_map"]:
        exported_metrics["p0_opt_loss"] = extra_sums["p0_opt_loss_sum"] / nsamp
        exported_metrics["p0_opt_acc1"] = extra_sums["p0_opt_acc1_sum"] / nsamp
        exported_metrics["p0_opt_acc2"] = extra_sums["p0_opt_acc2_sum"] / nsamp
        exported_metrics["p0_opt_acc4"] = extra_sums["p0_opt_acc4_sum"] / nsamp
    if eval_has_qvalues:
        exported_metrics["qwlloss"] = katago_all["qwlloss"]
        exported_metrics["qscloss"] = katago_all["qscloss"]

    def _safe_div(num: float, den: float) -> Optional[float]:
        return (num / den) if den > 0.0 else None

    weight_normalized: Dict[str, Optional[float]] = {
        "p0loss_wnorm": _safe_div(metric_sums["p0loss_sum"], extra_sums["p0wsum"]),
        "ptentr_wnorm": _safe_div(metric_sums["ptentr_sum"], extra_sums["p0wsum"]),
        "p0acc1_wnorm": _safe_div(extra_sums["p0acc1_sum"], extra_sums["p0wsum"]),
        "p0acc2_wnorm": _safe_div(extra_sums["p0acc2_sum"], extra_sums["p0wsum"]),
        "p0acc4_wnorm": _safe_div(extra_sums["p0acc4_sum"], extra_sums["p0wsum"]),
        "vloss_wnorm": _safe_div(metric_sums["vloss_sum"], extra_sums["vwsum"]),
        "oloss_wnorm": _safe_div(metric_sums["oloss_sum"], extra_sums["owsum"]),
        "smloss_wnorm": _safe_div(metric_sums["smloss_sum"], extra_sums["owsum"]),
        "leadloss_wnorm": _safe_div(metric_sums["leadloss_sum"], extra_sums["leadwsum"]),
        "vtimeloss_wnorm": _safe_div(metric_sums["vtimeloss_sum"], extra_sums["owsum"]),
    }

    # Heads that ARE exported in .bin.gz, but whose KataGo training loss uses a non-exported
    # auxiliary head (td_value, td_score, scorebelief) as the reference target/weight.
    partial_proxy_metrics: Dict[str, Any] = {
        "stverrloss_vproxy": extra_sums["stverrloss_vproxy_sum"] / nsamp,
        "stserrloss_smproxy": extra_sums["stserrloss_smproxy_sum"] / nsamp,
        "stverrloss_raw_zero_td": katago_all["evstloss"],
        "stserrloss_raw_zero_td": katago_all["esstloss"],
        "p0softloss_from_p0_temp4": extra_sums["p0softloss_from_p0_temp4_sum"] / nsamp,
        "pred_scorestdev_mean_ow": _safe_div(extra_sums["pred_scorestdev_sum"], extra_sums["owsum"]),
        "pred_stverr_mean_ow": _safe_div(extra_sums["pred_stverr_sum"], extra_sums["owsum"]),
        "pred_stserr_mean_ow": _safe_div(extra_sums["pred_stserr_sum"], extra_sums["owsum"]),
    }
    if 5 in model_info["policy_channel_map"]:
        partial_proxy_metrics["p0sopt_proxy"] = extra_sums["p0sopt_proxy_sum"] / nsamp
        partial_proxy_metrics["p0soptw_proxy"] = extra_sums["p0soptw_proxy_sum"] / nsamp
        partial_proxy_metrics["p0sopt_raw_zero_td"] = katago_all["p0sopt"]
        partial_proxy_metrics["p0soptw_raw_zero_td"] = katago_all["p0soptw"]

    non_exported_aux_metrics = {
        k: katago_all[k]
        for k in (
            "p1loss",
            "p0softloss",
            "p1softloss",
            "p0lopt",
            "p0loptw",
            "tdvloss1",
            "tdvloss2",
            "tdvloss3",
            "tdsloss",
            "sloss",
            "fploss",
            "skloss",
            "sbcdfloss",
            "sbpdfloss",
            "sdregloss",
            "loss",
        )
        if k in katago_all
    }

    return {
        "model_info": model_info,
        "eval_info": {
            "num_npz_files": len(npz_files),
            "npz_files": list(npz_files),
            "num_batches": num_batches,
            "num_samples": total_samples,
            "batch_size": batch_size,
            "pos_len": pos_len,
            "device": str(device),
            "amp": amp_mode,
            "seed": seed,
            "elapsed_sec": elapsed,
            "samples_per_sec": total_samples / max(elapsed, 1e-6),
            "wsum": metric_sums["wsum"],
            "p0wsum": extra_sums["p0wsum"],
            "vwsum": extra_sums["vwsum"],
            "owsum": extra_sums["owsum"],
            "leadwsum": extra_sums["leadwsum"],
        },
        "exported_head_metrics": exported_metrics,
        "weight_normalized_metrics": weight_normalized,
        "exported_head_proxy_metrics": partial_proxy_metrics,
        "non_exported_aux_head_metrics_zeroed": non_exported_aux_metrics,
        "raw_katago_metrics": katago_all,
    }


def _print_eval_summary(res: Dict[str, Any]) -> None:
    mi = res["model_info"]
    ei = res["eval_info"]
    em = res["exported_head_metrics"]
    wn = res["weight_normalized_metrics"]
    pm = res["exported_head_proxy_metrics"]
    am = res["non_exported_aux_head_metrics_zeroed"]

    print("=" * 84)
    print(f"KataGo .bin.gz PyTorch Validation Summary: {mi['bin_model_name']}")
    print("=" * 84)
    print(
        f"  Format version : v{mi['version']} | trunk_norm={mi['trunk_norm_kind']} "
        f"(spatial={mi['trunk_rmsnorm_spatial']}) | act={mi['activation']}"
    )
    print(
        f"  Architecture   : {mi['num_blocks']} blocks, c_trunk={mi['trunk_num_channels']}, "
        f"c_mid={mi['mid_num_channels']}, policy_ch={mi['policy_channel_map']}"
    )
    if mi["distinct_ffn_widths"]:
        print(
            f"  FFN widths     : distinct={mi['distinct_ffn_widths']} "
            f"(count={len(mi['ffn_widths'])})"
        )
    print(
        f"  Dataset        : {ei['num_samples']} samples ({ei['num_batches']} batches of {ei['batch_size']}) "
        f"across {ei['num_npz_files']} .npz file(s) in {ei['elapsed_sec']:.2f}s ({ei['samples_per_sec']:.1f} samp/s)"
    )
    print(
        f"  Weight sums    : wsum={ei['wsum']:.1f}, p0wsum={ei['p0wsum']:.1f}, "
        f"vwsum={ei['vwsum']:.1f}, owsum={ei['owsum']:.1f}, leadwsum={ei['leadwsum']:.1f}"
    )

    print("\n[EXACT Exported-Head Metrics (KataGo per-sample formula, matching train.py/test.py)]")
    for k in (
        "p0loss",
        "ptentr",
        "p0_kl",
        "p0acc1",
        "p0acc2",
        "p0acc4",
        "vloss",
        "vloss_unscaled",
        "vsquare",
        "oloss",
        "smloss",
        "leadloss",
        "vtimeloss",
        "p0_opt_loss",
        "p0_opt_acc1",
        "p0_opt_acc2",
        "p0_opt_acc4",
        "qwlloss",
        "qscloss",
    ):
        if k in em:
            print(f"  {k:<18s} = {em[k]:.6f}")

    print("\n[Weight-Normalized Exported-Head Metrics (sum / active_weight_sum)]")
    for k, v in wn.items():
        if v is not None:
            print(f"  {k:<18s} = {v:.6f}")

    print("\n[Exported Heads Whose KataGo Training Target Uses Non-Exported TD/Aux Heads]")
    print("  (stverr/stserr/p0sopt heads ARE exported, but KataGo's loss references td_value/td_score)")
    for k, v in pm.items():
        if v is not None:
            print(f"  {k:<26s} = {v:.6f}")

    print("\n[Non-Exported Training-Only Aux Heads (NOT in .bin.gz, weights zeroed — DO NOT COMPARE)]")
    aux_line = ", ".join(f"{k}={v:.5f}" for k, v in am.items())
    print(f"  {aux_line}")
    print("=" * 84)


# -----------------------------------------------------------------------------
# End-to-end --self-test using actual python/export_model_pytorch.py
# -----------------------------------------------------------------------------

def _randomize_norm_and_bias_params(model: Model, gen: torch.Generator) -> None:
    """Populate BN running stats, gamma, beta, BiasMask beta, and RMSNorm weights with non-trivial values."""
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, NormMask):
                if mod.is_using_batchnorm:
                    mod.running_mean.copy_(torch.randn(mod.running_mean.shape, generator=gen) * 0.5)
                    mod.running_std.copy_(torch.empty(mod.running_std.shape).uniform_(0.35, 2.2, generator=gen))
                if mod.gamma is not None:
                    mod.gamma.copy_(torch.randn(mod.gamma.shape, generator=gen) * 0.25)
                mod.beta.copy_(torch.randn(mod.beta.shape, generator=gen) * 0.25)
            elif isinstance(mod, BiasMask):
                mod.beta.copy_(torch.randn(mod.beta.shape, generator=gen) * 0.25)
            elif isinstance(mod, RMSNormMask):
                if not mod.spatial and mod.norm is not None:
                    mod.norm.weight.copy_(torch.empty(mod.norm.weight.shape).uniform_(0.5, 1.5, generator=gen))
                elif mod.spatial:
                    mod.gamma.copy_(torch.empty(mod.gamma.shape).uniform_(0.5, 1.5, generator=gen))
                mod.beta.copy_(torch.randn(mod.beta.shape, generator=gen) * 0.25)
            elif isinstance(mod, torch.nn.RMSNorm):
                mod.weight.copy_(torch.empty(mod.weight.shape).uniform_(0.5, 1.5, generator=gen))


def _make_mixed_board_inputs(pos_len: int, device: torch.device, seed: int = 1234) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create a batch of 4 mixed-size boards (19x19, 13x13, 9x9, 7x11) with masked binary features."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    board_sizes = [(pos_len, pos_len), (min(13, pos_len), min(13, pos_len)), (min(9, pos_len), min(9, pos_len)), (min(7, pos_len), min(11, pos_len))]
    n = len(board_sizes)
    bin_in = torch.zeros((n, 22, pos_len, pos_len), dtype=torch.float32)
    for b, (bh, bw) in enumerate(board_sizes):
        bin_in[b, 0, :bh, :bw] = 1.0  # on-board mask
        rand_feat = (torch.rand((21, bh, bw), generator=gen) > 0.75).float()
        bin_in[b, 1:, :bh, :bw] = rand_feat
    global_in = torch.randn((n, 19), generator=gen, dtype=torch.float32) * 0.5
    return bin_in.to(device), global_in.to(device)


def _export_via_official_script(
    model: Model,
    tmpdir: str,
    prefix: str,
    prune_dead_ffn: bool = False,
    gzip_output: bool = True,
) -> str:
    ckpt_path = os.path.join(tmpdir, f"{prefix}.ckpt")
    torch.save({"config": model.config, "model": model.state_dict()}, ckpt_path)

    export_script = os.path.join(_PYTHON_DIR, "export_model_pytorch.py")
    cmd = [
        sys.executable,
        export_script,
        "-checkpoint", ckpt_path,
        "-export-dir", tmpdir,
        "-model-name", f"selftest_{prefix}",
        "-filename-prefix", prefix,
        "-ignore-attn-logit-bound",
        "-ignore-attn-pv-bound",
    ]
    if prune_dead_ffn:
        cmd.extend(["-prune-dead-ffn-channels", "-prune-ffn-scratch-factor", "3.0"])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = _PYTHON_DIR + (os.pathsep + existing_pp if existing_pp else "")
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"export_model_pytorch.py failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    bin_path = os.path.join(tmpdir, f"{prefix}.bin")
    if not gzip_output:
        return bin_path
    gz_path = bin_path + ".gz"
    with open(bin_path, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=1) as f_out:
        f_out.write(f_in.read())
    return gz_path


def _compare_exported_outputs(
    orig_post: Tuple[torch.Tensor, ...],
    loaded_post: Tuple[torch.Tensor, ...],
    policy_channel_map: Sequence[int],
    tol: float = 1e-5,
    label: str = "",
) -> Dict[str, float]:
    (
        o_pol, o_val, _o_tdv, _o_tds, o_own, _o_sc, _o_fp, _o_sk,
        o_sm, o_sd, o_lead, o_vt, o_stve, o_stse, _o_sb,
    ) = orig_post
    (
        l_pol, l_val, _l_tdv, _l_tds, l_own, _l_sc, _l_fp, _l_sk,
        l_sm, l_sd, l_lead, l_vt, l_stve, l_stse, _l_sb,
    ) = loaded_post

    checks: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "value_logits": (o_val, l_val),
        "ownership_pretanh": (o_own, l_own),
        "pred_scoremean": (o_sm, l_sm),
        "pred_scorestdev": (o_sd, l_sd),
        "pred_lead": (o_lead, l_lead),
        "pred_variance_time": (o_vt, l_vt),
        "pred_shortterm_value_error": (o_stve, l_stve),
        "pred_shortterm_score_error": (o_stse, l_stse),
    }
    for ch in policy_channel_map:
        checks[f"policy_ch{ch}"] = (o_pol[:, ch, :], l_pol[:, ch, :])

    diffs: Dict[str, float] = {}
    for name, (a, b) in checks.items():
        diff = float((a - b).abs().max().item())
        diffs[name] = diff
        if not math.isfinite(diff) or diff >= tol:
            raise AssertionError(
                f"[{label}] Parity failure on {name}: max_abs_diff={diff:.3e} >= tol={tol:.1e}"
            )
    return diffs


def run_self_test(device: torch.device, tol: float = 1e-5) -> None:
    """Export fresh models via export_model_pytorch.py, reload via load_bin_gz_model, verify <1e-5 parity."""
    logging.info("Running --self-test on device=%s (tol=%.1e)...", device, tol)

    # Strict FP32 precision during parity checks
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    pos_len = 19
    bin_in, global_in = _make_mixed_board_inputs(pos_len=pos_len, device=device, seed=2026)

    def _run_case(
        case_name: str,
        model_kind: str,
        config_overrides: Optional[Dict[str, Any]] = None,
        zero_ffn_specs: Optional[List[Tuple[int, int, int]]] = None,
        prune_dead_ffn: bool = False,
        gzip_output: bool = True,
        load_kind: Optional[str] = None,
    ) -> None:
        cfg = copy.deepcopy(modelconfigs.config_of_name[model_kind])
        if config_overrides:
            cfg.update(config_overrides)

        torch.manual_seed(42)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(1337)

        orig = Model(cfg, pos_len=pos_len)
        orig.initialize()
        _randomize_norm_and_bias_params(orig, gen)

        if zero_ffn_specs:
            with torch.no_grad():
                for blk_idx, sub_idx, keep_k in zero_ffn_specs:
                    ffn = orig.blocks[blk_idx].blockstack[sub_idx]
                    assert isinstance(ffn, TransformerFFNBlock)
                    ffn.ffn_linear1.weight[keep_k:, :].zero_()
                    if ffn.use_swiglu:
                        ffn.ffn_linear_gate.weight[keep_k:, :].zero_()
                    ffn.ffn_linear2.weight[:, keep_k:].zero_()

        orig.use_flex_attention = False
        orig.eval()

        with tempfile.TemporaryDirectory(prefix="katago_bin_selftest_") as tmpdir:
            exported_path = _export_via_official_script(
                orig,
                tmpdir=tmpdir,
                prefix=case_name,
                prune_dead_ffn=prune_dead_ffn,
                gzip_output=gzip_output,
            )

            loaded, _desc, info = load_bin_gz_model(
                exported_path,
                model_kind=(load_kind if load_kind is not None else model_kind),
                pos_len=pos_len,
                device=device,
                use_flex_attention=False,
            )

        if prune_dead_ffn:
            assert len(info["distinct_ffn_widths"]) > 1, (
                f"[{case_name}] Expected pruned distinct FFN widths > 1, got {info['distinct_ffn_widths']}"
            )

        orig_dev = orig.to(device)
        orig_dev.eval()
        with torch.no_grad():
            o_post = orig_dev.postprocess_output(orig_dev.float32ify_output(orig_dev(bin_in, global_in)))[0]
            l_post = loaded.postprocess_output(loaded.float32ify_output(loaded(bin_in, global_in)))[0]

        diffs = _compare_exported_outputs(
            o_post,
            l_post,
            policy_channel_map=info["policy_channel_map"],
            tol=tol,
            label=case_name,
        )
        worst_name, worst_val = max(diffs.items(), key=lambda kv: kv[1])
        logging.info(
            "  PASS %-32s | max_diff=%.3e (%s) | policy_ch=%s | ffn_widths=%s",
            case_name,
            worst_val,
            worst_name,
            info["policy_channel_map"],
            info["distinct_ffn_widths"],
        )

    # 1. Target architecture: b10c384h6nbttflrs-fson-silu (.bin.gz, BN trunk tip, 2 policy ch)
    _run_case(
        case_name="b10c384_fson_silu_gz",
        model_kind="b10c384h6nbttflrs-fson-silu",
        gzip_output=True,
    )

    # 2. Target architecture with pruned dead FFN channels (multiple distinct pruned widths!)
    _run_case(
        case_name="b10c384_fson_silu_pruned_ffn",
        model_kind="b10c384h6nbttflrs-fson-silu",
        zero_ffn_specs=[(0, 1, 128), (0, 3, 200), (3, 1, 300), (5, 3, 192)],
        prune_dead_ffn=True,
        gzip_output=True,
    )

    # 3. Spatial RMSNormMask trunk tip (-rsnh), tested with mismatched --model-kind auto-adaptation
    _run_case(
        case_name="b5c384_rsnh_spatial_rmsnorm",
        model_kind="b5c384h6nbttflrs-fson-silu-rsnh",
        gzip_output=True,
        load_kind="b5c384h6nbttflrs-fson-silu",
    )

    # 4. Non-spatial RMSNormMask (-rnh) + 4 exported policy channels (predict_q_values=True)
    _run_case(
        case_name="b5c384_rnh_qvalues_4ch",
        model_kind="b5c384h6nbttflrs-fson-silu-rnh",
        config_overrides={"predict_q_values": True},
        gzip_output=False,
        load_kind="auto",
    )

    # 5. BiasMask trunk tip with non-None fixscale (-bnh, also has_intermediate_head on source)
    _run_case(
        case_name="b5c384_bnh_biasmask_scale",
        model_kind="b5c384h6nbttflrs-fson-silu-bnh",
        gzip_output=True,
        load_kind="b5c384h6nbttflrs-fson-silu-bnh",
    )

    # 6. QK-Norm transformer (b10c384h6nbttflrsqkn-fson-silu) loaded via auto config inference
    _run_case(
        case_name="b10c384_fson_silu_qkn_auto",
        model_kind="b10c384h6nbttflrsqkn-fson-silu",
        gzip_output=True,
        load_kind="auto",
    )

    logging.info("ALL SELF-TESTS PASSED (max abs diff < %.1e across all exported outputs)!", tol)


# -----------------------------------------------------------------------------
# CLI entrypoint
# -----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load a KataGo .bin / .bin.gz model into PyTorch Model and evaluate on .npz datasets."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end export via export_model_pytorch.py -> reload -> <1e-5 output parity test.",
    )
    parser.add_argument(
        "--model-bin",
        type=str,
        default=None,
        help="Path to KataGo .bin.gz (or .bin) model file.",
    )
    parser.add_argument(
        "--model-kind",
        type=str,
        default="b10c384h6nbttflrs-fson-silu",
        help="Base model config name in modelconfigs.config_of_name, or 'auto' to infer from .bin.gz.",
    )
    parser.add_argument(
        "--npz-paths",
        type=str,
        nargs="+",
        default=None,
        help="One or more .npz files or directories containing .npz validation shards (comma-separated also supported).",
    )
    parser.add_argument(
        "--pos-len",
        type=int,
        default=19,
        help="Board spatial size pos_len (default: 19).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional maximum number of samples to evaluate (default: all usable batches).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Evaluation batch size (default: 512).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device (default: 'cuda:0' for evaluation, 'cpu' for --self-test if omitted).",
    )
    parser.add_argument(
        "--amp",
        type=str,
        choices=["none", "bf16", "fp16"],
        default="none",
        help="Optional CUDA autocast dtype for trunk (default: none = exact FP32).",
    )
    parser.add_argument(
        "--no-tf32",
        action="store_true",
        help="Disable TF32 matmul/cuDNN acceleration for strict FP32 precision.",
    )
    parser.add_argument(
        "--use-flex-attention",
        action="store_true",
        help="Enable flex_attention on CUDA (default: False = eager SDPA for zero compile overhead).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible history-dropout in read_npz_training_data (default: 0).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log progress every N batches (default: 10; 0 disables progress logs).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output path to save full evaluation results as JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        dev_str = args.device if args.device is not None else "cpu"
        device = torch.device(dev_str)
        run_self_test(device=device)
        if args.model_bin is None:
            return

    if not args.model_bin:
        parser.error("--model-bin is required unless --self-test is specified.")
    if not args.npz_paths:
        parser.error("--npz-paths is required for evaluation.")

    dev_str = args.device if args.device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {dev_str!r}, but CUDA is not available.")

    if args.no_tf32:
        torch.set_float32_matmul_precision("highest")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_float32_matmul_precision("high")

    logging.info("Loading model from %s (model_kind=%s, device=%s)...", args.model_bin, args.model_kind, device)
    t_load = time.perf_counter()
    model, _desc, model_info = load_bin_gz_model(
        args.model_bin,
        model_kind=args.model_kind,
        pos_len=args.pos_len,
        device=device,
        use_flex_attention=args.use_flex_attention,
    )
    logging.info(
        "Loaded %s (v%d, %d blocks, trunk_norm=%s, policy_ch=%s, ffn_widths=%s) in %.2fs",
        model_info["bin_model_name"],
        model_info["version"],
        model_info["num_blocks"],
        model_info["trunk_norm_kind"],
        model_info["policy_channel_map"],
        model_info["distinct_ffn_widths"],
        time.perf_counter() - t_load,
    )
    for note in model_info["config_notes"]:
        logging.info("  Config adapted: %s", note)

    npz_files = collect_npz_files(args.npz_paths)
    logging.info(
        "Evaluating on %d .npz file(s) (batch_size=%d, max_samples=%s, amp=%s)...",
        len(npz_files),
        args.batch_size,
        args.max_samples,
        args.amp,
    )

    results = evaluate_model_on_npzs(
        model=model,
        model_info=model_info,
        npz_files=npz_files,
        batch_size=args.batch_size,
        pos_len=args.pos_len,
        device=device,
        max_samples=args.max_samples,
        amp_mode=args.amp,
        seed=args.seed,
        log_interval=args.log_interval,
    )

    _print_eval_summary(results)

    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=False)
        logging.info("Wrote JSON results to %s", args.out_json)


if __name__ == "__main__":
    main()
