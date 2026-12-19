import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from katago.train import modelconfigs
from katago.train.model_pytorch import (
    Model,
    PackedTokens,
    _pack_board_tokens,
    compute_attn_logit_dataless_bounds,
)
from katago.train.z2_equivariant import (
    build_z2_twin_inputs,
    combine_z2_value_outputs,
    make_z2_input_buffers,
)


def _tiny_z2_config():
    cfg = dict(modelconfigs.config_of_name["b10c512z2h4nbttflrsqkn-fson-silu"])
    cfg["trunk_num_channels"] = 32
    cfg["mid_num_channels"] = 32
    cfg["transformer_ffn_channels"] = 48
    cfg["transformer_heads"] = 2
    cfg["transformer_kv_heads"] = 2
    cfg["attention_query_head_dim"] = 16
    cfg["attention_value_head_dim"] = 16
    cfg["block_kind"] = [
        ["block1", "bottlenest2transformerropesg"],
        ["block2", "bottlenest2transformerropesg"],
    ]
    cfg["p1_num_channels"] = 16
    cfg["g1_num_channels"] = 16
    cfg["v1_num_channels"] = 16
    cfg["v2_size"] = 16
    cfg["sbv2_num_channels"] = 16
    return cfg


def _make_random_boards(batch_size: int = 4, pos_len: int = 9, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros((batch_size, 22, pos_len, pos_len), dtype=torch.float32)
    sizes = [(pos_len, pos_len), (pos_len - 2, pos_len - 2), (pos_len - 3, pos_len - 1), (pos_len, pos_len - 2)]
    for b in range(batch_size):
        h, w = sizes[b % len(sizes)]
        x[b, 0, :h, :w] = 1.0
        # Random disjoint black/white stones on-board
        r = torch.rand((h, w), generator=g)
        x[b, 1, :h, :w] = (r < 0.25).float()
        x[b, 2, :h, :w] = ((r >= 0.25) & (r < 0.50)).float()
        x[b, 3, :h, :w] = (torch.rand((h, w), generator=g) < 0.1).float()
        x[b, 18, :h, :w] = (torch.rand((h, w), generator=g) < 0.05).float()
        x[b, 19, :h, :w] = (torch.rand((h, w), generator=g) < 0.05).float()
    glob = torch.randn((batch_size, 19), generator=g) * 0.2
    glob[:, 18] = torch.tensor([0.5, -0.5, 0.5, -0.5][:batch_size])
    return x, glob


def test_b10c512z2_param_parity_and_reg_dict():
    cfg_base = modelconfigs.config_of_name["b10c384h6nbttflrsqkn-fson-silu"]
    cfg_z2 = modelconfigs.config_of_name["b10c512z2h4nbttflrsqkn-fson-silu"]

    m_base = Model(cfg_base, pos_len=19)
    m_z2 = Model(cfg_z2, pos_len=19)
    m_z2.initialize()

    p_base = sum(p.numel() for p in m_base.parameters())
    p_z2 = sum(p.numel() for p in m_z2.parameters())
    assert p_z2 <= p_base, f"Expected Z2 params ({p_z2}) <= base ({p_base})"
    assert p_z2 > 0.90 * p_base, f"Expected Z2 params ({p_z2}) close to base ({p_base})"

    reg_dict = {}
    m_z2.add_reg_dict(reg_dict)
    reg_ids = [id(p) for plist in reg_dict.values() for p in plist]
    all_ids = [id(p) for p in m_z2.parameters()]
    assert len(reg_ids) == len(set(reg_ids)), "Duplicate parameters in reg_dict"
    assert set(reg_ids) == set(all_ids), f"Missing/extra params in reg_dict: {len(all_ids)} vs {len(reg_ids)}"

    bounds = compute_attn_logit_dataless_bounds(m_z2)
    assert len(bounds) == 20
    assert all(math.isfinite(v) and v > 0 for v in bounds.values())


@pytest.mark.parametrize("train_mode", [False, True])
def test_exact_z2_stream_swap_equivariance_and_grad_cos(train_mode):
    torch.manual_seed(123)
    cfg = _tiny_z2_config()
    model = Model(cfg, pos_len=9)
    model.initialize()
    model.train(train_mode)
    # Use nonzero weights on column 19 (to_move) too; swap streams directly via zeroing col 19
    # OR verifying exact swap of (x_u, g_u_20) <-> (x_v, g_v_20).
    x, glob = _make_random_boards(batch_size=4, pos_len=9, seed=7)
    bin_perm, glob_mult = make_z2_input_buffers()

    # Zero to_move column so color_flip(x, glob) performs an exact stream swap (u <-> v).
    with torch.no_grad():
        model.linear_global.weight[:, 19].zero_()

    x_flip = x.index_select(1, bin_perm)
    glob_flip = glob * glob_mult

    out1 = model(x, glob)[0]
    out2 = model(x_flip, glob_flip)[0]

    pol1, val1, misc1, more1, own1, sc1, fp1, sk1, sb1 = out1
    pol2, val2, misc2, more2, own2, sc2, fp2, sk2, sb2 = out2

    tol = 1e-5
    # win <-> loss, draw even
    assert torch.allclose(val1[:, 0], val2[:, 1], atol=tol)
    assert torch.allclose(val1[:, 1], val2[:, 0], atol=tol)
    assert torch.allclose(val1[:, 2], val2[:, 2], atol=tol)
    # scoremean & lead odd; scorestdev & vtime even; td_val swaps 0<->1
    assert torch.allclose(misc1[:, 0], -misc2[:, 0], atol=tol)
    assert torch.allclose(misc1[:, 1], misc2[:, 1], atol=tol)
    assert torch.allclose(misc1[:, 2], -misc2[:, 2], atol=tol)
    assert torch.allclose(misc1[:, 3], misc2[:, 3], atol=tol)
    assert torch.allclose(misc1[:, 4], misc2[:, 5], atol=tol)
    assert torch.allclose(misc1[:, 5], misc2[:, 4], atol=tol)
    assert torch.allclose(misc1[:, 6], misc2[:, 6], atol=tol)
    assert torch.allclose(misc1[:, 7], misc2[:, 8], atol=tol)
    assert torch.allclose(misc1[:, 8], misc2[:, 7], atol=tol)
    assert torch.allclose(misc1[:, 9], misc2[:, 9], atol=tol)
    # shortterm err even; td_val_short swaps; td_score odd
    assert torch.allclose(more1[:, 0:2], more2[:, 0:2], atol=tol)
    assert torch.allclose(more1[:, 2], more2[:, 3], atol=tol)
    assert torch.allclose(more1[:, 3], more2[:, 2], atol=tol)
    assert torch.allclose(more1[:, 4], more2[:, 4], atol=tol)
    assert torch.allclose(more1[:, 5:8], -more2[:, 5:8], atol=tol)
    # spatial odd targets
    assert torch.allclose(own1, -own2, atol=tol)
    assert torch.allclose(sc1, -sc2, atol=tol)
    assert torch.allclose(fp1, -fp2, atol=tol)
    # seki: 0 even, 1<->2 swap, 3 even
    assert torch.allclose(sk1[:, 0], sk2[:, 0], atol=tol)
    assert torch.allclose(sk1[:, 1], sk2[:, 2], atol=tol)
    assert torch.allclose(sk1[:, 2], sk2[:, 1], atol=tol)
    assert torch.allclose(sk1[:, 3], sk2[:, 3], atol=tol)
    # scorebelief log-probs valid distribution and flipped exactly
    assert torch.allclose(torch.exp(sb1).sum(dim=1), torch.ones(4), atol=1e-5)
    assert torch.allclose(sb1, torch.flip(sb2, dims=[1]), atol=tol)

    # Exact +1.0000 0-ply gradient cosine on all non-to_move parameters: grad V(s) == -grad V(flip(s))!
    # (Column 19 of linear_global is the turn-specific sente weight whose input stays +s/-s on both sides.)
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    p1 = F.softmax(val1, dim=-1)
    v1_scalar = (p1[:, 0] - p1[:, 1]).sum()
    g1 = torch.autograd.grad(v1_scalar, params, allow_unused=True)
    p2 = F.softmax(val2, dim=-1)
    v2_scalar = (p2[:, 0] - p2[:, 1]).sum()
    g2 = torch.autograd.grad(v2_scalar, params, allow_unused=True)

    f1_parts, f2_parts = [], []
    for (n, p), ga, gb in zip(named_params, g1, g2):
        ta = torch.zeros_like(p) if ga is None else ga
        tb = torch.zeros_like(p) if gb is None else gb
        if n == "linear_global.weight":
            ta = ta[:, :19]
            tb = tb[:, :19]
        f1_parts.append(ta.reshape(-1))
        f2_parts.append(tb.reshape(-1))
    f1 = torch.cat(f1_parts)
    f2 = torch.cat(f2_parts)
    cos = F.cosine_similarity(f1.unsqueeze(0), (-f2).unsqueeze(0)).item()
    assert cos > 0.9999, f"Expected exact +1.0 0-ply gradient cosine on non-col19 params, got {cos}"


def test_z2_sente_expressivity_and_layout_parity():
    torch.manual_seed(42)
    cfg = _tiny_z2_config()
    model = Model(cfg, pos_len=9)
    model.initialize()
    model.eval()

    x, glob = _make_random_boards(batch_size=4, pos_len=9, seed=9)
    bin_perm, glob_mult = make_z2_input_buffers()
    x_flip = x.index_select(1, bin_perm)
    glob_flip = glob * glob_mult

    # With nonzero col-19 (to_move) weights, V(s) + V(flip(s)) can be nonzero (expresses sente!).
    out_s = model(x, glob)[0]
    out_f = model(x_flip, glob_flip)[0]
    p_s = F.softmax(out_s[1], dim=-1)
    p_f = F.softmax(out_f[1], dim=-1)
    v_s = p_s[:, 0] - p_s[:, 1]
    v_f = p_f[:, 0] - p_f[:, 1]
    assert (v_s + v_f).abs().max().item() > 1e-5, "Expected nonzero sente expressivity when to_move col is active"

    # Parity across NCHW vs NSC seq_layout vs _forward_per_block_units
    model.transformer_seq_layout = False
    model.compile_per_block_trunk = False
    ref = model(x, glob)[0]

    model.transformer_seq_layout = True
    model.compile_per_block_trunk = False
    seq_out = model(x, glob)[0]

    model.compile_per_block_trunk = True
    pb_out = model(x, glob)[0]

    for idx, (a, b, c) in enumerate(zip(ref, seq_out, pb_out)):
        assert torch.allclose(a, b, atol=1e-5), f"NCHW vs NSC mismatch on output {idx}"
        assert torch.allclose(a, c, atol=1e-5), f"NCHW vs per-block mismatch on output {idx}"


def test_z2_prepacked_mirror_matches_pack_board_tokens():
    x, _ = _make_random_boards(batch_size=4, pos_len=9, seed=11)
    mask = x[:, 0:1, :, :].contiguous()
    mask_2b = torch.cat((mask, mask), dim=0)

    p_ref, idx_ref = _pack_board_tokens(mask_2b)

    p_half, idx_half = _pack_board_tokens(mask)
    b_orig = mask.shape[0]
    t_half = idx_half.shape[0]
    pos_v = torch.stack((p_half.pos[0], p_half.pos[1] + b_orig), dim=0)
    pos_mir = torch.cat((p_half.pos, pos_v), dim=1)
    cu_mir = torch.cat((p_half.cu_seqlens, p_half.cu_seqlens[1:] + t_half), dim=0)
    idx_mir = torch.cat((idx_half, idx_half + b_orig * 9 * 9), dim=0)

    assert torch.equal(pos_mir, p_ref.pos)
    assert torch.equal(cu_mir, p_ref.cu_seqlens)
    assert torch.equal(idx_mir, idx_ref)


def test_z2_aurora_step_finite():
    from muon.muon import SingleDeviceMuonWithAuxAdam

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    cfg = _tiny_z2_config()
    model = Model(cfg, pos_len=9).to(device)
    model.initialize()
    model.train()

    reg_dict = {}
    model.add_reg_dict(reg_dict)
    muon_params = [p for p in reg_dict["normal"] + reg_dict["normal_attn"] if p.ndim >= 2]
    muon_ids = {id(p) for p in muon_params}
    adam_params = [p for p in model.parameters() if id(p) not in muon_ids]

    opt = SingleDeviceMuonWithAuxAdam(
        [
            {"params": muon_params, "use_muon": True, "lr": 1e-3, "weight_decay": 1e-4},
            {"params": adam_params, "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
        ],
        use_aurora=True,
        aurora_pp_iterations=2,
        aurora_pp_beta=0.5,
    )
    x, glob = _make_random_boards(batch_size=4, pos_len=9, seed=13)
    x, glob = x.to(device), glob.to(device)
    out = model(x, glob)[0]
    loss = sum(t.float().pow(2).mean() for t in out)
    loss.backward()
    opt.step()
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Nonfinite param {n} after Aurora step"
