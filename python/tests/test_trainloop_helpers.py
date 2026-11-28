"""Unit tests for training-loop helpers (lookahead foreach, async metrics readback, batch prefetch)."""

import pytest
import torch

from katago.train import trainloop_helpers


def test_lookahead_foreach_matches_per_parameter():
    torch.manual_seed(1)
    shapes = [(32, 16), (16, 32), (16,), (4, 8, 1, 1)]
    params_a = [torch.randn(s) for s in shapes for _ in range(3)]
    slows_a = [p + 0.01 * torch.randn_like(p) for p in params_a]
    params_b = [p.clone() for p in params_a]
    slows_b = [s.clone() for s in slows_a]

    for _ in range(3):
        trainloop_helpers.lookahead_sync_(params_a, slows_a, 0.5, foreach=True)
        trainloop_helpers.lookahead_sync_(params_b, slows_b, 0.5, foreach=False)
        for p in params_a + params_b:
            p.add_(0.003)
    for a, b in zip(params_a + slows_a, params_b + slows_b):
        assert torch.equal(a, b)

    trainloop_helpers.lookahead_restore_(params_a, slows_a, foreach=True)
    trainloop_helpers.lookahead_restore_(params_b, slows_b, foreach=False)
    for a, b in zip(params_a, params_b):
        assert torch.equal(a, b)


def test_async_metrics_readback_cpu_noop_and_cuda_parity():
    reader = trainloop_helpers.AsyncMetricsReadback()
    cpu_metrics = {"loss": torch.tensor(1.5), "lr": 0.01}
    assert reader.start(cpu_metrics) is None
    assert "loss" in cpu_metrics

    if not torch.cuda.is_available():
        return
    m1 = {"loss": torch.tensor(2.25, device="cuda"), "gnorm_batch": torch.tensor(float("inf"), device="cuda"), "exgnorm_sum": torch.tensor(1.0, device="cuda"), "lr": 0.01}
    m2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in m1.items()}
    handle = reader.start(m1)
    assert handle is not None
    out_async = reader.finish(handle, m1)
    out_sync = trainloop_helpers.detensorify_metrics(m2)
    assert out_async == out_sync


def test_prefetch_batches_order_early_stop_and_errors(monkeypatch):
    monkeypatch.setenv("KATAGO_DATA_PREFETCH_THREAD", "1")
    monkeypatch.setenv("KATAGO_ASYNC_PREFETCH_STREAM", "0")

    items = [{"i": i} for i in range(10)]
    assert list(trainloop_helpers.prefetch_batches(iter(items), depth=2)) == items

    # Early consumer break must stop cleanly without hanging.
    gen = trainloop_helpers.prefetch_batches(iter(items), depth=2)
    assert next(gen) == {"i": 0}
    gen.close()

    # Producer exceptions propagate to the consumer.
    def failing():
        yield {"i": 0}
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        list(trainloop_helpers.prefetch_batches(failing(), depth=2))
