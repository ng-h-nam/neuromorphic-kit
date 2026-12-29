import numpy as np
import pytest

from core.lif import (
    aggregate_input_current,
    compute_lif_stats,
    simulate_lif,
)


def test_aggregate_input_current_modes() -> None:
    spikes = np.array(
        [
            [1, 0, 1],
            [0, 0, 1],
        ],
        dtype=np.int8,
    )

    mean_out = aggregate_input_current(spikes, mode="mean")
    sum_out = aggregate_input_current(spikes, mode="sum")
    single_out = aggregate_input_current(spikes, mode="single", channel_idx=1)

    assert np.allclose(mean_out, [0.5, 0.0, 1.0])
    assert np.allclose(sum_out, [1.0, 0.0, 2.0])
    assert np.allclose(single_out, [0.0, 0.0, 1.0])
    assert mean_out.dtype == np.float32


def test_aggregate_input_current_errors() -> None:
    spikes_2d = np.zeros((2, 5), dtype=np.int8)
    spikes_1d = np.zeros((5,), dtype=np.int8)

    with pytest.raises(ValueError):
        aggregate_input_current(spikes_2d, mode="invalid")

    with pytest.raises(IndexError):
        aggregate_input_current(spikes_2d, mode="single", channel_idx=5)

    with pytest.raises(ValueError):
        aggregate_input_current(spikes_1d, mode="mean")


def test_simulate_lif_firing_and_reset() -> None:
    # Hand-checked example:
    # t=0: v = 0.8*0 + 0.6 = 0.60 < 1.0  -> s=0
    # t=1: v = 0.8*0.6 + 0.6 = 1.08 >= 1.0 -> s=1, reset to 0.0
    # t=2: v = 0.8*0 + 0.6 = 0.60 < 1.0  -> s=0
    current = np.array([0.6, 0.6, 0.6], dtype=np.float32)
    v_trace, out_spikes = simulate_lif(
        current,
        beta=0.8,
        weight=1.0,
        v_th=1.0,
        v_reset=0.0,
    )

    assert v_trace.shape == (3,)
    assert out_spikes.shape == (3,)
    assert v_trace.dtype == np.float32
    assert out_spikes.dtype == np.int8
    assert np.allclose(v_trace, [0.6, 1.08, 0.6], atol=1e-5)
    assert np.array_equal(out_spikes, [0, 1, 0])


def test_simulate_lif_subthreshold_no_spike() -> None:
    current = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    v_trace, out_spikes = simulate_lif(
        current,
        beta=0.5,
        weight=1.0,
        v_th=1.0,
        v_reset=0.0,
    )

    assert out_spikes.sum() == 0
    assert v_trace.max() < 1.0


def test_compute_lif_stats() -> None:
    v_trace = np.array([0.4, 1.1, 0.5, 0.2], dtype=np.float32)
    out_spikes = np.array([0, 1, 0, 0], dtype=np.int8)
    stats = compute_lif_stats(v_trace, out_spikes)

    assert stats["spike_count"] == 1.0
    assert np.isclose(stats["max_voltage"], 1.1)
    assert np.isclose(stats["output_sparsity"], 0.75)


def test_compute_lif_stats_empty() -> None:
    stats = compute_lif_stats(
        np.array([], dtype=np.float32),
        np.array([], dtype=np.int8),
    )

    assert stats["spike_count"] == 0.0
    assert stats["max_voltage"] == 0.0
    assert stats["output_sparsity"] == 1.0