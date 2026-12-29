import numpy as np
import pytest

from core.encoder import (
    compute_encoding_stats,
    encode_latency,
    encode_rate,
    generate_signal,
)


@pytest.mark.parametrize("signal_type", ["constant", "sine", "random"])
def test_generate_signal_shape_and_range(signal_type: str) -> None:
    sig = generate_signal(signal_type, num_channels=8, num_steps=50, seed=42)
    assert sig.shape == (8, 50)
    assert sig.min() >= 0.0
    assert sig.max() <= 1.0


def test_generate_signal_single_channel() -> None:
    sig = generate_signal("constant", num_channels=1, num_steps=20, seed=0)
    assert sig.shape == (1, 20)
    assert np.allclose(sig, 0.5)


def test_generate_signal_invalid_type() -> None:
    with pytest.raises(ValueError):
        generate_signal("triangle", num_channels=4, num_steps=10)


def test_encode_rate_binary_and_reproducible() -> None:
    sig = generate_signal("random", num_channels=8, num_steps=100, seed=42)
    s1 = encode_rate(sig, seed=43)  # Use different seed from generate_signal
    s2 = encode_rate(sig, seed=43)

    assert s1.shape == sig.shape
    assert s1.dtype == np.int8
    assert set(np.unique(s1)).issubset({0, 1})
    assert np.array_equal(s1, s2)
    assert s1.sum() > 0


def test_encode_latency_order_and_threshold() -> None:
    # Channel 0: weak (below threshold) -> no spike
    # Channel 1: medium (0.5) -> later spike
    # Channel 2: strong (0.9) -> earlier spike
    sig = np.array(
        [
            [0.01] * 10,
            [0.5] * 10,
            [0.9] * 10,
        ],
        dtype=np.float32,
    )
    spikes = encode_latency(sig, threshold=0.05)

    assert spikes.shape == (3, 10)
    assert spikes.dtype == np.int8
    assert spikes[0].sum() == 0
    assert spikes[1].sum() == 1
    assert spikes[2].sum() == 1

    t_medium = int(np.argmax(spikes[1]))
    t_strong = int(np.argmax(spikes[2]))
    assert t_strong < t_medium


def test_compute_encoding_stats() -> None:
    spikes = np.array([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=np.int8)
    stats = compute_encoding_stats(spikes)

    assert stats["total_spikes"] == 2.0
    assert np.isclose(stats["avg_firing_rate"], 0.25)
    assert np.isclose(stats["sparsity"], 0.75)


def test_compute_encoding_stats_empty() -> None:
    empty = np.zeros((0, 0), dtype=np.int8)
    stats = compute_encoding_stats(empty)

    assert stats["total_spikes"] == 0.0
    assert stats["avg_firing_rate"] == 0.0
    assert stats["sparsity"] == 1.0