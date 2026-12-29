import numpy as np
import pytest

from core.lif import simulate_lif
from core.quantizer import (
    compare_float_vs_quantized,
    quantize_value,
    simulate_lif_quantized,
)


def test_quantize_value_round_vs_truncate() -> None:
    # 4-bit signed: q_max = 7, max_abs = 2.0 -> scale = 2.0 / 7 ≈ 0.285714
    # 0.85 / scale = 2.975 -> round: 3 * scale ≈ 0.8571, truncate: 2 * scale ≈ 0.5714
    scale = 2.0 / 7.0
    q_round = quantize_value(0.85, num_bits=4, max_abs=2.0, rounding="round")
    q_trunc = quantize_value(0.85, num_bits=4, max_abs=2.0, rounding="truncate")

    assert isinstance(q_round, float)
    assert np.isclose(q_round, 3.0 * scale, atol=1e-5)
    assert np.isclose(q_trunc, 2.0 * scale, atol=1e-5)


def test_quantize_value_clipping_and_array() -> None:
    arr = np.array([-5.0, 0.0, 5.0], dtype=np.float32)
    q_arr = quantize_value(arr, num_bits=8, max_abs=2.0, rounding="round")

    assert q_arr.shape == (3,)
    assert q_arr.dtype == np.float32
    assert np.allclose(q_arr, [-2.0, 0.0, 2.0], atol=1e-5)


def test_quantize_value_invalid_rounding() -> None:
    with pytest.raises(ValueError):
        quantize_value(0.5, num_bits=8, rounding="ceil")


def test_simulate_lif_quantized_shape_and_dtypes() -> None:
    current = np.array([0.6, 0.6, 0.6, 0.2], dtype=np.float32)
    v_q, s_q = simulate_lif_quantized(
        current,
        num_bits=8,
        beta=0.8,
        weight=1.0,
        v_th=1.0,
        v_reset=0.0,
        max_abs=2.0,
        rounding="round",
    )

    assert v_q.shape == (4,)
    assert s_q.shape == (4,)
    assert v_q.dtype == np.float32
    assert s_q.dtype == np.int8
    assert set(np.unique(s_q)).issubset({0, 1})


def test_simulate_lif_quantized_high_bits_close_to_float() -> None:
    current = np.array([0.4, 0.5, 0.6, 0.3, 0.7], dtype=np.float32)
    v_f, s_f = simulate_lif(current, beta=0.85, weight=1.0, v_th=1.0, v_reset=0.0)
    v_q, s_q = simulate_lif_quantized(
        current,
        num_bits=16,
        beta=0.85,
        weight=1.0,
        v_th=1.0,
        v_reset=0.0,
        max_abs=2.0,
        rounding="round",
    )

    assert np.allclose(v_f, v_q, atol=1e-3)
    assert np.array_equal(s_f, s_q)


def test_compare_float_vs_quantized() -> None:
    v_f = np.array([0.5, 1.0, 0.5, 0.0], dtype=np.float32)
    s_f = np.array([0, 1, 0, 0], dtype=np.int8)
    v_q = np.array([0.5, 0.9, 0.5, 0.1], dtype=np.float32)
    s_q = np.array([0, 0, 0, 0], dtype=np.int8)

    metrics = compare_float_vs_quantized(v_f, s_f, v_q, s_q, num_bits=8)

    expected_mse = float(np.mean((v_f - v_q) ** 2))
    assert np.isclose(metrics["mse_voltage"], expected_mse)
    assert metrics["spike_mismatch_count"] == 1.0
    assert np.isclose(metrics["spike_mismatch_rate"], 0.25)
    assert np.isclose(metrics["memory_savings_ratio"], 4.0)


def test_compare_float_vs_quantized_empty() -> None:
    metrics = compare_float_vs_quantized(
        np.array([], dtype=np.float32),
        np.array([], dtype=np.int8),
        np.array([], dtype=np.float32),
        np.array([], dtype=np.int8),
        num_bits=4,
    )

    assert metrics["mse_voltage"] == 0.0
    assert metrics["spike_mismatch_count"] == 0.0
    assert metrics["spike_mismatch_rate"] == 0.0
    assert np.isclose(metrics["memory_savings_ratio"], 8.0)