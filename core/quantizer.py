import numpy as np


def quantize_value(
    value: float | np.ndarray,
    num_bits: int,
    max_abs: float = 2.0,
    rounding: str = "round",
) -> float | np.ndarray:
    """Apply symmetric uniform quantization and dequantization (fake quantization).

    Args:
        value: Scalar or array to quantize.
        num_bits: Bit-width N (e.g., 4, 6, 8, 16).
        max_abs: Clipping range [-max_abs, max_abs] defining the scale.
        rounding: One of {"round", "truncate"}.

    Returns:
        Dequantized value on the N-bit discrete grid, same shape as input.
    """
    q_max = (2 ** (num_bits - 1)) - 1
    scale = max_abs / q_max

    scaled = np.asarray(value, dtype=np.float32) / scale
    clipped = np.clip(scaled, -q_max, q_max)

    match rounding:
        case "round":
            q = np.round(clipped)
        case "truncate":
            q = np.trunc(clipped)
        case _:
            raise ValueError(f"Unknown rounding mode: {rounding}")

    deq = q * scale
    if np.isscalar(value):
        return float(deq)

    return deq.astype(np.float32)


def simulate_lif_quantized(
    input_current: np.ndarray,
    num_bits: int = 8,
    beta: float = 0.85,
    weight: float = 1.0,
    v_th: float = 1.0,
    v_reset: float = 0.0,
    max_abs: float = 2.0,
    rounding: str = "round",
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a LIF neuron using quantized parameters and state updates.

    Returns:
        Tuple of (v_trace_q, out_spikes_q).
    """
    beta_q = quantize_value(beta, num_bits, max_abs, rounding)
    weight_q = quantize_value(weight, num_bits, max_abs, rounding)
    v_th_q = quantize_value(v_th, num_bits, max_abs, rounding)
    v_reset_q = quantize_value(v_reset, num_bits, max_abs, rounding)

    current = np.asarray(input_current, dtype=np.float32)
    num_steps = len(current)
    v_trace_q = np.zeros(num_steps, dtype=np.float32)
    out_spikes_q = np.zeros(num_steps, dtype=np.int8)

    v = float(v_reset_q)
    for t in range(num_steps):
        v = beta_q * v + weight_q * float(current[t])
        v = quantize_value(v, num_bits, max_abs, rounding)
        v_trace_q[t] = v

        if v >= v_th_q:
            out_spikes_q[t] = 1
            v = float(v_reset_q)

    return v_trace_q, out_spikes_q


def compare_float_vs_quantized(
    v_float: np.ndarray,
    s_float: np.ndarray,
    v_quant: np.ndarray,
    s_quant: np.ndarray,
    num_bits: int,
) -> dict[str, float]:
    """Compare baseline float32 LIF outputs against quantized outputs.

    Returns:
        Dictionary containing:
            - mse_voltage: Mean Squared Error between v_float and v_quant.
            - spike_mismatch_count: Number of steps where s_float != s_quant.
            - spike_mismatch_rate: Fraction of steps with mismatched spikes.
            - memory_savings_ratio: 32 / num_bits.
    """
    if len(v_float) == 0 or len(s_float) == 0:
        return {
            "mse_voltage": 0.0,
            "spike_mismatch_count": 0.0,
            "spike_mismatch_rate": 0.0,
            "memory_savings_ratio": float(32 / num_bits),
        }

    mse_voltage = float(np.mean((v_float - v_quant) ** 2))
    mismatch = s_float != s_quant
    spike_mismatch_count = float(np.sum(mismatch))
    spike_mismatch_rate = float(np.mean(mismatch))
    memory_savings_ratio = float(32 / num_bits)

    return {
        "mse_voltage": mse_voltage,
        "spike_mismatch_count": spike_mismatch_count,
        "spike_mismatch_rate": spike_mismatch_rate,
        "memory_savings_ratio": memory_savings_ratio,
    }