import math
import numpy as np

BITS_PER_KB = 1024.0 * 8.0 # 1 KB = 1024 bytes = 8192 bits

def estimate_compute_energy(
    layer_sizes: list[int],
    time_steps: int,
    spike_rate: float,
    e_mac_pj: float = 4.6,
    e_ac_pj: float = 0.9,
) -> dict[str, float]:
    """Estimate ANN and SNN compute operations and energy.

    Args:
        layer_sizes: Neuron counts for each layer, including input and output.
        time_steps: Number of simulation steps used by the SNN.
        spike_rate: Fraction of active SNN neurons per time step.
        e_mac_pj: Energy for one ANN multiply-accumulate, in picojoules.
        e_ac_pj: Energy for one SNN accumulate, in picojoules.

    Returns:
        A mapping with ``ann_macs``, ``snn_sops``, ``ann_energy_pj``,
        ``snn_energy_pj``, ``energy_savings_ratio``, and
        ``break_even_spike_rate``.

    Raises:
        NotImplementedError: Until the estimator formulas are implemented.
    """
    if len(layer_sizes) < 2 or any(size <= 0 for size in layer_sizes):
        raise ValueError("layer_sizes must contain at least 2 positive integers.")
    if time_steps <= 0:
        raise ValueError("time_steps must be a positive integer.")
    if not (0.0 <= spike_rate <= 1.0):
        raise ValueError("spike_rate must be in range [0, 1].")
    if e_mac_pj < 0.0 or e_ac_pj < 0.0:
        raise ValueError("Energy constants must be non-negative.")

    ann_macs = float(
        sum(layer_sizes[i] * layer_sizes[i + 1] for i in range(len(layer_sizes) - 1))
    )
    snn_sops = float(ann_macs * time_steps * spike_rate)

    ann_energy_pj = ann_macs * e_mac_pj
    snn_energy_pj = snn_sops * e_ac_pj

    if snn_energy_pj > 0.0:
        energy_savings_ratio = ann_energy_pj / snn_energy_pj
    else:
        energy_savings_ratio = float("inf") if ann_energy_pj > 0.0 else 0.0

    if e_ac_pj > 0.0:
        break_even_spike_rate = e_mac_pj / (time_steps * e_ac_pj)
    else:
        break_even_spike_rate = 0.0

    return {
        "ann_macs": ann_macs,
        "snn_sops": snn_sops,
        "ann_energy_pj": ann_energy_pj,
        "snn_energy_pj": snn_energy_pj,
        "energy_savings_ratio": energy_savings_ratio,
        "break_even_spike_rate": break_even_spike_rate,
    }


def estimate_memory_footprint(
    num_weights: int,
    num_neurons: int,
    num_bits: int,
) -> dict[str, float]:
    """Compare float32 and quantized weight and membrane memory.

    Args:
        num_weights: Number of stored network weights.
        num_neurons: Number of membrane potentials stored.
        num_bits: Quantized storage width per value.

    Returns:
        A mapping with ``float32_weights_bits``, ``quantized_weights_bits``,
        ``float32_weights_kb``, ``quantized_weights_kb``,
        ``float32_membrane_bits``, ``quantized_membrane_bits``,
        ``float32_membrane_kb``, ``quantized_membrane_kb``,
        ``float32_total_bits``, ``quantized_total_bits``,
        ``float32_total_kb``, and ``quantized_total_kb``. KB should use a
        clearly defined conversion convention.

    Raises:
        NotImplementedError: Until the memory formulas are implemented.
    """
    if num_weights < 0 or num_neurons < 0:
        raise ValueError("num_weights and num_neurons must be non-negative.")
    if not (1 <= num_bits <= 32):
        raise ValueError("num_bits must be between 1 and 32.")

    float32_weights_bits = float(num_weights * 32)
    quantized_weights_bits = float(num_weights * num_bits)

    float32_membrane_bits = float(num_neurons * 32)
    quantized_membrane_bits = float(num_neurons * num_bits)

    float32_total_bits = float32_weights_bits + float32_membrane_bits
    quantized_total_bits = quantized_weights_bits + quantized_membrane_bits

    return {
        "float32_weights_bits": float32_weights_bits,
        "quantized_weights_bits": quantized_weights_bits,
        "float32_weights_kb": float32_weights_bits / BITS_PER_KB,
        "quantized_weights_kb": quantized_weights_bits / BITS_PER_KB,
        "float32_membrane_bits": float32_membrane_bits,
        "quantized_membrane_bits": quantized_membrane_bits,
        "float32_membrane_kb": float32_membrane_bits / BITS_PER_KB,
        "quantized_membrane_kb": quantized_membrane_bits / BITS_PER_KB,
        "float32_total_bits": float32_total_bits,
        "quantized_total_bits": quantized_total_bits,
        "float32_total_kb": float32_total_bits / BITS_PER_KB,
        "quantized_total_kb": quantized_total_bits / BITS_PER_KB,
    }


def estimate_aer_bandwidth(
    spike_train: np.ndarray,
    time_steps: int,
) -> dict[str, float]:
    """Compare dense binary spike storage with an AER event stream.

    Args:
        spike_train: Binary spike matrix with shape ``(channels, time_steps)``.
        time_steps: Number of timestamps represented by the matrix.

    Returns:
        A mapping with ``raw_binary_bits``, ``aer_bits``,
        ``compression_ratio``, and ``break_even_sparsity``. Each AER event
        encodes a channel ID and timestamp using
        ``ceil(log2(N)) + ceil(log2(T))`` bits.

    Raises:
        NotImplementedError: Until the bandwidth formulas are implemented.
    """
    arr = np.asarray(spike_train)
    if arr.ndim != 2:
        raise ValueError("spike_train must be a 2D array of shape (channels, time_steps).")

    num_channels, num_cols = arr.shape
    if num_channels == 0 or num_cols == 0 or time_steps <= 0:
        raise ValueError("spike_train dimensions and time_steps must be positive.")
    if num_cols != time_steps:
        raise ValueError("spike_train second dimension must match time_steps.")
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError("spike_train must contain only binary values (0 or 1).")

    channel_bits = math.ceil(math.log2(num_channels)) if num_channels > 1 else 0
    time_bits = math.ceil(math.log2(time_steps)) if time_steps > 1 else 0
    bits_per_event = channel_bits + time_bits

    raw_binary_bits = float(num_channels * time_steps)
    num_events = int(np.count_nonzero(arr))
    aer_bits = float(num_events * bits_per_event)

    if aer_bits > 0.0:
        compression_ratio = raw_binary_bits / aer_bits
    else:
        compression_ratio = float("inf")

    if bits_per_event > 0:
        break_even_sparsity = max(0.0, 1.0 - (1.0 / bits_per_event))
    else:
        break_even_sparsity = 0.0

    return {
        "raw_binary_bits": raw_binary_bits,
        "aer_bits": aer_bits,
        "compression_ratio": compression_ratio,
        "break_even_sparsity": break_even_sparsity,
    }
