import numpy as np


def generate_signal(
    signal_type: str,
    num_channels: int,
    num_steps: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate a normalized input signal in range [0, 1].

    Args:
        signal_type: One of {"constant", "sine", "random"}.
        num_channels: Number of input neurons / channels (N).
        num_steps: Number of discrete time steps (T).
        seed: Random seed for reproducibility.

    Returns:
        Array of shape (num_channels, num_steps) with values in [0, 1].
    """
    rng = np.random.default_rng(seed)

    match signal_type:
        case 'constant':
            levels = np.linspace(0.1, 0.9, num_channels) if num_channels != 1 else np.array([0.5])
            signal = np.repeat(levels[:, None], num_steps, axis=1)
        case 'sine':
            t = np.linspace(0, 4 * np.pi, num_steps)
            phases = np.linspace(0, np.pi, num_channels)[:, None]
            signal = 0.5 * (np.sin(t[None, :] + phases) + 1.0)
        case 'random':
            signal = rng.uniform(0.0, 1.0, size=(num_channels, num_steps))
        case _:
            raise ValueError(f"Unknown signal_type: {signal_type}")

    return np.clip(signal, 0.0, 1.0)

def encode_rate(signal: np.ndarray, seed: int = 42) -> np.ndarray:
    """Encode continuous signal into spikes using rate coding (Bernoulli sampling).

    Args:
        signal: Normalized array of shape (num_channels, num_steps) in [0, 1].
        seed: Random seed for reproducibility.

    Returns:
        Binary spike train array of shape (num_channels, num_steps) with dtype np.int8.
    """
    rng = np.random.default_rng(seed)

    draws = rng.uniform(0.0, 1.0, size=signal.shape)
    return (draws < signal).astype(np.int8)


def encode_latency(signal: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Encode continuous signal into spikes using temporal / latency coding.

    Args:
        signal: Normalized array of shape (num_channels, num_steps) in [0, 1].
        threshold: Minimum mean value required for a channel to emit a spike.

    Returns:
        Binary spike train array of shape (num_channels, num_steps) with dtype np.int8.
    """
    num_channels, num_steps = signal.shape
    spikes = np.zeros((num_channels, num_steps), dtype=np.int8)

    channel_means = signal.mean(axis=1)

    for ch, intensity in enumerate(channel_means):
        if intensity < threshold:
            continue

        t_spike = int((1.0 - intensity) * (num_steps - 1))
        t_spike = int(np.clip(t_spike, 0, num_steps - 1))
        spikes[ch, t_spike] = 1

    return spikes

def compute_encoding_stats(spike_train: np.ndarray) -> dict[str, float]:
    """Compute summary statistics for a spike train.

    Args:
        spike_train: Binary array of shape (num_channels, num_steps).

    Returns:
        Dictionary containing total_spikes, avg_firing_rate, and sparsity.
    """
    if spike_train.size == 0:
        return {
            "total_spikes": 0.0,
            "avg_firing_rate": 0.0,
            "sparsity": 1.0,
        }

    total_spikes = float(np.sum(spike_train))
    avg_firing_rate = float(total_spikes / spike_train.size)
    sparsity = 1.0 - avg_firing_rate

    return {
        "total_spikes": total_spikes,
        "avg_firing_rate": avg_firing_rate,
        "sparsity": sparsity,
    }