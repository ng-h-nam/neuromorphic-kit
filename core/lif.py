import numpy as np


def aggregate_input_current(
    spike_train: np.ndarray,
    mode: str = "mean",
    channel_idx: int = 0,
) -> np.ndarray:
    """Collapse a multi-channel spike train into a 1D input current series I[t].

    Args:
        spike_train: Binary array of shape (num_channels, num_steps).
        mode: One of {"mean", "sum", "single"}.
        channel_idx: Channel index to extract when mode == "single".

    Returns:
        1D float array of shape (num_steps,).
    """

    spikes = np.asarray(spike_train, dtype=np.float32)

    if spikes.ndim != 2:
        raise ValueError(
            f"Expected 2D spike_train (num_channels, num_steps), got shape {spikes.shape}"
        )

    match mode:
        case "mean":
            return spikes.mean(axis=0).astype(np.float32)
        case "sum":
            return spikes.sum(axis=0).astype(np.float32)
        case "single":
            if not (0 <= channel_idx < spikes.shape[0]):
                raise IndexError(
                    f"channel_idx {channel_idx} is out of range for {spikes.shape[0]} channels."
                )
            return spikes[channel_idx].astype(np.float32)
        case _:
            raise ValueError(f"Unknown mode: {mode}")


def simulate_lif(
    input_current: np.ndarray,
    beta: float = 0.85,
    weight: float = 1.0,
    v_th: float = 1.0,
    v_reset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a single discrete-time Leaky Integrate-and-Fire (LIF) neuron.

    Equation:
        V[t] = beta * V[t - 1] + weight * I[t]
        If V[t] >= v_th: S[t] = 1, V[t] = v_reset

    Args:
        input_current: 1D float array of shape (num_steps,).
        beta: Leak / decay factor in (0, 1].
        weight: Synaptic weight multiplier for input current.
        v_th: Firing threshold voltage.
        v_reset: Reset potential after firing a spike.

    Returns:
        Tuple of (v_trace, out_spikes):
            - v_trace: 1D float32 array of membrane potentials (shape: num_steps).
            - out_spikes: 1D int8 array of output spikes 0/1 (shape: num_steps).
    """
    num_steps = len(input_current)
    v_trace = np.zeros(num_steps, dtype=np.float32)
    out_spikes = np.zeros(num_steps, dtype=np.int8)

    v = float(v_reset)
    for t in range(num_steps):
        v = beta * v + weight * float(input_current[t])
        v_trace[t] = v

        if v >= v_th:
            out_spikes[t] = 1
            v = float(v_reset)

    return v_trace, out_spikes


def compute_lif_stats(
    v_trace: np.ndarray,
    out_spikes: np.ndarray,
) -> dict[str, float]:
    """Compute summary metrics for a LIF simulation run.

    Returns:
        Dictionary containing spike_count, max_voltage, and output_sparsity.
    """
    if out_spikes.size == 0:
        return {"spike_count": 0.0, "max_voltage": 0.0, "output_sparsity": 1.0}

    spike_count = float(np.sum(out_spikes))
    max_voltage = float(np.max(v_trace))
    firing_rate = float(spike_count / out_spikes.size)
    output_sparsity = 1.0 - firing_rate

    return {
        "spike_count": spike_count,
        "max_voltage": max_voltage,
        "output_sparsity": output_sparsity,
    }

