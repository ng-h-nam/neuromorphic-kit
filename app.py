import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.encoder import (
    compute_encoding_stats,
    encode_latency,
    encode_rate,
    generate_signal,
)
from core.lif import (
    aggregate_input_current,
    compute_lif_stats,
    simulate_lif,
)
from core.hw_cost import (
    estimate_aer_bandwidth,
    estimate_compute_energy,
    estimate_memory_footprint,
)
from core.quantizer import (
    compare_float_vs_quantized,
    simulate_lif_quantized,
)

# ---------------------------------------------------------------------------
# Page Configuration & Session State Initialization
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Neuromorphic Kit",
    layout="wide",
)

st.title("Neuromorphic Kit")
st.caption(
    "Spike Encoding -> LIF Neuron Simulation -> Fixed-Point Quantization "
    "-> Hardware Cost Estimation"
)


def init_session_state() -> None:
    """Initialize shared keys passed across the three tabs."""
    defaults = {
        "signal": None,
        "spike_train": None,
        "input_current": None,
        "lif_params": {
            "beta": 0.85,
            "weight": 1.0,
            "v_th": 1.0,
            "v_reset": 0.0,
        },
        "v_float": None,
        "s_float": None,
        "num_bits": 8,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# Helper Plotting Functions
# ---------------------------------------------------------------------------
def plot_raster(spike_train: np.ndarray) -> go.Figure:
    """Create a raster plot for a binary spike train (channels x time_steps)."""
    spike_train = np.asarray(spike_train)
    channels, time_steps = np.where(spike_train == 1)

    fig = go.Figure(
        data=go.Scatter(
            x=time_steps.ravel(),
            y=channels.ravel(),
            mode="markers",
            marker=dict(size=6, symbol="line-ns-open"),
            name="Spikes",
        )
    )
    fig.update_layout(
        title="Spike Raster Plot",
        xaxis_title="Time Step (t)",
        yaxis_title="Channel Index",
    )
    return fig


def plot_lif_trace(
    v_trace: np.ndarray,
    out_spikes: np.ndarray,
    v_th: float,
) -> go.Figure:
    """Plot membrane potential trace V[t], threshold line, and output spikes."""
    time_steps = np.arange(len(v_trace))
    fig = go.Figure()

    # Membrane potential
    fig.add_trace(
        go.Scatter(x=time_steps, y=v_trace, mode="lines", name="Membrane Potential V[t]")
    )
    # Threshold line
    fig.add_hline(
        y=v_th,
        line_dash="dash",
        line_color="red",
        annotation_text="Threshold (V_th)",
    )
    # Output spike markers
    spike_times = np.where(out_spikes == 1)[0]
    if len(spike_times) > 0:
        fig.add_trace(
            go.Scatter(
                x=spike_times,
                y=np.full_like(spike_times, v_th * 1.05, dtype=float),
                mode="markers",
                name="Output Spikes",
                marker=dict(color="orange", size=9, symbol="triangle-down"),
            )
        )

    fig.update_layout(
        title="LIF Membrane Potential Dynamics",
        xaxis_title="Time Step (t)",
        yaxis_title="Voltage (V)",
    )
    return fig


# ---------------------------------------------------------------------------
# Tabs Layout
# ---------------------------------------------------------------------------
tab_enc, tab_lif, tab_quant, tab_hw = st.tabs(
    [
        "1. Spike Encoder",
        "2. LIF Playground",
        "3. Quantization Simulator",
        "4. Hardware Cost Estimator",
    ]
)

# ===========================================================================
# TAB 1: SPIKE ENCODER & RASTER PLOT
# ===========================================================================
with tab_enc:
    st.subheader("Encode Continuous Signal into Spikes")

    col_ctrl, col_viz = st.columns([1, 2])

    with col_ctrl:
        signal_type = st.selectbox("Signal Type", ["constant", "sine", "random"])
        encoding_mode = st.radio("Encoding Scheme", ["rate", "latency"])
        num_channels = st.slider("Number of Channels (N)", min_value=1, max_value=32, value=8)
        num_steps = st.slider("Time Steps (T)", min_value=20, max_value=200, value=100, step=10)
        seed = st.number_input("Random Seed", min_value=0, value=42, step=1)
        latency_th = st.slider("Latency Threshold", 0.0, 0.5, 0.05, 0.01)

        run_encode = st.button("Generate & Encode", type="primary")

    with col_viz:
        if run_encode:
            try:
                signal = generate_signal(
                    signal_type=signal_type,
                    num_channels=num_channels,
                    num_steps=num_steps,
                    seed=int(seed),
                )
                if encoding_mode == "rate":
                    spike_train = encode_rate(signal, seed=int(seed) + 1)
                else:
                    spike_train = encode_latency(signal, threshold=latency_th)

                stats = compute_encoding_stats(spike_train)

                # Save to session_state for Tab 2
                st.session_state["signal"] = signal
                st.session_state["spike_train"] = spike_train

                # KPI metrics
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Spikes", int(stats["total_spikes"]))
                m2.metric("Avg Firing Rate", f"{stats['avg_firing_rate']:.3f}")
                m3.metric("Sparsity", f"{stats['sparsity'] * 100:.1f}%")

                st.plotly_chart(plot_raster(spike_train), use_container_width=True)

            except NotImplementedError:
                st.warning("Complete the TODOs in `core/encoder.py` to run this tab.")
        elif st.session_state["spike_train"] is not None:
            st.plotly_chart(
                plot_raster(st.session_state["spike_train"]),
                use_container_width=True,
            )
        else:
            st.info("Click **Generate & Encode** to create a spike train.")


# ===========================================================================
# TAB 2: INTERACTIVE LIF NEURON PLAYGROUND
# ===========================================================================
with tab_lif:
    st.subheader("Leaky Integrate-and-Fire (LIF) Neuron")

    col_ctrl, col_viz = st.columns([1, 2])

    with col_ctrl:
        use_constant_current = st.checkbox(
            "Override Tab 1 with flat constant current",
            value=False,
        )
        if use_constant_current:
            flat_level = st.slider("Constant Current Level", 0.0, 2.0, 0.3, 0.05)
            flat_steps = st.slider("Duration (T)", 20, 200, 100, 10)
            agg_mode = "mean"
            channel_idx = 0
        else:
            agg_mode = st.selectbox("Channel Aggregation", ["mean", "sum", "single"])
            channel_idx = 0
            if agg_mode == "single" and st.session_state["spike_train"] is not None:
                max_ch = st.session_state["spike_train"].shape[0] - 1
                channel_idx = st.slider("Channel Index", 0, max_ch, 0)

        st.markdown("---")
        beta = st.slider("Leak Factor (beta)", 0.1, 1.0, 0.85, 0.01)
        weight = st.slider("Synaptic Weight (W)", 0.1, 5.0, 1.0, 0.1)
        v_th = st.slider("Threshold (V_th)", 0.2, 5.0, 1.0, 0.1)
        v_reset = st.slider("Reset Voltage (V_reset)", -1.0, 0.5, 0.0, 0.05)

    with col_viz:
        if use_constant_current:
            input_current = np.full(flat_steps, flat_level, dtype=np.float32)
        elif st.session_state["spike_train"] is not None:
            try:
                input_current = aggregate_input_current(
                    st.session_state["spike_train"],
                    mode=agg_mode,
                    channel_idx=channel_idx,
                )
            except NotImplementedError:
                input_current = None
                st.warning("Complete `aggregate_input_current` in `core/lif.py`.")
        else:
            input_current = None
            st.info("Generate a spike train in **Tab 1**, or enable flat current override.")

        if input_current is not None:
            try:
                v_float, s_float = simulate_lif(
                    input_current=input_current,
                    beta=beta,
                    weight=weight,
                    v_th=v_th,
                    v_reset=v_reset,
                )
                stats = compute_lif_stats(v_float, s_float)

                # Save baseline float32 results for Tab 3
                st.session_state["input_current"] = input_current
                st.session_state["lif_params"] = {
                    "beta": beta,
                    "weight": weight,
                    "v_th": v_th,
                    "v_reset": v_reset,
                }
                st.session_state["v_float"] = v_float
                st.session_state["s_float"] = s_float

                k1, k2, k3 = st.columns(3)
                k1.metric("Output Spikes", int(stats["spike_count"]))
                k2.metric("Peak Voltage", f"{stats['max_voltage']:.3f}")
                k3.metric("Output Sparsity", f"{stats['output_sparsity'] * 100:.1f}%")

                st.plotly_chart(
                    plot_lif_trace(v_float, s_float, v_th),
                    use_container_width=True,
                )
            except NotImplementedError:
                st.warning("Complete the TODOs in `core/lif.py` to run this tab.")


# ===========================================================================
# TAB 3: FIXED-POINT & QUANTIZATION SIMULATOR
# ===========================================================================
with tab_quant:
    st.subheader("Float32 vs. Fixed-Point Quantized LIF")

    col_ctrl, col_viz = st.columns([1, 2])

    with col_ctrl:
        num_bits = st.select_slider("Bit-Width (N-bit)", options=[4, 6, 8, 16], value=8)
        st.session_state["num_bits"] = num_bits
        rounding = st.radio("Rounding Mode", ["round", "truncate"])
        max_abs = st.slider("Clipping Range (+/- max_abs)", 1.0, 5.0, 2.0, 0.5)

    with col_viz:
        input_current = st.session_state["input_current"]
        v_float = st.session_state["v_float"]
        s_float = st.session_state["s_float"]
        params = st.session_state["lif_params"]

        if input_current is None or v_float is None or s_float is None:
            st.info("Run **Tab 2 (LIF Playground)** first to create a float32 baseline.")
        else:
            try:
                v_quant, s_quant = simulate_lif_quantized(
                    input_current=input_current,
                    num_bits=num_bits,
                    beta=params["beta"],
                    weight=params["weight"],
                    v_th=params["v_th"],
                    v_reset=params["v_reset"],
                    max_abs=max_abs,
                    rounding=rounding,
                )
                metrics = compare_float_vs_quantized(
                    v_float=v_float,
                    s_float=s_float,
                    v_quant=v_quant,
                    s_quant=s_quant,
                    num_bits=num_bits,
                )

                # KPI comparison row
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Voltage MSE", f"{metrics['mse_voltage']:.5f}")
                c2.metric("Spike Mismatches", int(metrics["spike_mismatch_count"]))
                c3.metric("Mismatch Rate", f"{metrics['spike_mismatch_rate'] * 100:.1f}%")
                c4.metric("Memory Savings", f"{metrics['memory_savings_ratio']:.1f}x")

                # Overlay plot: float32 vs quantized
                t = np.arange(len(v_float))
                fig_cmp = go.Figure()
                fig_cmp.add_trace(
                    go.Scatter(x=t, y=v_float, mode="lines", name="Float32 Baseline")
                )
                fig_cmp.add_trace(
                    go.Scatter(
                        x=t,
                        y=v_quant,
                        mode="lines",
                        name=f"{num_bits}-bit ({rounding})",
                        line=dict(dash="dash"),
                    )
                )
                fig_cmp.add_hline(
                    y=params["v_th"],
                    line_dash="dot",
                    line_color="red",
                    annotation_text="V_th",
                )
                fig_cmp.update_layout(
                    title="Membrane Potential: Float32 vs. Quantized",
                    xaxis_title="Time Step (t)",
                    yaxis_title="Voltage (V)",
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

                # TODO: Optionally add a small DataFrame showing exact steps where s_float != s_quant
                mismatch_idx = np.where(s_float != s_quant)[0]
                if len(mismatch_idx) > 0:
                    st.caption(f"Mismatched spike time steps: {mismatch_idx[:15].tolist()}")

            except NotImplementedError:
                st.warning("Complete the TODOs in `core/quantizer.py` to run this tab.")


# ===========================================================================
# TAB 4: HARDWARE COST ESTIMATOR
# ===========================================================================
with tab_hw:
    st.subheader("Hardware Cost Estimator")
    spike_train = st.session_state["spike_train"]
    s_float = st.session_state["s_float"]
    lif_params = st.session_state["lif_params"]

    if s_float is not None and len(s_float) > 0:
        default_spike_rate = float(np.mean(s_float))
        spike_rate_source = "Tab 2 output spike sparsity"
    elif spike_train is not None and np.asarray(spike_train).size > 0:
        default_spike_rate = float(np.mean(spike_train))
        spike_rate_source = "Tab 1 spike-train sparsity"
    else:
        default_spike_rate = 0.1
        spike_rate_source = "manual default"

    st.caption(
        "LIF context: "
        f"beta={lif_params['beta']:.2f}, weight={lif_params['weight']:.2f}, "
        f"threshold={lif_params['v_th']:.2f}, reset={lif_params['v_reset']:.2f}."
    )

    st.markdown("### A. Compute Energy")
    energy_controls, energy_results = st.columns([1, 2])

    with energy_controls:
        layer_sizes_text = st.text_input(
            "Layer sizes (comma-separated)",
            value="128, 64, 10",
        )
        e_mac_pj = st.number_input(
            "ANN MAC energy (pJ)",
            min_value=0.0,
            value=4.6,
            step=0.1,
        )
        e_ac_pj = st.number_input(
            "SNN AC energy (pJ)",
            min_value=0.0,
            value=0.9,
            step=0.1,
        )
        default_steps = (
            int(np.asarray(spike_train).shape[1])
            if spike_train is not None and np.asarray(spike_train).ndim == 2
            else 100
        )
        time_steps = st.number_input(
            "Time steps (T)",
            min_value=1,
            max_value=10000,
            value=min(max(default_steps, 1), 10000),
            step=1,
        )
        spike_rate = st.slider(
            "Spike rate",
            min_value=0.0,
            max_value=1.0,
            value=min(max(default_spike_rate, 0.0), 1.0),
            step=0.01,
            help=f"Auto-populated from {spike_rate_source}; adjust as needed.",
        )

    try:
        layer_sizes = [int(size.strip()) for size in layer_sizes_text.split(",")]
        if not layer_sizes or any(size <= 0 for size in layer_sizes):
            raise ValueError("Layer sizes must be positive integers.")
    except ValueError as exc:
        layer_sizes = []
        st.warning(f"Enter comma-separated positive integer layer sizes: {exc}")

    with energy_results:
        if layer_sizes:
            try:
                energy = estimate_compute_energy(
                    layer_sizes=layer_sizes,
                    time_steps=int(time_steps),
                    spike_rate=spike_rate,
                    e_mac_pj=e_mac_pj,
                    e_ac_pj=e_ac_pj,
                )
            except NotImplementedError:
                st.warning(
                    "`estimate_compute_energy` in `core/hw_cost.py` still needs "
                    "to be completed."
                )
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("ANN MACs", f"{energy['ann_macs']:.0f}")
                m2.metric("SNN SOPs / ACs", f"{energy['snn_sops']:.0f}")
                m3.metric("Energy Savings", f"{energy['energy_savings_ratio']:.2f}x")
                m4.metric(
                    "Break-Even Spike Rate",
                    f"{energy['break_even_spike_rate']:.3f}",
                )
                st.plotly_chart(
                    go.Figure(
                        data=[
                            go.Bar(
                                x=["Energy (pJ)"],
                                y=[energy["ann_energy_pj"]],
                                name="ANN",
                            ),
                            go.Bar(
                                x=["Energy (pJ)"],
                                y=[energy["snn_energy_pj"]],
                                name="SNN",
                            ),
                        ]
                    ).update_layout(
                        title="ANN vs. SNN Compute Energy",
                        yaxis_title="Energy (pJ)",
                        barmode="group",
                    ),
                    use_container_width=True,
                )

    st.markdown("### B. Memory Footprint & AER Bandwidth")
    memory_controls, memory_results = st.columns([1, 2])
    parsed_layer_sizes = layer_sizes or [128, 64, 10]
    default_weights = sum(
        input_size * output_size
        for input_size, output_size in zip(
            parsed_layer_sizes[:-1],
            parsed_layer_sizes[1:],
        )
    )
    default_neurons = sum(parsed_layer_sizes)
    supported_bit_widths = [4, 6, 8, 16]
    saved_num_bits = st.session_state.get("num_bits", 8)
    default_num_bits = saved_num_bits if saved_num_bits in supported_bit_widths else 8

    with memory_controls:
        num_weights = st.number_input(
            "Number of weights",
            min_value=0,
            value=default_weights,
            step=1,
        )
        num_neurons = st.number_input(
            "Number of neurons",
            min_value=0,
            value=default_neurons,
            step=1,
        )
        num_bits = st.select_slider(
            "Quantized bit-width",
            options=supported_bit_widths,
            value=default_num_bits,
        )
        use_manual_spike_shape = st.checkbox(
            "Override spike train with manual shape and sparsity",
            value=spike_train is None,
        )
        if use_manual_spike_shape:
            manual_channels = st.number_input(
                "Manual channel count (N)",
                min_value=1,
                max_value=128,
                value=8,
                step=1,
            )
            manual_time_steps = st.number_input(
                "Manual time steps (T)",
                min_value=1,
                max_value=1000,
                value=100,
                step=1,
            )
            manual_sparsity = st.slider(
                "Manual spike sparsity",
                min_value=0.0,
                max_value=1.0,
                value=min(max(default_spike_rate, 0.0), 1.0),
                step=0.01,
            )

    if use_manual_spike_shape:
        manual_spike_count = int(
            manual_channels * manual_time_steps * manual_sparsity
        )
        aer_spike_train = np.zeros(
            (int(manual_channels), int(manual_time_steps)),
            dtype=np.uint8,
        )
        aer_spike_train.flat[:manual_spike_count] = 1
    elif spike_train is not None and np.asarray(spike_train).ndim == 2:
        aer_spike_train = np.asarray(spike_train)
    else:
        aer_spike_train = np.zeros((8, 100), dtype=np.uint8)
        st.info("No 2D spike train is available; using an empty 8-channel fallback.")

    with memory_results:
        try:
            memory = estimate_memory_footprint(
                num_weights=int(num_weights),
                num_neurons=int(num_neurons),
                num_bits=num_bits,
            )
        except NotImplementedError:
            st.warning(
                "`estimate_memory_footprint` in `core/hw_cost.py` still needs "
                "to be completed."
            )
        else:
            m1, m2 = st.columns(2)
            m1.metric(
                "Float32 Memory",
                f"{memory['float32_total_kb']:.2f} KB",
            )
            m2.metric(
                f"{num_bits}-bit Memory",
                f"{memory['quantized_total_kb']:.2f} KB",
            )
            st.caption(
                f"Weights: {memory['float32_weights_bits']:.0f} bits "
                f"({memory['float32_weights_kb']:.2f} KB) float32 vs. "
                f"{memory['quantized_weights_bits']:.0f} bits "
                f"({memory['quantized_weights_kb']:.2f} KB) quantized. "
                f"Membrane potentials: {memory['float32_membrane_bits']:.0f} bits "
                f"({memory['float32_membrane_kb']:.2f} KB) float32 vs. "
                f"{memory['quantized_membrane_bits']:.0f} bits "
                f"({memory['quantized_membrane_kb']:.2f} KB) quantized."
            )

        try:
            aer = estimate_aer_bandwidth(
                spike_train=aer_spike_train,
                time_steps=int(aer_spike_train.shape[1]),
            )
        except NotImplementedError:
            st.warning(
                "`estimate_aer_bandwidth` in `core/hw_cost.py` still needs "
                "to be completed."
            )
        else:
            b1, b2, b3 = st.columns(3)
            b1.metric("Raw Binary", f"{aer['raw_binary_bits']:.0f} bits")
            b2.metric("AER Stream", f"{aer['aer_bits']:.0f} bits")
            b3.metric("Compression Ratio", f"{aer['compression_ratio']:.2f}x")
            st.plotly_chart(
                go.Figure(
                    data=[
                        go.Bar(
                            x=["Encoded Size (bits)"],
                            y=[aer["raw_binary_bits"]],
                            name="Raw Binary",
                        ),
                        go.Bar(
                            x=["Encoded Size (bits)"],
                            y=[aer["aer_bits"]],
                            name="AER",
                        ),
                    ]
                ).update_layout(
                    title="Raw Binary vs. AER Bandwidth",
                    yaxis_title="Bits",
                    barmode="group",
                ),
                use_container_width=True,
            )
            if aer["aer_bits"] < aer["raw_binary_bits"]:
                st.success("AER saves bandwidth at the current spike sparsity.")
            else:
                st.info("AER does not save bandwidth at the current spike sparsity.")
            st.metric("Break-Even Sparsity", f"{aer['break_even_sparsity']:.3f}")