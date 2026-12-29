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
st.caption("Spike Encoding -> LIF Neuron Simulation -> Fixed-Point Quantization")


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
tab_enc, tab_lif, tab_quant = st.tabs(
    [
        "1. Spike Encoder",
        "2. LIF Playground",
        "3. Quantization Simulator",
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