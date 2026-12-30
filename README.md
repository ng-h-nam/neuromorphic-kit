# Neuromorphic Kit

An interactive Python and Streamlit toolkit for exploring spike encoding, leaky integrate-and-fire (LIF) neuron dynamics, fixed-point quantization, and hardware cost estimates.

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://neuromorphic-kit.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.11-blue.svg?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![NumPy](https://img.shields.io/badge/NumPy-Computing-4DABCF)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75)

## Overview

Neuromorphic Kit provides a four-stage educational pipeline:

1. **Spike Encoding** - Converts normalized continuous signals into binary spike trains using rate or latency coding.
2. **LIF Neuron Simulation** - Aggregates the spike train into input current and simulates a discrete-time LIF neuron.
3. **Fixed-Point Quantization** - Re-simulates the LIF neuron with quantized parameters and voltage updates, then compares it with the float32 baseline.
4. **Hardware Cost Estimator** - Compares ANN MAC and SNN SOP/AC compute energy, weight and membrane memory, and raw binary versus Address-Event Representation (AER) bandwidth.

The interface is organized into four Streamlit tabs. Spike-train, LIF, and quantization results are shared through `st.session_state` where applicable. Hardware cost formulas in `core/hw_cost.py` are function skeletons and raise `NotImplementedError` until completed.

## Key Features

### 1. Spike Encoder

- Generate constant, sine, or random normalized signals in shape `(num_channels, num_steps)`.
- Configure channel count, time steps, and random seed.
- Encode signals with:
  - **Rate coding** using Bernoulli sampling.
  - **Latency coding** using one spike per channel and a configurable mean-intensity threshold.
- View total spikes, average firing rate, sparsity, and a channel-time raster plot.

### 2. LIF Playground

- Aggregate a spike train as a mean, sum, or single-channel input current.
- Optionally replace Tab 1 data with a flat constant current.
- Configure:
  - Leak factor (`beta`)
  - Synaptic weight
  - Firing threshold
  - Reset voltage
- Plot the membrane voltage trace and output spike locations.
- View output spike count, peak voltage, and output sparsity.

### 3. Quantization Simulator

- Compare float32 and quantized LIF behavior.
- Select 4-, 6-, 8-, or 16-bit quantization.
- Choose round or truncate rounding.
- Configure symmetric quantization clipping range.
- View voltage MSE, spike mismatch count, mismatch rate, memory savings ratio, and an overlaid voltage plot.

### 4. Hardware Cost Estimator

- Compare ANN multiply-accumulate (MAC) and SNN accumulate (AC/SOP) counts and energy using configurable layer sizes, time steps, spike rate, and energy constants.
- Compare float32 and quantized memory for weights and membrane potentials.
- Compare raw binary spike-train size with an AER event stream, with manual shape and sparsity controls when no Tab 1 spike train is available.
- The estimator functions are intentionally unimplemented skeletons; the tab displays a targeted warning for each function that still needs implementation.

## Project Structure

```text
neuromorphic-kit/
├── core/
│   ├── __init__.py
│   ├── encoder.py       # Signal generation and spike encoding
│   ├── hw_cost.py       # Compute energy, memory, and AER estimators
│   ├── lif.py           # Input aggregation and LIF simulation
│   └── quantizer.py     # Fixed-point quantization and comparison
├── docs/
│   └── THEORY_AND_GUIDE.md
├── tests/
│   ├── test_encoder.py
│   ├── test_lif.py
│   └── test_quantizer.py
├── app.py               # Streamlit interface and session-state flow
├── LICENSE
├── README.md
├── requirements.txt
└── .gitignore
```

## Getting Started

### Setup and run

```bash
conda create -n neuro-kit python=3.11
conda activate neuro-kit
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Tabs 1–3 generate and compare model data; Tab 4 accepts those results or manual inputs for hardware cost estimates.

## Running Tests

Run the unit tests from the project root:

```bash
python -m pytest -v
```

The test suite covers:

- Signal generation shapes, ranges, signal types, and reproducibility.
- Rate and latency encoding output shapes and binary values.
- Encoding statistics, including empty spike trains.
- Spike-train aggregation modes and invalid inputs.
- LIF firing, reset behavior, subthreshold dynamics, and statistics.
- Symmetric quantization rounding, clipping, array/scalar handling, and invalid modes.
- Quantized LIF simulation and float-versus-quantized comparison metrics.

## Documentation

See [Theory and Implementation Guide](docs/THEORY_AND_GUIDE.md) for the encoding formulas, discrete LIF equations, quantization method, and metric definitions used by the application.

## Future Roadmap

- Add multi-neuron layers and configurable network connectivity.
- Introduce surrogate-gradient training and a simple supervised SNN learning example.
- Compare simulation behavior and workflows with libraries such as snnTorch.
- Export a reduced quantized model or Verilog-oriented representation for hardware-oriented prototyping.

## License

This project is licensed under the [MIT License](LICENSE).
