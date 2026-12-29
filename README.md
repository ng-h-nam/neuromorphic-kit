# Neuromorphic Kit

An interactive Python and Streamlit toolkit for exploring spike encoding, leaky integrate-and-fire (LIF) neuron dynamics, and fixed-point quantization.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![NumPy](https://img.shields.io/badge/NumPy-Computing-4DABCF)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75)

## Overview

Neuromorphic Kit implements a three-stage educational pipeline:

1. **Spike Encoding** - Converts normalized continuous signals into binary spike trains using rate or latency coding.
2. **LIF Neuron Simulation** - Aggregates the spike train into input current and simulates a discrete-time LIF neuron.
3. **Fixed-Point Quantization** - Re-simulates the LIF neuron with quantized parameters and voltage updates, then compares it with the float32 baseline.

The interface is organized into three linked Streamlit tabs. Results generated in Tab 1 are passed through `st.session_state` to Tab 2 and Tab 3.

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

## Demo / Screenshots

<!-- Replace this placeholder with a GIF of the complete three-tab workflow. -->
![Neuromorphic Kit demo](docs/images/demo.gif)

<!-- Replace this placeholder with a screenshot of the spike raster plot. -->
![Spike encoder](docs/images/spike-encoder.png)

<!-- Replace this placeholder with a screenshot of the LIF and quantization comparison. -->
![LIF and quantization](docs/images/lif-quantization.png)

## Project Structure

```text
neuromorphic-kit/
├── core/
│   ├── __init__.py
│   ├── encoder.py       # Signal generation and spike encoding
│   ├── lif.py           # Input aggregation and LIF simulation
│   └── quantizer.py     # Fixed-point quantization and comparison
├── docs/
│   └── THEORY_AND_GUIDE.md
├── tests/
│   ├── test_encoder.py
│   ├── test_lif.py
│   └── test_quantizer.py
├── app.py               # Streamlit interface and session-state flow
├── requirements.txt
├── README.md
└── .gitignore
```

## Getting Started

### Prerequisites

- Conda
- Python 3.11
- Internet access for package installation

### 1. Create and activate the Conda environment

```bash
conda create -n neuro-kit python=3.11
conda activate neuro-kit
```

### 2. Install dependencies

From the project root:

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in a browser. Use the tabs in order: generate a signal and spike train, run the LIF simulation, then compare it with quantized execution.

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
