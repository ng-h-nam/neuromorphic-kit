import math
import numpy as np
import pytest

from core.hw_cost import (
    BITS_PER_KB,
    estimate_aer_bandwidth,
    estimate_compute_energy,
    estimate_memory_footprint,
)


class TestEstimateComputeEnergy:
    def test_standard_network(self) -> None:
        res = estimate_compute_energy(
            layer_sizes=[128, 64, 10],
            time_steps=10,
            spike_rate=0.1,
            e_mac_pj=4.6,
            e_ac_pj=0.9,
        )
        expected_macs = 128 * 64 + 64 * 10  # 8832
        expected_sops = expected_macs * 10 * 0.1  # 8832
        expected_ann_e = expected_macs * 4.6
        expected_snn_e = expected_sops * 0.9

        assert res["ann_macs"] == pytest.approx(expected_macs)
        assert res["snn_sops"] == pytest.approx(expected_sops)
        assert res["ann_energy_pj"] == pytest.approx(expected_ann_e)
        assert res["snn_energy_pj"] == pytest.approx(expected_snn_e)
        assert res["energy_savings_ratio"] == pytest.approx(expected_ann_e / expected_snn_e)
        assert res["break_even_spike_rate"] == pytest.approx(4.6 / (10 * 0.9))

    def test_zero_spike_rate(self) -> None:
        res = estimate_compute_energy([16, 8], time_steps=20, spike_rate=0.0)
        assert res["snn_sops"] == 0.0
        assert res["snn_energy_pj"] == 0.0
        assert math.isinf(res["energy_savings_ratio"])

    def test_zero_energy_constants(self) -> None:
        res = estimate_compute_energy(
            [16, 8], time_steps=10, spike_rate=0.2, e_mac_pj=0.0, e_ac_pj=0.0
        )
        assert res["ann_energy_pj"] == 0.0
        assert res["snn_energy_pj"] == 0.0
        assert res["energy_savings_ratio"] == 0.0
        assert res["break_even_spike_rate"] == 0.0

    @pytest.mark.parametrize(
        "layer_sizes,time_steps,spike_rate,e_mac_pj,e_ac_pj",
        [
            ([10], 10, 0.1, 4.6, 0.9),         # fewer than 2 layers
            ([10, 0], 10, 0.1, 4.6, 0.9),       # zero layer size
            ([10, -4], 10, 0.1, 4.6, 0.9),      # negative layer size
            ([10, 8], 0, 0.1, 4.6, 0.9),        # non-positive time_steps
            ([10, 8], 10, -0.1, 4.6, 0.9),      # spike_rate < 0
            ([10, 8], 10, 1.2, 4.6, 0.9),       # spike_rate > 1
            ([10, 8], 10, 0.1, -1.0, 0.9),      # negative energy constant
            ([10, 8], 10, 0.1, 4.6, -0.5),      # negative energy constant
        ],
    )
    def test_invalid_inputs_raise(
        self,
        layer_sizes: list[int],
        time_steps: int,
        spike_rate: float,
        e_mac_pj: float,
        e_ac_pj: float,
    ) -> None:
        with pytest.raises(ValueError):
            estimate_compute_energy(layer_sizes, time_steps, spike_rate, e_mac_pj, e_ac_pj)


class TestEstimateMemoryFootprint:
    def test_standard_8bit(self) -> None:
        res = estimate_memory_footprint(num_weights=1000, num_neurons=100, num_bits=8)

        assert res["float32_weights_bits"] == 32000.0
        assert res["quantized_weights_bits"] == 8000.0
        assert res["float32_membrane_bits"] == 3200.0
        assert res["quantized_membrane_bits"] == 800.0
        assert res["float32_total_bits"] == 35200.0
        assert res["quantized_total_bits"] == 8800.0
        assert res["float32_total_kb"] == pytest.approx(35200.0 / BITS_PER_KB)
        assert res["quantized_total_kb"] == pytest.approx(8800.0 / BITS_PER_KB)

    def test_zero_counts_allowed(self) -> None:
        res = estimate_memory_footprint(num_weights=0, num_neurons=0, num_bits=4)
        assert res["float32_total_bits"] == 0.0
        assert res["quantized_total_bits"] == 0.0
        assert res["float32_total_kb"] == 0.0
        assert res["quantized_total_kb"] == 0.0

    @pytest.mark.parametrize(
        "num_weights,num_neurons,num_bits",
        [
            (-1, 10, 8),
            (10, -1, 8),
            (10, 10, 0),
            (10, 10, 33),
        ],
    )
    def test_invalid_inputs_raise(
        self, num_weights: int, num_neurons: int, num_bits: int
    ) -> None:
        with pytest.raises(ValueError):
            estimate_memory_footprint(num_weights, num_neurons, num_bits)


class TestEstimateAerBandwidth:
    def test_sparse_spike_train(self) -> None:
        spikes = np.zeros((8, 16), dtype=np.int8)
        spikes[0, 1] = 1
        spikes[5, 12] = 1

        # ceil(log2(8)) = 3, ceil(log2(16)) = 4 -> 7 bits per event
        res = estimate_aer_bandwidth(spikes, time_steps=16)

        assert res["raw_binary_bits"] == 128.0
        assert res["aer_bits"] == 14.0
        assert res["compression_ratio"] == pytest.approx(128.0 / 14.0)
        assert res["break_even_sparsity"] == pytest.approx(1.0 - 1.0 / 7.0)

    def test_no_spikes_infinite_compression(self) -> None:
        spikes = np.zeros((4, 8), dtype=np.int8)
        res = estimate_aer_bandwidth(spikes, time_steps=8)
        assert res["aer_bits"] == 0.0
        assert math.isinf(res["compression_ratio"])

    def test_single_channel_and_single_timestep(self) -> None:
        spikes = np.array([[1]], dtype=np.int8)
        res = estimate_aer_bandwidth(spikes, time_steps=1)

        assert res["raw_binary_bits"] == 1.0
        assert res["aer_bits"] == 0.0  # log2(1) = 0 -> 0 address bits needed
        assert res["break_even_sparsity"] == 0.0

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            estimate_aer_bandwidth(np.zeros((8,), dtype=np.int8), time_steps=8)  # 1D
        with pytest.raises(ValueError):
            estimate_aer_bandwidth(np.zeros((0, 8), dtype=np.int8), time_steps=8)  # empty
        with pytest.raises(ValueError):
            estimate_aer_bandwidth(np.zeros((4, 8), dtype=np.int8), time_steps=10)  # mismatch
        with pytest.raises(ValueError):
            estimate_aer_bandwidth(np.array([[0, 2]], dtype=np.int8), time_steps=2)  # non-binary