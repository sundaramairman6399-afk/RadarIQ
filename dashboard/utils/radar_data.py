
import numpy as np
import streamlit as st

from signal_processing.doppler_processing import (
    RadarConfig,
    Target,
    simulate_received_pulses,
    process_range_doppler,
)

from detection_engine.two_dimensional_cfar import ca_cfar_2d
from detection_engine.target_extraction import extract_targets


@st.cache_data(show_spinner=False)
def generate_radar_data(
    num_pulses=64,
    noise_std=0.03,
    pfa=0.01,
):
    """
    Run the RadarIQ simulation, processing, and detection pipeline.

    Results are cached for identical configurations to avoid
    repeating expensive radar computations unnecessarily.
    """

    # 1. Configure radar
    config = RadarConfig(
        num_pulses=num_pulses,
        noise_std=noise_std,
    )

    # 2. Define simulated targets
    targets = [
        Target(range_m=1500, velocity_mps=-1.875, amplitude=1.0),
        Target(range_m=3000, velocity_mps=0.9375, amplitude=0.7),
        Target(range_m=4500, velocity_mps=2.8125, amplitude=0.5),
    ]

    # 3. Simulate received radar pulses
    received_pulses = simulate_received_pulses(config, targets)

    # 4. Perform Range-Doppler processing
    result = process_range_doppler(received_pulses, config)

    # 5. Calculate power map
    power_map = np.abs(result.range_doppler_map) ** 2

    # 6. Apply 2D CA-CFAR
    detections, threshold_map, noise_map = ca_cfar_2d(
        power_map,
        guard_cells=(2, 2),
        training_cells=(4, 4),
        pfa=pfa,
    )

    # 7. Extract detected targets
    detected_targets = extract_targets(
        detections=detections,
        power_map=power_map,
        range_axis_m=result.range_axis_m,
        velocity_axis_mps=result.velocity_axis_mps,
        min_cluster_size=2,
    )

    # 8. Sort candidates by peak power
    strongest_targets = sorted(
        detected_targets,
        key=lambda target: target.peak_power,
        reverse=True,
    )[:10]

    # 9. Return dashboard data
    return {
        "config": config,
        "range_axis": result.range_axis_m,
        "velocity_axis": result.velocity_axis_mps,
        "range_doppler_map": result.range_doppler_map,
        "power_map": power_map,
        "detections": detections,
        "threshold_map": threshold_map,
        "noise_map": noise_map,
        "detected_targets": detected_targets,
        "strongest_targets": strongest_targets,
        "actual_targets": targets,
    }
