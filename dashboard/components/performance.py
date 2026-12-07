
import streamlit as st
import numpy as np


def display_performance_metrics(radar_data):
    """
    Display radar processing and detection statistics.
    """

    st.subheader("Radar Performance Metrics")

    detections = radar_data["detections"]
    detected_targets = radar_data["detected_targets"]
    config = radar_data["config"]

    total_detection_cells = int(np.sum(detections))
    total_candidate_clusters = len(detected_targets)

    # Display metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detection Cells",
        f"{total_detection_cells:,}",
    )

    col2.metric(
        "Candidate Clusters",
        f"{total_candidate_clusters:,}",
    )

    col3.metric(
        "Pulse Count",
        config.num_pulses,
    )

    col4.metric(
        "CFAR Pfa",
        "1%",
    )

    # Radar configuration
    st.subheader("Radar Configuration")

    config_col1, config_col2, config_col3 = st.columns(3)

    config_col1.metric(
        "Sampling Rate",
        f"{config.sampling_rate_hz / 1e6:.2f} MHz",
    )

    config_col2.metric(
        "Carrier Frequency",
        f"{config.carrier_frequency_hz / 1e9:.2f} GHz",
    )

    config_col3.metric(
        "Noise Standard Deviation",
        f"{config.noise_std:.3f}",
    )
