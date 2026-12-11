
import pandas as pd
import streamlit as st


def display_target_comparison(radar_data):
    """
    Compare actual simulated targets with detected targets.

    Calculates:
    - Detection status
    - Range estimation error
    - Velocity estimation error
    - Overall detection rate

    Matching tolerances are based on two radar resolution bins.
    """

    st.subheader("Ground Truth vs Detected Targets")

    actual_targets = radar_data["actual_targets"]
    detected_targets = radar_data["detected_targets"]
    config = radar_data["config"]

    # Matching tolerances: two resolution bins
    range_tolerance = 2 * config.range_bin_spacing_m
    velocity_tolerance = 2 * config.velocity_bin_spacing_mps

    used_detection_indices = set()
    comparison_rows = []

    detected_count = 0

    # Match every actual target to its nearest unused detection
    for index, actual in enumerate(actual_targets, start=1):

        best_match = None
        best_match_index = None
        best_distance = float("inf")

        for detection_index, detected in enumerate(detected_targets):

            if detection_index in used_detection_indices:
                continue

            range_error = abs(
                actual.range_m - detected.range_m
            )

            velocity_error = abs(
                actual.velocity_mps - detected.velocity_mps
            )

            normalized_distance = (
                (range_error / range_tolerance) ** 2
                + (velocity_error / velocity_tolerance) ** 2
            )

            if normalized_distance < best_distance:
                best_distance = normalized_distance
                best_match = detected
                best_match_index = detection_index

        # Check whether the nearest candidate is within tolerance
        if best_match is not None:

            range_error = abs(
                actual.range_m - best_match.range_m
            )

            velocity_error = abs(
                actual.velocity_mps - best_match.velocity_mps
            )

            is_detected = (
                range_error <= range_tolerance
                and velocity_error <= velocity_tolerance
            )

        else:
            is_detected = False

        if is_detected:

            used_detection_indices.add(best_match_index)
            detected_count += 1

            comparison_rows.append({
                "Target": f"Target {index}",
                "Actual Range (m)": round(actual.range_m, 2),
                "Detected Range (m)": round(best_match.range_m, 2),
                "Range Error (m)": round(range_error, 2),
                "Actual Velocity (m/s)": round(actual.velocity_mps, 4),
                "Detected Velocity (m/s)": round(best_match.velocity_mps, 4),
                "Velocity Error (m/s)": round(velocity_error, 4),
                "Peak Power": round(best_match.peak_power, 2),
                "Status": "Detected",
            })

        else:

            comparison_rows.append({
                "Target": f"Target {index}",
                "Actual Range (m)": round(actual.range_m, 2),
                "Detected Range (m)": None,
                "Range Error (m)": None,
                "Actual Velocity (m/s)": round(actual.velocity_mps, 4),
                "Detected Velocity (m/s)": None,
                "Velocity Error (m/s)": None,
                "Peak Power": None,
                "Status": "Missed",
            })

    # Calculate overall detection rate
    total_actual_targets = len(actual_targets)

    detection_rate = (
        detected_count / total_actual_targets * 100
        if total_actual_targets > 0
        else 0
    )

    # Display summary metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual Targets",
        total_actual_targets,
    )

    col2.metric(
        "Successfully Detected",
        detected_count,
    )

    col3.metric(
        "Detection Rate",
        f"{detection_rate:.2f}%",
    )

    # Display detailed comparison
    st.dataframe(
        pd.DataFrame(comparison_rows),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        f"Matching tolerances: +/-{range_tolerance:.2f} m in range "
        f"and +/-{velocity_tolerance:.4f} m/s in velocity. "
        "Each detected candidate can match only one actual target."
    )
