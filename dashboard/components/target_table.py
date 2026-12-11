
import pandas as pd
import streamlit as st


def display_target_table(detected_targets):
    """
    Display extracted radar target candidates in an interactive table.
    """

    st.subheader("Detected Target Candidates")

    if not detected_targets:
        st.warning("No target candidates detected.")
        return

    rows = []

    for index, target in enumerate(detected_targets, start=1):
        rows.append({
            "ID": index,
            "Range (m)": round(target.range_m, 2),
            "Velocity (m/s)": round(target.velocity_mps, 4),
            "Peak Power": round(target.peak_power, 2),
            "Detection Cells": target.num_detection_cells,
        })

    dataframe = pd.DataFrame(rows)

    st.dataframe(
        dataframe,
        width="stretch",
        hide_index=True,
    )
