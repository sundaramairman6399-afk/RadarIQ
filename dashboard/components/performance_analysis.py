
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _normalize_pd_results(results):
    """Accept either the complete validation return or a target list."""

    if isinstance(results, dict):
        results = results.get("targets", [])

    if not isinstance(results, list):
        return []

    normalized = []

    for target in results:
        if not isinstance(target, dict):
            continue

        if "range_m" not in target or "velocity_mps" not in target:
            continue

        if "pd" not in target:
            continue

        normalized.append({
            "range_m": target["range_m"],
            "velocity_mps": target["velocity_mps"],
            "amplitude": target.get("amplitude"),
            "pd": target["pd"],
            "trials": target.get("number_of_trials"),
        })

    return normalized


def _normalize_snr_results(results):
    """Accept either the complete validation return or an amplitude list."""

    if isinstance(results, dict):
        results = results.get("amplitudes", [])

    if not isinstance(results, list):
        return []

    normalized = []

    for item in results:
        if not isinstance(item, dict):
            continue

        snr_db = item.get(
            "average_snr_db",
            item.get("snr_db"),
        )

        if snr_db is None or "pd" not in item:
            continue

        normalized.append({
            "amplitude": item.get("amplitude"),
            "snr_db": snr_db,
            "pd": item["pd"],
            "trials": item.get("number_of_trials"),
        })

    return normalized


def display_performance_analysis(performance_results):
    """
    Display RadarIQ Monte Carlo performance evaluation.

    Data is taken from the actual CFAR, Pd and SNR
    validation experiment return dictionaries.
    """

    st.header("Radar Performance Evaluation")

    if not performance_results:
        st.info(
            "Performance validation results will appear here "
            "after running the Monte Carlo experiments."
        )
        return

    cfar_results = performance_results.get("cfar", {})
    pd_results = _normalize_pd_results(
        performance_results.get("pd", {})
    )
    snr_results = _normalize_snr_results(
        performance_results.get("snr", {})
    )

    # --------------------------------------------------
    # 1. CFAR FALSE ALARM RATE
    # --------------------------------------------------

    st.subheader("False Alarm Rate Validation")

    if isinstance(cfar_results, dict) and cfar_results:

        desired_pfa = cfar_results.get("desired_pfa")
        empirical_pfa = cfar_results.get("empirical_pfa")
        total_valid_cells = cfar_results.get("total_valid_cells")
        total_false_detections = cfar_results.get(
            "total_false_detections"
        )
        number_of_trials = cfar_results.get("number_of_trials")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Desired Pfa",
            f"{desired_pfa * 100:.3f}%"
            if desired_pfa is not None else "N/A",
        )

        col2.metric(
            "Empirical Pfa",
            f"{empirical_pfa * 100:.3f}%"
            if empirical_pfa is not None else "N/A",
        )

        col3.metric(
            "False Detections",
            f"{total_false_detections:,}"
            if total_false_detections is not None else "N/A",
        )

        col4.metric(
            "Valid CUT Cells",
            f"{total_valid_cells:,}"
            if total_valid_cells is not None else "N/A",
        )

        if number_of_trials is not None:
            st.caption(
                f"Monte Carlo trials: {number_of_trials}"
            )

        if (
            desired_pfa is not None
            and empirical_pfa is not None
        ):
            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=["Desired Pfa", "Empirical Pfa"],
                    y=[
                        desired_pfa * 100,
                        empirical_pfa * 100,
                    ],
                    text=[
                        f"{desired_pfa * 100:.3f}%",
                        f"{empirical_pfa * 100:.3f}%",
                    ],
                    textposition="outside",
                    marker_color=["#3B82F6", "#10B981"],
                )
            )

            fig.update_layout(
                title="Desired vs Empirical False Alarm Rate",
                yaxis_title="False Alarm Rate (%)",
                template="plotly_dark",
                height=400,
                showlegend=False,
            )

            st.plotly_chart(fig, width="stretch")

    else:
        st.info("CFAR Monte Carlo results are not available yet.")

    st.divider()

    # --------------------------------------------------
    # 2. PROBABILITY OF DETECTION
    # --------------------------------------------------

    st.subheader("Probability of Detection (Pd)")

    if pd_results:

        pd_dataframe = pd.DataFrame(pd_results)
        pd_dataframe["Pd (%)"] = pd_dataframe["pd"] * 100

        overall_pd = (
            performance_results.get("pd", {}).get("overall_pd")
            if isinstance(performance_results.get("pd"), dict)
            else None
        )

        total_trials = (
            performance_results.get("pd", {}).get("total_trials")
            if isinstance(performance_results.get("pd"), dict)
            else None
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Overall Pd",
            f"{overall_pd * 100:.2f}%"
            if overall_pd is not None else "Per-target results",
        )

        col2.metric(
            "Total Target Trials",
            f"{total_trials:,}"
            if total_trials is not None else "N/A",
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=[
                    f"{row.range_m:.0f} m"
                    for row in pd_dataframe.itertuples()
                ],
                y=pd_dataframe["Pd (%)"],
                text=[
                    f"{value:.1f}%"
                    for value in pd_dataframe["Pd (%)"]
                ],
                textposition="outside",
                marker_color="#3B82F6",
            )
        )

        fig.update_layout(
            title="Detection Probability by Target Range",
            xaxis_title="Target Range",
            yaxis_title="Probability of Detection (%)",
            yaxis_range=[0, 110],
            template="plotly_dark",
            height=420,
            showlegend=False,
        )

        st.plotly_chart(fig, width="stretch")

        display_columns = [
            "range_m",
            "velocity_mps",
            "amplitude",
            "pd",
            "Pd (%)",
        ]

        st.dataframe(
            pd_dataframe[display_columns],
            width="stretch",
            hide_index=True,
        )

    else:
        st.info("Pd Monte Carlo results are not available yet.")

    st.divider()

    # --------------------------------------------------
    # 3. SNR VS PROBABILITY OF DETECTION
    # --------------------------------------------------

    st.subheader("SNR vs Probability of Detection")

    if snr_results:

        snr_dataframe = pd.DataFrame(snr_results)

        snr_dataframe = snr_dataframe.sort_values("snr_db")

        snr_dataframe["Pd (%)"] = (
            snr_dataframe["pd"] * 100
        )

        snr_source = performance_results.get("snr", {})
        overall_snr_pd = (
            snr_source.get("overall_pd")
            if isinstance(snr_source, dict)
            else None
        )
        total_snr_trials = (
            snr_source.get("total_trials")
            if isinstance(snr_source, dict)
            else None
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Overall SNR Experiment Pd",
            f"{overall_snr_pd * 100:.2f}%"
            if overall_snr_pd is not None else "N/A",
        )

        col2.metric(
            "Total SNR Trials",
            f"{total_snr_trials:,}"
            if total_snr_trials is not None else "N/A",
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=snr_dataframe["snr_db"],
                y=snr_dataframe["Pd (%)"],
                mode="lines+markers",
                marker={
                    "size": 10,
                    "color": "#F59E0B",
                },
                line={
                    "width": 3,
                    "color": "#F59E0B",
                },
                name="2D CA-CFAR",
                hovertemplate=(
                    "Input SNR: %{x:.2f} dB<br>"
                    "Pd: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

        fig.update_layout(
            title="Radar Detection Performance vs Input SNR",
            xaxis_title="Input SNR (dB)",
            yaxis_title="Probability of Detection (%)",
            yaxis_range=[0, 105],
            template="plotly_dark",
            height=450,
        )

        st.plotly_chart(fig, width="stretch")

        display_columns = [
            "amplitude",
            "snr_db",
            "pd",
            "Pd (%)",
        ]

        st.dataframe(
            snr_dataframe[display_columns],
            width="stretch",
            hide_index=True,
        )

        st.caption(
            "Input SNR is measured from the simulated received "
            "signal before matched filtering."
        )

    else:
        st.info("SNR Monte Carlo results are not available yet.")

    st.divider()

    st.caption(
        "All metrics represent simulated Monte Carlo validation "
        "results under the configured RadarIQ experiment conditions."
    )
