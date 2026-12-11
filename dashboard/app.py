
import sys
import time
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

# --------------------------------------------------
# ADD PROJECT ROOT TO PYTHON PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st

from dashboard.utils.radar_data import generate_radar_data

from dashboard.components.range_doppler import (
    create_range_doppler_figure,
)

from dashboard.components.cfar_visualization import (
    create_cfar_figure,
)

from dashboard.components.target_table import (
    display_target_table,
)

from dashboard.components.performance import (
    display_performance_metrics,
)

from dashboard.components.target_comparison import (
    display_target_comparison,
)

from dashboard.components.performance_analysis import (
    display_performance_analysis,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RadarIQ | Radar Detection Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# MONTE CARLO VALIDATION RUNNER
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def run_monte_carlo_validation(number_of_trials):
    """
    Run the RadarIQ Monte Carlo validation experiments.

    The cache is keyed by number_of_trials:
        10 trials -> separate quick-mode cache
        100 trials -> separate full-mode cache

    Results are reused when the same mode is selected again.
    """

    from detection_engine.cfar_validation import (
        run_cfar_validation,
    )

    from detection_engine.pd_validation import (
        main as run_pd_validation,
    )

    from detection_engine.snr_validation import (
        main as run_snr_validation,
    )

    start_time = time.perf_counter()

    # Capture experiment console output instead of
    # flooding the Streamlit logs.

    with redirect_stdout(StringIO()):

        # 1. CFAR false alarm validation

        cfar_results = run_cfar_validation(
            number_of_trials=number_of_trials,
        )

        # 2. Probability of detection validation

        pd_results = run_pd_validation(
            number_of_trials=number_of_trials,
        )

        # 3. SNR versus probability of detection

        # Suppress the interactive Matplotlib window because
        # the experiment is running inside Streamlit.

        with patch("matplotlib.pyplot.show"):

            snr_results = run_snr_validation(
                number_of_trials=number_of_trials,
            )

        # Close Matplotlib figures left open by the
        # SNR validation experiment.

        import matplotlib.pyplot as plt

        plt.close("all")

    elapsed_time = time.perf_counter() - start_time

    return {
        "cfar": cfar_results,
        "pd": pd_results,
        "snr": snr_results,
        "number_of_trials": number_of_trials,
        "runtime_seconds": elapsed_time,
    }


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0;
        }

        .subtitle {
            color: #A0A0A0;
            font-size: 1rem;
            margin-top: 5px;
        }

        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            padding: 15px;
            border-radius: 10px;
            border: 1px solid rgba(128, 128, 128, 0.2);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    '<p class="main-title">📡 RadarIQ</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="subtitle">Interactive Radar Signal Processing and Target Detection System</p>',
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------

st.sidebar.title("Radar Configuration")

num_pulses = st.sidebar.selectbox(
    "Number of Pulses",
    options=[32, 64],
    index=1,
)

noise_std = st.sidebar.slider(
    "Noise Standard Deviation",
    min_value=0.01,
    max_value=0.10,
    value=0.03,
    step=0.01,
)

pfa = st.sidebar.selectbox(
    "CFAR Probability of False Alarm",
    options=[0.001, 0.005, 0.01, 0.05],
    index=2,
)

run_simulation = st.sidebar.button(
    "Run Radar Simulation",
    width="stretch",
)


# --------------------------------------------------
# GENERATE RADAR DATA
# --------------------------------------------------

if "radar_data" not in st.session_state:
    st.session_state.radar_data = None

if run_simulation or st.session_state.radar_data is None:

    with st.spinner("Running radar signal processing..."):

        st.session_state.radar_data = generate_radar_data(
            num_pulses=num_pulses,
            noise_std=noise_std,
            pfa=pfa,
        )

radar_data = st.session_state.radar_data


# --------------------------------------------------
# PERFORMANCE METRICS
# --------------------------------------------------

display_performance_metrics(radar_data)

st.divider()


# --------------------------------------------------
# RANGE-DOPPLER VISUALIZATION
# --------------------------------------------------

st.subheader("Range-Doppler Analysis")

range_doppler_fig = create_range_doppler_figure(
    range_axis=radar_data["range_axis"],
    velocity_axis=radar_data["velocity_axis"],
    range_doppler_map=radar_data["range_doppler_map"],
    detected_targets=radar_data["strongest_targets"][:3],
)

st.plotly_chart(
    range_doppler_fig,
    width="stretch",
)


# --------------------------------------------------
# 2D CFAR DETECTION VISUALIZATION
# --------------------------------------------------

st.divider()

st.subheader("2D CFAR Detection Analysis")

st.markdown(
    """
    This map displays the detection cells identified by the
    2D Cell-Averaging Constant False Alarm Rate algorithm.
    """
)

cfar_fig = create_cfar_figure(
    range_axis=radar_data["range_axis"],
    velocity_axis=radar_data["velocity_axis"],
    detections=radar_data["detections"],
)

st.plotly_chart(
    cfar_fig,
    width="stretch",
)


# --------------------------------------------------
# DETECTED TARGET TABLE
# --------------------------------------------------

st.divider()

display_target_table(
    radar_data["strongest_targets"]
)


# --------------------------------------------------
# GROUND TRUTH VS DETECTED TARGET COMPARISON
# --------------------------------------------------

st.divider()

display_target_comparison(radar_data)


# --------------------------------------------------
# MONTE CARLO PERFORMANCE VALIDATION
# --------------------------------------------------

st.divider()

st.header("Monte Carlo Performance Validation")

st.markdown(
    """
    Evaluate the radar detection system using three
    independent Monte Carlo experiments:

    - 2D CA-CFAR false alarm rate validation
    - Probability of detection across target ranges
    - Detection probability versus input SNR

    These experiments use their own configured parameters
    and are separate from the interactive simulation controls.
    """
)


# --------------------------------------------------
# VALIDATION MODE SELECTOR
# --------------------------------------------------

validation_mode = st.radio(
    "Select Validation Mode",
    options=[
        "Quick Validation",
        "Full Validation",
    ],
    horizontal=True,
)

if validation_mode == "Quick Validation":

    number_of_trials = 10

    st.info(
        """
        **Quick validation**

        Runs 10 trials per experiment unit:
        - CFAR: 10 Monte Carlo trials
        - Pd: 10 trials per target (30 total)
        - SNR: 10 trials per amplitude (80 total)

        Suitable for quick testing and development.
        """
    )

else:

    number_of_trials = 100

    st.warning(
        """
        **Full validation**

        Runs 100 trials per experiment unit:
        - CFAR: 100 Monte Carlo trials
        - Pd: 100 trials per target (300 total)
        - SNR: 100 trials per amplitude (800 total)

        Use this mode for final performance evaluation.
        """
    )


# --------------------------------------------------
# SESSION STATE FOR VALIDATION RESULTS
# --------------------------------------------------

if "performance_results_by_mode" not in st.session_state:
    st.session_state.performance_results_by_mode = {}


# --------------------------------------------------
# RUN VALIDATION
# --------------------------------------------------

run_validation = st.button(
    "Run Monte Carlo Validation",
    type="primary",
    width="stretch",
)

if run_validation:

    try:

        with st.spinner(
            f"Running {validation_mode.lower()} "
            f"with {number_of_trials} trials per experiment unit..."
        ):

            validation_results = run_monte_carlo_validation(
                number_of_trials
            )

            st.session_state.performance_results_by_mode[
                number_of_trials
            ] = validation_results

        st.success(
            f"{validation_mode} completed successfully."
        )

    except Exception as error:

        st.error(
            f"Monte Carlo validation failed: {error}"
        )


# --------------------------------------------------
# DISPLAY RESULTS FOR SELECTED MODE
# --------------------------------------------------

selected_results = (
    st.session_state.performance_results_by_mode.get(
        number_of_trials
    )
)

if selected_results is not None:

    st.subheader(
        f"{validation_mode} Results"
    )

    st.caption(
        f"Trials per experiment unit: {number_of_trials}"
    )

    st.metric(
        "Validation Runtime",
        f"{selected_results['runtime_seconds']:.2f} seconds",
    )

    display_performance_analysis(
        selected_results
    )

else:

    st.info(
        "No results are available for this validation mode yet. "
        "Click Run Monte Carlo Validation to begin."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RadarIQ | Radar Signal Processing, Range-Doppler Analysis, "
    "2D CA-CFAR Detection and Monte Carlo Performance Validation"
)
