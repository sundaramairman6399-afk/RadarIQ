
"""
RadarIQ - SNR versus Probability of Detection Validation

Purpose:
    Study how target signal strength affects the probability
    that the 2D CA-CFAR detector successfully detects a target.

SNR is measured on raw received complex samples,
before matched filtering.
"""

from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

from signal_processing.doppler_processing import (
    RadarConfig,
    Target,
    simulate_received_pulses,
    process_range_doppler,
)

from detection_engine.two_dimensional_cfar import ca_cfar_2d
from detection_engine.target_extraction import extract_targets


# =========================================================
# 1. EXPERIMENT CONFIGURATION
# =========================================================

NUM_TRIALS = 100

PFA = 0.01

GUARD_CELLS = (2, 2)
TRAINING_CELLS = (4, 4)

MIN_CLUSTER_SIZE = 2

RANGE_TOLERANCE_M = 30.0
VELOCITY_TOLERANCE_MPS = 0.5

AMPLITUDES = [
    0.005,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
]

BASE_CONFIG = RadarConfig()

TARGET_RANGE_M = 1500.0
TARGET_VELOCITY_MPS = -1.875


# =========================================================
# 2. VALIDATE TRIAL COUNT
# =========================================================

def validate_trial_count(number_of_trials):
    """Ensure the requested number of Monte Carlo trials is valid."""

    if (
        not isinstance(number_of_trials, int)
        or isinstance(number_of_trials, bool)
        or number_of_trials <= 0
    ):
        raise ValueError("number_of_trials must be a positive integer.")


# =========================================================
# 3. CALCULATE INPUT SIGNAL-TO-NOISE RATIO
# =========================================================

def calculate_input_snr_db(received_with_target, noise_only):
    """
    Estimate raw received-sample SNR.

    received_with_target = target echo + noise
    noise_only = noise

    Subtracting the two signals isolates the target echo.

    SNR = target echo power / noise power
    """

    target_echo = received_with_target - noise_only

    signal_power = np.mean(np.abs(target_echo) ** 2)

    noise_power = np.mean(np.abs(noise_only) ** 2)

    if noise_power <= 0:
        raise ValueError("Noise power must be positive.")

    snr_linear = signal_power / noise_power

    snr_db = 10.0 * np.log10(snr_linear)

    return snr_db


# =========================================================
# 4. CHECK WHETHER THE TARGET WAS DETECTED
# =========================================================

def target_was_detected(true_target, detected_targets):
    """
    A detection is successful when BOTH conditions hold:

        Range error <= range tolerance
        Velocity error <= velocity tolerance
    """

    for detection in detected_targets:

        range_error = abs(
            detection.range_m - true_target.range_m
        )

        velocity_error = abs(
            detection.velocity_mps - true_target.velocity_mps
        )

        if (
            range_error <= RANGE_TOLERANCE_M
            and velocity_error <= VELOCITY_TOLERANCE_MPS
        ):
            return True

    return False


# =========================================================
# 5. RUN MONTE CARLO EXPERIMENT FOR ONE AMPLITUDE
# =========================================================

def validate_amplitude(
    amplitude,
    amplitude_index,
    number_of_trials=NUM_TRIALS,
):
    validate_trial_count(number_of_trials)

    successful_detections = 0

    measured_snr_values = []

    true_target = Target(
        range_m=TARGET_RANGE_M,
        velocity_mps=TARGET_VELOCITY_MPS,
        amplitude=amplitude,
    )

    print("\n" + "=" * 60)
    print(f"TESTING TARGET AMPLITUDE: {amplitude}")
    print("=" * 60)

    for trial in range(number_of_trials):

        trial_seed = (
            BASE_CONFIG.random_seed
            + trial
            + 10000 * amplitude_index
        )

        trial_config = replace(
            BASE_CONFIG,
            random_seed=trial_seed,
        )

        # A. Generate noise-only received pulses.

        noise_only = simulate_received_pulses(
            trial_config,
            [],
        )

        # B. Generate received pulses containing the target.

        received_with_target = simulate_received_pulses(
            trial_config,
            [true_target],
        )

        # C. Measure input SNR.

        snr_db = calculate_input_snr_db(
            received_with_target,
            noise_only,
        )

        measured_snr_values.append(snr_db)

        # D. Generate the Range-Doppler map.

        result = process_range_doppler(
            received_with_target,
            trial_config,
        )

        power_map = np.abs(result.range_doppler_map) ** 2

        # E. Apply 2D CA-CFAR.

        detections, threshold_map, noise_map = ca_cfar_2d(
            power_map,
            guard_cells=GUARD_CELLS,
            training_cells=TRAINING_CELLS,
            pfa=PFA,
        )

        # F. Extract detection clusters.

        extracted_targets = extract_targets(
            detections,
            power_map,
            result.range_axis_m,
            result.velocity_axis_mps,
            min_cluster_size=MIN_CLUSTER_SIZE,
        )

        # G. Check whether the actual target was detected.

        if target_was_detected(true_target, extracted_targets):
            successful_detections += 1

        if (
            (trial + 1) % 20 == 0
            or trial + 1 == number_of_trials
        ):
            print(
                f"Completed {trial + 1}/{number_of_trials} trials"
            )

    # H. Calculate Pd and average input SNR.

    failed_detections = number_of_trials - successful_detections

    pd = successful_detections / number_of_trials

    average_snr_db = float(np.mean(measured_snr_values))

    print("\nAMPLITUDE RESULTS")
    print(f"Amplitude: {amplitude}")
    print(f"Average input SNR: {average_snr_db:.2f} dB")
    print(f"Successful detections: {successful_detections}")
    print(f"Failed detections: {failed_detections}")
    print(f"Probability of Detection: {pd:.4f}")
    print(f"Probability of Detection (%): {pd * 100:.2f}%")

    return {
        "amplitude": amplitude,
        "number_of_trials": number_of_trials,
        "average_snr_db": average_snr_db,
        "successful_detections": successful_detections,
        "failed_detections": failed_detections,
        "pd": pd,
        "pd_percent": pd * 100,
    }


# =========================================================
# 6. MAIN EXPERIMENT
# =========================================================

def main(number_of_trials=NUM_TRIALS):

    validate_trial_count(number_of_trials)

    print("=" * 65)
    print("RADARIQ - SNR VERSUS PROBABILITY OF DETECTION")
    print("=" * 65)

    print(f"Monte Carlo trials per amplitude: {number_of_trials}")
    print(f"Number of amplitude levels: {len(AMPLITUDES)}")
    print(f"Total trials: {number_of_trials * len(AMPLITUDES)}")
    print(f"Desired Pfa: {PFA}")

    print(f"Target range: {TARGET_RANGE_M} m")
    print(f"Target velocity: {TARGET_VELOCITY_MPS} m/s")

    amplitude_results = []

    # Test every amplitude independently.

    for index, amplitude in enumerate(AMPLITUDES):

        result = validate_amplitude(
            amplitude,
            index + 1,
            number_of_trials=number_of_trials,
        )

        amplitude_results.append(result)

    # -----------------------------------------------------
    # 7. PRINT FINAL RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL SNR VERSUS PD RESULTS")
    print("=" * 65)

    print(
        f"{'Amplitude':<15}"
        f"{'Input SNR (dB)':<20}"
        f"{'Pd (%)':<15}"
    )

    print("-" * 65)

    for result in amplitude_results:

        print(
            f"{result['amplitude']:<15.3f}"
            f"{result['average_snr_db']:<20.2f}"
            f"{result['pd_percent']:<15.2f}"
        )

    # -----------------------------------------------------
    # 8. PLOT SNR VERSUS PROBABILITY OF DETECTION
    # -----------------------------------------------------

    sorted_results = sorted(
        amplitude_results,
        key=lambda result: result["average_snr_db"],
    )

    sorted_snr = np.array([
        result["average_snr_db"]
        for result in sorted_results
    ])

    sorted_pd = np.array([
        result["pd"]
        for result in sorted_results
    ])

    plt.figure(figsize=(10, 6))

    plt.plot(
        sorted_snr,
        sorted_pd * 100,
        marker="o",
        linewidth=2,
        label="2D CA-CFAR",
    )

    plt.xlabel("Input SNR (dB)")
    plt.ylabel("Probability of Detection (%)")

    plt.title("RadarIQ - Pd versus SNR Performance")

    plt.ylim(-5, 105)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "pd_vs_snr.png",
        dpi=300,
    )

    print("\nGraph saved as: pd_vs_snr.png")

    plt.show()

    # -----------------------------------------------------
    # 9. CALCULATE OVERALL RESULTS
    # -----------------------------------------------------

    total_trials = sum(
        result["number_of_trials"]
        for result in amplitude_results
    )

    total_successful = sum(
        result["successful_detections"]
        for result in amplitude_results
    )

    total_failed = sum(
        result["failed_detections"]
        for result in amplitude_results
    )

    overall_pd = (
        total_successful / total_trials
        if total_trials > 0
        else 0.0
    )

    print("\nOVERALL SNR VALIDATION RESULTS")
    print("-" * 45)
    print(f"Total trials: {total_trials}")
    print(f"Successful detections: {total_successful}")
    print(f"Failed detections: {total_failed}")
    print(f"Overall Pd: {overall_pd:.4f}")
    print(f"Overall Pd (%): {overall_pd * 100:.2f}%")

    print("\nSNR VALIDATION COMPLETE")

    validation_results = {
        "number_of_trials_per_amplitude": number_of_trials,
        "number_of_amplitude_levels": len(AMPLITUDES),
        "total_trials": total_trials,
        "desired_pfa": PFA,
        "target_range_m": TARGET_RANGE_M,
        "target_velocity_mps": TARGET_VELOCITY_MPS,
        "range_tolerance_m": RANGE_TOLERANCE_M,
        "velocity_tolerance_mps": VELOCITY_TOLERANCE_MPS,
        "total_successful_detections": total_successful,
        "total_failed_detections": total_failed,
        "overall_pd": overall_pd,
        "overall_pd_percent": overall_pd * 100,
        "amplitudes": amplitude_results,
    }

    return validation_results


# =========================================================
# 10. PROGRAM ENTRY POINT
# =========================================================

if __name__ == "__main__":

    results = main()

    print("\nRETURNED STRUCTURED RESULTS")
    print("=" * 60)

    print(f"Total trials: {results['total_trials']}")
    print(f"Overall Pd: {results['overall_pd_percent']:.2f}%")

    for result in results["amplitudes"]:

        print(
            f"Amplitude: {result['amplitude']:.3f} | "
            f"SNR: {result['average_snr_db']:.2f} dB | "
            f"Pd: {result['pd_percent']:.2f}%"
        )
