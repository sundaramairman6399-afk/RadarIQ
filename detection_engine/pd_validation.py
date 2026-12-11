
"""
RadarIQ - Probability of Detection (Pd) Validation

Purpose:
    Measure how reliably the 2D CA-CFAR detector detects targets
    at different ranges and signal strengths.

Method:
    1. Simulate radar echoes containing one target at a time.
    2. Use a different random seed for every trial.
    3. Process the received pulses into a Range-Doppler map.
    4. Apply 2D CA-CFAR.
    5. Extract detected target clusters.
    6. Check whether a detection is sufficiently close to the
       configured target range and velocity.
    7. Calculate Pd = successful detections / total trials.

Important:
    This script does not modify the existing CFAR implementation.
"""

from dataclasses import replace

from signal_processing.doppler_processing import (
    RadarConfig,
    Target,
    simulate_received_pulses,
    process_range_doppler,
)

from detection_engine.two_dimensional_cfar import ca_cfar_2d
from detection_engine.target_extraction import extract_targets


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

NUM_TRIALS = 100

PFA = 0.01

GUARD_CELLS = (2, 2)
TRAINING_CELLS = (4, 4)

MIN_CLUSTER_SIZE = 2

RANGE_TOLERANCE_M = 30.0
VELOCITY_TOLERANCE_MPS = 0.5

BASE_CONFIG = RadarConfig()


# ---------------------------------------------------------
# TARGET CONFIGURATION
# ---------------------------------------------------------

TARGETS = [
    Target(
        range_m=1500.0,
        velocity_mps=-1.875,
        amplitude=1.0,
    ),
    Target(
        range_m=3000.0,
        velocity_mps=0.9375,
        amplitude=0.7,
    ),
    Target(
        range_m=4500.0,
        velocity_mps=2.8125,
        amplitude=0.5,
    ),
]


# ---------------------------------------------------------
# VALIDATE TRIAL COUNT
# ---------------------------------------------------------

def validate_trial_count(number_of_trials):
    if (
        isinstance(number_of_trials, bool)
        or not isinstance(number_of_trials, int)
        or number_of_trials < 1
    ):
        raise ValueError(
            "Number of trials must be a positive integer."
        )


# ---------------------------------------------------------
# CHECK WHETHER A TARGET WAS DETECTED
# ---------------------------------------------------------

def target_was_detected(true_target, detected_targets):
    """
    A detection counts as successful when BOTH conditions hold:

        Absolute range error <= range tolerance
        Absolute velocity error <= velocity tolerance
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


# ---------------------------------------------------------
# RUN MONTE CARLO VALIDATION FOR ONE TARGET
# ---------------------------------------------------------

def validate_target(
    target,
    target_number,
    number_of_trials=NUM_TRIALS,
):

    validate_trial_count(number_of_trials)

    successful_detections = 0

    print("\n" + "=" * 60)
    print(f"TARGET {target_number}")
    print("=" * 60)

    print(f"True range: {target.range_m:.2f} m")
    print(f"True velocity: {target.velocity_mps:+.4f} m/s")
    print(f"Target amplitude: {target.amplitude}")
    print(f"Monte Carlo trials: {number_of_trials}")

    for trial in range(number_of_trials):

        # Use reproducible seeds.
        # The first 10 trials are identical in quick and full modes.

        trial_config = replace(
            BASE_CONFIG,
            random_seed=BASE_CONFIG.random_seed
            + (target_number * NUM_TRIALS)
            + trial,
        )

        # 1. Simulate radar pulses containing this target.

        received_pulses = simulate_received_pulses(
            trial_config,
            [target],
        )

        # 2. Generate the Range-Doppler map.

        result = process_range_doppler(
            received_pulses,
            trial_config,
        )

        power_map = abs(result.range_doppler_map) ** 2

        # 3. Apply 2D CA-CFAR.

        detections, threshold_map, noise_map = ca_cfar_2d(
            power_map,
            guard_cells=GUARD_CELLS,
            training_cells=TRAINING_CELLS,
            pfa=PFA,
        )

        # 4. Extract detection clusters.

        extracted_targets = extract_targets(
            detections,
            power_map,
            result.range_axis_m,
            result.velocity_axis_mps,
            min_cluster_size=MIN_CLUSTER_SIZE,
        )

        # 5. Check whether the actual target was detected.

        if target_was_detected(target, extracted_targets):
            successful_detections += 1

        if (trial + 1) % 20 == 0 or trial + 1 == number_of_trials:
            print(
                f"Completed {trial + 1}/{number_of_trials} trials"
            )

    # 6. Calculate Probability of Detection.

    failed_detections = (
        number_of_trials - successful_detections
    )

    pd = successful_detections / number_of_trials

    print("\nTARGET RESULTS")
    print(f"Successful detections: {successful_detections}")
    print(f"Failed detections: {failed_detections}")
    print(f"Probability of Detection: {pd:.4f}")
    print(f"Probability of Detection (%): {pd * 100:.2f}%")

    return {
        "target_number": target_number,
        "range_m": target.range_m,
        "velocity_mps": target.velocity_mps,
        "amplitude": target.amplitude,
        "number_of_trials": number_of_trials,
        "successful_detections": successful_detections,
        "failed_detections": failed_detections,
        "pd": pd,
        "pd_percent": pd * 100,
    }


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main(number_of_trials=NUM_TRIALS):

    validate_trial_count(number_of_trials)

    print("=" * 60)
    print("RADARIQ - PROBABILITY OF DETECTION VALIDATION")
    print("=" * 60)

    print(f"Monte Carlo trials per target: {number_of_trials}")
    print(f"Desired Pfa: {PFA}")
    print(f"Range tolerance: {RANGE_TOLERANCE_M} m")
    print(f"Velocity tolerance: {VELOCITY_TOLERANCE_MPS} m/s")

    target_results = []

    # Test every target independently.

    for index, target in enumerate(TARGETS, start=1):

        result = validate_target(
            target,
            index,
            number_of_trials=number_of_trials,
        )

        target_results.append(result)

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL PROBABILITY OF DETECTION RESULTS")
    print("=" * 70)

    print(
        f"{'Range (m)':<15}"
        f"{'Velocity (m/s)':<20}"
        f"{'Amplitude':<15}"
        f"{'Pd (%)':<10}"
    )

    print("-" * 70)

    for result in target_results:

        print(
            f"{result['range_m']:<15.2f}"
            f"{result['velocity_mps']:<20.4f}"
            f"{result['amplitude']:<15.2f}"
            f"{result['pd_percent']:<10.2f}"
        )

    # -----------------------------------------------------
    # OVERALL RESULTS
    # -----------------------------------------------------

    total_trials = sum(
        result["number_of_trials"]
        for result in target_results
    )

    total_successful = sum(
        result["successful_detections"]
        for result in target_results
    )

    total_failed = sum(
        result["failed_detections"]
        for result in target_results
    )

    overall_pd = (
        total_successful / total_trials
        if total_trials > 0
        else 0.0
    )

    print("\nOVERALL VALIDATION RESULTS")
    print("-" * 40)
    print(f"Total target trials: {total_trials}")
    print(f"Successful detections: {total_successful}")
    print(f"Failed detections: {total_failed}")
    print(f"Overall Pd: {overall_pd:.4f}")
    print(f"Overall Pd (%): {overall_pd * 100:.2f}%")

    print("\nPD VALIDATION COMPLETE")

    validation_results = {
        "number_of_trials_per_target": number_of_trials,
        "total_trials": total_trials,
        "desired_pfa": PFA,
        "guard_cells": GUARD_CELLS,
        "training_cells": TRAINING_CELLS,
        "min_cluster_size": MIN_CLUSTER_SIZE,
        "range_tolerance_m": RANGE_TOLERANCE_M,
        "velocity_tolerance_mps": VELOCITY_TOLERANCE_MPS,
        "total_successful_detections": total_successful,
        "total_failed_detections": total_failed,
        "overall_pd": overall_pd,
        "overall_pd_percent": overall_pd * 100,
        "targets": target_results,
    }

    return validation_results


# ---------------------------------------------------------
# RUN VALIDATION
# ---------------------------------------------------------

if __name__ == "__main__":

    results = main()

    print("\nRETURNED STRUCTURED RESULTS")
    print("=" * 60)

    print(f"Overall Pd: {results['overall_pd']:.4f}")
    print(f"Total trials: {results['total_trials']}")

    for target in results["targets"]:

        print(
            f"Target {target['target_number']}: "
            f"Range={target['range_m']:.2f} m, "
            f"Pd={target['pd_percent']:.2f}%"
        )
