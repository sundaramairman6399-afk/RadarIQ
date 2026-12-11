
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# -----------------------------------------
# RADARIQ - CALIBRATED RANGE DOMAIN CA-CFAR
# -----------------------------------------

C = 3e8
FS = 10e6
DURATION = 100e-6
NUM_SAMPLES = int(FS * DURATION)

TARGET_DISTANCES = [1500, 3000, 4500]
TARGET_AMPLITUDES = [1.0, 0.7, 0.5]

PULSE_WIDTH = 10
NOISE_STD = 0.25

# CFAR settings
TRAINING_CELLS = 10
GUARD_CELLS = 10
PFA = 0.01

# Monte Carlo settings
CALIBRATION_TRIALS = 10000
VALIDATION_TRIALS = 2000

# -----------------------------------------
# STEP 1: CREATE TRANSMITTED PULSE
# -----------------------------------------

transmitted_pulse = np.ones(PULSE_WIDTH)

# -----------------------------------------
# STEP 2: MATCHED FILTER FUNCTION
# -----------------------------------------

def apply_matched_filter(signal):

    return np.convolve(
        signal,
        transmitted_pulse[::-1],
        mode="valid"
    )


# -----------------------------------------
# STEP 3: MONTE CARLO CALIBRATION
# -----------------------------------------

def calibrate_cfar():

    rng = np.random.default_rng(1000)

    profile_length = NUM_SAMPLES - PULSE_WIDTH + 1

    cut_index = profile_length // 2

    start = TRAINING_CELLS + GUARD_CELLS
    end = profile_length - start

    ratios = np.zeros(CALIBRATION_TRIALS)

    for trial in range(CALIBRATION_TRIALS):

        noise = rng.normal(
            0,
            NOISE_STD,
            NUM_SAMPLES
        )

        matched_output = apply_matched_filter(noise)

        range_power = matched_output ** 2

        left_training = range_power[
            cut_index - GUARD_CELLS - TRAINING_CELLS:
            cut_index - GUARD_CELLS
        ]

        right_training = range_power[
            cut_index + GUARD_CELLS + 1:
            cut_index + GUARD_CELLS + 1 + TRAINING_CELLS
        ]

        training_data = np.concatenate((
            left_training,
            right_training
        ))

        noise_estimate = np.mean(training_data)

        ratios[trial] = (
            range_power[cut_index] / noise_estimate
        )

    alpha = np.quantile(
        ratios,
        1 - PFA,
        method="higher"
    )

    return alpha


# -----------------------------------------
# STEP 4: VALIDATE CALIBRATED PFA
# -----------------------------------------

def validate_cfar(alpha):

    rng = np.random.default_rng(2000)

    profile_length = NUM_SAMPLES - PULSE_WIDTH + 1
    cut_index = profile_length // 2

    false_alarms = 0

    for trial in range(VALIDATION_TRIALS):

        noise = rng.normal(
            0,
            NOISE_STD,
            NUM_SAMPLES
        )

        matched_output = apply_matched_filter(noise)

        range_power = matched_output ** 2

        left_training = range_power[
            cut_index - GUARD_CELLS - TRAINING_CELLS:
            cut_index - GUARD_CELLS
        ]

        right_training = range_power[
            cut_index + GUARD_CELLS + 1:
            cut_index + GUARD_CELLS + 1 + TRAINING_CELLS
        ]

        training_data = np.concatenate((
            left_training,
            right_training
        ))

        noise_estimate = np.mean(training_data)

        threshold = alpha * noise_estimate

        if range_power[cut_index] > threshold:
            false_alarms += 1

    measured_pfa = false_alarms / VALIDATION_TRIALS

    return false_alarms, measured_pfa


# -----------------------------------------
# STEP 5: GENERATE ACTUAL TARGET SIGNAL
# -----------------------------------------

received_signal = np.zeros(NUM_SAMPLES)

for distance, amplitude in zip(
    TARGET_DISTANCES,
    TARGET_AMPLITUDES
):

    delay = (2 * distance) / C

    delay_samples = int(round(delay * FS))

    received_signal[
        delay_samples:delay_samples + PULSE_WIDTH
    ] += amplitude

rng = np.random.default_rng(42)

noise = rng.normal(
    0,
    NOISE_STD,
    NUM_SAMPLES
)

received_signal += noise


# -----------------------------------------
# STEP 6: APPLY MATCHED FILTER
# -----------------------------------------

matched_output = apply_matched_filter(received_signal)

range_power = matched_output ** 2

lags = np.arange(len(matched_output))

range_axis = (lags / FS) * C / 2


# -----------------------------------------
# STEP 7: CALIBRATE CFAR MULTIPLIER
# -----------------------------------------

alpha_theoretical = (
    2 * TRAINING_CELLS
    * (
        PFA ** (-1 / (2 * TRAINING_CELLS)) - 1
    )
)

alpha_calibrated = calibrate_cfar()


# -----------------------------------------
# STEP 8: VALIDATE FALSE ALARM PROBABILITY
# -----------------------------------------

false_alarms, measured_pfa = validate_cfar(
    alpha_calibrated
)


# -----------------------------------------
# STEP 9: CALCULATE RANGE-DOMAIN CFAR
# -----------------------------------------

threshold = np.full(
    len(range_power),
    np.inf
)

total_training = 2 * TRAINING_CELLS

start = TRAINING_CELLS + GUARD_CELLS

end = len(range_power) - start

for i in range(start, end):

    left_training = range_power[
        i - GUARD_CELLS - TRAINING_CELLS:
        i - GUARD_CELLS
    ]

    right_training = range_power[
        i + GUARD_CELLS + 1:
        i + GUARD_CELLS + 1 + TRAINING_CELLS
    ]

    training_data = np.concatenate((
        left_training,
        right_training
    ))

    noise_estimate = np.mean(training_data)

    threshold[i] = alpha_calibrated * noise_estimate


# -----------------------------------------
# STEP 10: DETECT TARGETS
# -----------------------------------------

detections, properties = find_peaks(
    range_power,
    height=threshold,
    distance=2 * PULSE_WIDTH
)

detected_distances = range_axis[detections]


# -----------------------------------------
# STEP 11: DISPLAY RESULTS
# -----------------------------------------

print("\nRADARIQ - CALIBRATED RANGE DOMAIN CA-CFAR")
print("------------------------------------------")

print(f"Sampling frequency: {FS / 1e6:.2f} MHz")
print(f"Noise standard deviation: {NOISE_STD}")

print("\nCFAR SETTINGS")
print("-------------")

print(f"Training cells per side: {TRAINING_CELLS}")
print(f"Guard cells per side: {GUARD_CELLS}")
print(f"Desired Pfa: {PFA}")

print("\nTHRESHOLD CALIBRATION")
print("---------------------")

print(f"Calibration trials: {CALIBRATION_TRIALS}")
print(f"Theoretical multiplier: {alpha_theoretical:.3f}")
print(f"Calibrated multiplier: {alpha_calibrated:.3f}")

print("\nFALSE ALARM VALIDATION")
print("----------------------")

print(f"Validation trials: {VALIDATION_TRIALS}")
print(f"False alarms: {false_alarms}")
print(f"Measured Pfa: {measured_pfa:.4f}")
print(f"Measured Pfa (%): {measured_pfa * 100:.2f}%")

print("\nACTUAL TARGETS")
print("--------------")

for distance in TARGET_DISTANCES:
    print(f"Target distance: {distance:.2f} m")

print("\nDETECTED TARGETS")
print("----------------")

for i, distance in enumerate(detected_distances):

    print(
        f"Detection {i + 1}: "
        f"Distance = {distance:.2f} m"
    )

print(f"\nTotal detections: {len(detected_distances)}")
print(f"Actual targets: {len(TARGET_DISTANCES)}")

print("\nCALIBRATED RANGE-DOMAIN CFAR COMPLETE")


# -----------------------------------------
# STEP 12: VISUALIZATION
# -----------------------------------------

plt.figure(figsize=(12, 7))

plt.plot(
    range_axis,
    range_power,
    label="Matched filter power"
)

plt.plot(
    range_axis,
    threshold,
    linestyle="--",
    label="Calibrated CA-CFAR threshold"
)

plt.scatter(
    detected_distances,
    range_power[detections],
    color="red",
    label="Detected targets",
    zorder=3
)

plt.xlabel("Range (metres)")
plt.ylabel("Power")

plt.title("Calibrated Radar Range-Domain CA-CFAR")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()
