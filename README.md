# Motion Compensated Pulse Rate Estimation

![](evidence/04_tracking_timeseries.png)

**Summary**

This repository includes a Python notebook:
- *pulse_rate.ipynb*: Python code for analyzing wrist-worn PPG signal data and estimating a pulse rate while including data from a three-axis accelerometer. The algorithm is designed to detect the correct pulse rate in the presence of severe movement artifacts. The `evidence/` folder holds the PNG plots that support the results below.

**Code Description**

The Python code may be used in two ways:

1) Analyze algorithm performance on the [TROIKA](https://ieeexplore.ieee.org/document/6905737) dataset.

The function *RunPulseRateAlgorithm()* expects two files as input:
- data_fl: .mat file containing PPG and X, Y, Z accelerometer data from the Troika dataset (or in Troika format)
- ref_fl: .mat file containing ground truth heart rates from the Troika dataset (or in Troika format)

RunPulseRateAlgorithm() computes the heart rate and confidence estimates for 8 second windows (2 second hop) of the PPG and accelerometer data, and calculates the error (reference minus estimate) for each 8 second window provided in the reference file. Each window uses only the algorithm's own previous estimate, never the reference.

The function *Evaluate()* calculates an overall mean absolute error at 90% availability (see Algorithm Performance below), assuming the Troika data is located at *./datasets/troika/training_data*.

2) Predict heart rate from new input PPG and accelerometer data.

The function *AnalyzeWindow()* accepts numpy arrays of ppg and of x, y and z accelerometer data, along with a sampling rate. A precondition is that the ppg and accelerometer data were sampled at the provided sampling rate and are aligned in time. Two optional inputs improve accuracy: `ppg2` (a second PPG channel) and `prev_bpm` (the previous window's estimate). The algorithm was only tested with 8 second windows at 125 Hz. Longer windows or other sampling rates should work, but windows shorter than 4 seconds are rejected with a `ValueError`. AnalyzeWindow() returns a tuple of (BPM prediction, confidence). A window with no usable signal (flat or non-finite) returns `(prev_bpm or NaN, 0.0)`.

**Data Description**

The data used to design and test this algorithm was taken from the [TROIKA](https://ieeexplore.ieee.org/document/6905737) dataset. The dataset includes 12 recordings from subjects aged 18 to 35, with simultaneously recorded two-channel wrist-mounted PPG signals, wrist-mounted three-axis accelerometer signals, and one-channel chest-mounted ECG, all sampled at 125 Hz. The subjects ran on a treadmill at increasing speeds, ranging from resting to intense-exercise heart rate. To build a more complete dataset, it would be beneficial to include more participants who represent the broader population in age, gender and skin tone. It would also be useful to record PPG and accelerometer data from other body locations such as the upper arm, ear, ankle and head, to show how motion affects PPG across the body. Other activities could be recorded as well, such as cycling, swimming, tennis and weight lifting, each of which may produce different physiological responses and signal patterns.

**Algorithm Description**

PPG shines light into the skin and measures how much of it returns to the sensor. Each heartbeat briefly increases the blood volume in the arteries and capillaries of the wrist, which absorbs more light, so the reflected light varies at the pulse frequency. Arm movement also changes blood volume and sensor contact, so periodic motion such as an arm swinging back and forth appears in the PPG signal as well. The algorithm separates these two components. For each window:

1) Apply a zero-phase bandpass filter (4th order Butterworth, 40-240 BPM) to each PPG channel and to each accelerometer axis separately. Filtering each axis separately removes the gravity offset from the accelerometer.

2) Transform each signal to a magnitude spectrum: remove the mean, apply a Hann window, and take the absolute value of a zero-padded FFT (8 times the window length, about 1 BPM resolution), keeping only the 40-240 BPM bins.

3) Combine the spectra. The two PPG spectra are each scaled to unit energy and summed so neither channel dominates. The three accelerometer axis spectra are summed. Both are normalized to a maximum of 1.

4) Suppress motion by subtracting 0.8 times the accelerometer spectrum from the PPG spectrum. Peaks that also appear in the accelerometer are likely arm swing and are weakened.

5) Choose a peak from the local maxima of the suppressed spectrum:
- If a previous estimate is available, each peak's strength is multiplied by a continuity prior: a Gaussian around the previous estimate (sigma 8 BPM) with a floor of 0.05. Pulse rate cannot change much in two seconds, so nearby peaks are preferred, but a clearly stronger distant peak can still win.
- If there is no previous estimate (cold start), choose the strongest peak. If a peak within 4 BPM of half that frequency has at least 30% of its strength, choose it instead, because the strongest peak may be the second harmonic of the pulse.

6) Convert the chosen peak frequency to a final **BPM Prediction**, and calculate a **Confidence Value** as the fraction of the motion-suppressed spectral energy that lies within +/- 20 BPM of the chosen peak (range 0 to 1).

The BPM Prediction and Confidence Value outputs are not guaranteed to be correct. Confidence is only used to rank predictions and discard the very poor ones: a low value means little of the energy is concentrated at the chosen peak (low signal to noise), while a high value means only that the peak dominates the signal, not that it is certainly the pulse. Known failure modes:
- The tracker can lock onto a wrong peak and take several windows to recover.
- A cold-start window can still pick a harmonic.
- If the pulse frequency equals the arm-swing frequency, the pulse is partly suppressed.
- Random movement spikes or non-periodic motion break the assumption behind the motion suppression.

**Algorithm Performance**

The algorithm was evaluated against the TROIKA reference data. All PPG-based estimates were compared against ECG "ground truth" BPM for the associated time windows. ECG measures electrical potentials across the heart and is much less sensitive to movement noise than PPG. Using the confidence estimates, the bottom 10% of predictions were discarded and the remaining 90% were evaluated against the ground truth.

| Version | MAE at 90% availability |
|---|---|
| Original starter code | 13.625 BPM |
| Improved algorithm, all 12 recordings (in-sample) | **1.796 BPM** (2.56 BPM with no windows discarded) |
| Improved algorithm, leave-one-subject-out for the tracking settings | about 3.9 BPM |

The in-sample figure can be verified by running *Evaluate()*. It is optimistic, because the hyperparameters and the cold-start threshold were chosen using the same 12 recordings. The leave-one-subject-out figure was measured before the cold-start rule was added and was not re-run. Every hyperparameter setting tried (27 combinations) scored better than the original code, with a worst case of 6.0 BPM, which suggests the improvement is not a tuning artifact, but only independent data can confirm it.

Contribution of each change (MAE at 90% availability, `evidence/01_ablation_mae.png`):

| Step | MAE (BPM) |
|---|---|
| New spectral pipeline, one PPG channel | 21.22 |
| + second PPG channel | 13.73 |
| + accelerometer suppression | 6.52 |
| + continuity tracking | 2.22 |
| + cold-start harmonic rule (final) | 1.80 |

The first row is worse than the original code because the original's peak-rejection rule was itself a form of motion handling; the later rows show where the gain comes from.

This algorithm may not perform as well at availability above 90%. Confidence is not guaranteed to be similar for consecutive or overlapping windows, so it can vary over time in a real-time setting. Without `prev_bpm`, every window is treated as a cold start, which slightly lowers accuracy, so use `prev_bpm` for continuous streams. The algorithm also assumes accelerometer motion comes mostly from swinging arms during treadmill running and is therefore consistently periodic. That may not hold for other activities, such as tennis or basketball. The dataset has only 12 young subjects on a treadmill, so results may not transfer to other people, sensors or activities.

**Evidence**

PNG files in `evidence/`: 01 ablation, 02 per-recording error, 03 prediction vs reference, 04 time series, 05 spectrum with motion suppression, 06 error vs availability, 07 confidence vs error, 08 hyperparameter sensitivity (generated before the cold-start rule was added).

# Part 1: Activity-Aware Pulse Rate Algorithm

All results come from `Evaluate()` in `unit_test.ipynb`.
<If pulse_rate.py is identical in logic, say so.>

## Run guide
1. Install Python 3 with numpy and scipy.
2. Put the TROIKA `DATA_*.mat` and `REF_*.mat` files in
   `datasets/troika/training_data/` (relative to the repo root), and open
   Jupyter from the repo root.
3. Run the code cell that defines the functions, then run `print(Evaluate())`.
4. It worked if a single number prints, the MAE in BPM at 90% availability
   on the training set: <your value, e.g. X.XX BPM>.

## Dataset (TROIKA)
<Fill in from Readme.pdf and your file counts: participants and activity,
sensors and sampling rate, number of files, number of distinct participants,
and one limitation. Use ls DATA_*.mat | wc -l for the file count.>
Each file holds one PPG channel (the second PPG channel; the ECG and the
first PPG row are dropped by `data[2:]`) and three accelerometer axes at 125 Hz.
The reference is `BPM0` from the matching REF file, one value every 2 s.

## Method
**Physiology.** Each heartbeat briefly increases blood volume in the wrist.
Blood absorbs the green light from the sensor, so less light returns at each
pulse, and the PPG signal rises and falls at the pulse rate.

**Estimating pulse rate.** Each signal is bandpass filtered (3rd-order
Butterworth, 40–240 BPM, zero-phase). The three accelerometer axes are
combined into one magnitude. Using 8-second windows that shift by 2 seconds,
I take the FFT of the PPG and the accelerometer and zero out frequencies
outside 40–240 BPM. I take the strongest PPG peak. If it falls on exactly the same frequency as the strongest
accelerometer peak, it is probably arm motion, so I also look at the PPG's
next-strongest peak and keep whichever has the higher confidence. The chosen
frequency f in Hz becomes 60 × f BPM.
Frequency resolution is 1/8 Hz = 7.5 BPM, set by the window length.

**Confidence.** Confidence is the share of PPG spectral magnitude within
±1 Hz (±60 BPM) of the chosen frequency. One dominant peak gives a value near
1. Two strong peaks more than 1 Hz apart split the magnitude, so the
confidence is lower. Peaks closer than 1 Hz both fall inside the window and are
not penalized.

**When it fails.** When arm swing rate is close to the pulse rate, the motion
peak and the pulse peak overlap or sit on adjacent bins. The motion check only
triggers on an exact frequency match, and the "second" peak is the next-largest
bin, which can be a neighbor of the same peak. The method can then pick a
motion peak and report high confidence.

## Results
MAE at 90% availability, `Evaluate()` in `unit_test.ipynb`, TROIKA training
set: <X.XX> BPM.
- Window k covers seconds 2k to 2k+8 and is compared with `BPM0[k]`.
- Error = |estimate − BPM0[k]|, in BPM.
- Errors and confidences from all files are pooled.
- The cutoff is the 10th percentile of confidence. Pairs with confidence >=
  cutoff are kept (a pair exactly at the cutoff is kept).
- MAE is the mean of the kept errors.
