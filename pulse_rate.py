
"""Motion-compensated pulse rate estimation from wrist PPG and accelerometer data.

For each <8>-second window (<2>-second step) of the Troika recordings, the
algorithm bandpass filters the PPG channels and accelerometer axes, finds the
strongest spectral peaks of the PPG, and discards peaks that coincide with
accelerometer peaks (motion artifacts). It picks the remaining peak closest to
the previous estimate to keep the track continuous.

Confidence is the fraction of spectral energy within <±N> BPM of the chosen
peak (verify: replace with your actual definition). Higher values mean the
estimate is dominated by a single clean frequency.

Run `Evaluate()` to score the algorithm on the training data. See README.md
for data setup.
"""
import glob

import numpy as np
import scipy.io
import scipy.signal
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Algorithm constants
# ---------------------------------------------------------------------------
FS = 125                   # Troika sampling rate (Hz)
LOW_BPM, HIGH_BPM = 40, 240  # physiologically plausible pulse range
ZERO_PAD_FACTOR = 8        # FFT length = 8 x window length (~0.94 BPM bins for 8 s)
ACC_SUPPRESSION = 0.8      # weight of the accelerometer spectrum that is subtracted
TRACK_SIGMA_BPM = 8.0      # width of the continuity prior around the previous estimate
TRACK_FLOOR = 0.05         # prior never drops below this, so strong evidence can still win
CONF_HALF_WIDTH_HZ = 0.33  # +/- 20 BPM around the chosen peak for the confidence ratio
MIN_WINDOW_SECONDS = 4     # shorter windows cannot resolve a pulse peak
SUBHARMONIC_RATIO = 0.3    # cold start only: prefer a peak at half the frequency if it has this fraction of the strength


def LoadTroikaDataset():
    """
    Retrieve the .mat filenames for the troika dataset.

    Review the README in ./datasets/troika/ to understand the organization of the .mat files.

    Returns:
        data_fls: Names of the .mat files that contain signal data
        ref_fls: Names of the .mat files that contain reference data
        <data_fls> and <ref_fls> are ordered correspondingly, so that ref_fls[5] is the
            reference data for data_fls[5], etc...
    """
    data_dir = "./datasets/troika/training_data"
    data_fls = sorted(glob.glob(data_dir + "/DATA_*.mat"))
    ref_fls = sorted(glob.glob(data_dir + "/REF_*.mat"))
    return data_fls, ref_fls


def LoadTroikaDataFile(data_fl):
    """
    Loads and extracts signals from a troika data file.

    Usage:
        data_fls, ref_fls = LoadTroikaDataset()
        ppg, accx, accy, accz = LoadTroikaDataFile(data_fls[0])

    Args:
        data_fl: (str) filepath to a troika .mat file.

    Returns:
        numpy arrays for ppg, accx, accy, accz signals. Only the second PPG channel is
        returned, which keeps the original starter-code interface.
    """
    data = scipy.io.loadmat(data_fl)['sig']
    return data[2:]


def LoadTroikaDataFileAllPPG(data_fl):
    """
    Like LoadTroikaDataFile, but also returns the first PPG channel.

    Rows of 'sig' are: 0 = ECG, 1 = PPG channel 1, 2 = PPG channel 2, 3-5 = accelerometer x, y, z.

    Returns:
        numpy arrays for ppg1, ppg2, accx, accy, accz signals.
    """
    data = scipy.io.loadmat(data_fl)['sig']
    return data[1:]


def AggregateErrorMetric(pr_errors, confidence_est):
    """
    Computes an aggregate error metric based on confidence estimates.

    Computes the MAE at 90% availability.

    Args:
        pr_errors: a numpy array of errors between pulse rate estimates and corresponding
            reference heart rates.
        confidence_est: a numpy array of confidence estimates for each pulse rate
            error.

    Returns:
        the MAE at 90% availability
    """
    pr_errors = np.asarray(pr_errors, dtype=float)
    confidence_est = np.asarray(confidence_est, dtype=float)

    # Estimates that could not be computed (NaN) are never available
    valid = np.isfinite(pr_errors) & np.isfinite(confidence_est)
    pr_errors, confidence_est = pr_errors[valid], confidence_est[valid]

    # Higher confidence means a better estimate. The best 90% of the estimates
    #    are above the 10th percentile confidence.
    percentile90_confidence = np.percentile(confidence_est, 10)

    # Find the errors of the best pulse rate estimates
    best_estimates = pr_errors[confidence_est >= percentile90_confidence]

    # Return the mean absolute error
    return np.mean(np.abs(best_estimates))


def Evaluate():
    """
    Top-level function evaluation function.

    Runs the pulse rate algorithm on the Troika dataset and returns an aggregate error metric.

    Returns:
        Pulse rate error on the Troika dataset. See AggregateErrorMetric.
    """
    # Retrieve dataset files
    data_fls, ref_fls = LoadTroikaDataset()
    errs, confs = [], []
    for data_fl, ref_fl in zip(data_fls, ref_fls):
        # Run the pulse rate algorithm on each trial in the dataset
        errors, confidence = RunPulseRateAlgorithm(data_fl, ref_fl)
        errs.append(errors)
        confs.append(confidence)
    # Compute aggregate error metric
    errs = np.hstack(errs)
    confs = np.hstack(confs)
    return AggregateErrorMetric(errs, confs)


def RunPulseRateAlgorithm(data_fl, ref_fl, use_ppg2=True, use_tracking=True,
                          acc_suppression=ACC_SUPPRESSION, return_details=False):
    '''Given a sample data file with PPG and 3 accelerometer channels and reference file with ground truth heart rates,
       compute pulse rates every two seconds.
       Parameters:
           data_fl: .mat file containing PPG and X, Y, Z accelerometer data from Troika dataset
           ref_fl: .mat file containing ground truth heart rates from Troika dataset
           use_ppg2: also use the first PPG channel (second channel is always used)
           use_tracking: bias each window toward the previous window's own estimate
           acc_suppression: weight of the accelerometer spectrum subtracted from the PPG spectrum
           return_details: also return the predictions and ground truth (used for plots)

       Returns:
           errors: numpy array with differences between predicted and reference heart rates
           confidence: numpy array with confidence values for heart rate predictions
           (if return_details) predictions, ground_truth: numpy arrays
    '''
    ppg1, ppg2, accx, accy, accz = LoadTroikaDataFileAllPPG(data_fl)

    winSize = 8 * FS   # Ground truth BPM provided in 8 second windows
    winShift = 2 * FS  # Successive ground truth windows overlap by 2 seconds

    ref = scipy.io.loadmat(ref_fl)['BPM0'].ravel()

    preds, confs = [], []
    prev_bpm = None  # Only this algorithm's own previous output is ever used, never the reference.

    # For each 8 second window, compute a predicted BPM and confidence and compare to ground truth
    for eval_window_idx in range(len(ref)):
        window_start = eval_window_idx * winShift
        window_end = window_start + winSize
        sl = slice(window_start, window_end)

        pred, conf = AnalyzeWindow(ppg2[sl], accx[sl], accy[sl], accz[sl], Fs=FS,
                                   ppg2=ppg1[sl] if use_ppg2 else None,
                                   prev_bpm=prev_bpm if use_tracking else None,
                                   acc_suppression=acc_suppression)
        if np.isfinite(pred):
            prev_bpm = pred
        preds.append(pred)
        confs.append(conf)

    preds, confidence = np.array(preds), np.array(confs)
    errors = ref - preds
    if return_details:
        return errors, confidence, preds, ref
    return errors, confidence


def BandpassFilter(signal, fs):
    '''Zero-phase bandpass filter the signal between 40 and 240 BPM.'''
    lo, hi = LOW_BPM / 60, HIGH_BPM / 60  # Convert to Hz
    sos = scipy.signal.butter(4, (lo, hi), btype='bandpass', fs=fs, output='sos')
    return scipy.signal.sosfiltfilt(sos, signal)


def _BandSpectrum(x, fs, fft_len, band):
    '''Bandpass filter, remove the mean, apply a Hann window and return the FFT magnitude
       restricted to the 40-240 BPM bins.'''
    x = BandpassFilter(np.asarray(x, dtype=float), fs)
    x = (x - np.mean(x)) * np.hanning(len(x))
    return np.abs(np.fft.rfft(x, fft_len))[band]


def CalcConfidence(score, peak_idx, band_freqs):
    '''Confidence = fraction of the (motion-cleaned) spectral energy that sits within
       +/- CONF_HALF_WIDTH_HZ of the chosen peak. Range 0..1; higher means a cleaner,
       more dominant peak.
       Parameters:
           score: motion-suppressed spectrum over the 40-240 BPM bins
           peak_idx: index into score of the chosen peak
           band_freqs: frequencies (Hz) corresponding to score
    '''
    energy = np.clip(score, 0, None) ** 2
    near = np.abs(band_freqs - band_freqs[peak_idx]) <= CONF_HALF_WIDTH_HZ
    return float(np.sum(energy[near]) / (np.sum(energy) + 1e-12))


def AnalyzeWindow(ppg, accx, accy, accz, Fs=125, verbose=False,
                  ppg2=None, prev_bpm=None, acc_suppression=ACC_SUPPRESSION):
    ''' Analyze a single window of PPG and Accelerometer data (designed for 8 seconds at 125 Hz).
        Parameters:
            ppg: numpy array with ppg values
            accx/y/z: numpy arrays with per-axis accelerometer data
            Fs: sampling rate used by both PPG and accelerometer sensors
            verbose: display plots and logging information.
            ppg2: optional second PPG channel, time aligned with ppg. Improves accuracy.
            prev_bpm: optional BPM estimate from the previous window. If given, peaks near it
                are preferred (pulse rate cannot change much in two seconds).
            acc_suppression: weight of the accelerometer spectrum subtracted from the PPG spectrum

        Returns:
            prediction: Tuple of (BPM prediction, confidence) for this window. If the window
                contains no usable signal the result is (prev_bpm or NaN, 0.0).
    '''
    channels = [np.asarray(ppg, dtype=float)]
    if ppg2 is not None:
        channels.append(np.asarray(ppg2, dtype=float))
    accs = [np.asarray(a, dtype=float) for a in (accx, accy, accz)]

    n = len(channels[0])
    if any(len(c) != n for c in channels + accs):
        raise ValueError("ppg and accelerometer windows must all have the same length")
    if n < MIN_WINDOW_SECONDS * Fs:
        raise ValueError(f"window must be at least {MIN_WINDOW_SECONDS} seconds long")

    fallback = (prev_bpm if prev_bpm is not None else np.nan, 0.0)
    if not all(np.all(np.isfinite(c)) for c in channels + accs):
        return fallback

    # Zero-padded FFT for finer frequency resolution, restricted to 40-240 BPM
    fft_len = ZERO_PAD_FACTOR * n
    freqs = np.fft.rfftfreq(fft_len, 1 / Fs)
    band = (freqs >= LOW_BPM / 60) & (freqs <= HIGH_BPM / 60)
    band_freqs = freqs[band]
    band_bpm = band_freqs * 60

    # PPG: each channel is scaled to unit energy so neither dominates, then summed.
    ppg_spec = np.zeros(band.sum())
    for c in channels:
        s = _BandSpectrum(c, Fs, fft_len, band)
        norm = np.linalg.norm(s)
        if norm > 0:
            ppg_spec += s / norm
    if ppg_spec.max() <= 0:
        return fallback
    ppg_spec = ppg_spec / ppg_spec.max()

    # Accelerometer: each axis is filtered separately (removes gravity/DC), then the spectra are summed.
    acc_spec = sum(_BandSpectrum(a, Fs, fft_len, band) for a in accs)
    acc_spec = acc_spec / acc_spec.max() if acc_spec.max() > 0 else np.zeros_like(acc_spec)

    # Subtract the motion spectrum: peaks that also appear in the accelerometer are likely arm swing.
    score = ppg_spec - acc_suppression * acc_spec

    peaks = scipy.signal.find_peaks(score)[0]
    if len(peaks) == 0:
        peaks = np.array([np.argmax(score)])

    if prev_bpm is not None and np.isfinite(prev_bpm):
        # Continuity prior: a Gaussian around the last estimate with a small floor.
        prior = TRACK_FLOOR + (1 - TRACK_FLOOR) * np.exp(-0.5 * ((band_bpm[peaks] - prev_bpm) / TRACK_SIGMA_BPM) ** 2)
        use_peak = peaks[np.argmax(np.clip(score[peaks], 1e-6, None) * prior)]
    else:
        use_peak = peaks[np.argmax(score[peaks])]
        # Cold start (no previous estimate): the strongest peak can be the 2nd harmonic of the pulse.
        # If a real peak sits at half that frequency, take it as the fundamental instead.
        half = [p for p in peaks if abs(band_bpm[p] - band_bpm[use_peak] / 2) <= 4
                and band_bpm[p] >= LOW_BPM and score[p] >= SUBHARMONIC_RATIO * score[use_peak]]
        if half:
            use_peak = max(half, key=lambda p: score[p])

    prediction = band_bpm[use_peak]
    confidence = CalcConfidence(score, use_peak, band_freqs)

    if verbose:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))
        t = np.arange(n) / Fs
        ax1.set_title('Bandpassed PPG and accelerometer (time domain)')
        ax1.plot(t, BandpassFilter(channels[0], Fs) / np.std(BandpassFilter(channels[0], Fs)), label='PPG')
        acc_t = np.sqrt(sum(BandpassFilter(a, Fs) ** 2 for a in accs))
        ax1.plot(t, acc_t / np.std(acc_t), color='purple', alpha=0.6, label='Accel magnitude')
        ax1.set_xlabel('Time (s)'); ax1.legend()
        ax2.set_title('Spectra and chosen peak')
        ax2.plot(band_bpm, ppg_spec, label='PPG')
        ax2.plot(band_bpm, acc_spec, color='purple', label='Accel')
        ax2.plot(band_bpm, score, color='green', label='PPG - w * Accel')
        ax2.axvline(prediction, color='red', linestyle='--', label=f'Chosen: {prediction:.1f} BPM')
        ax2.set_xlabel('BPM'); ax2.legend()
        plt.show()
        print(f"Predicted BPM: {prediction:.2f}, Confidence: {confidence:.3f}")

    return (float(prediction), confidence)
