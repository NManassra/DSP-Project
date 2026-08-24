# Contributor A 1000000
# Contributor B 1000000
# ============================================================
# Step 1: Load and Inspect the ECG Signal
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import iirnotch, filtfilt, find_peaks
# ----------------------------
# [STEP 1.0] Choose data source
# ----------------------------
LOAD_FROM_FILE = False # Set to True when dataset file is available

# ----------------------------
# [STEP 1.1] Import ECG dataset
# ----------------------------
def load_ecg_from_file(path: str):
    """
   if there is a dataset file provided, implement this function to load it.
   For now, this is a placeholder function.
then it must return:
   ecg (1D numpy array), Fs (sampling frequency in Hz)
    """
    raise NotImplementedError("Dataset loader is not implemented because no file was provided yet.")

def generate_synthetic_ecg(Fs=300.0, T=10.0, hr_bpm=75.0, pli_freq=50.0, pli_amp=0.15, seed=7):
    """
    if there is no dataset file, generate a synthetic ECG-like signal with 50 Hz interference
    it must return:
      t, ecg_noisy, Fs
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, 1.0/Fs)

    # ECG like clean signal (simple pulses)
    rr = 60.0 / hr_bpm
    r_times = np.arange(0.5, T, rr)
    ecg_clean = np.zeros_like(t)
    for r in r_times:
        ecg_clean += np.exp(-0.5 * ((t - r) / 0.03)**2)

    ecg_clean += 0.02*np.sin(2*np.pi*0.5*t)          # baseline wander
    ecg_clean += 0.01*rng.standard_normal(len(t))    # white noise

    # add 50 Hz power line interference (required to detect in FFT)
    pli = pli_amp * np.sin(2*np.pi*pli_freq*t)
    ecg_noisy = ecg_clean + pli

    return t, ecg_noisy, Fs

if LOAD_FROM_FILE:
    # replace with your real file path
    ecg_path = "Dr_Given_File"
    ecg, Fs = load_ecg_from_file(ecg_path)
    t = np.arange(len(ecg)) / Fs
else:
    t, ecg, Fs = generate_synthetic_ecg(Fs=300.0, T=10.0)

# ----------------------------
# [STEP 1.2] Plot raw ECG in time domain
# ----------------------------
plt.figure()
plt.plot(t, ecg, color="#E91E63", linewidth=1.8)  # Pink
plt.title("STEP 1.2 — Raw ECG (Time Domain) _Noura & Contributor B", fontsize=13)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.xlim(0, min(5, t[-1]))
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()


# ----------------------------
# [STEP 1.3] Compute FFT and identify 50 Hz interference
# ----------------------------
N = len(ecg)
freqs = np.fft.rfftfreq(N, d=1.0/Fs)          # frequency axis (0 .. Fs/2)
X = np.abs(np.fft.rfft(ecg)) / N              # magnitude spectrum (single-sided)

plt.figure()
plt.plot(freqs, X, color="#7B1FA2", linewidth=1.8)  # Plum / Purple
plt.title("STEP 1.3 — FFT Magnitude of Raw ECG (Look for ~50 Hz)_Noura & Contributor B", fontsize=13)
plt.xlabel("Frequency (Hz)")
plt.ylabel("|X(f)|")
plt.xlim(0, 150)
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()


# identify the strongest peak near 50 Hz (search window 45–55 Hz)
mask = (freqs >= 45) & (freqs <= 55)
f50_est = freqs[mask][np.argmax(X[mask])] if np.any(mask) else None

print("STEP 1.3 — Strongest peak near 50 Hz found at:", f50_est, "Hz")

# ============================================================
# Step 2: Fixed 50 Hz Notch Filter
# 2.1 Filter design: iirnotch + zero-phase
# 2.2 Apply the filter: plot time-domain + FFT spectrum
# 2.3 Apply Pan-Tompkins: FULL pipeline + R-peaks
# Deliverables:
#   - Filter design + plots
#   - Pan-Tompkins output with R-peaks, note that for this step we followed the exact steps mentioned in 
#     the original Pan-Tompkins paper including dual thresholds and RR interval logic.
# ============================================================


# ----------------------------
# [HELPER] FFT function (for spectrum plots)
# ----------------------------
def compute_fft(x, Fs):
    """
    compute FFT magnitude (single-sided)
    returns:
      freqs, Xmag
    """
    N = len(x)
    freqs = np.fft.rfftfreq(N, d=1.0/Fs)
    Xmag  = np.abs(np.fft.rfft(x)) / N
    return freqs, Xmag


# ============================================================
# [STEP 2.1] Filter Design (Fixed 50 Hz Notch) + Zero-phase filtering
#   - design notch at 50 Hz using iirnotch
#   - apply zero-phase filtering using filtfilt
# ============================================================
def apply_fixed_notch_filter(ecg_in, Fs, f0=50.0, Q=30.0):
    """
    design a standard notch filter at 50 Hz using iirnotch
    apply zero-phase filtering using filtfilt
    returns:
      ecg_out, b, a
    """
    w0 = f0 / (Fs / 2.0)        # normalize to Nyquist
    b, a = iirnotch(w0, Q)      # notch filter coefficients
    ecg_out = filtfilt(b, a, ecg_in)  # zero-phase filtering
    return ecg_out, b, a

# apply fixed notch
ecg_fixed, b_notch, a_notch = apply_fixed_notch_filter(ecg, Fs, f0=50.0, Q=30.0)

print("\n[STEP 2.1] Fixed 50 Hz Notch Filter Designed and Applied (Zero-phase).")
print("Notch filter coefficients:")
print("b =", b_notch)
print("a =", a_notch)


# ============================================================
# [STEP 2.2] Apply the Filter: Plot time-domain + FFT spectrum
# ============================================================

# ---- time-domain plot (filtered)
plt.figure()
plt.plot(t, ecg_fixed, color="#F48FB1", linewidth=1.8)
plt.title("STEP 2.2 — Fixed 50 Hz Notch Filtered ECG (Time Domain)_Noura & Contributor B", fontsize=13)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.xlim(0, min(5, t[-1]))
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()

# ---- spectrum plot (filtered)
freqs_f, X_f = compute_fft(ecg_fixed, Fs)

plt.figure()
plt.plot(freqs_f, X_f, color="#4A148C", linewidth=1.8)  # Dark Purple
plt.axvline(50, color="#E91E63", linestyle=":", linewidth=2, label="50 Hz")
plt.title("STEP 2.2 — FFT of Fixed Notch Filtered ECG (50 Hz should be reduced)_Noura & Contributor B", fontsize=13)
plt.xlabel("Frequency (Hz)")
plt.ylabel("|X(f)|")
plt.xlim(0, 150)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()

# ============================================================
# [STEP 2.3] Pan–Tompkins: FULL pipeline (paper-exact) + R-peak detection
# Paper blocks:
#   Bandpass = Low-pass (Eq.3) then High-pass (Eq.6)
#   Derivative (Eq.9)
#   Squaring
#   Moving Window Integration (~150 ms)
# Paper decision logic:
#   Dual thresholds on BOTH Integration and Bandpass peaks
#   SPKI/NPKI, SPKF/NPKF updates, THRESH_I1/I2, THRESH_F1/F2
#   RR limits + search-back if missed beat
#   Confirm QRS in BOTH signals (integration + bandpass)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ----------------------------
# [PT Block 1] Low-pass filter (Eq.3)
# y(n) = 2y(n-1) - y(n-2) + x(n) - 2x(n-6) + x(n-12)
# ----------------------------
def pt_lowpass_eq3(x):
    y = np.zeros_like(x)
    for n in range(len(x)):
        y[n] = (2*y[n-1] if n-1 >= 0 else 0) \
             - (y[n-2] if n-2 >= 0 else 0) \
             + x[n] \
             - (2*x[n-6] if n-6 >= 0 else 0) \
             + (x[n-12] if n-12 >= 0 else 0)
    return y

# ----------------------------
# [PT Block 2] High-pass filter (Eq.6)
# y(n) = 32x(n-16) - [y(n-1) + x(n) - x(n-32)]
# ----------------------------
def pt_highpass_eq6(x):
    y = np.zeros_like(x)
    for n in range(len(x)):
        y[n] = (32*x[n-16] if n-16 >= 0 else 0) \
             - ((y[n-1] if n-1 >= 0 else 0) + x[n] - (x[n-32] if n-32 >= 0 else 0))
    return y

# ----------------------------
# [PT Block 3] Derivative filter (Eq.9) five-point derivative
# y(n) = (1/8T)*[-x(n-2) - 2x(n-1) + 2x(n+1) + x(n+2)]
# (T scaling is not essential for detection decisions)
# ----------------------------
def pt_derivative_eq9(x):
    y = np.zeros_like(x)
    N = len(x)
    for n in range(N):
        xm2 = x[n-2] if n-2 >= 0 else 0
        xm1 = x[n-1] if n-1 >= 0 else 0
        xp1 = x[n+1] if n+1 < N else 0
        xp2 = x[n+2] if n+2 < N else 0
        y[n] = (-xm2 - 2*xm1 + 2*xp1 + xp2) / 8.0
    return y

# ----------------------------
# [PT Block 4] Moving Window Integration (~150 ms)
# Paper uses ~150 ms window
# Here: Nw = round(0.150*Fs)
# ----------------------------
def pt_mwi(x, Fs):
    win_n = max(1, int(round(0.150 * Fs)))
    kernel = np.ones(win_n) / win_n
    return np.convolve(x, kernel, mode="same")

# ----------------------------
# [PT Logic] RR limits (from RR_AVERAGE2)
# RR_LOW  = 0.92*RR_AVERAGE2
# RR_HIGH = 1.16*RR_AVERAGE2
# RR_MISS = 1.66*RR_AVERAGE2
# ----------------------------
def compute_rr_limits(rr_sel):
    if len(rr_sel) == 0:
        return None
    rr_avg2 = np.mean(rr_sel[-8:])
    rr_low  = 0.92 * rr_avg2
    rr_high = 1.16 * rr_avg2
    rr_miss = 1.66 * rr_avg2
    return rr_avg2, rr_low, rr_high, rr_miss

# ----------------------------
# [PT Main] Paper-exact Pan–Tompkins detector
# Dual thresholds + confirmation on BOTH MWI and BP + search-back
# ----------------------------
def pan_tompkins_paper_exact(ecg_in, Fs):

    # ----- Build paper blocks
    lp = pt_lowpass_eq3(ecg_in)
    bp = pt_highpass_eq6(lp)        # bandpass output (LP then HP)
    der = pt_derivative_eq9(bp)
    sq  = der**2
    mwi = pt_mwi(sq, Fs)

    # ----- Peak candidates (local maxima)
    min_dist = int(round(0.200 * Fs))
    p_mwi, _ = find_peaks(mwi, distance=min_dist)
    p_bp,  _ = find_peaks(np.abs(bp), distance=min_dist)

    # nearest BP peak to MWI peak (±150 ms window)
    tol = int(round(0.150 * Fs))

    def nearest_bp_peak(idx):
        L = max(0, idx - tol)
        R = min(len(bp)-1, idx + tol)
        candidates = [p for p in p_bp if L <= p <= R]
        if not candidates:
            return None
        best = max(candidates, key=lambda k: abs(bp[k]))
        return best

    # ----- Initialize estimates & thresholds
    SPKI = 0.0; NPKI = 0.0
    SPKF = 0.0; NPKF = 0.0

    THI1 = 0.0; THI2 = 0.0
    THF1 = 0.0; THF2 = 0.0

    def update_thresh_I():
        nonlocal THI1, THI2
        THI1 = NPKI + 0.25 * (SPKI - NPKI)
        THI2 = 0.5 * THI1

    def update_thresh_F():
        nonlocal THF1, THF2
        THF1 = NPKF + 0.25 * (SPKF - NPKF)
        THF2 = 0.5 * THF1

    update_thresh_I()
    update_thresh_F()

    # ----- RR tracking
    r_locs = []
    rr_sel = []
    rr_limits = None
    last_qrs = None

    # store between-threshold candidates for search-back
    cand_between = []  # (idx, peakI, peakF)

    for idx in p_mwi:

        peakI = mwi[idx]
        bp_idx = nearest_bp_peak(idx)
        peakF = abs(bp[bp_idx]) if bp_idx is not None else 0.0

        # ===== Search-back if missed beat (RR_MISS exceeded)
        if last_qrs is not None and rr_limits is not None:
            rr_avg2, rr_low, rr_high, rr_miss = rr_limits
            if (idx - last_qrs) > rr_miss:
                if len(cand_between) > 0:
                    best = max(cand_between, key=lambda x: x[1])  # max by peakI
                    sb_idx, sb_peakI, sb_peakF = best

                    # confirm in BOTH signals using THRESHOLD2
                    if (sb_peakI >= THI2) and (sb_peakF >= THF2):
                        r_locs.append(sb_idx)

                        # update SPK with search-back rule
                        SPKI = 0.25*sb_peakI + 0.75*SPKI
                        SPKF = 0.25*sb_peakF + 0.75*SPKF
                        update_thresh_I()
                        update_thresh_F()

                        # update RR selected
                        rr = sb_idx - last_qrs
                        if rr_low <= rr <= rr_high:
                            rr_sel.append(rr)
                        rr_limits = compute_rr_limits(rr_sel) if len(rr_sel) > 0 else rr_limits

                        last_qrs = sb_idx

                cand_between = []

        # ===== Main decision using THRESHOLD1
        is_qrs_primary = (peakI >= THI1) and (peakF >= THF1)   # must pass BOTH
        is_between     = (peakI >= THI2) and (peakF >= THF2) and (not is_qrs_primary)

        if is_qrs_primary:
            # accept QRS
            r_locs.append(idx)

            # update signal peaks (0.125/0.875)
            SPKI = 0.125*peakI + 0.875*SPKI
            SPKF = 0.125*peakF + 0.875*SPKF
            update_thresh_I()
            update_thresh_F()

            # update RR limits if possible
            if last_qrs is not None:
                rr = idx - last_qrs
                if rr_limits is not None:
                    rr_avg2, rr_low, rr_high, rr_miss = rr_limits
                    if rr_low <= rr <= rr_high:
                        rr_sel.append(rr)
                rr_limits = compute_rr_limits(rr_sel) if len(rr_sel) > 0 else rr_limits

            last_qrs = idx
            cand_between = []

        elif is_between:
            # store candidate for search-back
            cand_between.append((idx, peakI, peakF))

            # update noise estimates (0.125/0.875)
            NPKI = 0.125*peakI + 0.875*NPKI
            NPKF = 0.125*peakF + 0.875*NPKF
            update_thresh_I()
            update_thresh_F()

        else:
            # noise peak
            NPKI = 0.125*peakI + 0.875*NPKI
            NPKF = 0.125*peakF + 0.875*NPKF
            update_thresh_I()
            update_thresh_F()

        # ===== irregular rhythm rule: reduce thresholds by half
        if rr_limits is not None and len(r_locs) >= 2:
            rr_avg2, rr_low, rr_high, rr_miss = rr_limits
            rr_now = r_locs[-1] - r_locs[-2]
            if (rr_now < rr_low) or (rr_now > rr_high):
                THI1 *= 0.5
                THF1 *= 0.5
                THI2 = 0.5 * THI1
                THF2 = 0.5 * THF1

    r_locs = np.array(sorted(set(r_locs)), dtype=int)
    return bp, mwi, r_locs

# ============================================================
# Run Pan–Tompkins on Fixed-Notch ECG
# ============================================================
bp_fixed, mwi_fixed, r_peaks_fixed = pan_tompkins_paper_exact(ecg_fixed, Fs)

# ----------------------------
# [STEP 2.3 - FIX] Refine R-peak locations on ECG (for correct R markers)
#   - remove early transient detections
#   - refine each detected location to the local maximum in ecg_fixed
# ----------------------------

# 1) remove detections in the first 0.4 seconds (transient)
transient_sec = 0.4
r_peaks_clean = r_peaks_fixed[r_peaks_fixed > int(transient_sec * Fs)]

# 2) refine: search local max around each detected index (±80 ms)
refine_ms = 80
refine_win = int(round((refine_ms/1000.0) * Fs))

r_peaks_refined = []
for idx in r_peaks_clean:
    L = max(0, idx - refine_win)
    R = min(len(ecg_fixed), idx + refine_win + 1)
    r_peaks_refined.append(L + np.argmax(ecg_fixed[L:R]))

# refined (with possible duplicates merged by set)
r_peaks_refined = np.array(sorted(set(r_peaks_refined)), dtype=int)

# keep a copy BEFORE dedup (for reporting counts)
r_peaks_refined_before_dedup = r_peaks_refined.copy()

# ----------------------------
# [STEP 2.3 - OPTIONAL] Remove duplicates too-close (physiological constraint)
# Keep only peaks separated by at least 200 ms (same min_dist used earlier)
# ----------------------------
min_rr_sec = 0.200
min_rr = int(round(min_rr_sec * Fs))

if len(r_peaks_refined) > 0:
    cleaned = [r_peaks_refined[0]]
    for p in r_peaks_refined[1:]:
        if (p - cleaned[-1]) >= min_rr:
            cleaned.append(p)
    r_peaks_refined = np.array(cleaned, dtype=int)

print("\n[STEP 2.3] Pan–Tompkins (paper-exact) finished.")
print("Detected R-peaks count (raw)                =", len(r_peaks_fixed))
print("Detected R-peaks count (refined)            =", len(r_peaks_refined_before_dedup))
print("Detected R-peaks count (refined + dedup)    =", len(r_peaks_refined))


# ----------------------------
# Plot 1: MWI output (for report)
# ----------------------------
plt.figure()
plt.plot(t, mwi_fixed, color="#6A1B9A", linewidth=1.6)  # Purple
plt.title("STEP 2.3 — MWI Output (Paper-Exact, Fixed Notch)_Noura & Contributor B", fontsize=13)
plt.xlabel("Time (s)")
plt.ylabel("MWI")
plt.xlim(0, min(5, t[-1]))
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()

# ----------------------------
# Plot 2: ECG with REFINED R-peaks (deliverable) ✅
# ----------------------------
plt.figure()
plt.plot(t, ecg_fixed, color="#F48FB1", linewidth=1.6, label="Fixed Notch ECG")
plt.plot(t[r_peaks_refined], ecg_fixed[r_peaks_refined], "x",
         color="#4A148C", markersize=8, label="R-peaks (refined)")
plt.title("STEP 2.3 — R-peaks after Fixed 50 Hz Notch (Pan–Tompkins)_Noura & Contributor B", fontsize=13)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.xlim(0, min(5, t[-1]))
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()


# ============================================================
# STEP 3: FFT-Based Adaptive Notch Filter + Pan-Tompkins
# ============================================================
# power line frequency may slightly drift around 50 
# a fixed notch filter may not fully remove this interference.
# therefore, an FFT-based adaptive notch filter is used to track the
# interference frequency and update the notch filter accordingly.

# ----------------------------
# [STEP 3.2] Frequency Tracking using FFT
# ----------------------------

# compute FFT of the (unfiltered) ECG signal
N = len(ecg)
freqs = np.fft.rfftfreq(N, d=1.0 / Fs)
X = np.abs(np.fft.rfft(ecg)) / N

# search for the strongest peak around 50 Hz (45–55 Hz window)
search_band = (freqs >= 45) & (freqs <= 55)
f_pl_est = freqs[search_band][np.argmax(X[search_band])]

print("STEP 3.2 — Estimated power-line frequency:", f_pl_est, "Hz")

# ----------------------------
# [STEP 3.3] Design Adaptive Notch Filter
# ----------------------------

# quality factor (controls notch bandwidth)
Q = 30.0

# design IIR notch filter centered at estimated frequency
b_adapt, a_adapt = iirnotch(w0=f_pl_est, Q=Q, fs=Fs)

# apply zero-phase filtering to avoid phase distortion
ecg_adaptive = filtfilt(b_adapt, a_adapt, ecg)

# ----------------------------
# [STEP 3.4] Plot Adaptive Filtered ECG (Time Domain)
# ----------------------------
plt.figure()
plt.plot(t, ecg_adaptive, color="#009688", linewidth=1.8)  # Teal
plt.title("STEP 3.4 — ECG after FFT-Based Adaptive Notch Filter_ Noura & Contributor B", fontsize=13)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.xlim(0, min(5, t[-1]))
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()

# ----------------------------
# [STEP 3.5] FFT of Adaptive Filtered ECG
# ----------------------------
X_adapt = np.abs(np.fft.rfft(ecg_adaptive)) / N

plt.figure()
plt.plot(freqs, X_adapt, color="#00695C", linewidth=1.8)
plt.title("STEP 3.5 — FFT of Adaptive Filtered ECG_ Noura & Contributor B", fontsize=13)
plt.xlabel("Frequency (Hz)")
plt.ylabel("|X(f)|")
plt.xlim(0, 150)
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()

# ============================================================
# STEP 3.6: Pan-Tompkins QRS Detection (Same Pipeline)
# ============================================================

# ----------------------------
# Bandpass filtering (5–15 Hz)
# ----------------------------
lowcut = 5.0
highcut = 15.0
order = 1

from scipy.signal import butter

b_bp, a_bp = butter(order, [lowcut, highcut], btype='bandpass', fs=Fs)
ecg_bp = filtfilt(b_bp, a_bp, ecg_adaptive)

# ----------------------------
# Differentiation
# ----------------------------
diff_ecg = np.diff(ecg_bp, prepend=ecg_bp[0])

# ----------------------------
# Squaring
# ----------------------------
squared_ecg = diff_ecg ** 2

# ----------------------------
# Moving Window Integration
# ----------------------------
window_size = int(0.15 * Fs)  # 150 ms window
mwi_ecg = np.convolve(squared_ecg,
                      np.ones(window_size) / window_size,
                      mode='same')

# ----------------------------
# R-Peak Detection
# ----------------------------
peaks, _ = find_peaks(mwi_ecg,
                      distance=int(0.25 * Fs),
                      height=np.mean(mwi_ecg))

# ----------------------------
# Plot R-Peaks on ECG
# ----------------------------
plt.figure()
plt.plot(t, ecg_adaptive, label="Adaptive Filtered ECG", color="#009688")
plt.plot(t[peaks], ecg_adaptive[peaks],
         'rx', label="Detected R-peaks")
plt.title("STEP 3.6 — R-Peak Detection (Adaptive Notch + Pan-Tompkins)_ Noura & Contributor B",
          fontsize=13)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.xlim(0, min(5, t[-1]))
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()


# ============================================================
# step 4: comparison between fixed notch vs adaptive notch
# ============================================================

# ----------------------------
# [step 4.0] configuration flags
# ----------------------------
# if ecg_clean is not available, prd becomes a proxy vs raw ecg
# set this to true to plot distortion only when ecg_clean exists
PLOT_DISTORTION_ONLY_WITH_CLEAN_REF = False

# ----------------------------
# [step 4.1] safe aliases for peak arrays (fix naming mismatch)
# ----------------------------
# this allows the comparison section to work with your variable names
if "peaks_fixed" not in globals() and "r_peaks_fixed" in globals():
    peaks_fixed = r_peaks_fixed

if "peaks_adaptive" not in globals() and "r_peaks_adaptive" in globals():
    peaks_adaptive = r_peaks_adaptive

# ----------------------------
# [step 4.2] helper: fft magnitude (single-sided)
# ----------------------------
def fft_mag(x, fs):
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    X = np.abs(np.fft.rfft(x)) / n
    return freqs, X

# ----------------------------
# [step 4.3] metric: residual 50 hz (peak in 49–51 hz band)
# ----------------------------
def residual_50hz_peak(x, fs, band=(49.0, 51.0)):
    freqs, X = fft_mag(x, fs)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(mask):
        return np.nan
    return float(np.max(X[mask]))

# ----------------------------
# [step 4.4] metric: snr proxy (db)
# signal band: 0.5–40 hz, noise band: 49–51 hz
# ----------------------------
def bandpower_from_fft(x, fs, f1, f2):
    freqs, X = fft_mag(x, fs)
    mask = (freqs >= f1) & (freqs <= f2)
    if not np.any(mask):
        return 0.0
    return float(np.sum((X[mask]) ** 2))

def snr_proxy_db(x, fs):
    p_sig = bandpower_from_fft(x, fs, 0.5, 40.0)
    p_noise = bandpower_from_fft(x, fs, 49.0, 51.0)
    if p_noise <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((p_sig + 1e-12) / (p_noise + 1e-12)))

# ----------------------------
# [step 4.5] metric: distortion (prd %)
# ----------------------------
def prd_percent(x_ref, x_test):
    num = np.linalg.norm(x_ref - x_test)
    den = np.linalg.norm(x_ref) + 1e-12
    return float(100.0 * num / den)

# ----------------------------
# [step 4.6] metric: missed beats & false detections (needs reference r-peaks)
# ----------------------------
def match_peaks(ref_idx, det_idx, fs, tol_sec=0.10):
    tol = int(tol_sec * fs)
    ref_idx = np.asarray(ref_idx, dtype=int)
    det_idx = np.asarray(det_idx, dtype=int)

    matched_ref = np.zeros(len(ref_idx), dtype=bool)
    matched_det = np.zeros(len(det_idx), dtype=bool)

    for i, r in enumerate(ref_idx):
        candidates = np.where(np.abs(det_idx - r) <= tol)[0]
        if len(candidates) > 0:
            j = candidates[np.argmin(np.abs(det_idx[candidates] - r))]
            matched_ref[i] = True
            matched_det[j] = True

    missed = int(np.sum(~matched_ref))
    false = int(np.sum(~matched_det))
    return missed, false

def qrs_accuracy_percent(ref_idx, missed, false):
    total = len(ref_idx)
    if total == 0:
        return np.nan
    return float(100.0 * (1.0 - (missed + false) / total))

# ============================================================
# [step 4.7] check required signals exist
# ============================================================
required_vars = ["t", "Fs", "ecg", "ecg_fixed", "ecg_adaptive"]
missing = [v for v in required_vars if v not in globals()]
if len(missing) > 0:
    raise NameError(f"missing required variables for step 4: {missing}")

methods_all = ["raw", "fixed notch", "adaptive notch"]
signals_all = [ecg, ecg_fixed, ecg_adaptive]

# ============================================================
# [step 4.8] compute metrics (always available)
# ============================================================
res50_vals = [residual_50hz_peak(x, Fs) for x in signals_all]
snr_vals = [snr_proxy_db(x, Fs) for x in signals_all]

# distortion reference selection
has_clean_ref = "ecg_clean" in globals()
if has_clean_ref:
    x_ref_for_dist = ecg_clean
    distortion_note = "prd vs clean reference"
else:
    x_ref_for_dist = ecg
    distortion_note = "prd proxy vs raw (no clean ref)"

prd_vals_all = [prd_percent(x_ref_for_dist, x) for x in signals_all]
prd_fixed = prd_vals_all[1]
prd_adap = prd_vals_all[2]

# ============================================================
# [step 4.9] compute pan-tompkins performance metrics (only if reference exists)
# ============================================================
has_ref = ("ref_r_idx" in globals()) and ("peaks_fixed" in globals()) and ("peaks_adaptive" in globals())

if has_ref:
    missed_fixed, false_fixed = match_peaks(ref_r_idx, peaks_fixed, Fs, tol_sec=0.10)
    missed_adap, false_adap = match_peaks(ref_r_idx, peaks_adaptive, Fs, tol_sec=0.10)
    acc_fixed = qrs_accuracy_percent(ref_r_idx, missed_fixed, false_fixed)
    acc_adap = qrs_accuracy_percent(ref_r_idx, missed_adap, false_adap)
else:
    missed_fixed = false_fixed = missed_adap = false_adap = None
    acc_fixed = acc_adap = None

# ============================================================
# [step 4.10] figure: residual 50 hz (spectrum around 50 hz)
# ============================================================
freqs, X_raw = fft_mag(ecg, Fs)
_, X_fixed = fft_mag(ecg_fixed, Fs)
_, X_adap = fft_mag(ecg_adaptive, Fs)

plt.figure()
plt.plot(freqs, X_raw, linewidth=1.4, label="raw")
plt.plot(freqs, X_fixed, linewidth=1.4, label="fixed notch")
plt.plot(freqs, X_adap, linewidth=1.4, label="adaptive notch")
plt.xlim(40, 60)
plt.xlabel("frequency (hz)")
plt.ylabel("|x(f)|")
plt.title("step 4.7 — residual 50 hz (spectrum around 50 hz) _ Noura & Contributor B")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()

# ============================================================
# [step 4.11] figure: snr comparison (bar chart)
# ============================================================
plt.figure()
plt.bar(methods_all, snr_vals)
plt.xlabel("method")
plt.ylabel("snr (db) [proxy]")
plt.title("step 4.8 — snr comparison _ Noura & Contributor B")
plt.grid(True, axis="y", linestyle="--", alpha=0.4)
plt.show()

# ============================================================
# [step 4.12] figure: distortion comparison (prd %)
# plots only if allowed by the flag
# ============================================================
plot_distortion = True
if PLOT_DISTORTION_ONLY_WITH_CLEAN_REF and (not has_clean_ref):
    plot_distortion = False

if plot_distortion:
    plt.figure()
    plt.bar(["fixed notch", "adaptive notch"], [prd_fixed, prd_adap])
    plt.xlabel("method")
    plt.ylabel("distortion (prd %)")
    plt.title("step 4.9 — distortion comparison (prd %) _ Noura & Contributor B")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.show()

# ============================================================
# [step 4.13] figures: qrs accuracy / missed / false (only if ref exists)
# ============================================================
if has_ref:
    # qrs accuracy
    if (acc_fixed is not None) and (acc_adap is not None):
        plt.figure()
        plt.bar(["fixed notch", "adaptive notch"], [acc_fixed, acc_adap])
        plt.xlabel("method")
        plt.ylabel("qrs accuracy (%)")
        plt.title("step 4.10 — qrs accuracy comparison _ Noura & Contributor B")
        plt.grid(True, axis="y", linestyle="--", alpha=0.4)
        plt.show()

    # missed beats
    plt.figure()
    plt.bar(["fixed notch", "adaptive notch"], [missed_fixed, missed_adap])
    plt.xlabel("method")
    plt.ylabel("missed beats")
    plt.title("step 4.11 — missed beats comparison _ Noura & Contributor B")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.show()

    # false detections
    plt.figure()
    plt.bar(["fixed notch", "adaptive notch"], [false_fixed, false_adap])
    plt.xlabel("method")
    plt.ylabel("false detections")
    plt.title("step 4.12 — false detections comparison _ Noura & Contributor B")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.show()

# ============================================================
# [step 4.14] figures: r-peak detection plots (only if peak arrays have data)
# ============================================================
if ("peaks_fixed" in globals()) and (peaks_fixed is not None) and (len(peaks_fixed) > 0):
    plt.figure()
    plt.plot(t, ecg_fixed, label="fixed filtered ecg")
    plt.plot(t[peaks_fixed], ecg_fixed[peaks_fixed], "rx", label="detected r-peaks")
    plt.xlim(0, min(5, t[-1]))
    plt.xlabel("time (s)")
    plt.ylabel("amplitude")
    plt.title("step 4.13 — r-peak detection (fixed notch) _ Noura & Contributor B")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.show()

if ("peaks_adaptive" in globals()) and (peaks_adaptive is not None) and (len(peaks_adaptive) > 0):
    plt.figure()
    plt.plot(t, ecg_adaptive, label="adaptive filtered ecg")
    plt.plot(t[peaks_adaptive], ecg_adaptive[peaks_adaptive], "rx", label="detected r-peaks")
    plt.xlim(0, min(5, t[-1]))
    plt.xlabel("time (s)")
    plt.ylabel("amplitude")
    plt.title("step 4.14 — r-peak detection (adaptive notch) _ Noura & Contributor B")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.show()

# ============================================================
# [step 4.15] print values (for ieee summary table)
# ============================================================
print("\n========== step 4 summary (numbers for ieee table) ==========")
print("residual 50 hz (raw, fixed, adaptive):", res50_vals)
print("snr proxy (db)   (raw, fixed, adaptive):", snr_vals)
print("distortion prd (%) fixed:", prd_fixed, " adaptive:", prd_adap)
print("distortion note:", distortion_note)

if has_ref:
    print("qrs accuracy (%) fixed:", acc_fixed, " adaptive:", acc_adap)
    print("missed beats fixed:", missed_fixed, " adaptive:", missed_adap)
    print("false detections fixed:", false_fixed, " adaptive:", false_adap)
else:
    print("note: ref_r_idx not available -> qrs accuracy / missed / false were not plotted")
