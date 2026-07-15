"""
Denoising methods under comparison:
  1. noisy    -- no processing (baseline / floor)
  2. fif      -- FIF adaptive-elbow hard IMF cutoff (v1 from the portfolio script)
  3. wiener   -- classical spectral subtraction + decision-directed a priori SNR
                 smoothing (Ephraim-Malah style), the "v3" upgrade discussed
  4. rnnoise  -- pretrained RNNoise (small GRU model, C library, no torch needed)
"""
import subprocess
import os
import numpy as np
import librosa
import soundfile as sf

from fif_denoise import if_options, choose_cutoff  # same directory (src/)
import fifpy

RNNOISE_DEMO = os.environ.get(
    "RNNOISE_DEMO_PATH",
    os.path.join(os.path.dirname(__file__), "..", "rnnoise", "examples", "rnnoise_demo"),
)


def method_noisy(x, fs):
    return x.copy()


def method_fif(x, fs):
    opts = if_options()
    solver = fifpy.IF(**opts)
    solver.run(x.astype(np.float64))
    imfs = solver.data["IMC"]
    cutoff_result = choose_cutoff(imfs)
    return np.sum(imfs[cutoff_result.cutoff_index:, :], axis=0)


def method_wiener_decision_directed(x, fs, n_fft=1024, hop=256, alpha=0.98,
                                     oversub=1.3, floor=0.08):
    """
    Spectral subtraction with decision-directed a priori SNR smoothing
    (Ephraim & Malah, 1984-style), the fix for musical noise from plain
    spectral subtraction. Noise profile from the bottom-40%-energy frames.
    """
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    mag, phase = np.abs(S), np.angle(S)
    power = mag ** 2

    frame_energy = np.mean(power, axis=0)
    thresh = np.percentile(frame_energy, 40)
    noise_power = np.mean(power[:, frame_energy < thresh], axis=1, keepdims=True) + 1e-12

    n_bins, n_frames = power.shape
    a_priori = np.zeros((n_bins, n_frames))
    gain = np.zeros((n_bins, n_frames))

    prev_a_priori = np.maximum(power[:, 0:1] / noise_power - 1, 0)
    for t in range(n_frames):
        a_posteriori = power[:, t:t+1] / noise_power
        instant_snr = np.maximum(a_posteriori - 1, 0)
        a_priori_t = alpha * (gain[:, t-1:t] ** 2 * a_posteriori if t > 0 else prev_a_priori) \
            + (1 - alpha) * instant_snr
        g = a_priori_t / (a_priori_t + 1)  # Wiener-style gain from smoothed a priori SNR
        g = oversub * g
        g = np.clip(g, floor, 1.0)
        gain[:, t:t+1] = g

    S_clean = mag * gain * np.exp(1j * phase)
    return librosa.istft(S_clean, hop_length=hop, length=len(x))


def method_rnnoise(x, fs):
    """
    RNNoise requires 48kHz mono 16-bit PCM raw input/output via its demo CLI.
    """
    assert fs == 48000, "RNNoise demo expects 48kHz input"
    x16 = np.clip(x, -1, 1)
    x16 = (x16 * 32767).astype(np.int16)

    in_path = "/tmp/_rnn_in.raw"
    out_path = "/tmp/_rnn_out.raw"
    x16.tofile(in_path)

    subprocess.run([RNNOISE_DEMO, in_path, out_path], check=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    y16 = np.fromfile(out_path, dtype=np.int16)
    y = y16.astype(np.float64) / 32767.0
    # rnnoise_demo can pad to a multiple of its frame size; trim/pad to match input
    if len(y) > len(x):
        y = y[:len(x)]
    elif len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


METHODS = {
    "noisy": method_noisy,
    "fif": method_fif,
    "wiener_dd": method_wiener_decision_directed,
    "rnnoise": method_rnnoise,
}
