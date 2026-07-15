"""
audio_denoising_backend.py

Backend processing for the two-arm audio denoising demo.

  - RNNoise is the default engine for any upload: a small pretrained GRU
    model, generalizes across noise types (validated grid: best or
    near-best on 4 of 5 synthetic noise types, never catastrophic).
  - FIF is offered only as an explicit opt-in for users who know their
    noise is short/impulsive -- the one category where it beat RNNoise in
    the validation grid. It is NEVER served as the default, and its
    output is guarded (see `is_fif_result_trustworthy`) because the
    validation grid showed it can score *worse than doing nothing at all*
    on continuous broadband noise (pink: -33.7dB, waterfall: -13.9dB mean
    SI-SDR vs. ~+5-7dB for unprocessed audio).

Deployment note (Railway):
  RNNoise here is invoked via the compiled `rnnoise_demo` CLI binary
  (matches exactly what generated the validation grid numbers -- a fresh
  ctypes binding could subtly differ in framing/latency behavior, so this
  intentionally reuses the tested binary rather than reimplementing).
  Build it into the container with something like:

    apt-get install -y build-essential autoconf automake libtool git
    git clone --depth 1 https://github.com/xiph/rnnoise.git /opt/rnnoise
    cd /opt/rnnoise && ./autogen.sh && ./configure && make

  then point RNNOISE_DEMO_PATH at /opt/rnnoise/examples/rnnoise_demo.
  This needs a Dockerfile-based Railway deploy (not the default buildpack)
  since it requires apt packages beyond what Nixpacks installs by default.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass

import numpy as np
import librosa
import soundfile as sf

# --- Config -----------------------------------------------------------

RNNOISE_DEMO_PATH = os.environ.get("RNNOISE_DEMO_PATH", "/opt/rnnoise/examples/rnnoise_demo")
MAX_DURATION_SECONDS = 10.0
TARGET_SR = 48000  # required by RNNoise; also what FIF path uses here for consistency

# FIF safety-guard thresholds. Calibrated directly against the validation
# grid's failure cases (not this demo's own examples): every catastrophic
# FIF failure in the grid kept <=12.5% of extracted IMFs; every healthy
# result, including the real waterfall recording used in the demo above,
# kept >=77%. That gap is the actual signal -- energy-fraction alone
# turned out NOT to separate the two groups (the real waterfall recording
# discards a similar fraction of total energy to the pathological pink-
# noise case), so it's kept only as a loose backstop, not the primary gate.
FIF_MIN_KEPT_IMF_FRACTION = 0.25          # primary gate, validated against the grid
FIF_MAX_ENERGY_DISCARD_FRACTION = 0.97    # backstop only, near-total-discard cases
FIF_MIN_OUTPUT_RMS_RATIO = 0.05           # backstop only, near-silence collapse


class AudioTooLongError(Exception):
    pass


@dataclass
class DenoiseResult:
    method: str
    audio: np.ndarray
    sample_rate: int
    trustworthy: bool = True
    reason: str = ""


# --- Loading / IO -------------------------------------------------------

def load_and_validate(file_path: str) -> np.ndarray:
    x, _ = librosa.load(file_path, sr=TARGET_SR, mono=True)
    duration = len(x) / TARGET_SR
    if duration > MAX_DURATION_SECONDS:
        raise AudioTooLongError(
            f"Clip is {duration:.1f}s; the live demo is capped at {MAX_DURATION_SECONDS:.0f}s."
        )
    return x.astype(np.float64)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2) + 1e-12))


def rms_normalize(x: np.ndarray, target_rms: float = 0.2, clip: float = 0.99) -> np.ndarray:
    r = _rms(x)
    if r < 1e-9:
        return x
    return np.clip(x * (target_rms / r), -clip, clip)


# --- RNNoise (default engine) -------------------------------------------

def run_rnnoise(x: np.ndarray) -> DenoiseResult:
    x16 = (np.clip(x, -1, 1) * 32767).astype(np.int16)

    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "in.raw")
        out_path = os.path.join(td, "out.raw")
        x16.tofile(in_path)

        subprocess.run(
            [RNNOISE_DEMO_PATH, in_path, out_path],
            check=True, timeout=30,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        y16 = np.fromfile(out_path, dtype=np.int16)

    y = y16.astype(np.float64) / 32767.0
    if len(y) > len(x):
        y = y[: len(x)]
    elif len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))

    return DenoiseResult(method="rnnoise", audio=rms_normalize(y), sample_rate=TARGET_SR)


# --- FIF (opt-in engine, safety-guarded) ---------------------------------

def run_fif(x: np.ndarray) -> DenoiseResult:
    """
    Runs the FIF pipeline and checks the result against the failure
    signature found in the validation grid (see module docstring) before
    handing it back. If the guard trips, `trustworthy=False` is returned
    with a plain-language reason -- callers should not serve this audio
    as a result, only the explanation.
    """
    import fifpy
    from fif_denoise import if_options, choose_cutoff  # the portfolio's existing module

    opts = if_options()
    solver = fifpy.IF(**opts)
    solver.run(x)
    imfs = solver.data["IMC"]

    cutoff_result = choose_cutoff(imfs)
    cutoff = cutoff_result.cutoff_index
    n_imfs = imfs.shape[0]

    energies = np.array(cutoff_result.energies)          # RMS amplitude per IMF
    power = energies ** 2                                  # proportional to energy
    discarded_fraction = float(np.sum(power[:cutoff]) / (np.sum(power) + 1e-12))
    kept_imf_fraction = float((n_imfs - cutoff) / n_imfs)

    x_clean = np.sum(imfs[cutoff:, :], axis=0)
    output_ratio = _rms(x_clean) / (_rms(x) + 1e-12)

    trustworthy, reason = is_fif_result_trustworthy(
        discarded_fraction, output_ratio, kept_imf_fraction
    )

    return DenoiseResult(
        method="fif",
        audio=rms_normalize(x_clean) if trustworthy else x_clean,
        sample_rate=TARGET_SR,
        trustworthy=trustworthy,
        reason=reason,
    )


def is_fif_result_trustworthy(
    discarded_energy_fraction: float, output_rms_ratio: float, kept_imf_fraction: float
) -> tuple[bool, str]:
    """
    Guards against the degenerate-cutoff failure mode found in the
    validation grid (elbow detector locking onto a spurious point on
    non-monotonic energy curves, discarding almost everything including
    the speech). Thresholds were set from that grid's failure cases, not
    tuned on this demo's own examples.
    """
    if kept_imf_fraction < FIF_MIN_KEPT_IMF_FRACTION:
        return False, (
            "The automatic cutoff kept only a handful of this clip's "
            "components, which is a known failure pattern for continuous "
            "background noise. Try RNNoise instead."
        )
    if discarded_energy_fraction > FIF_MAX_ENERGY_DISCARD_FRACTION:
        return False, (
            "The noise/signal split for this clip looks unreliable "
            "(it would discard most of the signal's energy). "
            "This usually means the noise isn't a good match for FIF's "
            "impulsive-noise strength -- try RNNoise instead."
        )
    if output_rms_ratio < FIF_MIN_OUTPUT_RMS_RATIO:
        return False, (
            "The cleaned result collapsed to near silence, which means "
            "the automatic cutoff failed on this clip. Try RNNoise instead."
        )
    return True, ""


# --- Orchestration --------------------------------------------------------

def process_upload(file_path: str, try_fif: bool = False) -> dict:
    """
    Returns a plain dict, ready to serve as a JSON response body.
    RNNoise always runs. FIF only runs if requested, and its result is
    withheld (with an explanation) if the safety guard trips.
    """
    x = load_and_validate(file_path)

    rnnoise_result = run_rnnoise(x)
    response = {
        "method_used": "rnnoise",
        "rnnoise": {
            "audio": rnnoise_result.audio,   # caller writes this to storage and returns a URL
            "sample_rate": rnnoise_result.sample_rate,
        },
    }

    if try_fif:
        fif_result = run_fif(x)
        if fif_result.trustworthy:
            response["fif"] = {
                "audio": fif_result.audio,
                "sample_rate": fif_result.sample_rate,
            }
        else:
            response["fif_unavailable_reason"] = fif_result.reason

    return response
