"""
fif_denoise.py

Python port of audio_denoising.m, using the fifpy package (Emanuele Papini /
Antonio Cicone, University of L'Aquila) instead of the MATLAB FIF toolbox.

Key differences from the MATLAB version, and why:

1. Uses `IF` (Iterative Filtering) rather than `FIF` (Fast Iterative Filtering).
   FIF requires the signal to be periodic (or pre-extended to look periodic);
   arbitrary user-uploaded audio clips are not. IF uses the same FFT-accelerated
   machinery without that constraint, so it's the right tool once this stops
   being a controlled lab clip and becomes "whatever the visitor uploads."

2. Replaces the hardcoded `IMFs(7:end,:)` cutoff with an adaptive one, based on
   the energy-per-IMF curve. Which IMF index is "noise" vs "signal" depends on
   the clip's noise profile and length, so a fixed index doesn't generalize.

3. Adds a JSON export of the per-IMF energy curve and chosen cutoff, meant to
   feed the "Tier 1" client-side interactive slider on the portfolio page
   (precomputed IMFs -> instant remix in the browser via Web Audio API).

Install:
    pip install iterativefiltering pyfftw soundfile librosa --break-system-packages

Usage:
    python fif_denoise.py input.wav --outdir ./output
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import librosa
import soundfile as sf
import fifpy


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

def if_options(**overrides) -> dict:
    """
    IF/FIF solver options. Values below are set to match the *defaults* in
    your Settings_FIF_v4.m exactly (delta, ExtPoints, NIMFs, Xi, alpha,
    MaxInner, MonotoneMaskLength, NumSteps). Settings_FIF_v4.m has no
    'Derivative' equivalent in fifpy -- its default (0, i.e. off) means this
    doesn't affect the comparison. 'saveEnd', 'saveInter', 'plots',
    'saveplots' are MATLAB-script-level conveniences (workspace saving,
    plotting) with no numerical effect, so they're not ported.

    BCmode, Maxmins_method, imf_method, and MaxlogM are fifpy-specific
    parameters with no field in Settings_FIF_v4.m at all (that MATLAB
    version didn't expose them) -- left at fifpy's own defaults.

    If you later tune Settings_FIF_v4 away from its defaults, mirror the
    change here via `overrides` to keep the two pipelines comparable.
    """
    opts = dict(
        stdout=False,
        verbose=False,
        delta=0.001,               # SC1: 2-norm convergence threshold
        ExtPoints=3,                # SC2: minimum number of extrema
        NIMFs=200,                  # SC3: max number of IMFs to extract
        MaxInner=200,                # SC4: max inner iterations
        Xi=1.6,                      # mask stretching factor
        alpha="ave",                 # mask length rule
        MonotoneMaskLength=True,
        NumSteps=1,
        BCmode="clip",                # 'clip' for non-periodic audio; 'wrap' if periodic
        Maxmins_method="zerocrossing",
        imf_method="fft_adv",          # fifpy default
        MaxlogM=None,
    )
    opts.update(overrides)
    return opts


# ---------------------------------------------------------------------------
# Adaptive cutoff selection
# ---------------------------------------------------------------------------

@dataclass
class CutoffResult:
    energies: list          # per-IMF energy, IMF 0 = highest frequency
    energies_normalized: list
    cutoff_index: int       # first IMF index treated as "signal" (not noise)
    method: str


def imf_energies(imfs: np.ndarray) -> np.ndarray:
    """RMS energy of each IMF row."""
    return np.sqrt(np.mean(imfs**2, axis=1))


def find_elbow(values: np.ndarray) -> int:
    """
    Simple geometric elbow detector: treats the (index, value) curve as a
    polyline from the first to the last point, and picks the index with the
    maximum perpendicular distance from that chord. Standard "kneedle"-style
    approach, no extra dependency required.
    """
    n = len(values)
    if n < 3:
        return 0

    x = np.arange(n, dtype=float)
    y = values.astype(float)

    # Normalize both axes to [0, 1] so the geometry isn't skewed by scale.
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    line_unit = line_vec / (line_len + 1e-12)

    distances = np.zeros(n)
    for i in range(n):
        p = np.array([x_norm[i], y_norm[i]]) - p1
        proj_len = np.dot(p, line_unit)
        proj_point = proj_len * line_unit
        distances[i] = np.linalg.norm(p - proj_point)

    return int(np.argmax(distances))


def choose_cutoff(imfs: np.ndarray) -> CutoffResult:
    """
    IMF 0 is highest-frequency (most likely noise); energy typically decays
    as IMF index increases, then the "signal" IMFs dominate. We find the
    elbow in the energy curve and treat every IMF from that index onward as
    signal to keep.
    """
    energies = imf_energies(imfs)
    energies_norm = energies / (energies.max() + 1e-12)
    cutoff = find_elbow(energies)

    # Guard against a degenerate elbow pick (e.g. right at the start/end).
    cutoff = int(np.clip(cutoff, 1, len(energies) - 2)) if len(energies) > 3 else cutoff

    return CutoffResult(
        energies=energies.tolist(),
        energies_normalized=energies_norm.tolist(),
        cutoff_index=cutoff,
        method="geometric_elbow",
    )


# ---------------------------------------------------------------------------
# Amplification (unchanged logic from the MATLAB script)
# ---------------------------------------------------------------------------

def rms_normalize(x: np.ndarray, target_rms: float = 0.2, clip: float = 0.99) -> np.ndarray:
    current_rms = np.sqrt(np.mean(x**2))
    if current_rms < 1e-12:
        return x
    x_amp = x * (target_rms / current_rms)
    return np.clip(x_amp, -clip, clip)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def denoise_audio(
    input_path: str,
    outdir: str,
    target_rms: float = 0.2,
    solver_overrides: dict | None = None,
) -> dict:
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]

    # Load and force mono, preserving native sample rate.
    x, fs = librosa.load(input_path, sr=None, mono=True)
    x = x.astype(np.float64)

    # Run IF decomposition.
    opts = if_options(**(solver_overrides or {}))
    solver = fifpy.IF(**opts)
    solver.run(x)
    imfs = solver.data["IMC"]  # shape (n_imfs, n_samples); last row is the trend

    # Adaptive noise/signal cutoff based on per-IMF energy.
    cutoff_result = choose_cutoff(imfs)
    cutoff = cutoff_result.cutoff_index
    x_clean = np.sum(imfs[cutoff:, :], axis=0)

    # NOTE on indexing: this cutoff is 0-indexed (Python convention). It is
    # NOT directly comparable to a MATLAB `IMFs(N:end,:)` slice as a raw
    # number -- MATLAB's IMFs(7:end,:) discards the first 6 IMFs (1-indexed),
    # while cutoff_index=7 here discards the first 7 (0-indexed IMFs 0..6).
    # Compare `n_imfs_discarded` below across pipelines instead of the index.
    n_discarded = cutoff
    n_kept = imfs.shape[0] - cutoff

    # RMS-based amplification with clip guard.
    x_amp = rms_normalize(x_clean, target_rms=target_rms)

    # Write cleaned audio.
    out_wav = os.path.join(outdir, f"{base}_cleaned.wav")
    sf.write(out_wav, x_amp, fs)

    # Export metadata + energy curve for the client-side interactive demo.
    manifest = {
        "source_file": os.path.basename(input_path),
        "sample_rate": fs,
        "n_samples": int(len(x)),
        "n_imfs": int(imfs.shape[0]),
        "cutoff_index": cutoff,          # 0-indexed; see docstring note on MATLAB comparison
        "n_imfs_discarded": n_discarded,
        "n_imfs_kept": n_kept,
        "cutoff_method": cutoff_result.method,
        "imf_energies": cutoff_result.energies,
        "imf_energies_normalized": cutoff_result.energies_normalized,
        "target_rms": target_rms,
        "output_wav": os.path.basename(out_wav),
    }
    out_json = os.path.join(outdir, f"{base}_manifest.json")
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)

    # Also save the raw IMF stack (float32 to keep file size down) so the
    # Tier-1 client-side slider can resum arbitrary IMF ranges without
    # re-running the solver.
    out_imfs = os.path.join(outdir, f"{base}_imfs.npy")
    np.save(out_imfs, imfs.astype(np.float32))

    print(f"[fif_denoise] {base}: {imfs.shape[0]} IMFs total, "
          f"discarding first {n_discarded} (0-indexed IMF 0..{n_discarded-1}), "
          f"keeping {n_kept}")
    print(f"[fif_denoise] wrote {out_wav}")
    print(f"[fif_denoise] wrote {out_json}")
    print(f"[fif_denoise] wrote {out_imfs}")

    return manifest


def main():
    parser = argparse.ArgumentParser(description="FIF-based audio denoising (Python port)")
    parser.add_argument("input", help="Path to input audio file")
    parser.add_argument("--outdir", default="./output", help="Output directory")
    parser.add_argument("--target-rms", type=float, default=0.2, help="Target RMS for amplification")
    args = parser.parse_args()

    denoise_audio(args.input, args.outdir, target_rms=args.target_rms)


if __name__ == "__main__":
    main()
