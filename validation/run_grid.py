import numpy as np
import soundfile as sf
from pystoi import stoi
from methods import METHODS

FS = 48000
SNRS_DB = [0, 5, 10]
NOISE_TYPES = ["white", "pink", "waterfall", "transient", "babble"]

clean = np.load("clean_speech.npy").astype(np.float64)


def rms(x):
    return np.sqrt(np.mean(x**2) + 1e-12)


def si_sdr(estimate, reference):
    """Scale-invariant SDR in dB. Higher is better."""
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)
    alpha = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-12)
    proj = alpha * reference
    noise = estimate - proj
    return 10 * np.log10((np.sum(proj**2) + 1e-12) / (np.sum(noise**2) + 1e-12))


def mix_at_snr(clean, noise, snr_db):
    noise = noise[:len(clean)] if len(noise) >= len(clean) else np.tile(noise, len(clean)//len(noise)+1)[:len(clean)]
    target_noise_rms = rms(clean) / (10 ** (snr_db / 20))
    noise_scaled = noise * (target_noise_rms / rms(noise))
    return clean + noise_scaled


results = []

for noise_name in NOISE_TYPES:
    noise = np.load(f"noise_{noise_name}.npy").astype(np.float64)
    for snr in SNRS_DB:
        mix = mix_at_snr(clean, noise, snr)
        mix = np.clip(mix, -0.99, 0.99)

        for method_name, fn in METHODS.items():
            try:
                out = fn(mix, FS)
                out = out[:len(clean)] if len(out) >= len(clean) else np.pad(out, (0, len(clean)-len(out)))

                sdr = si_sdr(out, clean)
                try:
                    intel = stoi(clean, out, FS, extended=False)
                except Exception:
                    intel = float("nan")

                results.append(dict(noise=noise_name, snr=snr, method=method_name,
                                     si_sdr=sdr, stoi=intel))
                print(f"[{noise_name:10s} {snr:3d}dB] {method_name:10s}  SI-SDR={sdr:6.2f}dB  STOI={intel:.3f}")
            except Exception as e:
                print(f"[{noise_name:10s} {snr:3d}dB] {method_name:10s}  FAILED: {e}")
                results.append(dict(noise=noise_name, snr=snr, method=method_name,
                                     si_sdr=float("nan"), stoi=float("nan")))

import json
with open("grid_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nwrote grid_results.json")
