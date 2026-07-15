# Adaptive Audio Denoising: Fast Iterative Filtering vs. a Pretrained Neural Model

A speaker-over-waterfall recording was the starting point. The question that
mattered more than any single result: when is an adaptive, physics-derived
signal decomposition actually the right tool for audio denoising, and when
does it fail -- and how do you find out, with numbers, rather than by ear on
one clip?

This repo contains the code behind the [interactive demo](#) on my portfolio
site: a Fast Iterative Filtering (FIF) pipeline, a lightweight pretrained
neural denoiser (RNNoise), a classical DSP baseline (decision-directed
Wiener filtering), and the validation grid that was used to decide which one
actually belongs in a general-purpose tool.

## TL;DR

| Method | Mean SI-SDR (dB) across 5 noise types x 3 SNRs |
|---|---|
| **RNNoise** (pretrained, small GRU) | **+10.63** |
| Wiener, decision-directed (classical) | +9.22 |
| No processing at all | +6.61 |
| **FIF, hard IMF cutoff** | **-4.88** |

FIF loses to *doing nothing* on average -- but that average hides the actual
finding:

| Noise type | No processing | FIF | Wiener (DD) | RNNoise |
|---|---|---|---|---|
| Impulsive / transient (clicks) | 10.95 | **13.68** | 10.57 | 13.04 |
| White noise | 4.98 | 6.45 | **14.44** | 12.45 |
| Babble (overlapping speech) | 5.01 | 3.10 | 5.18 | **5.10** |
| Pink noise | 6.70 | **-33.71** | 7.64 | **11.58** |
| Continuous / waterfall-like | 5.40 | **-13.94** | 8.29 | **10.97** |

FIF's hard-cutoff approach is genuinely the best method here for **impulsive
noise** -- its structure-preserving decomposition suits brief, sharp
interference better than anything else tested. On continuous broadband
noise it's not just worse, it's actively harmful, in one case scoring 40+ dB
below simply leaving the recording alone. That failure was root-caused (see
[Findings](#findings-worth-knowing-before-reusing-this) below), not just
observed.

## Repo structure

```
src/
  fif_denoise.py               FIF pipeline: adaptive elbow-based IMF cutoff
  methods.py                   All four methods under one interface (noisy /
                                fif / wiener_dd / rnnoise), used by the grid
  audio_denoising_backend.py   Production-facing wrapper: RNNoise as default,
                                FIF gated behind a validated safety guard

validation/
  build_signals.py             Synthesizes clean speech (espeak-ng) + 5 noise
                                types (white, pink, waterfall-like, transient,
                                babble) at 48kHz
  run_grid.py                  Runs all 4 methods x 5 noise types x 3 SNRs,
                                scores with SI-SDR and STOI
  results/grid_results.json    Raw output of the above

examples/
  waterfall_original.mp3       Real recording: speech over waterfall noise
  waterfall_fif.mp3            ...cleaned with FIF (mediocre -- see Findings)
  waterfall_rnnoise.mp3        ...cleaned with RNNoise (the better result)
  transient_original.mp3       Synthetic: speech + click/tap noise, 5dB SNR
  transient_fif.mp3            ...cleaned with FIF (the case FIF wins)
  transient_rnnoise.mp3        ...cleaned with RNNoise, for comparison
```

## Method summary

- **FIF** (`src/fif_denoise.py`) decomposes a signal into Intrinsic Mode
  Functions (IMFs), ordered by frequency content, using [`fifpy`](https://github.com/EmanuelePapini/FIF)
  -- a Python implementation of Iterative Filtering from the same research
  group (Cicone et al., University of L'Aquila) whose numerical methods
  underpin this decomposition. A per-IMF energy curve is computed and an
  elbow-detection heuristic picks a cutoff; IMFs below the cutoff are
  discarded as noise, the rest are summed back into the cleaned signal.
- **RNNoise** (`src/methods.py::method_rnnoise`) is a small pretrained GRU
  model ([Valin, 2018](https://github.com/xiph/rnnoise)), run via its
  compiled C demo binary. Not trained or fine-tuned here -- used as-is, as
  the generalization baseline.
- **Wiener (decision-directed)** (`src/methods.py::method_wiener_decision_directed`)
  is classical spectral subtraction with Ephraim-Malah-style a priori SNR
  smoothing, included as the "well-tuned classical DSP" comparison point,
  not a hand-picked strawman.
- **No processing** is included in the grid deliberately, because a
  denoiser that can score below it (see: FIF on pink/waterfall noise below)
  is not simply "not the best" -- it's actively net-negative.

## Findings worth knowing before reusing this

1. **FIF's elbow-detection cutoff has a diagnosed failure mode.** It relies
   on the per-IMF energy curve decaying roughly monotonically. On some
   noise types (pink, in particular) the curve is flatter and the trend
   component spikes, which fools the elbow heuristic into keeping only a
   handful of IMFs -- discarding almost all of the actual speech content
   along with the noise. Confirmed directly: every catastrophic failure in
   the grid kept <=12.5% of extracted IMFs; every healthy result kept
   >=77%. `audio_denoising_backend.py`'s `is_fif_result_trustworthy()`
   guards against exactly this, calibrated against these grid numbers, not
   tuned on the demo's own examples.
2. **A metric that "sounds strict" isn't necessarily discriminative.**
   An earlier version of the safety guard used discarded-energy-fraction
   as the primary gate; it turned out not to separate catastrophic
   failures from healthy results at all (the real waterfall recording and
   the pathological pink-noise case had similar discarded-energy
   fractions despite wildly different outcomes). Kept-IMF-*count* fraction
   turned out to be the actual signal. Worth remembering if you extend
   this: validate a guard's discriminative power against known failure
   cases before trusting it, not just its intuitive plausibility.
3. **Plain spectral subtraction produces musical noise.** An earlier
   iteration used flat-ratio spectral subtraction (no temporal smoothing);
   it measurably suppressed noise but sounded worse by ear than the
   simpler FIF baseline, because of the classic "musical noise" artifact.
   The decision-directed a priori SNR smoothing in `method_wiener_decision_directed`
   is the fix, and it's the reason that method is included as the
   classical baseline instead of the simpler version.
4. **No single method is a general answer.** That's the actual point of
   this repo -- see the interactive demo for how this translates into a
   two-arm design (RNNoise by default, FIF offered as an explicit,
   labelled choice for impulsive noise) rather than picking one winner.

## Reproducing the validation grid

```bash
pip install -r requirements.txt

# RNNoise is a C library, not a pip package -- build it once:
git clone --depth 1 https://github.com/xiph/rnnoise.git
cd rnnoise && ./autogen.sh && ./configure && make && cd ..

cd validation
python build_signals.py   # synthesizes clean speech + 5 noise types
python run_grid.py        # runs all methods, writes results/grid_results.json
```

`build_signals.py` uses `espeak-ng` for the clean-speech reference (real
synthesized speech, not a stand-in signal) -- install it via your package
manager (`apt install espeak-ng` / `brew install espeak-ng`) before running.

## Requirements

See `requirements.txt`. Notably: `iterativefiltering` (the `fifpy` package)
requires Python <3.13 as of this writing -- see `.python-version`.

## License

MIT. Attribution appreciated if you reuse the FIF pipeline or the
validation-grid methodology.
