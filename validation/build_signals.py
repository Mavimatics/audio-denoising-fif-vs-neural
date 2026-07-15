"""
Build a clean speech reference + 4 distinct noise types, all at 48kHz mono,
for the noise-type/SNR validation grid.
"""
import numpy as np
import librosa
import soundfile as sf

FS = 48000
RNG = np.random.default_rng(42)

# ---- 1. Clean speech reference (concatenate espeak sentences, resample to 48k) ----
clips = []
for i in range(4):
    y, sr = librosa.load(f"sent_{i}.wav", sr=FS, mono=True)
    pad = np.zeros(int(0.3 * FS))  # short pause between sentences
    clips.append(y)
    clips.append(pad)
clean = np.concatenate(clips).astype(np.float64)
sf.write("clean_speech.wav", clean, FS)
N = len(clean)
print(f"clean speech: {N/FS:.2f}s at {FS}Hz")


def rms(x):
    return np.sqrt(np.mean(x**2) + 1e-12)


# ---- 2. Noise types, all generated at length N ----

# (a) White noise -- flat spectrum, the textbook "easy" case
white = RNG.standard_normal(N)

# (b) Pink noise -- 1/f spectrum, closer to many real ambient noises
def pink_noise(n):
    # Voss-McCartney-ish via FFT filtering
    X = np.fft.rfft(RNG.standard_normal(n))
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]  # avoid div by zero
    X = X / np.sqrt(freqs)
    return np.fft.irfft(X, n)

pink = pink_noise(N)

# (c) Waterfall-like -- broadband noise with slow amplitude modulation
# (keeps a link to the original project's actual noise character)
t = np.arange(N) / FS
am = 0.7 + 0.3 * np.sin(2 * np.pi * 0.15 * t) + 0.15 * RNG.standard_normal(N)
am = np.clip(am, 0.3, None)
waterfall = pink_noise(N) * am

# (d) Transient/impulsive -- sparse clicks + short bursts (door taps, keyboard clicks)
transient = np.zeros(N)
n_clicks = int(N / FS * 4)  # ~4 clicks/sec
click_positions = RNG.integers(0, N - 200, n_clicks)
for p in click_positions:
    width = RNG.integers(20, 150)
    envelope = np.exp(-np.linspace(0, 8, width))
    transient[p:p + width] += RNG.standard_normal(width) * envelope

# (e) Babble -- overlapping *other* speech (the hardest classical case)
babble_voices = []
other_sentences = [
    "I have no idea what time the meeting starts tomorrow morning",
    "Can somebody please pass me the salt and pepper",
    "The train was delayed again because of the weather",
]
import subprocess, os
for i, s in enumerate(other_sentences):
    fn = f"babble_src_{i}.wav"
    if not os.path.exists(fn):
        subprocess.run(["espeak-ng", "-v", f"en+f{i%4}", "-s", str(140 + i * 15), s, "-w", fn], check=True)
    y, _ = librosa.load(fn, sr=FS, mono=True)
    babble_voices.append(y)

babble = np.zeros(N)
for v in babble_voices:
    reps = int(np.ceil(N / len(v))) + 1
    tiled = np.tile(v, reps)[:N]
    shift = RNG.integers(0, N)
    tiled = np.roll(tiled, shift)
    babble += tiled
babble = babble / len(babble_voices)

noise_types = {
    "white": white,
    "pink": pink,
    "waterfall": waterfall,
    "transient": transient,
    "babble": babble,
}

for name, n in noise_types.items():
    n = n / rms(n)  # normalize to unit RMS; scaling to target SNR happens at mix time
    np.save(f"noise_{name}.npy", n.astype(np.float32))
    print(f"noise '{name}': rms(after norm)={rms(n):.3f}")

np.save("clean_speech.npy", clean.astype(np.float32))
print("done")
