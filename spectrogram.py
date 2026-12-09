"""Live microphone spectrogram (1500-2500 Hz) showing the last 5 seconds.

Only whistling is shown: each frame is kept only if it contains one narrow
tone well above the rest of the band, and only the bins around that tone are
drawn. Speech, hiss and clicks are blanked.

Requires: pip install numpy sounddevice matplotlib
"""
import queue

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
from matplotlib.animation import FuncAnimation

SAMPLE_RATE = 8000      # Nyquist = 4000 Hz
WINDOW_SECONDS = 5
NFFT = 512              # FFT size -> 15.6 Hz frequency resolution
HOP = 128               # samples between columns -> 16 ms time resolution
MIN_FREQ = 1500
MAX_FREQ = 2500

TONAL_DB = 20          # peak must be this many dB above the band median
TONE_WIDTH = 3         # bins kept on each side of the peak (~47 Hz)

n_cols = WINDOW_SECONDS * SAMPLE_RATE // HOP
freqs = np.fft.rfftfreq(NFFT, 1 / SAMPLE_RATE)
band = (freqs >= MIN_FREQ) & (freqs <= MAX_FREQ)
band_freqs = freqs[band]
n_bins = band.sum()
window = np.hanning(NFFT)

audio_q = queue.Queue()
spec = np.zeros((n_bins, n_cols))
buffer = np.zeros(0, dtype=np.float32)


def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_q.put(indata[:, 0].copy())


def clean_column(frame):
    """Keep only a whistle: one narrow tone far louder than the rest of the band.

    Returns the tone's level in dB above the band's median (the background),
    with everything outside a few bins around the tone set to zero. Columns
    without a clear tone (speech, hiss, clicks) come back all zero.
    """
    frame = frame - frame.mean()                      # remove DC offset
    mag = np.abs(np.fft.rfft(frame * window))[band]
    db = 20 * np.log10(mag + 1e-10)
    rel = db - np.median(db)

    k = int(np.argmax(rel))
    out = np.zeros_like(rel)
    if rel[k] >= TONAL_DB:
        lo, hi = max(k - TONE_WIDTH, 0), k + TONE_WIDTH + 1
        out[lo:hi] = np.clip(rel[lo:hi], 0, None)
    return out


def mark_peak(col):
    """Mark the loudest frequency in the most recent column."""
    k = int(np.argmax(col))
    if col[k] <= 0:
        marker.set_data([], [])
        label.set_text("")
        return
    freq = band_freqs[k]
    # Parabolic interpolation between neighbouring bins for a finer estimate
    if 0 < k < len(col) - 1:
        a, b, c = col[k - 1], col[k], col[k + 1]
        denom = a - 2 * b + c
        if denom != 0:
            freq += 0.5 * (a - c) / denom * (band_freqs[1] - band_freqs[0])
    marker.set_data([0], [freq])
    label.set_text(f"{freq:.0f} Hz  +{col[k]:.1f} dB")
    label.set_y(freq)


def update(_):
    global buffer, spec
    while not audio_q.empty():
        buffer = np.concatenate((buffer, audio_q.get_nowait()))

    cols = []
    while len(buffer) >= NFFT:
        cols.append(clean_column(buffer[:NFFT]))
        buffer = buffer[HOP:]

    if cols:
        new = np.array(cols).T[:, -n_cols:]
        spec = np.roll(spec, -new.shape[1], axis=1)
        spec[:, -new.shape[1]:] = new
        img.set_data(spec)
        mark_peak(spec[:, -1])
    return img, marker, label


fig, ax = plt.subplots(figsize=(10, 5))
img = ax.imshow(
    spec,
    origin="lower",
    aspect="auto",
    extent=[-WINDOW_SECONDS, 0, MIN_FREQ, MAX_FREQ],
    cmap="magma",
    vmin=0,
    vmax=40,
)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title("Live Spectrogram")
fig.colorbar(img, ax=ax, label="dB above background")
(marker,) = ax.plot([], [], "c<", markersize=12, clip_on=False)
label = ax.text(-0.1, MIN_FREQ, "", color="cyan", ha="right", va="center", fontsize=11, fontweight="bold")

stream = sd.InputStream(
    samplerate=SAMPLE_RATE, channels=1, blocksize=HOP, callback=audio_callback
)

with stream:
    anim = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)
    plt.show()
