"""
mission3_features.py -- Mission 3, task 1: the NumPy feature pipeline (the reference the board must match)

Recipe (handout section 5):
  frame k = samples k*hop .. k*hop+win-1, whole frames only
  x Hann (np.hanning, symmetric)  ->  zero-pad to nfft  ->  P[k] = |X[k]|^2 / nfft, k = 0..nfft/2
  `mels` triangles, edges evenly spaced on mel = 2595*log10(1 + f/700) from 20 Hz to fs/2
  10*log10(max(band, 1e-10))
  optional orthonormal DCT-II of the log-mel vector, first `mfcc` values kept

    python mission3_features.py              # self-check only (no audio pool needed)
    python mission3_features.py --team 17    # also writes m3_logmel_classes.png (needs speech_pool.npz)
"""
import argparse

import numpy as np


def hz2mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel2hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(fs, nfft, mels, fmin=20.0):
    """(mels, nfft//2+1) triangle weights; same edge rule as features.h (rising side f in (lo, ce], falling side (ce, hi))."""
    nb = nfft // 2 + 1
    edges = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fs / 2.0), mels + 2))
    f = np.arange(nb) * fs / nfft
    W = np.zeros((mels, nb))
    for m in range(mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (f > lo) & (f <= ce)
        down = (f > ce) & (f < hi)
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, down] = (hi - f[down]) / (hi - ce)
    return W


def dct_matrix(n_in, n_out):
    """Orthonormal DCT-II rows: D[q, m] = sqrt(1/M or 2/M) * cos(pi*q*(2m+1)/(2M))."""
    q = np.arange(n_out)[:, None]
    m = np.arange(n_in)[None, :]
    D = np.cos(np.pi * q * (2 * m + 1) / (2.0 * n_in))
    D *= np.sqrt(2.0 / n_in)
    D[0] *= np.sqrt(0.5)
    return D


def n_frames(n, win, hop):
    return 0 if n < win else 1 + (n - win) // hop


def features(x, fs, win=480, hop=320, nfft=512, mels=40, mfcc=0):
    """(frames, mfcc or mels) float64 array. x: 1-D samples (already de-quantised, e.g. mission2_quant.roundtrip)."""
    if nfft & (nfft - 1) or win > nfft or mfcc > mels:
        raise ValueError("nfft must be a power of two, win <= nfft, mfcc <= mels")
    x = np.asarray(x, dtype=np.float64)
    nf = n_frames(len(x), win, hop)
    if nf == 0:
        return np.zeros((0, mfcc or mels))
    idx = np.arange(win)[None, :] + hop * np.arange(nf)[:, None]
    frames = x[idx] * np.hanning(win)[None, :]
    X = np.fft.rfft(frames, n=nfft, axis=1)            # zero-pads each frame to nfft
    P = (X.real ** 2 + X.imag ** 2) / nfft
    band = P @ mel_filterbank(fs, nfft, mels).T
    logmel = 10.0 * np.log10(np.maximum(band, 1e-10))
    if not mfcc:
        return logmel
    return logmel @ dct_matrix(mels, mfcc).T


# ---------------------------------------------------------------- self-check
def _selfcheck():
    fs, win, hop, nfft, mels = 16000, 480, 320, 512, 40
    t = np.arange(fs) / fs

    # 1. digital silence -> every band at the 1e-10 floor = -100 dB
    z = features(np.zeros(fs), fs, win, hop, nfft, mels)
    assert z.shape == (n_frames(fs, win, hop), mels) and np.allclose(z, -100.0)

    # 2. a pure tone lands in the band whose triangle covers it, and nowhere far away
    W = mel_filterbank(fs, nfft, mels)
    f0 = 1000.0
    L = features(0.5 * np.sin(2 * np.pi * f0 * t), fs, win, hop, nfft, mels)[10]
    k0 = int(round(f0 * nfft / fs))
    covering = np.flatnonzero(W[:, k0] > 0)
    assert np.argmax(L) in covering, (np.argmax(L), covering)
    assert L.max() - np.median(L) > 40
    print(f"1 kHz tone -> strongest band {np.argmax(L)} (bands covering {f0:.0f} Hz: {list(covering)}), "
          f"{L.max():.1f} dB vs median {np.median(L):.1f} dB")

    # 3. power scaling by hand: one frame of a full-scale DC signal
    w = np.hanning(win)
    P0 = (w.sum()) ** 2 / nfft                            # |X[0]|^2 / nfft for x = 1
    got = features(np.ones(win), fs, win, hop, nfft, 1)[0, 0]
    band0 = (np.abs(np.fft.rfft(w, nfft)) ** 2 / nfft) @ mel_filterbank(fs, nfft, 1)[0]
    assert abs(got - 10 * np.log10(band0)) < 1e-9 and P0 > 0

    # 4. frame count, MFCC shape, orthonormal DCT
    assert features(np.zeros(160000), fs, win, hop, nfft, mels).shape[0] == 499
    assert features(np.zeros(100), fs, win, hop, nfft, mels).shape == (0, mels)
    D = dct_matrix(40, 40)
    assert np.allclose(D @ D.T, np.eye(40), atol=1e-12)
    M = features(np.random.default_rng(0).standard_normal(fs) * 0.1, fs, win, hop, nfft, mels, 13)
    assert M.shape == (49, 13) or M.shape[1] == 13
    print(f"frame count 499 for 10 s OK; MFCC shape {M.shape}; DCT orthonormal; silence = -100 dB; self-check passed")


# ---------------------------------------------------------------- the six-class plot
def plot_classes(team, out="m3_logmel_classes.png", fs=16000, win=480, hop=320, nfft=512, mels=40):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mission2_quant import roundtrip
    from team_audio import CLASSES, clip_list, get_clip

    first = {lab: next(i for i, l in clip_list(team) if l == lab) for lab in CLASSES}
    feats = {}
    for lab in CLASSES:
        x = roundtrip(get_clip(team, first[lab], fs, antialias=True), "i16", 1.0)
        feats[lab] = features(x, fs, win, hop, nfft, mels)
    vmin = float(np.floor(min(v.min() for v in feats.values()) / 10.0) * 10.0)   # the data's own floor, not the -100 dB clamp
    vmax = max(v.max() for v in feats.values())
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, constrained_layout=True)
    ext = [0, 1.0, 0.5, mels + 0.5]
    for ax, lab in zip(axes.ravel(), CLASSES):
        im = ax.imshow(feats[lab].T, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax, extent=ext)
        ax.set_title(f"{lab} (clip {first[lab]})", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mel band")
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label("log-mel energy (dB, floor -100)")
    fig.suptitle(f"Team {team}: log-mel features, {fs//1000} kHz, win {win}, hop {hop}, {mels} mels (shared scale)")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}; dB range {vmin:.0f} .. {vmax:.0f}")
    for lab in CLASSES:
        top = feats[lab][:, -8:].mean()
        print(f"  {lab:9s} mean of the top 8 bands {top:6.1f} dB (the 7 kHz whine sits there), overall mean {feats[lab].mean():6.1f} dB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, default=0)
    a = ap.parse_args()
    _selfcheck()
    if a.team:
        plot_classes(a.team)