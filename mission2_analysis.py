"""
mission2_analysis.py -- Mission 2: aliasing spectra, SQNR table, peak amplitudes, storage sizes.
Run from the folder that holds team_audio.py, speech_pool.npz and mission2_quant.py:

    python mission2_analysis.py --team 17

Writes: m2_spectra.png, m2_sqnr.csv, m2_peaks.csv  (and prints every table).
"""
import argparse
import csv

import numpy as np

import team_audio as ta
from team_audio import CLASSES, CLIPS_PER_CLASS, clip_list, get_clip
from mission2_quant import BITS, clipped_fraction, roundtrip, sqnr_db


def spectrum_db(x, fs):
    """Amplitude spectrum in dB relative to a full-scale sine (Hann window)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    amp = np.abs(X) / (w.sum() / 2)
    return np.fft.rfftfreq(len(x), 1 / fs), 20 * np.log10(np.maximum(amp, 1e-12))


def peak_above(f, db, fmin=200.0):
    """Frequency and level of the strongest bin above fmin (skips the 50/100 Hz mains hum)."""
    m = f >= fmin
    i = np.argmax(db[m])
    return float(f[m][i]), float(db[m][i])


def alias(f, fs):
    """Where a tone at f shows up when sampled at fs: distance to the nearest multiple of fs."""
    return abs(f - fs * round(f / fs))


def part_spectra(team, outdir):
    room = ta._team(team)
    whine = room["whine"]
    sil = [i for i, lab in clip_list(team) if lab == "_silence"][0]
    cases = [("48 kHz (no decimation)", 48000, False),
             ("8 kHz, NO filter", 8000, False),
             ("8 kHz, antialias=True", 8000, True),
             ("16 kHz, antialias=True", 16000, True)]
    print(f"\n== spectra of silence clip {sil}: whine {whine:.2f} Hz, hum {room['hum']:.0f} Hz ==")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(cases), 1, figsize=(8, 9), sharey=True)
    res = {}
    for ax, (name, fs, aa) in zip(axes, cases):
        x = get_clip(team, sil, fs, antialias=aa)
        f, db = spectrum_db(x, fs)
        pf, pdb = peak_above(f, db)
        res[name] = (pf, pdb)
        ax.plot(f, db, lw=0.8)
        ax.set_title(f"{name}: strongest peak above 200 Hz at {pf:,.1f} Hz ({pdb:.1f} dB)", fontsize=9)
        ax.set_ylabel("dB re full scale"); ax.grid(alpha=.3)
        ax.axvline(whine if whine < fs / 2 else alias(whine, fs), color="r", ls="--", lw=0.8)
    axes[-1].set_xlabel("Hz")
    fig.tight_layout(); fig.savefig(f"{outdir}m2_spectra.png", dpi=150)
    for name, fs, aa in cases:
        pf, pdb = res[name]
        if aa and whine > 0.45 * fs and whine >= fs / 2:
            pred = "whine removed (peak above 200 Hz is just noise)"
        else:
            pred = f"{whine if whine < fs / 2 else alias(whine, fs):.2f} Hz"
        print(f"  {name:26s} peak {pf:9.2f} Hz  {pdb:7.2f} dB   predicted {pred}")
    unf, fil = res["8 kHz, NO filter"][1], res["8 kHz, antialias=True"][1]
    # level of the 999 Hz bin in each 8 kHz spectrum
    a = alias(whine, 8000)
    levels = []
    for aa in (False, True):
        f, db = spectrum_db(get_clip(team, sil, 8000, antialias=aa), 8000)
        levels.append(db[np.argmin(abs(f - a))])
    print(f"  alias bin at {a:.2f} Hz: {levels[0]:.1f} dB unfiltered vs {levels[1]:.1f} dB filtered "
          f"=> filter removes {levels[0] - levels[1]:.1f} dB")


def part_sqnr(team, outdir):
    clips = clip_list(team)
    first = {lab: next(i for i, l in clips if l == lab) for lab in CLASSES}
    picks = [("word 'on'", first["on"]), ("word 'stop'", first["stop"]), ("silence", first["_silence"])]
    configs = [(16000, "i16", 1.0), (16000, "i8", 1.0), (16000, "i8", 0.5), (16000, "i8", 0.25),
               (16000, "i8", 0.125), (8000, "i8", 1.0), (8000, "i16", 1.0)]
    rows = []
    print("\n== SQNR (reference = the float clip, antialias on) ==")
    print(f"  {'fs':>6} {'fmt':>4} {'S':>6} | " + " | ".join(f"{n:>22s}" for n, _ in picks))
    for fs, fmt, S in configs:
        cells = []
        for name, cid in picks:
            x = get_clip(team, cid, fs, antialias=True).astype(np.float64)
            xh = roundtrip(x, fmt, S)
            q = sqnr_db(x, xh); cf = clipped_fraction(x, BITS[fmt], S)
            rows.append(dict(fs=fs, fmt=fmt, S=S, clip=name, clip_id=cid, sqnr_db=round(q, 2),
                             clipped_pct=round(100 * cf, 3), peak=round(float(np.abs(x).max()), 4),
                             rms=round(float(np.sqrt(np.mean(x ** 2))), 5)))
            cells.append(f"{q:7.2f} dB clip {100 * cf:5.2f}%")
        print(f"  {fs:>6} {fmt:>4} {S:>6} | " + " | ".join(f"{c:>22s}" for c in cells))
    with open(f"{outdir}m2_sqnr.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def part_peaks(team, outdir):
    print("\n== peak |x| over all 144 clips (16 kHz, antialias on) -- how small can S go? ==")
    clips = clip_list(team)
    peak = {i: float(np.abs(get_clip(team, i, 16000, antialias=True)).max()) for i, _ in clips}
    rows = []
    for lab in CLASSES:
        p = [peak[i] for i, l in clips if l == lab]
        rows.append(dict(cls=lab, min_peak=round(min(p), 4), median_peak=round(float(np.median(p)), 4),
                         max_peak=round(max(p), 4)))
        print(f"  {lab:9s} min {min(p):.3f}  median {np.median(p):.3f}  max {max(p):.3f}")
    allp = np.array(list(peak.values()))
    print(f"  overall max peak {allp.max():.3f}")
    for S in (1.0, 0.75, 0.5, 0.25, 0.125):
        n = int((allp > S).sum())
        print(f"  S={S:<6}: {n:3d} of {len(allp)} clips would clip")
    with open(f"{outdir}m2_peaks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def part_sizes():
    print("\n== bytes for 144 clips x 1 s ==")
    flash_default, sram_max = 1441792, 204788
    for fs in (16000, 8000):
        for fmt, b in (("f32", 4), ("i16", 2), ("i8", 1)):
            n = 144 * fs * b
            print(f"  {fs//1000:>2} kHz {fmt}: {n:>9,} B  | fits default flash ({flash_default:,})? "
                  f"{'yes' if n <= flash_default else 'no'} | fits SRAM block ({sram_max:,})? "
                  f"{'yes' if n <= sram_max else 'no'} | 8 MB PSRAM? {'yes' if n <= 8 * 2**20 else 'no'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    out = a.outdir
    part_spectra(a.team, out)
    part_sqnr(a.team, out)
    part_peaks(a.team, out)
    part_sizes()
    print("\nwrote m2_spectra.png, m2_sqnr.csv, m2_peaks.csv")


if __name__ == "__main__":
    main()