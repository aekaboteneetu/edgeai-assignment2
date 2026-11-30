"""
mission5_run.py -- Mission 5: laptop vs board domain shift, heat maps, and nearest-centroid classifier.

Usage:
    python mission5_run.py --port COM8
    python mission5_run.py --port COM5 --set-baud 2000000
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from board_link import Board
from mission2_quant import quantise_pack, roundtrip
from mission3_features import features
from team_audio import CLASSES, clip_list, get_clip


def connect(a):
    b = Board(a.port, a.baud)
    if a.set_baud:
        b.set_baud(a.set_baud)
    return b


def disconnect(b, a):
    if a.set_baud:
        try:
            b.set_baud(a.baud)
        except Exception:
            print("!! could not restore baud; press RST on the board")
    b.close()


def pure_mask_for(first_sample, fs, win, n_clips):
    start_clip = first_sample // fs
    end_clip = (first_sample + win - 1) // fs
    return (start_clip == end_clip) & (start_clip < n_clips)


def laptop_pure_features(team, clips, fs, win, hop, nfft, mels, antialias=True, quant_fmt=None, scale=1.0):
    feats, cids, firsts = [], [], []
    for cid, _ in clips:
        x = get_clip(team, cid, fs=fs, antialias=antialias).astype(np.float64)
        if quant_fmt is not None:
            x = roundtrip(x, quant_fmt, scale)
        f = features(x, fs=fs, win=win, hop=hop, nfft=nfft, mels=mels, mfcc=0)
        feats.append(f)
        cids.append(np.full(len(f), cid, dtype=np.int32))
        firsts.append(cid * fs + np.arange(len(f), dtype=np.int64) * hop)
    return np.vstack(feats), np.concatenate(cids), np.concatenate(firsts)


def stream_board_pure(b, team, clips, fs, fmt, scale, win, hop, nfft, mels, antialias=True, speed=4.0, spp=320):
    audio = np.concatenate([get_clip(team, cid, fs=fs, antialias=antialias) for cid, _ in clips])
    payload = quantise_pack(audio, fmt, scale)
    r = b.stream(
        payload, fs=fs, fmt=fmt, scale=scale,
        win=win, hop=hop, nfft=nfft, mels=mels, mfcc=0,
        feat=True, store="none", speed=speed, samples_per_packet=spp
    )
    bd = r["board"] or {}
    if bd.get("seq_gaps", 1) != 0 or bd.get("bad_crc", 1) != 0 or r["lost_features"] != 0:
        raise RuntimeError(f"Loss occurred during stream ({fs} Hz {fmt} S={scale}): {bd}")
    mask = pure_mask_for(r["first_sample"], fs, win, len(clips))
    return (
        r["features"][mask].astype(np.float64),
        (r["first_sample"][mask] // fs).astype(np.int32),
        r["first_sample"][mask].astype(np.int64),
    )


def clip_vectors(feats, cids, n_clips):
    n_bands = feats.shape[1]
    vecs = np.zeros((n_clips, 2 * n_bands), dtype=np.float64)
    for cid in range(n_clips):
        sub = feats[cids == cid]
        vecs[cid, :n_bands] = sub.mean(axis=0)
        vecs[cid, n_bands:] = sub.std(axis=0)
    return vecs


def nearest_centroid_eval(train_X, train_y, test_X, test_y):
    mu = train_X.mean(axis=0, keepdims=True)
    sd = np.maximum(train_X.std(axis=0, keepdims=True), 1e-8)
    Xtr = (train_X - mu) / sd
    Xte = (test_X - mu) / sd
    centroids = np.array([Xtr[train_y == c].mean(axis=0) for c in range(len(CLASSES))])
    dists = np.linalg.norm(Xte[:, None, :] - centroids[None, :, :], axis=2)
    preds = np.argmin(dists, axis=1)
    return float(np.mean(preds == test_y))


def save_heatmap(diff_matrix, labels, title, out_path):
    n_clips = len(CLASSES) * 24
    clip_band = np.zeros((n_clips, diff_matrix.shape[1]), dtype=np.float64)
    per_clip = diff_matrix.shape[0] // n_clips
    for cid in range(n_clips):
        clip_band[cid] = diff_matrix[cid * per_clip : (cid + 1) * per_clip].mean(axis=0)

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    im = ax.imshow(clip_band, aspect="auto", origin="lower", cmap="magma")
    for k in range(1, len(CLASSES)):
        ax.axhline(k * 24 - 0.5, color="cyan", lw=0.8, ls="--")
    ax.set_yticks([k * 24 + 11.5 for k in range(len(CLASSES))])
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("mel band (0 .. 39)")
    ax.set_ylabel("clip (grouped by class)")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("mean |board - laptop| (dB)")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--set-baud", type=int, default=0)
    ap.add_argument("--team", type=int, default=17)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--dataset", default="team_17_dataset.npz")
    a = ap.parse_args()

    clips = clip_list(a.team)
    n_clips = len(clips)
    clip_y = np.array([cid // 24 for cid, _ in clips], dtype=np.int32)
    train_mask = np.array([(cid % 24) < 16 for cid, _ in clips])
    test_mask = ~train_mask

    # 1. Baseline 16 kHz i16 S=1.0 (reuse Mission 4 dataset if available)
    if os.path.exists(a.dataset):
        ds = np.load(a.dataset)
        bd_16_i16 = ds["features"].astype(np.float64)
        cids_16 = ds["clip_id"].astype(np.int32)
        print(f"Loaded {a.dataset}: {bd_16_i16.shape}")
    else:
        b = connect(a)
        try:
            bd_16_i16, cids_16, _ = stream_board_pure(
                b, a.team, clips, 16000, "i16", 1.0, 480, 320, 512, 40, antialias=True, speed=a.speed
            )
        finally:
            disconnect(b, a)

    lap_16_f32, _, _ = laptop_pure_features(a.team, clips, 16000, 480, 320, 512, 40, antialias=True)
    lap_16_q16, _, _ = laptop_pure_features(a.team, clips, 16000, 480, 320, 512, 40, antialias=True, quant_fmt="i16", scale=1.0)

    diff_base = np.abs(bd_16_i16 - lap_16_f32)
    diff_math = np.abs(bd_16_i16 - lap_16_q16)
    diff_quant = np.abs(lap_16_q16 - lap_16_f32)

    print("\n=== 1. BASELINE DOMAIN SHIFT (16 kHz, i16, S=1.0, antialias=True) ===")
    print(f"  Board vs Laptop float32 : mean={diff_base.mean():.4f} dB, max={diff_base.max():.4f} dB")
    print(f"  Quantisation only       : mean={diff_quant.mean():.4f} dB, max={diff_quant.max():.4f} dB")
    print(f"  Board math vs Quantised : mean={diff_math.mean():.4e} dB, max={diff_math.max():.4e} dB")

    print("\n  Per-class |Board - Laptop float32| (dB):")
    for idx, cls in enumerate(CLASSES):
        m = diff_base[cids_16 // 24 == idx]
        print(f"    {cls:10s}: mean={m.mean():.4f} dB, max={m.max():.4f} dB")

    band_mean = diff_base.mean(axis=0)
    band_max = diff_base.max(axis=0)
    with open("m5_band_diff_baseline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["band", "mean_db", "max_db"])
        for band_i in range(40):
            w.writerow([band_i, f"{band_mean[band_i]:.6f}", f"{band_max[band_i]:.6f}"])
    print("  Saved per-band table to m5_band_diff_baseline.csv")
    save_heatmap(diff_base, CLASSES, "16 kHz i16 S=1.0 (filtered): |Board - Laptop float32| (dB)", "m5_heatmap_16k_i16_S1.png")

    # 2. Stream extra comparison settings on the board
    extra_specs = [
        ("16k_i8_S1.0", 16000, "i8", 1.0, 480, 320, 512, 40, True, "m5_heatmap_16k_i8_S1.png"),
        ("16k_i8_S0.25", 16000, "i8", 0.25, 480, 320, 512, 40, True, "m5_heatmap_16k_i8_S025.png"),
        ("8k_i16_unfiltered", 8000, "i16", 1.0, 240, 160, 256, 40, False, "m5_heatmap_8k_i16_unfiltered.png"),
    ]

    lap_8_f32_clean, cids_8, _ = laptop_pure_features(a.team, clips, 8000, 240, 160, 256, 40, antialias=True)

    results = [
        ("16k_i16_S1.0_filtered", lap_16_f32, bd_16_i16, cids_16, diff_base),
    ]

    b = connect(a)
    try:
        for tag, fs, fmt, sc, win, hop, nfft, mels, aa, png in extra_specs:
            print(f"\nStreaming {tag} ...")
            bd_f, cids_f, _ = stream_board_pure(
                b, a.team, clips, fs, fmt, sc, win, hop, nfft, mels, antialias=aa, speed=a.speed, spp=320 if fs == 16000 else 160
            )
            lap_ref = lap_16_f32 if fs == 16000 else lap_8_f32_clean
            diff = np.abs(bd_f - lap_ref)
            save_heatmap(diff, CLASSES, f"{tag}: |Board - Laptop clean float32| (dB)", png)
            results.append((tag, lap_ref, bd_f, cids_f, diff))
    finally:
        disconnect(b, a)

    # 3. Nearest-Centroid Classifier & Summary Table
    print("\n=== 2. SUMMARY & NEAREST-CENTROID ACCURACY (2/3 train, 1/3 test) ===")
    summary_rows = []
    for tag, lap_f, bd_f, cids_f, diff in results:
        V_lap = clip_vectors(lap_f, cids_f, n_clips)
        V_bd = clip_vectors(bd_f, cids_f, n_clips)
        acc_lap = nearest_centroid_eval(V_lap[train_mask], clip_y[train_mask], V_lap[test_mask], clip_y[test_mask])
        acc_bd = nearest_centroid_eval(V_lap[train_mask], clip_y[train_mask], V_bd[test_mask], clip_y[test_mask])
        row = dict(
            setting=tag,
            mean_diff_db=round(float(diff.mean()), 4),
            max_diff_db=round(float(diff.max()), 4),
            laptop_test_acc=round(100.0 * acc_lap, 2),
            board_test_acc=round(100.0 * acc_bd, 2),
            acc_drop_pct=round(100.0 * (acc_lap - acc_bd), 2),
        )
        summary_rows.append(row)
        print(f"  {tag:22s} | mean={row['mean_diff_db']:7.4f} dB | max={row['max_diff_db']:7.4f} dB | "
              f"lap_acc={row['laptop_test_acc']:5.1f}% | bd_acc={row['board_test_acc']:5.1f}% "
              f"(drop={row['acc_drop_pct']:+5.1f}%)")

    with open("m5_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print("\nSaved m5_summary.csv and 4 heatmap PNGs.")


if __name__ == "__main__":
    main()
