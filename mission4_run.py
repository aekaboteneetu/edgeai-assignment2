"""
mission4_run.py -- Mission 4: loss accounting, skip verification, speed limits, and dataset creation.

Usage:
    python mission4_run.py --port COM8
    python mission4_run.py --port COM5 --set-baud 2000000
    python mission4_run.py --port COM8 --mode ladder --speeds 1 2 4 6 8 12 16
    python mission4_run.py --port COM5 --mode ladder --set-baud 2000000 --speeds 1 2 4 6 8 12 16
"""
import argparse
import csv
import os
import time
import zlib

import numpy as np

from board_link import Board
from mission2_quant import quantise_pack
from mission3_features import n_frames
from team_audio import CLASSES, clip_list, get_clip

BYTES = {"f32": 4, "i16": 2, "i8": 1}
CSV_LOG = "m4_runs.csv"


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


def build_all_clips(team, fs, fmt, scale):
    clips = clip_list(team)
    audio = np.concatenate([get_clip(team, cid, fs, antialias=True) for cid, _ in clips])
    payload = quantise_pack(audio, fmt, scale)
    return clips, len(audio), payload


def print_predictions(n_clips, fs, fmt, win, hop, spp):
    total_samples = n_clips * fs
    total_bytes = total_samples * BYTES[fmt]
    total_packets = (total_samples + spp - 1) // spp
    total_frames = n_frames(total_samples, win, hop)
    pure_frames_per_clip = n_frames(fs, win, hop)
    pure_total = n_clips * pure_frames_per_clip
    straddling = total_frames - pure_total
    print("=== MISSION 4 PREDICTIONS ===")
    print(f"  Clips           : {n_clips} ({n_clips // len(CLASSES)} per class)")
    print(f"  Total samples   : {total_samples:,} ({total_bytes:,} bytes in {fmt})")
    print(f"  Data packets    : {total_packets:,} (at {spp} samples/packet, +1 END packet)")
    print(f"  Feature frames  : {total_frames:,} total = {pure_total:,} pure + {straddling:,} straddling")
    print(f"  Pure per class  : {pure_frames_per_clip * (n_clips // len(CLASSES)):,}\n")


def run_clean_and_save(b, a, clips, n_samples, payload):
    print("=== 1. FULL 144-CLIP STREAM (speed=1.0, store=psram) ===")
    r = b.stream(
        payload, fs=a.fs, fmt=a.fmt, scale=a.scale,
        win=a.win, hop=a.hop, nfft=a.nfft, mels=a.mels, mfcc=a.mfcc,
        feat=True, store="psram", max_bytes=len(payload),
        speed=1.0, samples_per_packet=a.spp
    )
    bd = r["board"]
    if not bd:
        raise RuntimeError("No summary received from board.")

    exp_pkts = (n_samples + a.spp - 1) // a.spp
    print(f"  packets_sent      : {r['packets_sent']} (expected {exp_pkts})")
    print(f"  board frames_ok   : {bd['frames_ok']} (includes 1 END frame -> {bd['frames_ok'] - 1} data)")
    print(f"  seq_gaps / bad_crc: {bd['seq_gaps']} / {bd['bad_crc']} (bad_crc_back={r['bad_crc_back']})")
    print(f"  uart_errors       : {bd['uart_errors']} | store_full={bd['store_full']}")
    print(f"  samples           : {bd['samples']:,} (expected {n_samples:,})")
    print(f"  features          : {len(r['features']):,} received / {r['expected_features']:,} expected "
          f"(lost={r['lost_features']})")
    print(f"  compute_us        : avg={bd['avg_us']} us, max={bd['max_us']} us")

    clean = (
        bd["seq_gaps"] == 0 and bd["bad_crc"] == 0 and bd["bad_len"] == 0 and bd["dup"] == 0
        and bd["uart_errors"] == 0 and bd["store_full"] == 0
        and bd["samples"] == n_samples and r["lost_features"] == 0 and r["bad_crc_back"] == 0
    )
    if not clean:
        raise RuntimeError(f"Clean stream failed integrity checks: {bd}")

    # Label frames and drop boundary-straddling frames
    first = r["first_sample"]
    last = first + a.win - 1
    start_clip = first // a.fs
    end_clip = last // a.fs
    pure_mask = (start_clip == end_clip) & (start_clip < len(clips))

    kept_features = r["features"][pure_mask].astype(np.float32)
    kept_first = first[pure_mask].astype(np.int64)
    kept_clip_id = start_clip[pure_mask].astype(np.int32)
    id_to_label = np.array([lab for _, lab in clips])
    kept_labels = id_to_label[kept_clip_id]

    dropped = int((~pure_mask).sum())
    print(f"\n=== 2. LABELLING & DATASET EXPORT ===")
    print(f"  Total frames      : {len(first):,}")
    print(f"  Dropped straddling: {dropped:,}")
    print(f"  Kept pure frames  : {len(kept_features):,}")
    for cls in CLASSES:
        cnt = int((kept_labels == cls).sum())
        print(f"    {cls:10s}: {cnt:,} frames")

    out_npz = f"team_{a.team:02d}_dataset.npz"
    np.savez_compressed(
        out_npz,
        features=kept_features,
        label=kept_labels,
        clip_id=kept_clip_id,
        first_sample=kept_first,
        fs=np.int32(a.fs),
        win=np.int32(a.win),
        hop=np.int32(a.hop),
        nfft=np.int32(a.nfft),
        mels=np.int32(a.mels),
        mfcc=np.int32(a.mfcc),
        fmt=a.fmt,
        scale=np.float32(a.scale),
    )
    print(f"  Saved {out_npz} ({os.path.getsize(out_npz):,} bytes)")

    if a.save_flash:
        b.ser.timeout = 300
        sv = b.save()
        b.ser.timeout = 5
        crc_ok = sv.get("crc") == zlib.crc32(payload)
        print(f"  Flash SAVE        : {sv} (CRC match={crc_ok})")

    return r


def run_skip_test(b, a, payload, skip_pkts=(10, 11, 200)):
    print(f"\n=== 3. LOSS ACCOUNTING TEST: skip={skip_pkts} ===")
    r = b.stream(
        payload, fs=a.fs, fmt=a.fmt, scale=a.scale,
        win=a.win, hop=a.hop, nfft=a.nfft, mels=a.mels, mfcc=a.mfcc,
        feat=True, store="none", speed=2.0, samples_per_packet=a.spp, skip=skip_pkts
    )
    bd = r["board"]
    first = r["first_sample"]
    expected_all = np.arange(0, (len(payload) // BYTES[a.fmt]) - a.win + 1, a.hop, dtype=np.int64)
    missing_first = np.setdiff1d(expected_all, first)

    # Identify missing packets from gaps in first_sample
    missing_pkts = set()
    for s in missing_first:
        p_start = int(s // a.spp)
        p_end = int((s + a.win - 1) // a.spp)
        for p in range(p_start, p_end + 1):
            missing_pkts.add(p)

    # Verify post-gap timeline alignment (clip_id at t > 200*spp must still match true clip)
    post_idx = np.flatnonzero(first > 205 * a.spp)[0]
    fs_post = int(first[post_idx])
    aligned = (fs_post % a.hop == 0) and (fs_post // a.fs == (post_idx + len(missing_first)) * a.hop // a.fs)

    print(f"  board seq_gaps    : {bd['seq_gaps']} (expected {len(skip_pkts)})")
    print(f"  board samples     : {bd['samples']:,} (expected {len(payload) // BYTES[a.fmt]:,})")
    print(f"  frames received   : {len(first):,} / {r['expected_features']:,} (missing {len(missing_first)} frames)")
    print(f"  missing first_samp: {missing_first.tolist()}")
    print(f"  inferred packets  : {sorted(missing_pkts)}")
    print(f"  post-gap sample   : first_sample[{post_idx}] = {fs_post} (mod hop = {fs_post % a.hop}, aligned={aligned})")


def run_speed_ladder(b, a, payload, speeds):
    print(f"\n=== 4. ZERO-LOSS SPEED LADDER ({a.port}, baud={a.set_baud or a.baud}) ===")
    n_samples = len(payload) // BYTES[a.fmt]
    rows = []
    for sp in speeds:
        r = b.stream(
            payload, fs=a.fs, fmt=a.fmt, scale=a.scale,
            win=a.win, hop=a.hop, nfft=a.nfft, mels=a.mels, mfcc=a.mfcc,
            feat=True, store="none", speed=sp, samples_per_packet=a.spp
        )
        bd = r["board"] or {}
        clean = (
            bool(bd)
            and bd.get("seq_gaps", 1) == 0 and bd.get("bad_crc", 1) == 0
            and bd.get("uart_errors", 1) == 0 and bd.get("samples") == n_samples
            and r["lost_features"] == 0 and r["bad_crc_back"] == 0
        )
        row = dict(
            port=a.port, baud=a.set_baud or a.baud, speed=sp, ok="yes" if clean else "no",
            offered_Bps=round(len(payload) / r["send_seconds"]),
            samples=bd.get("samples", 0), seq_gaps=bd.get("seq_gaps", -1),
            bad_crc=bd.get("bad_crc", -1), uart_errors=bd.get("uart_errors", -1),
            frames_got=len(r["features"]), frames_exp=r["expected_features"],
            avg_us=bd.get("avg_us", -1), max_us=bd.get("max_us", -1),
        )
        rows.append(row)
        print(f"  speed={sp:<5g} | ok={row['ok']:<3} | offered={row['offered_Bps']:>8,} B/s | "
              f"gaps={row['seq_gaps']} crc={row['bad_crc']} uart_err={row['uart_errors']} | "
              f"frames={row['frames_got']}/{row['frames_exp']}")

    new_file = not os.path.exists(CSV_LOG)
    with open(CSV_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"  Logged to {CSV_LOG}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--set-baud", type=int, default=0)
    ap.add_argument("--team", type=int, default=17)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--fmt", default="i16", choices=["f32", "i16", "i8"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--win", type=int, default=480)
    ap.add_argument("--hop", type=int, default=320)
    ap.add_argument("--nfft", type=int, default=512)
    ap.add_argument("--mels", type=int, default=40)
    ap.add_argument("--mfcc", type=int, default=0)
    ap.add_argument("--spp", type=int, default=320)
    ap.add_argument("--mode", default="all", choices=["all", "dataset", "skip", "ladder"])
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0, 4.0, 6.0, 8.0, 12.0])
    ap.add_argument("--save-flash", action="store_true")
    a = ap.parse_args()

    clips, n_samples, payload = build_all_clips(a.team, a.fs, a.fmt, a.scale)
    print_predictions(len(clips), a.fs, a.fmt, a.win, a.hop, a.spp)

    b = connect(a)
    try:
        if a.mode in ("all", "dataset"):
            run_clean_and_save(b, a, clips, n_samples, payload)
        if a.mode in ("all", "skip"):
            run_skip_test(b, a, payload, skip_pkts=(10, 11, 200))
        if a.mode in ("all", "ladder"):
            run_speed_ladder(b, a, payload, a.speeds)
    finally:
        disconnect(b, a)


if __name__ == "__main__":
    main()