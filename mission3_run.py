"""
mission3_run.py -- Mission 3 on the board: stream with features on (or off) and report compute time, lag, loss,
and the difference between the board's features and NumPy's on the SAME quantised samples.

Run from the folder with board_link.py, team_audio.py, speech_pool.npz, mission2_quant.py, mission3_features.py.
Opening a port resets the board (Mission 2), so each command = one fresh board; everything happens in one session.

  # BASELINE with the starter's features.h (do this BEFORE flashing the fast one)
  python mission3_run.py --port COM8 --label starter --speeds 1
  # the starter is so slow that it may not finish a 10 s speed-1 run inside the host's wait. To time ONE frame without
  # overwhelming it, stream slowly (a frame every 0.4 s at speed 0.05; 1 s of audio = 49 frames, takes ~20 s):
  python mission3_run.py --port COM8 --label starter --secs 1 --speeds 0.05
  python mission3_run.py --port COM5 --label starter --speeds 1
  # after flashing the fast features.h
  python mission3_run.py --port COM8 --label fast --speeds 1
  python mission3_run.py --port COM5 --label fast --speeds 1
  # fastest speed, features ON, then OFF, on each port (the highest row with  ok=yes  is the answer)
  python mission3_run.py --port COM8 --label fast --speeds 1 2 4 8 16 32
  python mission3_run.py --port COM8 --label fast --speeds 1 2 4 8 16 32 --feat 0
  python mission3_run.py --port COM5 --label fast --speeds 1 2 4 8 16 32 --set-baud 2000000
  # other settings
  python mission3_run.py --port COM8 --label fast --speeds 1 --win 400 --hop 160
  python mission3_run.py --port COM8 --label fast --speeds 1 --mfcc 13

The starter is so slow at speed=1 that the run can take a minute: that is part of the result.
Rows are appended to m3_runs.csv; the last run's features go to m3_<label>_<port>.npz.
"""
import argparse
import csv
import math
import os
import time

import numpy as np

from board_link import Board
from mission2_quant import quantise_pack, roundtrip
from mission3_features import features, n_frames
from team_audio import get_clip

CSV = "m3_runs.csv"


def build_samples(team, secs, fs):
    """secs seconds of mixed clips: one of each class, then the second of each class, ... (a fair sample of the dataset)."""
    ids = [c * 24 + k for k in range(24) for c in range(6)][:secs]
    return np.concatenate([get_clip(team, i, fs, antialias=True) for i in ids])


def one(b, a, payload, ref, speed):
    n = len(payload) // 2
    row = dict(label=a.label, port=a.port, baud=a.set_baud or a.baud, speed=speed, feat=a.feat, win=a.win, hop=a.hop,
               nfft=a.nfft, mels=a.mels, mfcc=a.mfcc, secs=n / a.fs)
    try:
        r = b.stream(payload, fs=a.fs, fmt="i16", scale=1.0, win=a.win, hop=a.hop, nfft=a.nfft, mels=a.mels,
                     mfcc=a.mfcc, feat=bool(a.feat), store="none", speed=speed, samples_per_packet=a.spp)
    except Exception as e:
        row.update(ok="no", why=f"exception: {e}")
        time.sleep(4); b.ser.reset_input_buffer()          # let the board's 3 s silence timeout end any stuck stream
        return row, None
    bd = r["board"]
    exp, got = r["expected_features"], len(r["frame_numbers"])
    us = r["compute_us"]; lag = r["lag_s"]
    # everything the laptop saw, whether or not the board's summary arrived
    row.update(offered_Bps=round(len(payload) / r["send_seconds"]), send_s=round(r["send_seconds"], 2),
               frames_expected=exp, frames_got=got, bad_crc_back=r["bad_crc_back"])
    if len(us):
        row.update(compute_avg_us=int(us.mean()), compute_first_us=int(us[0]), compute_max_us=int(us.max()))
    if len(lag):
        row.update(lag_first_s=round(float(lag[0]), 3), lag_median_s=round(float(np.median(lag)), 3),
                   lag_last_s=round(float(lag[-1]), 3), lag_max_s=round(float(lag.max()), 3))
    if not bd:
        # the host stops waiting 10 s + audio length after the last packet; a board that is far behind
        # is still working through its receive buffer (or lost the END frame) and answers later
        row.update(ok="no", board_clean="?",
                   why=f"no summary from the board within the wait; {got} of {exp} frames had arrived. "
                       f"Board still busy, or it lost the END frame")
        time.sleep(4); b.ser.reset_input_buffer()
        return row, r
    clean = all(bd.get(k, 1) == 0 for k in ("seq_gaps", "bad_crc", "bad_len", "dup", "uart_errors", "store_full")) \
        and bd.get("samples") == n
    ok = clean and (not a.feat or r["lost_features"] == 0) and r["bad_crc_back"] == 0
    row.update(
        board_clean="yes" if clean else "no", samples_seen=bd.get("samples"), bad_crc=bd.get("bad_crc"),
        seq_gaps=bd.get("seq_gaps"), uart_errors=bd.get("uart_errors"), summary_why=bd.get("why"),
        ok="yes" if ok else "no", why="" if ok else f"clean={clean} lost={r['lost_features']} badcrc_back={r['bad_crc_back']}")
    # accuracy against NumPy: only meaningful when nothing was lost (frame index = first_sample // hop)
    if a.feat and clean and got:
        fs_ = r["first_sample"]
        idx = fs_ // a.hop
        if np.all(fs_ % a.hop == 0) and idx.max() < len(ref):
            d = np.abs(r["features"].astype(np.float64) - ref[idx])
            row.update(max_db=float(f"{d.max():.3e}"), mean_db=float(f"{d.mean():.3e}"))
    return row, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600, help="the rate the board's UART port is at now (USB ignores it)")
    ap.add_argument("--set-baud", type=int, default=0, help="UART port only; restored at the end")
    ap.add_argument("--label", default="run", help="starter or fast: what is flashed")
    ap.add_argument("--team", type=int, default=17)
    ap.add_argument("--secs", type=int, default=10)
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0])
    ap.add_argument("--feat", type=int, default=1)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--win", type=int, default=480)
    ap.add_argument("--hop", type=int, default=320)
    ap.add_argument("--nfft", type=int, default=512)
    ap.add_argument("--mels", type=int, default=40)
    ap.add_argument("--mfcc", type=int, default=0)
    ap.add_argument("--spp", type=int, default=320)
    a = ap.parse_args()

    x = build_samples(a.team, a.secs, a.fs)
    payload = quantise_pack(x, "i16", 1.0)
    ref = features(roundtrip(x, "i16", 1.0), a.fs, a.win, a.hop, a.nfft, a.mels, a.mfcc)
    dim = a.mfcc or a.mels
    bytes_back = (a.fs / a.hop) * (13 + 8 + 4 * dim) if a.feat else 0
    print(f"{a.label}: {a.secs} s, fs {a.fs}, win {a.win}/hop {a.hop} (budget {1000 * a.hop / a.fs:.0f} ms per frame), "
          f"nfft {a.nfft}, {'MFCC ' + str(a.mfcc) if a.mfcc else str(a.mels) + ' mels'}, features {'ON' if a.feat else 'OFF'}; "
          f"{n_frames(len(x), a.win, a.hop)} frames expected; features come back at {bytes_back:,.0f} B/s at speed 1")

    b = Board(a.port, a.baud)
    if a.set_baud:
        b.set_baud(a.set_baud)
    rows, last = [], None
    try:
        for sp in a.speeds:
            row, r = one(b, a, payload, ref, sp)
            rows.append(row); last = r or last
            print(f"\nspeed {sp:g}: ok={row['ok']}  offered {row.get('offered_Bps', 0):,} B/s  sent in {row.get('send_s', '?')} s  "
                  f"board clean={row.get('board_clean', '?')}  frames {row.get('frames_got', '?')}/{row.get('frames_expected', '?')}")
            if "compute_avg_us" in row:
                print(f"   compute per frame (as the board timed it): first {row.get('compute_first_us', '?')} us, "
                      f"avg {row['compute_avg_us']} us, max {row['compute_max_us']} us "
                      f"(budget {1000 * a.hop / a.fs / sp * 1000:,.0f} us at this speed)")
                if row.get("lag_max_s") != "":
                    print(f"   lag (s): first {row['lag_first_s']}  median {row['lag_median_s']}  last {row['lag_last_s']}  max {row['lag_max_s']}")
                if row.get("board_clean") == "no":
                    print(f"   LOSS: samples seen {row['samples_seen']}/{len(payload) // 2}, bad_crc {row['bad_crc']}, "
                          f"seq_gaps {row['seq_gaps']}, uart_errors {row['uart_errors']}, board says why={row['summary_why']}")
                if "max_db" in row:
                    print(f"   board vs NumPy (same quantised samples): max {row['max_db']:.2e} dB, mean {row['mean_db']:.2e} dB")
            else:
                print("   ", row["why"])
            if row["ok"] == "no" and row.get("why") and "compute_avg_us" in row:
                print("   NOT OK:", row["why"])
    finally:
        if a.set_baud:
            try:
                b.set_baud(a.baud)
            except Exception:
                print("!! could not restore the board's baud: press RST")
        b.close()

    new = not os.path.exists(CSV)
    keys = ["label", "port", "baud", "speed", "feat", "win", "hop", "nfft", "mels", "mfcc", "secs", "ok", "offered_Bps", "send_s",
            "board_clean", "frames_expected", "frames_got", "samples_seen", "bad_crc", "seq_gaps", "uart_errors", "summary_why",
            "compute_avg_us", "compute_max_us", "lag_first_s", "lag_median_s", "lag_last_s", "lag_max_s", "max_db", "mean_db", "why"]
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    if last is not None and a.feat and len(last["features"]):
        np.savez(f"m3_{a.label}_{a.port}.npz", features=last["features"], first_sample=last["first_sample"],
                 compute_us=last["compute_us"], lag_s=last["lag_s"])

    print("\nSUMMARY  speed | ok | offered B/s | frames | compute avg/max us | lag max s | max dB vs NumPy")
    for r in rows:
        print(f"  {r['speed']:>5g} | {r['ok']:>3} | {r.get('offered_Bps', 0):>9,} | {r.get('frames_got', '-')}/{r.get('frames_expected', '-')}"
              f" | {r.get('compute_avg_us', '-')}/{r.get('compute_max_us', '-')} | {r.get('lag_max_s', '-')} | {r.get('max_db', '-')}")
    print(f"appended to {CSV}")


if __name__ == "__main__":
    main()