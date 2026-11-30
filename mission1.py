"""
mission1_measure.py -- Mission 1 measurements (the pipe)
Run from the folder that holds board_link.py and team_audio.py.

    python mission1_measure.py --team 17 --uart COM5 --usb COM8            # everything
    python mission1_measure.py --team 17 --uart COM5 --usb COM8 --part baud
    parts: baud | pkt | rt | all      --reps 3 (median of reps)

Every run: feat=False, store="none". A run only counts if the board saw zero loss
and exactly the samples we sent. Throughput is bytes / board "ms" (the board's own clock,
first byte to END frame); the laptop-side figure is also saved as a cross-check, because
pyserial's write() can return before the bytes have left.

Outputs: m1_results.csv, m1_speed_vs_baud.png, m1_speed_vs_packet.png, m1_realtime.csv
Before starting: board should be at its default 921600 on the UART port (press RST if unsure).
"""
import argparse
import csv
import math
import statistics as st
import time

import numpy as np

from board_link import Board
from team_audio import get_clip

BPS = {"f32": 4, "i16": 2, "i8": 1}
_cache = {}


def payload_for(team, seconds, fs, fmt):
    key = (team, seconds, fs, fmt)
    if key not in _cache:
        x = np.concatenate([get_clip(team, i, fs, antialias=True) for i in range(seconds)])
        if fmt == "f32":
            p = x.astype("<f4")
        elif fmt == "i16":
            p = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
        else:
            p = np.clip(np.round(x * 127), -128, 127).astype(np.int8)
        _cache[key] = p.tobytes()
    return _cache[key]


def one_run(b, payload, fs, fmt, spp, speed=0):
    """One stream with the board only receiving. Returns a dict; ok=True only if loss-free."""
    n = len(payload) // BPS[fmt]
    packets = math.ceil(n / spp)
    try:
        r = b.stream(payload, fs=fs, fmt=fmt, feat=False, store="none", speed=speed,
                     samples_per_packet=spp)
    except Exception as e:                                  # timeout, ERR from board...
        try:
            b.ser.reset_input_buffer()
        except Exception:
            pass
        return dict(ok=False, why=f"exception {e}")
    bd = r["board"]
    if not bd:
        return dict(ok=False, why="no summary from board")
    clean = all(bd.get(k, 1) == 0 for k in ("seq_gaps", "bad_crc", "bad_len", "dup", "uart_errors", "store_full"))
    ok = clean and bd["samples"] == n and bd["frames_ok"] == packets + 1
    ms = bd.get("ms", 0)
    return dict(
        ok=ok, why="" if ok else f"loss: {bd}",
        bps_board=len(payload) / (ms / 1000) if ms else float("nan"),
        bps_laptop=len(payload) / r["send_seconds"],
        send_s=r["send_seconds"], audio_s=r["audio_seconds"], ms=ms,
    )


def median_runs(b, payload, fs, fmt, spp, reps, speed=0, warmup=True):
    if warmup:
        one_run(b, payload, fs, fmt, spp, speed)            # first run is often slower: discard
    runs = [one_run(b, payload, fs, fmt, spp, speed) for _ in range(reps)]
    good = [r for r in runs if r["ok"]]
    if not good:
        return dict(ok=False, why=runs[-1]["why"], n_good=0, n=reps)
    return dict(ok=True, n_good=len(good), n=reps,
                bps_board=st.median(r["bps_board"] for r in good),
                bps_laptop=st.median(r["bps_laptop"] for r in good),
                send_s=st.median(r["send_s"] for r in good),
                audio_s=good[0]["audio_s"], why="")


def feedback_rate(fs, win, hop, dim):
    """Bytes/s the board sends back: 13 (frame overhead) + 8 (first_sample, compute_us) + 4*dim per frame."""
    return (fs / hop) * (13 + 8 + 4 * dim)


# ---------------------------------------------------------------- parts
def part_baud(team, uart, usb, reps, rows):
    print("\n== baud sweep (i16, 16 kHz, 320 samples/packet) ==")
    b = Board(uart, 921600)
    try:
        for baud in (921600, 2000000, 115200):              # 115200 last, it is the slow one
            b.set_baud(baud)
            secs = 3 if baud == 115200 else 10
            res = median_runs(b, payload_for(team, secs, 16000, "i16"), 16000, "i16", 320, reps)
            rows.append(dict(part="baud", port="UART", baud=baud, spp=320, fmt="i16", fs=16000, **res))
            print(f"UART {baud:>8}: {res.get('bps_board', float('nan')):>10,.0f} B/s "
                  f"(predicted max {baud/10:,.0f}) {res['why']}")
    finally:
        try:
            b.set_baud(921600)
        except Exception:
            print("!! could not restore 921600 on the UART port: press RST")
        b.close()
    for baud in (921600, 115200):                            # the baud on the native port should change nothing
        b = Board(usb, baud)
        res = median_runs(b, payload_for(team, 10, 16000, "i16"), 16000, "i16", 320, reps)
        rows.append(dict(part="baud", port="USB", baud=baud, spp=320, fmt="i16", fs=16000, **res))
        print(f"USB  (opened at {baud:>7}): {res.get('bps_board', float('nan')):>10,.0f} B/s {res['why']}")
        b.close()


def part_pkt(team, uart, usb, reps, rows):
    print("\n== packet-size sweep (i16, 16 kHz) ==")
    for port, name in ((uart, "UART"), (usb, "USB")):
        b = Board(port, 921600)
        for spp in (8, 64, 320, 1024):
            secs = 3 if spp == 8 else 10
            res = median_runs(b, payload_for(team, secs, 16000, "i16"), 16000, "i16", spp, reps)
            eff = 2 * spp / (2 * spp + 13)
            rows.append(dict(part="pkt", port=name, baud=921600, spp=spp, fmt="i16", fs=16000, **res))
            print(f"{name} spp={spp:>5}: {res.get('bps_board', float('nan')):>10,.0f} B/s  "
                  f"(payload efficiency {eff:.1%}) {res['why']}")
        b.close()


def part_rt(team, uart, usb, rows, secs=5):
    """Can each link carry each format at speed=1? Real time = zero loss AND the sender kept pace."""
    print("\n== real-time table (speed=1) ==")
    best = {}
    for r in rows:                                           # best loss-free speed seen per link
        if r["part"] == "baud" and r["ok"]:
            best[(r["port"], r["baud"] if r["port"] == "UART" else 0)] = r["bps_board"]
    links = [("UART", 115200), ("UART", 921600), ("UART", 2000000), ("USB", 0)]
    cases = [(16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8")]
    out = []
    for port, baud in links:
        top = best.get((port, baud))
        if top is None and port == "USB":
            top = best.get(("USB", 0))
        b = Board(uart if port == "UART" else usb, 921600)
        try:
            if port == "UART":
                b.set_baud(baud)
            for fs, fmt in cases:
                need = fs * BPS[fmt] * (333 / 320)           # incl. framing at 320 samples/packet (approx.)
                if top and need > 1.2 * top:
                    verdict, note = "no", f"needs {need:,.0f} B/s > measured max {top:,.0f}"
                else:
                    res = one_run(b, payload_for(team, secs, fs, fmt), fs, fmt, 320, speed=1.0)
                    keep_pace = res["ok"] and res["send_s"] <= res["audio_s"] + 0.15
                    verdict = "yes" if keep_pace else "no"
                    note = res["why"] or f"sent in {res.get('send_s', 0):.2f}s for {res.get('audio_s', 0):.0f}s audio"
                out.append(dict(link=f"{port} {baud or ''}".strip(), fs=fs, fmt=fmt, need_Bps=int(need),
                                real_time=verdict, note=note))
                print(f"{port:4} {baud or '':>8} {fs//1000:>2} kHz {fmt}: {verdict:3} ({note})")
        finally:
            if port == "UART":
                try:
                    b.set_baud(921600)
                except Exception:
                    print("!! press RST on the board")
            b.close()
    with open("m1_realtime.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)


# ---------------------------------------------------------------- output
def plots(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = [r for r in rows if r["ok"]]
    u = sorted((r["baud"], r["bps_board"]) for r in ok if r["part"] == "baud" and r["port"] == "UART")
    v = [r["bps_board"] for r in ok if r["part"] == "baud" and r["port"] == "USB"]
    if u:
        plt.figure(figsize=(6, 4))
        plt.loglog([a for a, _ in u], [b for _, b in u], "o-", label="COM (UART bridge), measured")
        bauds = [a for a, _ in u]
        plt.loglog(bauds, [a / 10 for a in bauds], "k--", label="baud / 10 (theory)")
        if v:
            plt.axhline(st.median(v), color="C2", label="USB (native), measured")
        plt.xlabel("baud"); plt.ylabel("bytes per second"); plt.legend(); plt.grid(True, which="both", alpha=.3)
        plt.title("Speed vs baud"); plt.tight_layout(); plt.savefig("m1_speed_vs_baud.png", dpi=150)
    plt.figure(figsize=(6, 4))
    for port in ("UART", "USB"):
        p = sorted((r["spp"], r["bps_board"]) for r in ok if r["part"] == "pkt" and r["port"] == port)
        if p:
            plt.semilogx([a for a, _ in p], [b for _, b in p], "o-", label=port)
    plt.xlabel("samples per packet"); plt.ylabel("bytes per second (incl. headers)")
    plt.legend(); plt.grid(True, which="both", alpha=.3); plt.title("Speed vs packet size")
    plt.tight_layout(); plt.savefig("m1_speed_vs_packet.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--uart", required=True, help="the COM / UART-bridge port, e.g. COM5")
    ap.add_argument("--usb", required=True, help="the native USB port, e.g. COM8")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--part", default="all", choices=["baud", "pkt", "rt", "all"])
    a = ap.parse_args()
    rows = []
    t0 = time.time()
    if a.part in ("baud", "all"):
        part_baud(a.team, a.uart, a.usb, a.reps, rows)
    if a.part in ("pkt", "all"):
        part_pkt(a.team, a.uart, a.usb, a.reps, rows)
    if a.part in ("rt", "all"):
        if not any(r["part"] == "baud" for r in rows):
            print("(no baud results in this run; real-time table will just try every case)")
        part_rt(a.team, a.uart, a.usb, rows)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open("m1_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        plots(rows)
    print("\nBytes/s sent back as features:")
    for name, fs, win, hop, dim in (("40 mels, win 480 hop 320", 16000, 480, 320, 40),
                                    ("40 mels, win 400 hop 160", 16000, 400, 160, 40),
                                    ("13 MFCC, hop 320", 16000, 480, 320, 13)):
        print(f"  {name:28s} {feedback_rate(fs, win, hop, dim):>8,.0f} B/s")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()