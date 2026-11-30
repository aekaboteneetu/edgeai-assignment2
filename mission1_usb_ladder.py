"""
mission1_usb_ladder.py -- find the fastest loss-free rate on a port by stepping `speed` up.
    python mission1_usb_ladder.py --team 17 --port COM8
    python mission1_usb_ladder.py --team 17 --port COM8 --spp 64 320 1024
Needs board_link.py and team_audio.py in the same folder.
Offered rate = bytes / laptop send time. Board rate = bytes / board 'ms'. Loss-free = all board counters 0
and the sample count matches. Writes m1_usb_ladder.csv and m1_usb_ladder.png.
"""
import argparse, csv, math
import numpy as np
from board_link import Board
from team_audio import get_clip


def payload(team, secs=10, fs=16000):
    x = np.concatenate([get_clip(team, i, fs, antialias=True) for i in range(secs)])
    return np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes()


def run(b, p, spp, speed):
    n = len(p) // 2
    try:
        r = b.stream(p, fs=16000, fmt="i16", feat=False, store="none", speed=speed, samples_per_packet=spp)
    except Exception as e:
        b.ser.reset_input_buffer()
        return dict(ok=False, why=str(e), offered=float("nan"), board=float("nan"), got_pct=0.0)
    bd = r["board"] or {}
    clean = bd and all(bd.get(k, 1) == 0 for k in ("seq_gaps", "bad_crc", "bad_len", "dup", "uart_errors", "store_full"))
    ok = bool(clean) and bd.get("samples") == n and bd.get("frames_ok") == math.ceil(n / spp) + 1
    ms = bd.get("ms", 0)
    return dict(ok=ok, why="" if ok else f"crc={bd.get('bad_crc')} gaps={bd.get('seq_gaps')} why={bd.get('why')}",
                offered=len(p) / r["send_seconds"], board=len(p) / (ms / 1000) if ms else float("nan"),
                got_pct=100 * bd.get("samples", 0) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--spp", type=int, nargs="+", default=[320])
    ap.add_argument("--speeds", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32, 0])
    a = ap.parse_args()
    b = Board(a.port, 921600)
    p = payload(a.team)
    rows = []
    for spp in a.spp:
        run(b, p, spp, 1)                                   # warm-up, discarded
        for sp in a.speeds:
            r = run(b, p, spp, sp)
            rows.append(dict(spp=spp, speed=sp, **r))
            print(f"spp={spp:>5} speed={sp:>4}: offered {r['offered']:>9,.0f} B/s  board {r['board']:>9,.0f} B/s  "
                  f"received {r['got_pct']:5.1f}%  {'OK' if r['ok'] else 'LOSS ' + r['why']}")
        good = [r for r in rows if r["spp"] == spp and r["ok"]]
        if good:
            top = max(good, key=lambda r: r["offered"])
            print(f"  -> spp={spp}: fastest loss-free = speed {top['speed']} ({top['offered']:,.0f} B/s offered)")
    b.close()
    with open("m1_usb_ladder.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        for spp in a.spp:
            rr = [r for r in rows if r["spp"] == spp]
            plt.plot([r["offered"] for r in rr], [r["got_pct"] for r in rr], "o-", label=f"{spp} samples/packet")
        plt.xscale("log"); plt.xlabel("offered bytes per second"); plt.ylabel("% of samples received")
        plt.legend(); plt.grid(True, alpha=.3); plt.title(f"{a.port}: where loss starts"); plt.tight_layout()
        plt.savefig("m1_usb_ladder.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()