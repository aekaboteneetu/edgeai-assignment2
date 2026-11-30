"""
mission2_board.py -- Mission 2 on the board: SRAM limit, PSRAM store, SAVE to flash, replug check.

Run from the folder with board_link.py, team_audio.py, speech_pool.npz and mission2_quant.py.
The board's UART (COM) port starts at 921600 after a reset; do NOT open it at 115200 unless you changed it.
The native USB port ignores baud. Use --speed 4 or lower on USB (speed 0 loses data there).

    python mission2_board.py info   --port COM8
    python mission2_board.py sram   --port COM8                      # longest recording that fits in SRAM
    python mission2_board.py store  --port COM8 --where psram        # all 144 clips -> PSRAM, dump, CRC check
    python mission2_board.py store  --port COM8 --where psram --save   # same, then SAVE to flash in the SAME session
    python mission2_board.py info   --port COM8                      # is `stored` still 4,608,000? (if 0: reopening the port resets the board)
    # now UNPLUG and REPLUG the board (or press RST)
    python mission2_board.py verify --port COM8                      # flash CRC and bytes vs what we sent; PSRAM gone?

Options: --noreset (open with DTR/RTS low; test whether a new process still finds the stored recording)
         --team 17 --fs 16000 --fmt i16 --scale 1.0 --speed 4
         --baud 921600 (the rate the board is at now) --set-baud 2000000 (UART port only, restored at the end)
"""
import argparse
import json
import re
import sys
import time
import zlib

import numpy as np
import serial

from board_link import Board
from mission2_quant import quantise_pack
from team_audio import clip_list, get_clip

EXPECT = "m2_expected.json"
BYTES = {"f32": 4, "i16": 2, "i8": 1}


def build_payload(a):
    """All 144 clips, in clip_list order, filtered and sampled at a.fs, quantised and packed."""
    x = np.concatenate([get_clip(a.team, cid, a.fs, antialias=True) for cid, _ in clip_list(a.team)])
    return quantise_pack(x, a.fmt, a.scale)


def connect(a):
    if a.noreset:
        # Opening a serial port raises DTR/RTS, which can reset the board (and wipe its RAM).
        # Hold both low *before* opening, so a new process can find the stored recording still there.
        b = Board.__new__(Board)
        ser = serial.Serial()
        ser.port, ser.baudrate, ser.timeout = a.port, a.baud, 5.0
        ser.dtr = False
        ser.rts = False
        ser.open()
        time.sleep(0.2)
        ser.reset_input_buffer()
        b.ser = ser
    else:
        b = Board(a.port, a.baud)
    if a.set_baud:
        b.set_baud(a.set_baud)
    return b


def finish(b, a):
    if a.set_baud:
        try:
            b.set_baud(a.baud)
        except Exception:
            print("!! could not restore the board's baud: press RST")
    b.close()


def stream_store(b, a, payload, where):
    return b.stream(payload, fs=a.fs, fmt=a.fmt, scale=a.scale, feat=False, store=where,
                    max_bytes=len(payload), speed=a.speed, samples_per_packet=320)


def clean(board, n_samples):
    keys = ("seq_gaps", "bad_crc", "bad_len", "dup", "uart_errors", "store_full")
    return board and all(board.get(k, 1) == 0 for k in keys) and board.get("samples") == n_samples


def show_info(b):
    i = b.info()
    for k, v in i.items():
        print(f"  {k:14s} {v:>12,}" if isinstance(v, int) else f"  {k:14s} {v}")
    return i


# ---------------------------------------------------------------- commands
def cmd_info(a):
    b = connect(a)
    i = show_info(b)
    print(f"\n  PSRAM {'OK' if i.get('psram_size', 0) > 0 else 'MISSING (Tools > PSRAM = OPI PSRAM)'}; "
          f"file system {i.get('fs_total', 0):,} B "
          f"({'big enough for 4.6 MB' if i.get('fs_total', 0) > 4_700_000 else 'too small for the full recording'})")
    finish(b, a)


def cmd_sram(a):
    b = connect(a)
    show_info(b)
    one_second = build_payload(a)[: a.fs * BYTES[a.fmt]]
    print("\nAsking for an impossible 10,000,000 bytes of SRAM to read the real limit from the error...")
    try:
        b.stream(one_second, fs=a.fs, fmt=a.fmt, scale=a.scale, feat=False, store="sram", max_bytes=10_000_000, speed=0)
        print("unexpected: the board accepted 10 MB of SRAM"); finish(b, a); return
    except RuntimeError as e:
        m = re.search(r"largest=(\d+)", str(e))
        if not m:
            print("board said:", e); finish(b, a); return
        largest = int(m.group(1))
    bps = BYTES[a.fmt]
    L = largest - largest % bps
    print(f"largest free SRAM block after the feature buffers: {largest:,} B "
          f"(INFO's heap_largest was higher: the feature pipeline takes its share first)")
    full = build_payload(a)[:L]
    r = b.stream(full, fs=a.fs, fmt=a.fmt, scale=a.scale, feat=False, store="sram", max_bytes=L, speed=a.speed)
    bd = r["board"]
    ok = clean(bd, L // bps) and bd["stored"] == L
    crc_ok = b.crc("sram").get("crc") == zlib.crc32(full)
    print(f"filled {bd['stored']:,} of {L:,} B: loss-free {bool(clean(bd, L // bps))}, store_full={bd['store_full']}, "
          f"CRC match {crc_ok}")
    print(f"=> longest SRAM recording: {L:,} B = {L / (a.fs * bps):.2f} s at {a.fs} Hz {a.fmt}  "
          f"(= {L / (a.fs * bps) / 1.0:.2f} one-second clips)")
    try:
        b.stream(full[:4096], fs=a.fs, fmt=a.fmt, scale=a.scale, feat=False,
                 store="sram", max_bytes=L + 8192, speed=0)
        print(f"asking for {L + 8192:,} B was accepted: the limit is higher than {L:,}")
    except RuntimeError as e:
        print(f"asking for {L + 8192:,} B: refused as expected ({str(e)[:60]})")
    b.free()
    finish(b, a)
    print("RESULT", "PASS" if ok and crc_ok else "CHECK ABOVE")


def cmd_store(a):
    b = connect(a)
    payload = build_payload(a)
    n = len(payload)
    crc_sent = zlib.crc32(payload)
    print(f"payload: {n:,} B ({n / (a.fs * BYTES[a.fmt]):.0f} s at {a.fs} Hz {a.fmt}, S={a.scale}), CRC {crc_sent:08x}")
    try:
        r = stream_store(b, a, payload, a.where)
    except RuntimeError as e:
        print("board refused:", e)
        print("If this says 'no psram': Tools > PSRAM must be OPI PSRAM (read INFO psram_size first)."); finish(b, a); return
    bd = r["board"]
    print(f"sent in {r['send_seconds']:.1f} s; board: {bd}")
    print(f"loss-free: {bool(clean(bd, n // BYTES[a.fmt]))}; stored {bd['stored']:,} of {n:,}")
    rep = b.crc(a.where)
    print(f"CRC on the board ({a.where}): n={rep.get('n'):,} crc={rep.get('crc'):08x}  sent crc={crc_sent:08x}  "
          f"match {rep.get('crc') == crc_sent and rep.get('n') == n}")
    t0 = time.time(); back = b.dump(a.where)
    print(f"dump: {len(back):,} B in {time.time() - t0:.1f} s, identical to what we sent: {back == payload}")
    json.dump(dict(n=n, crc=crc_sent, team=a.team, fs=a.fs, fmt=a.fmt, scale=a.scale, where=a.where), open(EXPECT, "w"))
    print(f"wrote {EXPECT}")
    if a.save:
        print("\n-- SAVE in the same session (the recording is still in RAM) --")
        do_save(b, a, json.load(open(EXPECT)))
    show_info(b)
    finish(b, a)


def do_save(b, a, exp):
    before = b.info()
    b.ser.timeout = 300                                  # writing about 4.6 MB to flash can take a minute or more
    rep = b.cmd("SAVE")
    b.ser.timeout = 5
    print("board:", rep)
    if not rep.startswith("OK"):
        return False
    kv = dict(tok.split("=") for tok in rep.split()[2:])
    n, us, crc = int(kv["n"]), int(kv["us"]), int(kv["crc"], 16)
    print(f"saved {n:,} B in {us / 1e6:.2f} s = {n / (us / 1e6) / 1e3:,.0f} kB/s; CRC {crc:08x}; "
          f"matches what we sent: {crc == exp['crc'] and n == exp['n']}")
    after = b.info()
    print(f"fs_used {before['fs_used']:,} -> {after['fs_used']:,} of {after['fs_total']:,} "
          f"(room left {after['fs_total'] - after['fs_used']:,} B)")
    print("flash CRC command:", b.crc("flash"))
    print("\nNow UNPLUG and REPLUG the board, then run: python mission2_board.py verify --port <PORT>")
    return True


def cmd_save(a):
    """Save in a NEW session. Only works if the board kept its RAM when the port was reopened
    (it did not, on our board: use `store --save` instead, which saves in the same session)."""
    exp = json.load(open(EXPECT))
    b = connect(a)
    do_save(b, a, exp)
    finish(b, a)


def dump_partial(b, where, idle=10.0):
    """Like Board.dump, but keeps whatever arrives instead of raising when the board stops early."""
    rep = b.cmd(f"DUMP {where}")
    if not rep.startswith("DATA"):
        raise RuntimeError(rep)
    n = int(rep.split()[1])
    old = b.ser.timeout
    b.ser.timeout = idle
    buf = bytearray()
    try:
        while len(buf) < n:
            part = b.ser.read(min(65536, n - len(buf)))
            if not part:
                break
            buf += part
    finally:
        b.ser.timeout = old
        b.ser.reset_input_buffer()
    return n, bytes(buf)


def cmd_verify(a):
    exp = json.load(open(EXPECT))
    b = connect(a)
    i = show_info(b)
    print(f"\nafter the power cycle: stored={i['stored']} where={i['where']}")
    p = b.crc("psram")
    print(f"PSRAM copy: n={p.get('n')} -> {'GONE (RAM does not survive a power cut)' if p.get('n') == 0 else 'still there?!'}")
    f = b.crc("flash")
    print(f"flash CRC: n={f.get('n'):,} crc={f.get('crc'):08x}  expected n={exp['n']:,} crc={exp['crc']:08x}  "
          f"match {f.get('crc') == exp['crc'] and f.get('n') == exp['n']}")
    again = build_payload(a)
    for attempt in range(1, 4):
        t0 = time.time()
        n, data = dump_partial(b, "flash")
        same = data == again
        print(f"dump('flash') attempt {attempt}: got {len(data):,} of {n:,} B in {time.time() - t0:.1f} s; "
              f"zlib crc {zlib.crc32(data):08x}; byte-identical to a fresh quantisation: {same}")
        if same:
            break
        m = min(len(data), len(again))
        diff = np.flatnonzero(np.frombuffer(data[:m], np.uint8) != np.frombuffer(again[:m], np.uint8))
        print(f"   short by {n - len(data):,} B; first differing byte: {diff[0] if len(diff) else 'none in the part received'}")
    finish(b, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["info", "sram", "store", "save", "verify"])
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--set-baud", type=int, default=0)
    ap.add_argument("--team", type=int, default=17)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--fmt", default="i16", choices=["f32", "i16", "i8"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--where", default="psram", choices=["psram", "sram"])
    ap.add_argument("--noreset", action="store_true", help="open the port with DTR/RTS low (try to avoid resetting the board)")
    ap.add_argument("--save", action="store_true", help="with `store`: also SAVE to flash in the same session")
    a = ap.parse_args()
    {"info": cmd_info, "sram": cmd_sram, "store": cmd_store, "save": cmd_save, "verify": cmd_verify}[a.what](a)


if __name__ == "__main__":
    main()
