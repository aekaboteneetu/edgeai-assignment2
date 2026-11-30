"""
mission2_quant.py -- Mission 2, task 1: quantiser and packer

    q    = clip(round(x / S * (2**(b-1) - 1)), -2**(b-1), 2**(b-1) - 1)
    xhat = q * S / (2**(b-1) - 1)

The board dequantises with x = q * (1/qmax) * scale, so pass scale=S to Board.stream().
Formats: "i16" (little-endian int16), "i8" (int8), "f32" (little-endian float32, no scale).

    python mission2_quant.py        # runs the self-test
"""
import numpy as np

BITS = {"i16": 16, "i8": 8}


def qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def quantise(x, bits: int, S: float = 1.0):
    """Float samples in about -S..S -> integer codes (int32 array, clipped to the b-bit range)."""
    q = np.round(np.asarray(x, dtype=np.float64) / S * qmax(bits))
    return np.clip(q, -2 ** (bits - 1), 2 ** (bits - 1) - 1).astype(np.int32)


def dequantise(q, bits: int, S: float = 1.0):
    """Integer codes -> float samples (what the board reconstructs)."""
    return np.asarray(q, dtype=np.float64) * S / qmax(bits)


def pack(q, fmt: str) -> bytes:
    """Codes (or floats for f32) -> bytes in the wire format the board expects."""
    if fmt == "i16":
        return np.asarray(q).astype("<i2").tobytes()
    if fmt == "i8":
        return np.asarray(q).astype(np.int8).tobytes()
    if fmt == "f32":
        return np.asarray(q).astype("<f4").tobytes()
    raise ValueError("fmt must be i16, i8 or f32")


def unpack(data: bytes, fmt: str):
    """Bytes -> codes (int32) for i16/i8, or float32 samples for f32."""
    if fmt == "i16":
        return np.frombuffer(data, "<i2").astype(np.int32)
    if fmt == "i8":
        return np.frombuffer(data, np.int8).astype(np.int32)
    if fmt == "f32":
        return np.frombuffer(data, "<f4").copy()
    raise ValueError("fmt must be i16, i8 or f32")


def quantise_pack(x, fmt: str, S: float = 1.0) -> bytes:
    """Float clip -> bytes ready for Board.stream(payload, fmt=fmt, scale=S)."""
    if fmt == "f32":
        return pack(np.asarray(x, dtype=np.float32), "f32")
    return pack(quantise(x, BITS[fmt], S), fmt)


def roundtrip(x, fmt: str, S: float = 1.0):
    """The samples the board will actually see: quantise, pack, unpack, dequantise."""
    if fmt == "f32":
        return unpack(pack(x, "f32"), "f32").astype(np.float64)
    b = BITS[fmt]
    return dequantise(unpack(quantise_pack(x, fmt, S), fmt), b, S)


def sqnr_db(x, xhat) -> float:
    """10*log10(signal power / error power)."""
    x = np.asarray(x, dtype=np.float64)
    e = x - np.asarray(xhat, dtype=np.float64)
    pe = np.mean(e ** 2)
    return float("inf") if pe == 0 else 10 * np.log10(np.mean(x ** 2) / pe)


def clipped_fraction(x, bits: int, S: float = 1.0) -> float:
    """Share of samples that hit the rails (|x| beyond S, within half a step)."""
    q = np.round(np.asarray(x, dtype=np.float64) / S * qmax(bits))
    return float(np.mean((q > qmax(bits)) | (q < -(2 ** (bits - 1)))))


# ---------------------------------------------------------------- self-test
def _selftest():
    rng = np.random.default_rng(0)
    t = np.arange(16000) / 16000
    sine = 0.999 * np.sin(2 * np.pi * 1000.3 * t)            # near full scale
    quiet = 0.037 * rng.standard_normal(16000)                # about the rms of a silence clip

    for fmt, b in (("i16", 16), ("i8", 8)):
        q = quantise(sine, b, 1.0)
        assert q.min() >= -2 ** (b - 1) and q.max() <= qmax(b)
        assert np.array_equal(unpack(pack(q, fmt), fmt), q), "pack/unpack must round-trip exactly"
        assert len(pack(q, fmt)) == len(q) * (b // 8)
        assert abs(roundtrip(sine, fmt, 1.0) - sine).max() <= 0.5 / qmax(b) + 1e-12   # half a step
        print(f"{fmt}: full-scale sine SQNR {sqnr_db(sine, roundtrip(sine, fmt)):6.2f} dB "
              f"(theory 6.02*{b}+1.76 = {6.02 * b + 1.76:6.2f})")

    # clipping: a signal that exceeds S must saturate, not wrap around
    over = np.array([2.0, -2.0, 0.5])
    assert list(quantise(over, 8, 1.0)) == [127, -128, 64]
    assert clipped_fraction(over, 8, 1.0) > 0.6

    # a smaller S gives finer steps: about +12 dB for S = 0.25 on a signal that fits
    s1, s4 = sqnr_db(quiet, roundtrip(quiet, "i8", 1.0)), sqnr_db(quiet, roundtrip(quiet, "i8", 0.25))
    print(f"i8 on rms-0.037 noise: S=1 {s1:5.1f} dB, S=0.25 {s4:5.1f} dB, gain {s4 - s1:4.1f} dB (expect about 12)")
    assert 10 < s4 - s1 < 14

    # f32 is lossless
    assert np.array_equal(roundtrip(quiet.astype(np.float32), "f32"), quiet.astype(np.float32).astype(np.float64))
    print("self-test passed")


if __name__ == "__main__":
    _selftest()