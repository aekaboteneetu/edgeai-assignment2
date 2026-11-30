# Data Card: `team_17_dataset.npz`

## 1. Overview & Provenance
* **Dataset File:** `team_17_dataset.npz` (998,945 bytes, uncompressed NumPy archive)
* **Team / Hardware:** Team 17 — Generated directly on an **ESP32-S3-DevKitC-1** (dual-core Xtensa LX7 @ 240 MHz, 8 MB OPI PSRAM, 16 MB Flash) via native USB CDC (`COM8`, 921,600 baud).
* **Source Audio:** Deterministic 144-clip corpus (`team_audio.py`, seed `17`) synthesized from the course speech pool with Team 17's acoustic environment profile (ambient room noise, 50/100 Hz mains hum, and a ~5.6–7.4 kHz switching-regulator whine).
* **Classes (6):** `on`, `off`, `stop`, `go`, `_unknown`, `_silence` (24 one-second clips per class; 144 seconds total).

## 2. Signal Processing & Feature Pipeline
* **Capture Format:** `16,000 Hz` sample rate, anti-aliasing low-pass filter enabled (`antialias=True`), 16-bit signed PCM (`i16`), full-scale normalization (`S = 1.0`).
* **Framing:** 30 ms analysis windows (`win = 480` samples) advancing every 20 ms (`hop = 320` samples), yielding 49 pure frames per 1-second clip.
* **On-Board Feature Extraction:** Pre-emphasis ($\alpha = 0.97$), 480-point Hann window, zero-padded 512-point radix-2 real FFT, power spectrum, 40-band Slaney-normalized mel filterbank (`20 Hz` to `8,000 Hz`), and natural-log compression ($\ln(\max(E, 10^{-10}))$).
* **Compute Latency:** `424 µs` mean (`473 µs` max) per frame on the ESP32-S3.

## 3. Dataset Structure & Class Balance
Of the `7,199` total feature frames computed across the continuous 144-clip stream (`2,304,000` samples), **`143` boundary-straddling frames** (windows spanning consecutive clips) were discarded, leaving **`7,056` pure frames**:

| Array Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `features` | `(7056, 40)` | `float32` | On-board 40-band log-mel energy features |
| `label` | `(7056,)` | `<U8` | Ground-truth class name (`1,176` frames per class) |
| `clip_id` | `(7056,)` | `int32` | Source clip index (`0` to `143`) |
| `first_sample` | `(7056,)` | `int64` | Global sample offset of frame start (`first_sample // 16000 == clip_id`) |

## 4. Quality & Integrity Checks
* **Transport & Storage Integrity:** `7,200` data packets (`320` samples/packet) transmitted with `seq_gaps = 0`, `bad_crc = 0`, and `lost_features = 0`. Raw PCM payload (`4,608,000` bytes) verified byte-identical after PSRAM-to-LittleFS `SAVE` and cold power cycle via CRC-32 (`dump("flash")`).
* **Loss-Alignment Verification:** Firmware sample-counter advancement validated under simulated drops (`skip=(10, 11, 200)`), maintaining exact frame-to-clip alignment (`first_sample mod hop == 0`).
* **Domain Fidelity:** Mean absolute difference against clean laptop `float32` features is **`0.0056 dB`** (`0.1344 dB` max), with **`0.0%` accuracy degradation** (`66.7%` laptop vs. `66.7%` board) on a stratified 2/3-train, 1/3-test nearest-centroid benchmark.

## 5. Known Limitations & Intended Use
* **Intended Use:** Keyword spotting benchmarking, embedded feature-pipeline validation, and domain-shift evaluation for the six target doorbell classes.
* **Limitations:** Semi-synthetic single-channel 16 kHz audio containing fixed hardware-specific background artifacts (mains hum and ~7 kHz regulator tone); models trained solely on this dataset may require multi-room noise augmentation before deployment in unseen acoustic environments.