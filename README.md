# Module 2: The Doorbell's Ears — Team 17

End-to-end audio acquisition, transport, on-device log-mel feature extraction, loss-accounted dataset generation, and domain-shift evaluation on the **ESP32-S3-DevKitC-1**.

---

## Shipping Configuration (Commitment Summary)

| Parameter | Chosen Value | Justification |
| :--- | :--- | :--- |
| **Sample Rate (`fs`)** | `16,000 Hz` | Captures full speech formants without aliasing the ~7 kHz switching-regulator whine observed at `8 kHz` (`8.16 dB` shift). |
| **Anti-Alias Filter** | `Enabled` (`antialias=True`) | Prevents out-of-band noise folding into speech bands. |
| **Sample Format** | `i16` (16-bit signed PCM) | Achieves ~66–71 dB SQNR vs. ~18–23 dB for `i8`, with `0.0056 dB` mean shift vs. float32 and `0.0%` classifier accuracy drop. |
| **Scale Factor (`S`)** | `1.0` | Accommodates full-scale acoustic peaks (~0.70) with zero clipping and negligible quantization noise. |
| **Framing & Features** | `win=480` (30 ms), `hop=320` (20 ms), `nfft=512`, `40` mel bands | Computes on-board in **424 µs avg** (473 µs max) — **47× faster** than the 20 ms hop budget. |
| **Transport & Storage** | Native USB (`COM8`) @ `921600` baud (`speed <= 4.0`) + PSRAM/LittleFS | Zero packet loss (`seq_gaps=0`, `bad_crc=0`) and byte-exact CRC persistence across power cycles (`4,608,000 B`). |

---

## Arduino IDE Tools Settings

Flash `doorbell_board_starter/doorbell_board_starter.ino` (with `features.h`) using the following board configuration:

| Setting | Value |
| :--- | :--- |
| **Board** | `ESP32S3 Dev Module` |
| **USB CDC On Boot** | `Enabled` |
| **Flash Size** | `16MB (128Mb)` |
| **Partition Scheme** | `16MB Flash (3MB APP/9.9MB FATFS)` |
| **PSRAM** | `OPI PSRAM` |
| **Upload Speed** | `921600` |

---

## Repository Index

### Firmware & Core Helpers
* `doorbell_board_starter/doorbell_board_starter.ino` — ESP32-S3 streaming, CRC verification, PSRAM/LittleFS storage, and gap-aligned framing firmware.
* `doorbell_board_starter/features.h` — Optimized radix-2 FFT and precomputed Hann/Mel filterbank feature extractor (`424 µs/frame`).
* `doorbell_board_starter/features_starter.h` — Unoptimized baseline reference (`~1.86 s/frame`).
* `board_link.py` — Host serial framing, CRC-32, telemetry parser, and `Board` interface.
* `team_audio.py` — Deterministic 144-clip generator (`24 clips × 6 classes`) with Team 17 acoustic profile.
* `STARTER_README.md` — Original assignment starter documentation.

### Mission Scripts, Results & Plots
| Mission | Script(s) | Generated Outputs |
| :--- | :--- | :--- |
| **1. Transport & Real-Time** | `mission1.py`, `mission1_usb_ladder.py` | `m1_results.csv`, `m1_realtime.csv`, `m1_usb_ladder.csv`, `m1_speed_vs_baud.png`, `m1_speed_vs_packet.png`, `m1_usb_ladder.png` |
| **2. Quantisation & Flash Storage** | `mission2_quant.py`, `mission2_analysis.py`, `mission2_board.py` | `m2_peaks.csv`, `m2_sqnr.csv`, `m2_spectra.png`, `m2_expected.json` |
| **3. Board Feature Pipeline** | `mission3_features.py`, `mission3_run.py` | `m3_runs.csv`, `m3_logmel_classes.png` |
| **4. Dataset & Loss Accounting** | `mission4_run.py` | `team_17_dataset.npz` (999 KB), `m4_runs.csv` |
| **5. Domain Shift & Classifier** | `mission5_run.py` | `m5_summary.csv`, `m5_band_diff_baseline.csv`, `m5_heatmap_16k_i16_S1.png`, `m5_heatmap_16k_i8_S1.png`, `m5_heatmap_16k_i8_S025.png`, `m5_heatmap_8k_i16_unfiltered.png` |

### Dataset & Documentation
* `team_17_dataset.npz` — Final 7,056-frame labeled log-mel dataset (`1,176` pure frames per class).
* `data_card.md` — Dataset specifications, provenance, preprocessing, quality checks, and limitations.

---

## Quick Reproduction Commands

```bash
# 1. Inspect board PSRAM & LittleFS partition
python mission2_board.py info --port COM8

# 2. Stream all 144 clips, export team_17_dataset.npz, and save recording to flash
python mission4_run.py --port COM8 --mode dataset --save-flash

# 3. Verify flash persistence & byte-exact CRC after unplugging/replugging
python mission2_board.py verify --port COM8

# 4. Run Mission 5 domain-shift sweep & nearest-centroid evaluation
python mission5_run.py --port COM8
```