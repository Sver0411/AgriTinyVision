# AgriTinyVision

**English** | [简体中文](README.zh-CN.md)

[![Paper PDF](https://img.shields.io/badge/Paper-COMPAG%20Manuscript%20(PDF)-b31b1b?style=flat-square)](research/field-edge-audit/paper/manuscript_compag.pdf)
[![BASA Accuracy](https://img.shields.io/badge/Cross--Orchard%20BASA-73.50%25%20Bal.%20Acc.%20(Top%20of%2017)-16a34a?style=flat-square)](#results)
[![ESP32-S3 Silicon](https://img.shields.io/badge/ESP32--S3%20INT8-527.8%20ms%20%2B%20134%20%C2%B5s%20C99-0284c7?style=flat-square)](#results)
[![RAM Budget](https://img.shields.io/badge/BASA%20C99%20RAM-1%2C836%20B%20%C2%B7%200%20B%20PSRAM%20Delta-b9770e?style=flat-square)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

**AgriTinyVision keeps tiny crop-disease vision models accurate on ESP32-S3 orchard cameras when lighting or farms change — running `INT8` MobileNetV2 (`527.8 ms`) plus a `134 µs` / `1,836 B` RAM C99 edge-adaptation runtime (`BASA`) under tight wireless upload budgets.**

[How It Works](#how-it-works) · [Results](#results) · [Quick Start](#quick-start) · [COMPAG Paper (PDF)](research/field-edge-audit/paper/manuscript_compag.pdf)

---

## Why This Matters

Deploying low-power orchard cameras to screen leaf disease faces two colliding constraints in the field:

- **Models trained in one farm lose accuracy in another.** Changes in sunlight, leaf variety, and background cause fixed factory models to degrade quickly on new orchards.
- **Wireless upload budgets are tight, and MCUs run quantized `INT8`.** A battery-powered camera cannot send every photo to the cloud — it has to choose wisely between spending bytes to get a few local leaves labeled (to adapt its tiny on-device head) vs. sending uncertain frames to a cloud model. Worse, `INT8` quantization on microcontrollers reverses up to **13/45** router rankings compared to desktop `FP32`.

---

## How It Works

AgriTinyVision combines an ESP32-S3 `INT8` vision pipeline with **`BASA` (Budget-Amortized Source-Anchored Adaptation)** on one shared byte budget:

- **Quality filter + three-state screening.** Rejects blurry or poorly exposed frames up front (`UNKNOWN`) before running the frozen `MobileNetV2 160×160 INT8` backbone (`ESP-DL`).
- **Source-anchored small-sample adaptation (`ASAR`).** Anchors the adapted classifier head to the pretrained factory direction so even a handful of labeled orchard photos improves accuracy without overfitting, packed into a **`1,294 B` `EQ01`** over-the-air head update.
- **Causal rolling deferral gate.** Tracks a 64-frame rolling confidence percentile to decide locally which uncertain frames deserve scarce cloud-review bytes — running in **`134 µs`** and **`1,836 B`** RAM on ESP32-S3 (`0.025%` of backbone time).
- **SHA-256 verified USB camera web console.** Verifies on-chip model hashes and quantization scales before streaming live frames or collecting field data.

![BASA End-to-End Architecture and Unified Byte Ledger](research/field-edge-audit/paper/figures/compag_basa_arch.png)

---

## Results

Audited across **3 decontaminated apple-leaf orchards** (Cornell, Kashmir, date-split Latvia), **3 edge vision pipelines** (MobileNetV2 FP32, ESP32-S3 INT8 replay, MobileNetV4-Conv-Small), **16 baselines**, and **live ESP32-S3 N16R8 hardware**:

| Benchmark | `BASA` / AgriTinyVision | Key Comparison |
|---|---|---|
| **36 primary 25%-uplink cross-orchard settings** | **73.50%** mean balanced accuracy (`74.49%` prepaid · `72.52%` earned) | **Highest of all 17 methods**: **+1.5 to +5.4 pp** over 13 fixed-cap baselines & **+1.1 to +1.4 pp** over budget-clamped baselines under earned credit |
| **Tight 10% uplink vs. abundant 50% boundary** | **70.49%** at 10% uplink (**+1.09 pp** vs. `Clamped-CE`) | Cleanly documents the 50% abundant-uplink crossover (`Clamped-CE` `75.56%` vs. `BASA` `75.29%`) |
| **ESP32-S3 `INT8` quantization audit** | Up to **13/45** router rank reversals vs. desktop `FP32` | Proves deferral routers must be audited on quantized activations |
| **Live ESP32-S3 N16R8 silicon runtime** | Backbone **527.8 ms** (`500/500` frames, `0` restarts) · C99 **134 µs** · **1,836 B** RAM | **0 B** PSRAM growth · **0/16** silicon & **0/81,180** host C99 bit mismatches |
| **External PlantDoc field subset (60 images)** | **88.3%** binary accuracy · **95.0%** coverage · **89.5%** accepted acc. | `9/10` controlled lighting/blur/noise probes match between ONNX FP32 and physical ESP32-S3 |

![BASA Main Cross-Orchard and Funding-Schedule Comparison](research/field-edge-audit/paper/figures/compag_main_comparison.png)

![ESP32-S3 INT8 Quantization Router Rank Reversals](research/field-edge-audit/paper/figures/compag_precision_ranks.png)

Full tables, ablations, and hardware validation reports are in [research/field-edge-audit/paper/manuscript_compag.pdf](research/field-edge-audit/paper/manuscript_compag.pdf) and [reports/HARDWARE_V02.md](reports/HARDWARE_V02.md).

---

## Quick Start

Requires **Python 3.10+** (and **ESP-IDF 5.4.4** / **ESP-DL 3.3.13** for flashing ESP32-S3 hardware):

```bash
# 1. Verify BASA cross-orchard experiments, clamped baselines, and C99 parity
cd research/field-edge-audit
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/clamped_baselines.py

# 2. Train, export ONNX & quantize MobileNetV2 160 INT8 (from repo root)
python -m pip install -e '.[dev]' esp-ppq
python -m agritinyvision train --config configs/train_mobilenetv2_160.yaml --output runs/baseline160
python -m agritinyvision export --checkpoint runs/baseline160/best.pt --format onnx
python -m agritinyvision quantize --checkpoint runs/baseline160/best.pt --model runs/baseline160/tinyvision.onnx
```

| Path | Contents |
|---|---|
| `agritinyvision/` | Core training, ONNX export, ESP-PPQ `INT8` quantization, and SHA-256 verified USB camera Web console |
| `firmware_example/` | ESP-IDF 5.4.4 / ESP-DL 3.3.13 ESP32-S3 camera inference & quality-gate firmware |
| `research/field-edge-audit/` | **BASA** manuscript ([manuscript_compag.pdf](research/field-edge-audit/paper/manuscript_compag.pdf)), unified byte-ledger benchmarks, C99 reference (`c_reference/`), and ESP32-S3 silicon benchmark (`esp32s3_bench/`) |
| `docs/` & `reports/` | Hardware setup guides, field validation summaries, and quantization probe reports |

---

## License & Research Stack

Released under the [MIT License](LICENSE) (external datasets and pretrained weights retain their original licenses).

Part of a 4-layer AIoT & CPS research stack: **L1** [ShiftProof-CSI](https://github.com/Sver0411/ShiftProof-CSI) · [SensorTrust](https://github.com/Sver0411/SensorTrust) | **L2** [TAIS](https://github.com/Sver0411/TAIS) · [AdaptiveSense](https://github.com/Sver0411/AdaptiveSense) | **L3** [PQ-Slipstream](https://github.com/Sver0411/PQ-Slipstream) · [IoT-MPQUIC-Scheduler](https://github.com/Sver0411/IoT-MPQUIC-Scheduler) · [NetAdapt-IoT](https://github.com/Sver0411/NetAdapt-IoT) · [sqrtw-aoi-csit-artifacts](https://github.com/Sver0411/sqrtw-aoi-csit-artifacts) | **L4** **AgriTinyVision** · [SafeAge-ROS2](https://github.com/Sver0411/SafeAge-ROS2) · [EdgeFaultLab](https://github.com/Sver0411/EdgeFaultLab)
