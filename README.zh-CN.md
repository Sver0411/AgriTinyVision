# AgriTinyVision

[English](README.md) | **简体中文**

[![论文 PDF](https://img.shields.io/badge/%E8%AE%BA%E6%96%87-COMPAG%20%E6%89%8B%E7%A8%BF%20(PDF)-b31b1b?style=flat-square)](research/field-edge-audit/paper/manuscript_compag.pdf)
[![跨果园 BASA](https://img.shields.io/badge/%E8%B7%A8%E6%9E%9C%E5%9B%AD%20BASA-73.50%25%20%E5%B9%B3%E8%A1%A1%E5%87%86%E7%A1%AE%E7%8E%87%20(17%20%E6%B3%95%E7%AC%AC%E4%B8%80)-16a34a?style=flat-square)](#核心实测效果)
[![ESP32-S3 实机](https://img.shields.io/badge/ESP32--S3%20INT8-527.8%20ms%20%2B%20134%20%C2%B5s%20C99-0284c7?style=flat-square)](#核心实测效果)
[![C99 内存占用](https://img.shields.io/badge/BASA%20C99%20%E5%86%85%E5%AD%98-1%2C836%20B%20%C2%B7%200%20B%20PSRAM%20%E5%A2%9E%E9%95%BF-b9770e?style=flat-square)](#核心实测效果)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

**AgriTinyVision 让部署在 ESP32-S3 果园相机上的微型病害识别模型在换果园、换光照时依然保持高准确率——芯片实跑 `INT8` MobileNetV2（`527.8 ms`）配合 `134 µs` / `1,836 B` RAM 的 C99 边缘自适应引擎（`BASA`），严控无线上传流量。**

[工作原理](#工作原理) · [核心实测效果](#核心实测效果) · [快速开始](#快速开始) · [COMPAG 论文 PDF](research/field-edge-audit/paper/manuscript_compag.pdf)

---

## 解决什么问题

把低功耗果园相机搬到田间做叶片病害筛查，有两个绕不开的现实冲突：

- **换一片果园，模型精度就掉。** 光照、品种和背景一变，出厂固定模型很快水土不服。
- **无线上传流量极贵，且单片机只能跑 `INT8` 量化。** 电池相机不可能把每张图都传云端，必须精打细算：是花一点流量传少量本地叶片请专家标注来微调本地分类头，还是把拿不准的照片转给云端判别？更关键的是，ESP32-S3 的 `INT8` 量化会让多达 **13/45** 对云边路由策略排名相对桌面 `FP32` 发生反转。

---

## 工作原理

AgriTinyVision 把 ESP32-S3 `INT8` 端侧视觉流水线与 **`BASA`（预算摊销源锚定边缘自适应）**统一到同一本字节账本里：

- **成像质检 + 三态输出。** 模糊、过曝或欠曝照片在推理前直接拦截返回 `UNKNOWN`，合格图像再进入冻结的 `MobileNetV2 160×160 INT8` 主干网络（`ESP-DL`）。
- **源锚定小样本微调（`ASAR`）。** 把新果园的小样本更新锚定到出厂分类方向上，防止少量标注过拟合，并打包成仅 **`1,294 B` 的 `EQ01`** 空中微调头直接下发到单片机。
- **因果滑动分位云边门控。** 用 64 帧滑动置信度分位实时决定哪些疑难图像值得消耗云端额度——在 ESP32-S3 上仅增 **`134 µs`**（主干耗时的 `0.025%`）与 **`1,836 B`** 常驻内存。
- **SHA-256 校验 USB 网页采集台。** 推流前先校验板载模型哈希与量化指数，支持田间无损采图与标注回流。

![BASA 端到端架构与统一字节账本](research/field-edge-audit/paper/figures/compag_basa_arch.png)

---

## 核心实测效果

在 **3 个去污跨果园苹果叶数据集**（Cornell、Kashmir、按日期切分的 Latvia）、**3 套端侧视觉流水线**、**16 种基线方法**以及 **ESP32-S3 N16R8 实机芯片**上完成全面审计：

| 测试项 | `BASA` / AgriTinyVision | 关键对比 |
|---|---|---|
| **36 组 25% 预算跨果园主实验** | **73.50%** 平均平衡准确率（预付 `74.49%` · 渐进额度 `72.52%`） | **全部 17 种方法第一**：超 13 种固定上限基线 **+1.5 至 +5.4 pp**，渐进额度下超预算钳制基线 **+1.1 至 +1.4 pp** |
| **极紧 10% 与宽松 50% 预算边界** | 10% 极紧预算达 **70.49%**（超 `Clamped-CE` **+1.09 pp**） | 清晰标明 50% 宽松预算交叉边界（`Clamped-CE` `75.56%` vs. `BASA` `75.29%`） |
| **ESP32-S3 `INT8` 量化路由审计** | 多达 **13/45** 对路由策略相对 `FP32` 发生排名反转 | 证实端侧路由必须在真实量化激活上选型 |
| **ESP32-S3 N16R8 实机运行** | 主干 **527.8 ms**（连跑 `500/500` 帧零重启）· C99 **134 µs** · **1,836 B** RAM | **0 B** PSRAM 增长 · 芯片 `0/16` 与主机 `0/81,180` 逐位零误差 |
| **外部 PlantDoc 田间子集（60 图）** | **88.3%** 二分类准确率 · **95.0%** 覆盖 · **89.5%** 采纳准确率 | 10 项光照/模糊/噪声对照探针中 `9/10` 门控状态与 ONNX FP32 一致 |

![BASA 跨果园与不同预算拨付模式主对比结果](research/field-edge-audit/paper/figures/compag_main_comparison.png)

![ESP32-S3 INT8 量化导致的路由策略排名反转审计](research/field-edge-audit/paper/figures/compag_precision_ranks.png)

完整数据表、消融实验与硬件实测报告见 [COMPAG 论文 PDF](research/field-edge-audit/paper/manuscript_compag.pdf) 与 [reports/HARDWARE_V02.md](reports/HARDWARE_V02.md)。

---

## 快速开始

依赖 **Python 3.10+**（烧录 ESP32-S3 需 **ESP-IDF 5.4.4** 与 **ESP-DL 3.3.13**）：

```bash
# 1. 复现 BASA 跨果园实验、预算钳制基线与 C99 一致性测试
cd research/field-edge-audit
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/clamped_baselines.py

# 2. 训练、导出 ONNX 并量化 MobileNetV2 160 INT8（在仓库根目录运行）
python -m pip install -e '.[dev]' esp-ppq
python -m agritinyvision train --config configs/train_mobilenetv2_160.yaml --output runs/baseline160
python -m agritinyvision export --checkpoint runs/baseline160/best.pt --format onnx
python -m agritinyvision quantize --checkpoint runs/baseline160/best.pt --model runs/baseline160/tinyvision.onnx
```

| 目录 | 说明 |
|---|---|
| `agritinyvision/` | 训练、ONNX 导出、ESP-PPQ `INT8` 量化及带 SHA-256 校验的 USB 相机网页控制台 |
| `firmware_example/` | ESP-IDF 5.4.4 / ESP-DL 3.3.13 ESP32-S3 相机推理与图像质检固件 |
| `research/field-edge-audit/` | **BASA** 论文（[manuscript_compag.pdf](research/field-edge-audit/paper/manuscript_compag.pdf)）、统一字节账本实验、C99 参考实现与 ESP32-S3 实机基准 |
| `docs/` & `reports/` | 硬件部署指南、田间验证总结与量化探针报告 |

---

## 开源协议与研究体系

代码与文档采用 [MIT License](LICENSE) 开源（外部数据集与预训练权重沿用原始协议）。

属于四层 AIoT 与 CPS 研究体系的 **L4 · 边缘 AI 与 CPS 验证层**：**L1** [ShiftProof-CSI](https://github.com/Sver0411/ShiftProof-CSI) · [SensorTrust](https://github.com/Sver0411/SensorTrust) | **L2** [TAIS](https://github.com/Sver0411/TAIS) · [AdaptiveSense](https://github.com/Sver0411/AdaptiveSense) | **L3** [PQ-Slipstream](https://github.com/Sver0411/PQ-Slipstream) · [IoT-MPQUIC-Scheduler](https://github.com/Sver0411/IoT-MPQUIC-Scheduler) · [NetAdapt-IoT](https://github.com/Sver0411/NetAdapt-IoT) · [sqrtw-aoi-csit-artifacts](https://github.com/Sver0411/sqrtw-aoi-csit-artifacts) | **L4** **AgriTinyVision** · [SafeAge-ROS2](https://github.com/Sver0411/SafeAge-ROS2) · [EdgeFaultLab](https://github.com/Sver0411/EdgeFaultLab)
