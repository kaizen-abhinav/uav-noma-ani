# Deep-SIC for UAV NOMA-ANI Physical Layer Security (UAV NOMA-ANI-PLS)

MATLAB simulation and deep learning framework for securing UAV NOMA-ANI downlinks using a two-stage cascaded **Dilated 1D-ResNet + Squeeze-and-Excitation (SE) Attention** Deep-SIC receiver under full AD9361 RF hardware impairments.

## Key Features
- **Full AD9361 RF & Mobility Channel (`src/phy/`):** Rapp PA non-linearity, 12-bit DAC backoff (`0.70`), I/Q imbalance, 3-tap multipath fading with UAV Doppler (`0-30 m/s`), CFO (`+-450 Hz`), asynchronous frame arrival, and blind Zadoff-Chu synchronization.
- **Dilated 1D-ResNet + SE Receiver (`src/ml/build_deepsic_network.m`):** Two-stage Soft-SIC architecture (`541,716` params, `1.06 MB` FP16) with multi-scale dilated residual blocks (`dilation = 1, 2, 4, 8`) and SE channel attention.
- **Parallel CPU + GPU Streaming Trainer (`src/ml/train_deepsic_rtx_streaming.m`):** `parfor` waveform synthesis + `dlfeval`/`adamupdate` GPU training across **512,000 unique frames**.

## Benchmark Results (Full AD9361 RF + Blind Sync, v = 12 m/s, beta = 0.15)
| SNR | Classical SIC (Fair CFO) BER | Dilated 1D-ResNet+SE BER | Classical Rs_eff (bps/Hz) | Dilated 1D-ResNet+SE Rs_eff (bps/Hz) |
| :---: | :---: | :---: | :---: | :---: |
| **5 dB** | 0.2032 | **0.1697** | 0.0000 | **0.0377** |
| **10 dB** | 0.1356 | **0.0874** | 0.2390 | **0.6841** |
| **15 dB** | 0.0887 | **0.0468** | 0.6686 | **1.2681** |
| **20 dB** | 0.0741 | **0.0307 (-58.6%)** | 0.8234 | **1.5946 (+93.7%)** |
| **25 dB** | 0.0760 | **0.0331** | 0.8069 | **1.5403** |

- **RTX 4050 Latency:** **`66.2 us/frame`** burst throughput (`Batch=64`), **4.8x faster** than the `320.0 us` air-interface frame budget.

## Quick Start
```matlab
addpath(genpath(pwd));
p = get_sim_params();
[net, stats] = train_deepsic_rtx_streaming(p, 512000, 512);

