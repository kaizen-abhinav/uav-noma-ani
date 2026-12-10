# Deep-SIC for UAV NOMA-ANI Physical Layer Security (UAV NOMA-ANI-PLS)

MATLAB simulation and deep learning framework for securing UAV NOMA-ANI downlinks using a two-stage cascaded **Dilated 1D-ResNet + Squeeze-and-Excitation (SE) Attention** Deep-SIC receiver under active nonlinear AD9361 RF hardware impairments, genuine Zheng-Xiao Jakes LTV Doppler fading, and $N_t = 4$ MISO zero-key null-space beamforming. All figures (`Fig1`–`Fig8`), tables, and metrics are backed by a **single canonical dataset**: [`results/data/unified_paper_results.mat`](results/data/unified_paper_results.mat).

## Physical Assumptions & Scope
- **Unified Geometry, SNR Normalization & Worst-Case Eavesdroppers (`eve_sic = true`):** Both pipelines share the identical UAV-to-ground topology (`pos_users = [-120, 0; 45, 0]`, `pos_eves = [20, 15; -40, -35]`, `H_uav = 100 m`), $M = 2$ worst-case eavesdroppers modeled as a **distortionless TX-PA + RX SIC-capable capacity upper bound** (`max` wiretap rate per user over $E_1, E_2$, conservative for legitimate users), transmit SNR normalized to `mean(omega_users)`, and CFO bound `cfo_hz_max = 350 Hz`.
- **Two Distinct AN Physical Modes:**
  1. **MISO Zero-Key Null-Space AN ($N_t = 4 > K = 2$, `Fig 1/2/5/6`):** Constructs complex vector channels $\mathbf{h}_k \in \mathbb{C}^{4 \times 1}$, unit-norm beamformer $\|\mathbf{w}\|_2 = 1$, and SVD null-space precoder $\mathbf{W}_{\text{AN}} \in \mathbb{C}^{4 \times 2}$ ($\|\hat{\mathbf{H}}_{\text{leg}}\mathbf{W}_{\text{AN}}\|_F < 10^{-10}$, max `6.05e-19`), paired with closed-form $L=8$ Wiener Jakes CSI prediction (`compute_wiener_rho.m` / `predict_jakes_csi.m`, embedding pilot noise $\text{SNR}_p = 1/\sigma_e^2$ with zero double-counting).
  2. **SISO Keyed-AN Baseband SDR Mode ($N_t = 1$, `Fig 3/4/7/8`):** Single-antenna AD9361 waveform simulator where legitimate receivers regenerate $z_{\text{AN}}$ via a pre-shared PRNG key while passive Eves without the key experience full AN power.
- **Active Nonlinear Rapp PA & Jakes LTV Channel (`src/channel/apply_rf_impairments.m`):** $\sqrt{\text{sps}}$-compensated TX RMS drives the Rapp PA ($p = 2.0, A_{\text{sat}} = 0.85$) into active nonlinear compression (`PA_EVM = -22.78 dB`, `PA_comp = -0.730 dB`, `clipFrac = 0.1141%` QPSK; `PA_EVM = -23.88 dB`, `PA_comp = -0.593 dB`, `clipFrac = 0.0619%` 16-QAM), followed by TX/RX I/Q imbalance, Farrow fractional delay, 3-tap Zheng-Xiao Sum-of-Sinusoids Rayleigh fading (`generate_jakes_sos.m`) matching $J_0(2\pi f_D \Delta t)$, CFO (`±350 Hz`), and calibrated symbol $E_s/N_0$.
- **Oracle-Free Receivers & Calibrated Classical Baselines (`src/phy/`):** `txMeta` strictly contains only `{pilots, rrcFilt, z_ani, n_pilot, n_data, clipFrac}` with zero TX ground-truth leaks. Joint 4-tap Toeplitz LS pilot CFO (`estimate_pilot_cfo_4tap.m`) eliminates Zadoff-Chu chirp multipath bias (`293.3 -> 152.3 Hz`), and 3-pass soft `M^2` `dd_cfo_track.m` tracks full-RF Rayleigh `±350 Hz` CFO to **`44.3 Hz` median residual** (`118.4 Hz` RMSE under deep Rayleigh fades; `13.3 Hz` RMSE on deterministic `25 dB` flat AWGN). DoF-corrected Bayesian + James-Stein tap shrinkage in `lmmse_equalize_frame.m`, 2-component outlier-mixture $U_2$ likelihoods in `classical_sic_rx.m`, and calibrated deterministic RF+multipath excess variance eliminate receiver hierarchy inversions across $U_2$ BER, QPSK $R_{s,\text{eff}}$, and 16-QAM sum GMI ($\ge 15\text{ dB}$) and satisfy `GMI(s=1) >= BSC_MI` everywhere against natively trained **Dilated 1D-ResNet + SE** models (`deepsic_net.mat` QPSK, `deepsic_net_16qam.mat` 16-QAM with non-overlapping $\alpha_1 = 0.92$).
- **Exact Uncalibrated (`s = 1`) Empirical BICM-GMI (`src/phy/compute_empirical_gmi.m`):** Evaluates exact `s = 1` GMI for both $U_1$ and $U_2$ with zero test-set temperature fitting. Across all benchmarks, Deep-SIC matches exact Joint-ML on high-power $U_1$ BER while outperforming all three classical receivers on SIC-impaired $U_2$ BER and on sum GMI / empirical secrecy under nonlinear PA + Doppler.

## Programmatic Complexity & GPU Latency
- **QPSK Model (`deepsic_net.mat`):** `541,716` params (`1,058.0 KB` FP16 / `2,116.1 KB` FP32), `82.44 MMACs`, `164.88 MFLOPs` (`2*MAC`; `165.58 MFLOPs` total).
- **16-QAM Model (`deepsic_net_16qam.mat`):** `542,616` params (`1,059.8 KB` FP16 / `2,119.6 KB` FP32), `82.58 MMACs`, `165.17 MFLOPs` (`2*MAC`; `165.87 MFLOPs` total).
- **Single-Frame GPU Inference Latency (`Batch=1`, NVIDIA GeForce RTX 4050 Laptop GPU):** **`3.922 ms/frame`** (`3,921.9 us` for a `320 us` air frame). Single-frame real-time operation (`< 320 us`) on edge hardware requires TensorRT FP16/INT8 acceleration (`>12x` speedup over MATLAB RTX 4050 `Batch=1`) or packet-pipelined batching.
- **Batched GPU Throughput (`Batch=64`, `20.48 ms` buffering window):** **`67.1 us/frame`** amortized.
- *(ADALM-Pluto / NVIDIA Jetson HIL hardware deployment is future work; all benchmarks below are measured on the calibrated MATLAB GPU/CPU simulation pipeline.)*

## Unified Benchmark Results (`v = 12 m/s`, `beta = 0.15`, 1,000 frames/point)
### QPSK (`alpha_1 = 0.75`, Uncalibrated `s = 1` GMI, `eve_sic = true`, $M = 2$ Eves)
| SNR | Sync % | $U_1$ BER (ZF / LM / JML / Deep) | $U_2$ BER (ZF / LM / JML / Deep) | Deep GMI ($U_1$ / $U_2$) | $R_{s,\text{eff}}$ (ZF / LM / JML / Deep) bps/Hz |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5 dB** | 90.9% (`0.9085`) | 0.2697 / 0.2697 / 0.2682 / 0.2695 | 0.3733 / 0.3724 / 0.3566 / **0.3542** | 0.509 / 0.268 | 0.0000 / 0.0000 / 0.0000 / **0.0000** |
| **10 dB** | 97.2% (`0.9725`) | 0.1917 / 0.1914 / 0.1872 / 0.1882 | 0.2960 / 0.2948 / 0.2764 / **0.2713** | 0.874 / 0.563 | 0.0000 / 0.0000 / 0.0000 / **0.0000** |
| **15 dB** | 99.4% (`0.9940`) | 0.1268 / 0.1251 / 0.1163 / 0.1166 | 0.2057 / 0.2002 / 0.1709 / **0.1645** | 1.235 / 1.029 | 0.0000 / 0.0000 / 0.0000 / **0.0000** |
| **20 dB** | 99.9% (`0.9985`) | 0.0819 / 0.0773 / 0.0661 / 0.0663 | 0.1285 / 0.1179 / 0.0907 / **0.0838** | 1.539 / 1.472 | 0.0000 / 0.0000 / 0.1092 / **0.3373** |
| **25 dB** | 100.0% (`1.0000`) | 0.0491 / 0.0418 / 0.0299 / **0.0298** | 0.0887 / 0.0702 / 0.0510 / **0.0430** | 1.771 / 1.719 | 0.1880 / 0.3310 / 0.6167 / **0.7741** |

### Native 16-QAM (`alpha_1 = 0.92`, `v = 12 m/s`, `beta = 0.15`, `s = 1` GMI)
| SNR | Sync % | $U_1$ BER (ZF / LM / JML / Deep) | $U_2$ BER (ZF / LM / JML / Deep) | Sum GMI (ZF / LM / JML / Deep) bps/Hz |
| :---: | :---: | :---: | :---: | :---: |
| **10 dB** | 97.7% (`0.9765`) | 0.2617 / 0.2623 / 0.2564 / **0.2550** | 0.4621 / 0.4616 / 0.4480 / **0.4476** | 1.123 / 1.104 / 1.219 / **1.294** |
| **15 dB** | 99.7% (`0.9965`) | 0.2041 / 0.2029 / 0.1970 / **0.1960** | 0.4317 / 0.4277 / 0.4102 / **0.4068** | 1.656 / 1.664 / 1.761 / **1.965** |
| **20 dB** | 100.0% | 0.1520 / 0.1476 / 0.1425 / **0.1412** | 0.3784 / 0.3615 / 0.3455 / **0.3374** | 2.323 / 2.402 / 2.529 / **2.897** |
| **25 dB** | 100.0% (`0.9995`) | 0.1206 / 0.1120 / 0.1086 / **0.1064** | 0.3305 / 0.2925 / 0.2796 / **0.2653** | 2.888 / 3.110 / 3.300 / **3.781** |
| **30 dB** | 100.0% | 0.1019 / 0.0890 / 0.0860 / **0.0843** | 0.2973 / 0.2391 / 0.2298 / **0.2066** | 3.290 / 3.657 / 3.876 / **4.520** |
| **35 dB** | 100.0% | 0.0904 / 0.0744 / 0.0716 / **0.0701** | 0.2760 / 0.2082 / 0.1991 / **0.1737** | 3.524 / 3.969 / 4.199 / **4.949** |

## Quick Start & Reproducibility
```matlab
addpath(genpath(pwd));
run_all_paper_results();  % Generates unified_paper_results.mat and Fig1-Fig8 (.png + .pdf)
run_all_tests();          % Runs the 11-test physical, DSP, ML, freshness, and GMI>=BSC suite
```
