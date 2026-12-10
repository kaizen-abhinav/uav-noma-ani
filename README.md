# Deep-SIC for UAV NOMA-ANI Physical Layer Security (UAV NOMA-ANI-PLS)

MATLAB simulation, deep learning, and over-the-air (OTA) SDR testbed framework for securing UAV NOMA-ANI downlinks using a two-stage cascaded **Dilated 1D-ResNet + Squeeze-and-Excitation (SE) Attention** Deep-SIC receiver under active nonlinear AD9361 RF hardware impairments, Zheng-Xiao Jakes LTV Doppler fading, and $N_t = 4$ MISO zero-key null-space beamforming. All paper figures (`Fig1`–`Fig8`), tables, and metrics are backed by a **single canonical dataset**: [`results/data/unified_paper_results.mat`](results/data/unified_paper_results.mat).

---

## Repository Layout

| Directory / Entrypoint | Purpose |
| :--- | :--- |
| [`config/`](config/get_sim_params.m), [`src/`](src/), [`tests/`](tests/run_all_tests.m), [`results/`](results/data/unified_paper_results.mat), [`run_all_paper_results.m`](run_all_paper_results.m) | **Frozen v3.0 core engine**, pre-trained native QPSK/16-QAM Deep-SIC models, `Fig1`–`Fig8` generators, and 11-test physical/DSP/ML integrity suite. |
| [`docs/`](docs/01_system_model_and_math.md) | Mathematical formulation ([01_system_model_and_math.md](docs/01_system_model_and_math.md)), verification/HIL notes ([03_verification_and_hil_guide.md](docs/03_verification_and_hil_guide.md)), and manuscript draft ([IEEE_Manuscript_Draft.md](docs/IEEE_Manuscript_Draft.md)). |
| [`ota/`](ota/ota_config.m) | Two-laptop NI USRP-2901 (`B210`) point-to-point calibration (`50 kHz` CW trim), continuous TX streaming, dual-channel RX capture, and offline/air evaluation. |
| [`testing/`](testing/run_local_sim_demo.m) | Isolated 3-node dual-backend (`"sim"` / `"hw"`) real-time testbed for **Laptop A (TX USRP)**, **Laptop B (Dual-Ch RX USRP + Orchestrator)**, and **Laptop C (ADALM-PLUTO Passive Eve / Active Jammer)** with an 8-panel live dashboard and automated 7-regime IEEE exporter. |

---

## Core Engine (`v3.0`): Physical Assumptions & Scope
- **Unified Geometry, SNR Normalization & Worst-Case Eavesdroppers (`eve_sic = true`):** Both analytical and baseband pipelines share the UAV-to-ground topology (`pos_users = [-120, 0; 45, 0]`, `pos_eves = [20, 15; -40, -35]`, `H_uav = 100 m`), $M = 2$ worst-case eavesdroppers modeled as a **distortionless TX-PA + RX SIC-capable capacity upper bound** (`max` wiretap rate per user over $E_1, E_2$, conservative for legitimate users), transmit SNR normalized to `mean(omega_users)`, and CFO bound `cfo_hz_max = 350 Hz`.
- **Two Distinct AN Physical Modes:**
  1. **MISO Zero-Key Null-Space AN ($N_t = 4 > K = 2$, `Fig 1/2/5/6`):** Constructs complex vector channels $\mathbf{h}_k \in \mathbb{C}^{4 \times 1}$, unit-norm beamformer $\|\mathbf{w}\|_2 = 1$, and SVD null-space precoder $\mathbf{W}_{\text{AN}} \in \mathbb{C}^{4 \times 2}$ ($\|\hat{\mathbf{H}}_{\text{leg}}\mathbf{W}_{\text{AN}}\|_F < 10^{-10}$, max `6.05e-19`), paired with closed-form $L=8$ Wiener Jakes CSI prediction (`compute_wiener_rho.m` / `predict_jakes_csi.m`, embedding pilot noise $\text{SNR}_p = 1/\sigma_e^2$ with zero double-counting).
  2. **SISO Keyed-AN Baseband SDR Mode ($N_t = 1$, `Fig 3/4/7/8` & OTA/Testbed):** Single-antenna AD9361 waveform pipeline where legitimate receivers regenerate $z_{\text{AN}}$ via a pre-shared PRNG key while passive Eves without the key experience full AN power.
- **Active Nonlinear Rapp PA & Jakes LTV Channel (`src/channel/apply_rf_impairments.m`):** $\sqrt{\text{sps}}$-compensated TX RMS drives the Rapp PA ($p = 2.0, A_{\text{sat}} = 0.85$) into active nonlinear compression (`PA_EVM = -22.78 dB`, `PA_comp = -0.730 dB`, `clipFrac = 0.1141%` QPSK; `PA_EVM = -23.88 dB`, `PA_comp = -0.593 dB`, `clipFrac = 0.0619%` 16-QAM), followed by TX/RX I/Q imbalance, Farrow fractional delay, 3-tap Zheng-Xiao Sum-of-Sinusoids Rayleigh fading (`generate_jakes_sos.m`) matching $J_0(2\pi f_D \Delta t)$, CFO (`±350 Hz`), and calibrated symbol $E_s/N_0$.
- **Oracle-Free Receivers & Calibrated Classical Baselines (`src/phy/`):** `txMeta` strictly contains only `{pilots, rrcFilt, z_ani, n_pilot, n_data, clipFrac}` with zero TX ground-truth leaks. Joint 4-tap Toeplitz LS pilot CFO (`estimate_pilot_cfo_4tap.m`) eliminates Zadoff-Chu chirp multipath bias (`293.3 -> 152.3 Hz`), and 3-pass soft `M^2` `dd_cfo_track.m` tracks full-RF Rayleigh `±350 Hz` CFO to **`44.3 Hz` median residual** (`118.4 Hz` RMSE under deep Rayleigh fades; `13.3 Hz` RMSE on deterministic `25 dB` flat AWGN). DoF-corrected Bayesian + James-Stein tap shrinkage in `lmmse_equalize_frame.m`, 2-component outlier-mixture $U_2$ likelihoods in `classical_sic_rx.m`, and calibrated deterministic RF+multipath excess variance eliminate receiver hierarchy inversions across $U_2$ BER, QPSK $R_{s,\text{eff}}$, and 16-QAM sum GMI ($\ge 15\text{ dB}$) and satisfy `GMI(s=1) >= BSC_MI` everywhere against natively trained **Dilated 1D-ResNet + SE** models (`deepsic_net.mat` QPSK, `deepsic_net_16qam.mat` 16-QAM with non-overlapping $\alpha_1 = 0.92$).
- **Exact Uncalibrated (`s = 1`) Empirical BICM-GMI (`src/phy/compute_empirical_gmi.m`):** Evaluates exact `s = 1` GMI for both $U_1$ and $U_2$ with zero test-set temperature fitting.

## Programmatic Complexity & GPU Latency
- **QPSK Model (`deepsic_net.mat`):** `541,716` params (`1,058.0 KB` FP16 / `2,116.1 KB` FP32), `82.44 MMACs`, `164.88 MFLOPs` (`2*MAC`; `165.58 MFLOPs` total).
- **16-QAM Model (`deepsic_net_16qam.mat`):** `542,616` params (`1,059.8 KB` FP16 / `2,119.6 KB` FP32), `82.58 MMACs`, `165.17 MFLOPs` (`2*MAC`; `165.87 MFLOPs` total).
- **Single-Frame GPU Inference Latency (`Batch=1`, NVIDIA GeForce RTX 4050 Laptop GPU):** **`3.922 ms/frame`** (`3,921.9 us` for a `320 us` air frame). Single-frame real-time operation (`< 320 us`) on edge hardware requires TensorRT FP16/INT8 acceleration (`>12x` speedup over MATLAB RTX 4050 `Batch=1`) or packet-pipelined batching.
- **Batched GPU Throughput (`Batch=64`, `20.48 ms` buffering window):** **`67.1 us/frame`** amortized.

## Unified Paper Benchmark Results (`v = 12 m/s`, `beta = 0.15`, 1,000 frames/point)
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

---

## Quick Start: Core Simulation & Integrity Suite
```matlab
addpath(genpath(pwd));
run_all_paper_results();  % Generates unified_paper_results.mat and Fig1-Fig8 (.png + .pdf)
run_all_tests();          % Runs the 11-test physical, DSP, ML, freshness, and GMI>=BSC suite
```

---

## Point-to-Point NI USRP-2901 OTA Scripts (`ota/`)
Standalone two-laptop SDR capture scripts operating at `fc = 2.478 GHz` (alt `5.805 GHz`), `masterClockRate = 16e6`, `interpDecimFactor = 8` (`fs = 2.0 MSPS`):
1. **CW Crystal CFO Calibration:**
   - **TX Laptop:** `addpath('ota'); ota_cw_trim_tx();` streams a continuous `50 kHz` CW tone (`Gain = 45`, `ChannelMapping = 1`) with an `onCleanup` release guard.
   - **RX Laptop:** `addpath('ota'); ota_cw_trim_rx();` captures `N = 65536` samples on `RX2` (`Gain = 25`), estimates offset via Hann FFT + parabolic refinement, and writes `ota/ota_cfo_trim.mat` (`staticCfoTrimHz`).
2. **NOMA-ANI Streaming & Burst Evaluation:**
   - **TX Laptop:** `ota_tx_stream()` builds `nFrames = 50` deterministic frames (`rng(9001, 'twister')`, Re/Im component peaks normalized within `[-0.95, 0.95]`, `guardLen = 128`, `frameLen = 789`), saves `ota/ota_tx_groundtruth.mat`, and streams continuously via `comm.SDRuTransmitter` (`EnableBurstMode = false`, `Gain = 50`). Pass `ota_tx_stream(500)` for a bounded self-test.
   - **RX Laptop:** `ota_rx_capture_and_eval()` captures `60` contiguous dual-channel bursts (`ChannelMapping = [1 2]`, `CenterFrequency = fc + staticCfoTrimHz`), verifies `overruns == 0` and ADC headroom `[0.15, 0.85]`, saves `ota/ota_rx_capture.mat`, and evaluates `1-Tap ZF`, `Multi-Tap LMMSE Hard-SIC`, `DD-CFO + Joint-ML`, and `Deep-SIC` BER & GMI.

---

## 3-Node Live Testbed & Automated Stress Suite (`testing/`)

### Prerequisites
- **MATLAB:** Tested on MATLAB `R2026b` with *Communications Toolbox*, *DSP System Toolbox*, *Signal Processing Toolbox*, *Deep Learning Toolbox*, *Statistics and Machine Learning Toolbox*, and *Parallel Computing Toolbox*.
- **Hardware Support Packages (`"hw"` mode only):**
  - *Communications Toolbox Support Package for USRP Radio* on **Laptop A** & **Laptop B**.
  - *Communications Toolbox Support Package for Analog Devices ADALM-PLUTO Radio* on **Laptop C** (`comm.SDRRxPluto` / `comm.SDRTxPluto`).

### Node Architecture & Radio Mapping
| Node | Hardware (`"hw"` mode) | Role & Script | Config File |
| :--- | :--- | :--- | :--- |
| **Laptop A (Alice TX)** | NI USRP-2901 (`B210`, `SerialNum='3273224'`, `Ch1 TX/RX`, `EnableBurstMode=false`, `2.0 MSPS`) | Continuous NOMA-ANI TX + UDP control ACK + optional TX-emulated Jakes HIL Doppler ([run_tx_live.m](testing/transmitter/run_tx_live.m)) | [transmitter/live_params.json](testing/transmitter/live_params.json) |
| **Laptop B (Bob RX)** | NI USRP-2901 (`B210`, `SerialNum='327322E'`, `Ch1 = U2 Strong [62 dB]`, `Ch2 = U1 Weak [56 dB]`, `EnableBurstMode=true, NumFramesInBurst=1`) | 8-panel real-time benchmark dashboard (`~5 Hz`, `historyCycles=500` ring buffer) ([run_rx_live.m](testing/receiver/run_rx_live.m)) + 7-regime orchestrator ([run_campaign_master.m](testing/receiver/run_campaign_master.m)) | [receiver/live_params.json](testing/receiver/live_params.json) |
| **Laptop C (Node C)** | ADALM-PLUTO (`usb:0`, `2.478 GHz`, `2.0 MSPS`) | Dual-mode: Blind Passive Eve (no `z_ani`, `beta_ani=0` LLR calibration, single-channel fast path) **or** Active Jammer (`barrage` / `chirp` / `cw_pilot` at `0.35` RMS, RF gain stepped by `jammer_ref_gain_db + jsr_db`) ([run_eve_jammer_live.m](testing/eavesdropper/run_eve_jammer_live.m)) | [eavesdropper/live_params.json](testing/eavesdropper/live_params.json) |

### 1. Single-Laptop Verification (`"sim"` Backend, No Radios Required)
```matlab
addpath('testing');
run_local_sim_demo();
```
This runs:
1. Sub-second `watch_live_params` JSON hot-reload check and non-blocking `udp_testbed_bus` JSON round-trip check.
2. Lightweight HIL TX Doppler check (`apply_hil_doppler.m`: `3.570 ms/cycle` vs. `19.725 ms` cycle budget at `30 m/s`, `maxCompPk <= 0.95`).
3. Live 3-node loop (`Alice TX` + `Bob 8-panel RX` + `Node C Passive Eve` $\rightarrow$ `Active Chirp Jammer` switch) demonstrating non-inflation secrecy gating (`SecGap = NaN` during jamming/offline Eve).
4. Automated 7-regime mini campaign (`run_campaign_master('sim')`) + IEEE figure/table export ([export_publication_suite.m](testing/analysis/export_publication_suite.m)), generating `PubFig1`–`PubFig6` (`.pdf` + `600-DPI .png` under [`testing/results/figures/`](testing/results/figures/PubFig1_SecrecyGap_and_SOP_vs_Beta.png)) and [`testing/results/results_table.tex`](testing/results/results_table.tex).

### 2. Multi-Laptop Over-the-Air Runbook (`"hw"` Backend)
1. **Calibrate Crystal CFO Trims (one-time per session/warm-up):**
   - Run `ota_cw_trim_tx` on Laptop A (`3273224`).
   - Run `ota_cw_trim_rx` on Laptop B (`327322E`) to write `ota/ota_cfo_trim.mat` (`staticCfoTrimHz`).
   - Run `calibrate_pluto_cfo` ([calibrate_pluto_cfo.m](testing/eavesdropper/calibrate_pluto_cfo.m)) on Laptop C (`usb:0`) to write `testing/eavesdropper/ota_pluto_cfo_trim.mat` (`plutoCfoTrimHz`).
2. **Configure LAN IPs & `"hw"` Mode:**
   In all three `live_params.json` files, set `"backend": "hw"` and populate `"hw_hosts"` with the real LAN IPs of Laptop A (`tx_host`), Laptop B (`rx_host`), and Laptop C (`eve_host`). Default UDP ports: TX control `51001`, Eve telemetry `51002`, Eve control `51004`, campaign ACKs `51005`.
3. **Interactive Live Monitoring (~0.5 s Zero-Restart Hot-Reload):**
   - Laptop A: `addpath('testing'); run_tx_live();`
   - Laptop C: `addpath('testing'); run_eve_jammer_live();`
   - Laptop B: `addpath('testing'); run_rx_live();`
   - Edit any parameter in `live_params.json` on disk (e.g., toggle `"mode": "jammer"`, change `"beta_ani": 0.25`, `"mod_order": 16`, or `"jsr_db": 5`) to update live radios within `~0.5 s` without restarting. Note: interactive mode caps `maxFramesPerCycle = 10` for `3–5 Hz` UI responsiveness; `run_campaign_master` evaluates all `50` frames/cycle.
4. **Automated 7-Regime Stress Campaign & Publication Export:**
   - Stop `run_rx_live` on Laptop B while leaving `run_tx_live` (Laptop A) and `run_eve_jammer_live` (Laptop C) running.
   - Run on Laptop B:
     ```matlab
     addpath('testing');
     run_campaign_master('hw');      % Orchestrates R1-R7 with cmd_id/ACK handshake
     export_publication_suite();     % Writes PubFig1-PubFig6 (.pdf + .png) & results_table.tex
     ```

### Hot-Reload JSON Parameter Reference
- **Transmitter ([transmitter/live_params.json](testing/transmitter/live_params.json)):** `backend` (`"sim"|"hw"`), `txSerial` (`"3273224"`), `txGain` (`50`), `beta_ani` (`0.15`), `alpha_noma` (`[0.75, 0.25]`), `mod_order` (`4|16`), `cfo_inject_hz` (`0`), `uav_speed_mps` (`0` default; swept `0..30 m/s` ONLY in Regime 5 HIL), `paused` (`false`), `udp_ctrl_port` (`51001`), `ack_udp_port` (`51005`), `historyCycles` (`500`).
- **Receiver ([receiver/live_params.json](testing/receiver/live_params.json)):** `backend` (`"sim"|"hw"`), `rxSerial` (`"327322E"`), `rxGain` (`[62, 56]`), `zc_thresh` (`0.15`), `maxFramesPerCycle` (`10` live / `50` campaign), `historyCycles` (`500`), `eve_udp_port` (`51002`), `eve_stale_sec` (`3.0`), `use_cfo_trim` (`true`).
- **Node C Eve/Jammer ([eavesdropper/live_params.json](testing/eavesdropper/live_params.json)):** `backend` (`"sim"|"hw"`), `mode` (`"eve"|"jammer"`), `gain` (`50` RX dB), `use_cfo_trim` (`true`), `pluto_cfo_trim_hz` (`0`), `max_frames_per_cycle` (`10`), `jammer_ref_gain_db` (`-15`, mapped as `plutoTxGain = min(0, max(-89.75, jammer_ref_gain_db + jsr_db))`), `jammer_type` (`"barrage"|"chirp"|"cw_pilot"`), `jsr_db` (`0`).

### 7-Regime `"sim"` Campaign Results Summary (Mean $\pm$ 95% Student-t CI, 5 cycles/pt = 250 frames/pt; Soak = 750 frames)
From [`testing/results/results_table.tex`](testing/results/results_table.tex) (Secrecy metrics strictly report `--` / `NaN` during active jamming when passive Eve rate is unavailable):
| Regime | Operating Point | $U_2$ BER (Deep-SIC) | Sum GMI (Deep-SIC) | Eve GMI | Secrecy Gap | EST / Goodput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **R1: AN Split** | `beta=0.15` | $0.0505 \pm 0.0363$ | $3.321 \pm 0.119$ | $1.142 \pm 0.071$ | $2.179 \pm 0.176$ | $0.806 \pm 0.247$ |
| **R2: TX Gain** | `txGain=50` | $0.0351 \pm 0.0176$ | $3.399 \pm 0.160$ | $1.177 \pm 0.048$ | $2.222 \pm 0.158$ | $0.834 \pm 0.102$ |
| **R3: QPSK Split** | `QPSK 75/25` | $0.0216 \pm 0.0212$ | $3.674 \pm 0.197$ | $1.245 \pm 0.058$ | $2.429 \pm 0.222$ | $1.526 \pm 0.351$ |
| **R3: 16-QAM** | `16QAM 92/08` | $0.2067 \pm 0.0498$ | $4.302 \pm 0.322$ | $1.452 \pm 0.196$ | $2.850 \pm 0.356$ | $0.000 \pm 0.000$ |
| **R4: CFO Stress** | `cfo=350Hz` | $0.0512 \pm 0.0287$ | $3.280 \pm 0.234$ | $1.131 \pm 0.083$ | $2.149 \pm 0.265$ | $0.761 \pm 0.140$ |
| **R5: Doppler** | `v=12m/s` | $0.0427 \pm 0.0122$ | $3.345 \pm 0.115$ | $1.141 \pm 0.072$ | $2.204 \pm 0.180$ | $0.884 \pm 0.263$ |
| **R6: Chirp Jam** | `chirp_0dB` | $0.1797 \pm 0.0172$ | $2.373 \pm 0.126$ | `--` | `--` | $0.440 \pm 0.121$ (GP) |
| **R7: Soak Hold** | `SoakBaseline` | $0.0409 \pm 0.0098$ | $3.351 \pm 0.054$ | $1.145 \pm 0.030$ | $2.206 \pm 0.067$ | $0.830 \pm 0.073$ |

### Hardware Bench Notes
- All core v3.0 tests (`11/11`) and the single-laptop `"sim"` testbed suite (`run_local_sim_demo`, UDP JSON round-trip, equal-RMS jammer verification, `< 5 ms` HIL Doppler benchmark, and `NaN` secrecy gating) have been executed and verified headlessly.
- Live 3-laptop `"hw"` multi-radio campaigns (`USRP 3273224` + `USRP 327322E` + `ADALM-PLUTO`) should validate on-bench RF gain headroom (`jammer_ref_gain_db`), handshake ACK ordering under live air load, and Pluto continuous jammer buffering (`transmitRepeat`) during initial over-the-air runs.
