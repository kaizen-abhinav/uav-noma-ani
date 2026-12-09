# System Model & Mathematical Formulation

This document specifies the exact mathematical equations implemented across `src/channel/`, `src/phy/`, and `src/ml/` in this repository, backed solely by `results/data/unified_paper_results.mat`.

## 1. Unified 3D Air-to-Ground Geometry & Gauss-Markov Channel Aging
Both the analytical MISO pipeline (`Fig 1/2/5/6`) and the baseband waveform pipeline (`Fig 3/4/7/8`) use the identical topology: UAV at $(\mathbf{q}_u, H) = (x_u, y_u, 100\text{ m})$, $K = 2$ legitimate ground users (GUs) at `pos_users = [-120, 0; 45, 0]`, and $M = 2$ passive ground eavesdroppers (Eves) at `pos_eves = [20, 15; -40, -35]`. The large-scale path gain is:
$$\Omega_i = \frac{\rho_0}{H^2 + \|\mathbf{q}_u - \mathbf{w}_i\|_2^2}, \quad \rho_0 = 10^{-3}\ (-30\text{ dB at } 1\text{ m}),$$
with transmit SNR normalized symmetrically against `mean(omega_users)`.

With UAV velocity $v$, carrier frequency $f_c = 2.4\text{ GHz}$, Doppler shift $f_D = v f_c / c$, and CSI delay $\tau = 2\text{ ms}$:
- **Raw Aging (No Predictor):** $\rho_{\text{eff}} = J_0(2\pi f_D \tau)\sqrt{1 - \sigma_e^2}$.
- **Wiener $L$-Tap Jakes Predictor (`compute_wiener_rho.m` & `predict_jakes_csi.m`):** $\mathbf{R}_{m,n} = J_0(2\pi f_D |m-n|\tau) + \frac{1}{\text{SNR}_p}\delta_{m,n}$, $\mathbf{r}_m = J_0(2\pi f_D (m + 1)\tau)$, yielding closed-form $\rho_{\text{pred}} = \sqrt{\mathbf{r}^H \mathbf{R}^{-1}\mathbf{r}}$ where pilot noise $\text{SNR}_p = 1/\sigma_e^2$ is embedded directly inside $\mathbf{R}$ with zero double-counting ($\sigma_e = 0$ in `generate_uav_channels`). Analytical MISO sweeps use closed-form `compute_wiener_rho`, while `predict_jakes_csi` (delegating its Toeplitz solver to `compute_wiener_rho`) is verified empirically on multi-frame Jakes time-series trajectories in `tests/run_all_tests.m`.

## 2. Two Distinct Artificial Noise Physical Modes (Unified $M = 2$, `eve_sic = true`)
All secrecy figures (`Fig 1`, `Fig 2`, `Fig 5`, `Fig 6`, `Fig 8`) model $M = 2$ passive eavesdroppers as a **distortionless TX-PA + RX SIC-capable capacity upper bound** (`eve_sic = true`, taking $\max_{m \in \{1,2\}} R_{e,m,k}$, conservative for legitimate users). Note why the `Fig 5(b)` spatial peak occurs near $(-45, 0)$ (close to $E_2 = (-40, -35)$): under $N_t = 4$ SVD null-space AN, Eves are heavily jammed while moving toward the weak user $U_1 = (-120, 0)$ raises $R_{U1}$.

### A. MISO Zero-Key Null-Space AN ($N_t = 4 > K = 2$, `Fig 1/2/5/6`)
True and estimated MISO channels $\mathbf{H}_{\text{leg}}, \hat{\mathbf{H}}_{\text{leg}} \in \mathbb{C}^{2 \times 4}$ satisfy $\hat{\mathbf{H}}_{\text{leg}} = \rho_{\text{eff}}\mathbf{H}_{\text{leg}} + \mathbf{E}$.
- **SVD Null-Space Precoder:** From $\hat{\mathbf{H}}_{\text{leg}} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^H$, $\mathbf{W}_{\text{AN}} = \mathbf{V}(:, K+1:N_t) \in \mathbb{C}^{4 \times 2}$ satisfies $\|\hat{\mathbf{H}}_{\text{leg}}\mathbf{W}_{\text{AN}}\|_F < 10^{-10}$ (measured `6.05e-19`) and $\mathbf{W}_{\text{AN}}^H \mathbf{W}_{\text{AN}} = \mathbf{I}_2$.
- **Unit-Norm NOMA Beamformer:** $\mathbf{w} = \text{normalize}\!\left(\frac{\hat{\mathbf{h}}_1}{\|\hat{\mathbf{h}}_1\|_2} + \frac{\hat{\mathbf{h}}_2}{\|\hat{\mathbf{h}}_2\|_2}\right)$, $\|\mathbf{w}\|_2 = 1$.
- **Physical AN Leakage:** $I_{\text{AN}, k} = \|\mathbf{h}_k^H \mathbf{W}_{\text{AN}}\|_2^2 \frac{\beta P_{\text{total}}}{N_t - K}$.

### B. SISO Keyed-AN Baseband SDR Mode ($N_t = 1$, `Fig 3/4/7/8`)
Legitimate SDR receivers regenerate keyed $z_{\text{AN}}$ via a pre-shared PRNG seed while passive Eves without the key experience full AN power. Note the architectural distinction between modes: `miso_nullspace` computes instantaneous per-trial zero-forcing secrecy across $N_t = 4$ transmit antennas (`Fig 1/2/5/6`), whereas `siso_keyed` evaluates single-antenna waveform receivers (`Fig 3/4/7/8`) where legitimate keyed AN cancellation has thermal/multipath residual rather than null-space CSI leakage.

## 3. Nonlinear AD9361 RF Chain, Jakes LTV Fading, and Oracle-Free Receivers
1. **$\sqrt{\text{sps}}$-Compensated Transmitter (`noma_ani_tx.m`):** $N_p = 32$ Zadoff-Chu preamble + $N_d = 128$ NOMA-ANI data symbols ($\alpha = [0.75, 0.25]$ for QPSK; non-overlapping $\alpha = [0.92, 0.08]$ for 16-QAM), RRC pulse-shaped ($\text{sps} = 4, f_s = 2\text{ MSPS}$), scaled by $g_{\text{tx}} = \sqrt{\text{sps}}\cdot \text{rms}_{\text{target}}$ (`0.54` QPSK, `0.50` 16-QAM) and hard-clipped at DAC full-scale $\pm 1.0$. `txMeta` exposes only `{pilots, rrcFilt, z_ani, n_pilot, n_data, clipFrac}`.
2. **Nonlinear Rapp PA & Zheng-Xiao Jakes Channel (`apply_rf_impairments.m`, `generate_jakes_sos.m`):** Rapp PA ($p = 2.0, A_{\text{sat}} = 0.85$) operates in active compression (`PA_EVM = -22.78 dB` QPSK / `-23.88 dB` 16-QAM), followed by TX/RX I/Q imbalance, Farrow fractional delay, 3-tap time-varying Zheng-Xiao Sum-of-Sinusoids Rayleigh fading matching $J_0(2\pi f_D \Delta t)$, CFO bounded by `cfo_hz_max = 350 Hz`, and calibrated post-MF $E_s/N_0$.
3. **Blind Sync & Calibrated Classical Baselines (`sync_and_extract_frame.m`, `estimate_pilot_cfo_4tap.m`, `lmmse_equalize_frame.m`, `dd_cfo_track.m`, `classical_sic_rx.m`):**
   - Double-RRC matched-filtered preamble correlation (`threshold = 0.22`, `1%` whole-buffer CFAR $P_{\text{FA}}$, `90.85%` detection at `5 dB` QPSK and `>= 97.25%` at `>= 10 dB`).
   - `1-Tap ZF Classical SIC` (4-tap Toeplitz LS pilot CFO + 1-tap scalar LS + 2-component outlier-mixture $U_2$ likelihood).
   - `Multi-Tap LMMSE Hard-SIC` (4-tap LS ZC pilot CFO + DoF-corrected Bayesian 4-tap LS with James-Stein $2\sigma^2$ positive-part shrinkage + channel-estimation-error-aware 7-tap LMMSE + 2-component outlier-mixture $U_2$ likelihood accounting for discrete $s_1$ jumps: $p(y_2|s_2) = p_{c,1}\mathcal{CN}(y_2; s_2, \sigma_{2,\text{clean}}^2) + p_{e,1}\mathcal{CN}(y_2; 0, \sigma_{2,\text{clean}}^2 + \sigma_{\text{outlier}}^2)$).
   - `Multi-Tap LMMSE + Soft DD-CFO + Joint-ML` (3-pass soft $M^2$ expectation `dd_cfo_track` + exact $M^2$ log-sum-exp marginalization calibrated with DoF-corrected pilot residual, `C_h` channel estimation variance, deterministic Rapp PA+I/Q+multipath floor, and 4-quartile LTV drift + Fisher phase-jitter variance—without any isotropic EM loop).
4. **Canonical 7-Channel Deep-SIC (`prepare_deepsic_frame.m`, `build_deepsic_network.m`):** Consumes $[\Re(y_{\text{eq}}), \Im(y_{\text{eq}}), \Re(y_{\text{sic}}), \Im(y_{\text{sic}}), \Re(e_p), \Im(e_p), \alpha_1] \in \mathbb{R}^{1 \times 160 \times 7}$ through a Dilated 1D-ResNet + SE network natively trained across both `rx1` and `rx2` on frozen code for QPSK (`541,716` params; `[2, 28] dB`) and 16-QAM (`542,616` params; `[6, 38] dB`).

## 4. Exact Uncalibrated (`s = 1`) Empirical GMI & Jensen Secrecy Aggregation
For soft posterior probabilities $\hat{p}_{n,k} = \Pr(b_{n,k}=1|\mathbf{y})$ and logits $L_{n,k} = \log\frac{\hat{p}_{n,k}}{1-\hat{p}_{n,k}}$ with $s = 1$ (no test-set temperature fitting):
$$\text{GMI}_u = \sum_{k=1}^{\log_2 M} \max\!\left(0,\; 1 - \frac{1}{N_d} \sum_{n=1}^{N_d} \log_2\!\left(1 + e^{-(2b_{n,k}-1)L_{n,k}}\right) \right) \in [0, \log_2 M].$$
In the analytical MISO ergodic formulation (`Fig 1/2/5/6`), instantaneous frame secrecy rates are averaged across realizations, $R_s = \mathbb{E}\big[\sum_{k=1}^2 [R_{u,k} - \max_{m \in \{1,2\}} R_{e,m,k}]^+\big]$. In the waveform empirical evaluation (`Fig 8`), empirical BICM-GMI is computed across the 1,000-frame ensemble per user and compared against the ergodic Eve upper bound:
$$R_{s,\text{eff}} = \max\!\left(0,\; \text{GMI}_{U1} - \mathbb{E}[R_{e,1}]\right) + \max\!\left(0,\; \text{GMI}_{U2} - \mathbb{E}[R_{e,2}]\right),$$
which is a Jensen-conservative lower bound on instantaneous $\mathbb{E}[\sum_k [\text{GMI}_{u,k} - R_{e,k}]^+]$.
