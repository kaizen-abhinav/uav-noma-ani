# Deep-SIC Enhanced UAV-Assisted NOMA-ANI Networks Under Imperfect CSI, Doppler Aging, and Residual SIC

**Authors:** Abhinav Varghese Abraham, Pretty Joy, and Ragesh G K  
**Affiliation:** C.R.E.A.T.E. Lab, Department of Electronics and Communication Engineering, Indian Institute of Information Technology (IIIT) Kottayam, Kerala, India  

---

## Abstract
Unmanned Aerial Vehicle (UAV)-assisted Non-Orthogonal Multiple Access (NOMA) enhanced with Artificial Noise Injection (ANI) provides an effective physical-layer security (PLS) architecture against passive ground eavesdroppers. However, practical rotary-wing and fixed-wing UAV flight links violate idealized analytical assumptions due to Gauss-Markov channel state information (CSI) estimation errors, Jakes velocity-induced Doppler channel aging, carrier frequency offset (CFO), and residual Successive Interference Cancellation (SIC) error ($\xi$). In this paper, we first establish an exact analytical and Monte Carlo secrecy evaluation framework quantifying how joint CSI error ($\sigma_e$), UAV velocity ($v \in [0, 30]\text{ m/s}$), and imperfect SIC degrade sum secrecy rate ($R_s$) and secrecy outage probability (SOP) relative to ideal SISO NOMA-ANI baselines. Second, we transition from symbol-level abstractions to a hardware-portable complex baseband I/Q transceiver ($2\text{ MSPS}$ at $2.4\text{ GHz}$) and propose a lightweight, two-stage cascaded 1D Convolutional Neural Network (**Deep-SIC**) receiver that jointly compensates intra-frame CFO/Doppler phase drift and performs non-linear interference cancellation. Monte Carlo and waveform-level benchmarks demonstrate that while imperfect CSI and SIC reduce 20 dB sum secrecy rate from $0.8306\text{ bps/Hz}$ to $0.0947\text{ bps/Hz}$, the proposed Deep-SIC receiver breaks the classical analytical SIC error floor, reducing strong-user Bit Error Rate (BER) by $2.24\times$ ($0.1314 \to 0.0587$ at $25\text{ dB}$) and maintaining velocity-invariant decoding up to $30\text{ m/s}$.

**Keywords:** Unmanned Aerial Vehicles (UAV), Non-Orthogonal Multiple Access (NOMA), Artificial Noise Injection (ANI), Physical-Layer Security (PLS), Imperfect SIC, Deep Learning, Software-Defined Radio (SDR).

---

## I. Introduction
Unmanned Aerial Vehicles (UAVs) are increasingly deployed as agile aerial base stations and relays due to dominant Line-of-Sight (LoS) air-to-ground (A2G) propagation and rapid 3D trajectory adaptability [1]. Integrating power-domain Non-Orthogonal Multiple Access (NOMA) with Artificial Noise Injection (ANI) enables simultaneous spectral efficiency gains and physical-layer confidentiality against passive ground eavesdroppers without relying exclusively on upper-layer cryptographic key distribution [2], [3].

Prior work on SISO UAV-assisted NOMA-ANI [2] established foundational secrecy rate and outage bounds under idealized channel state information (CSI) and perfect Successive Interference Cancellation (SIC). In operational UAV testbeds—such as Software-Defined Radio (SDR) payloads flying at $5\text{--}30\text{ m/s}$—three coupled physical impairments invalidate those assumptions:
1. **Channel Aging & Imperfect CSI:** Finite pilot feedback latency ($\tau = 2\text{ ms}$) at $2.4\text{ GHz}$ induces Jakes temporal decorrelation $\rho_d = J_0(2\pi f_d \tau)$ compounded by pilot estimation noise variance $\sigma_e^2$ [4].
2. **Residual SIC Error Propagation ($\xi$):** Phase rotation from residual Carrier Frequency Offset (CFO) and channel mismatch corrupts analytical waveform reconstruction ($\hat{h}_2\sqrt{(1-\beta)\alpha_1}\hat{s}_1$), causing severe error floors at the strong NOMA user.
3. **Isotropic ANI Self-Interference:** In single-antenna (SISO) relays lacking spatial null-space beamforming [5], isotropic ANI degrades both legitimate and wiretap SINRs, requiring careful power-splitting ($\beta$) and trajectory-aware positioning.

To bridge analytical PLS theory and real-time embedded SDR deployment, this work makes three contributions:
* **Impairment-Aware Analytical & Monte Carlo Engine:** Models 3D A2G path loss, Rayleigh/Rician small-scale fading, Jakes Doppler aging, Gauss-Markov CSI error, and residual SIC ($\xi$) across $10^4$ trials per operating point.
* **Baseband I/Q Transceiver & Two-Stage Cascaded Deep-SIC Receiver:** Implements a pulse-shaped QPSK NOMA-ANI baseband pipeline ($f_s = 2\text{ MSPS}$, Root-Raised Cosine roll-off $0.35$, Zadoff-Chu preamble) paired with a TensorRT-compatible 1D-CNN that decodes weak-user bits in Stage 1 and performs residual feature-level interference cancellation for strong-user decoding in Stage 2.
* **Spatial Trajectory Secrecy Mapping & HIL Readiness:** Evaluates 2D aerial secrecy contours across a $300\text{ m} \times 300\text{ m}$ operational plane ($H = 100\text{ m}$) and validates `single`-precision DAC-safe waveforms for NVIDIA Jetson and ADALM-Pluto hardware-in-the-loop (HIL) execution.

---

## II. System, Channel, and Secrecy Model
### A. 3D Air-to-Ground Geometry and Channel Aging
Consider a rotary-wing UAV operating at altitude $H = 100\text{ m}$ and horizontal coordinates $\mathbf{q}_u = (x_u, y_u)$ serving $K = 2$ legitimate ground users (GUs) at $\mathbf{w}_k$ in the presence of $M = 2$ passive eavesdroppers (Eves) at $\mathbf{w}_{e,m}$. The large-scale path gain to node $i$ is $\Omega_i = \rho_0 / (H^2 + \|\mathbf{q}_u - \mathbf{w}_i\|^2)$, where $\rho_0 = -30\text{ dB}$ is the reference channel gain at $1\text{ m}$.

The true instantaneous channel is $h_i = \sqrt{\Omega_i} g_i$, with $g_i \sim \mathcal{CN}(0, 1)$. Accounting for UAV velocity $v$, maximum Doppler shift $f_d = v f_c / c$, feedback delay $\tau$, and pilot estimation error $\sigma_e$, the effective temporal-estimation correlation coefficient is:
$$\rho_{\text{eff}} = J_0(2\pi f_d \tau)\sqrt{1 - \sigma_e^2}$$
yielding the Gauss-Markov CSI relation $\hat{h}_i = \rho_{\text{eff}} h_i + e_i$, where $e_i \sim \mathcal{CN}(0, \Omega_i(1 - \rho_{\text{eff}}^2))$.

### B. NOMA-ANI Signal Model and Imperfect SIC SINR
The UAV allocates fraction $(1-\beta)$ of total transmit power $P_{\text{total}}$ to superimposed NOMA symbols ($\alpha_1 + \alpha_2 = 1$, $\alpha_1 = 0.75, \alpha_2 = 0.25$) and fraction $\beta \in [0, 0.5)$ to isotropic Gaussian artificial noise $z \sim \mathcal{CN}(0, 1)$:
$$x = \sqrt{(1-\beta)P_{\text{total}}}\left(\sqrt{\alpha_1}s_1 + \sqrt{\alpha_2}s_2\right) + \sqrt{\beta P_{\text{total}}}\,z$$
Ordering legitimate users by estimated channel gain $|\hat{h}_1|^2 \le |\hat{h}_2|^2$, the instantaneous SINRs under residual SIC factor $\xi \in [0, 0.2]$ are:
$$\gamma_1 = \frac{|\hat{h}_1|^2 \rho_{\text{eff}}^2 \alpha_1 (1-\beta)P_{\text{total}}}{|\hat{h}_1|^2 \rho_{\text{eff}}^2 \alpha_2 (1-\beta)P_{\text{total}} + \Omega_1(1-\rho_{\text{eff}}^2)(1-\beta)P_{\text{total}} + \Omega_1 \beta P_{\text{total}} + \sigma_n^2}$$
$$\gamma_2 = \frac{|\hat{h}_2|^2 \rho_{\text{eff}}^2 \alpha_2 (1-\beta)P_{\text{total}}}{\xi |\hat{h}_2|^2 \rho_{\text{eff}}^2 \alpha_1 (1-\beta)P_{\text{total}} + \Omega_2(1-\rho_{\text{eff}}^2)(1-\beta)P_{\text{total}} + \Omega_2 \beta P_{\text{total}} + \sigma_n^2}$$
The worst-case passive eavesdropper SINR for stream $i \in \{1, 2\}$ is $\gamma_{e,i} = \max_{m \in \{1,2\}} \frac{|h_{e,m}|^2 \alpha_i (1-\beta)P_{\text{total}}}{|h_{e,m}|^2 \alpha_{-i} (1-\beta)P_{\text{total}} + |h_{e,m}|^2 \beta P_{\text{total}} + \sigma_n^2}$, giving sum secrecy rate $R_s = \sum_{i=1}^2 [\log_2(1+\gamma_i) - \log_2(1+\gamma_{e,i})]^+$ and Secrecy Outage Probability $\text{SOP} = \Pr(R_s < R_{\text{th}})$.

---

## III. Baseband I/Q Transceiver and Proposed Deep-SIC Architecture
### A. Waveform Framing and RF Impairments
Each baseband frame prepends $N_p = 32$ unit-power Zadoff-Chu pilot symbols to $N_d = 128$ QPSK superimposed NOMA-ANI symbols, upsampled by $\text{sps} = 4$ through a Root-Raised Cosine (RRC) filter ($\beta_{\text{rrc}} = 0.35$, span $6$ symbols) at $f_s = 2\text{ MSPS}$ and scaled to $0.70$ peak DAC amplitude in `single` precision. The waveform undergoes time-varying Jakes Doppler drift, random CFO $\Delta f \in [-500, +500]\text{ Hz}$, and calibrated AWGN.

### B. Two-Stage Cascaded 1D-CNN Deep-SIC Receiver
Classical analytical receivers perform coarse pilot CFO/LS equalization and hard-decision subtraction $\tilde{y}_2 = y_{\text{eq}} - \sqrt{(1-\beta)\alpha_1}\hat{s}_1$, which amplifies errors when intra-frame phase drift rotates $s_1$. Instead, our **Deep-SIC** receiver processes a 4-channel symbol tensor $[\Re(y_{\text{eq}}), \Im(y_{\text{eq}}), \Re(e_{\text{pilot}}), \Im(e_{\text{pilot}})] \in \mathbb{R}^{1 \times 160 \times 4}$ using purely convolutional TensorRT-compatible layers:
1. **Stage 1 (Weak-User Extractor):** Two $1\times 5$ convolutional blocks ($64$ channels, LeakyReLU $\alpha=0.1$) extract intra-frame phase trajectories and output User 1 bit probabilities $\hat{\mathbf{p}}_1 \in (0,1)^{160 \times 2}$.
2. **Stage 2 (Feature-Level Residual Canceller):** Concatenates the raw equalized I/Q tensor, Stage 1 latent representations, and $\hat{\mathbf{p}}_1$ into two $1\times 5$ convolutional refinement blocks ($96 \to 64$ channels) to decode User 2 bit probabilities $\hat{\mathbf{p}}_2$ without hard-decision error propagation.

---

## IV. Simulation Results and Discussion
All analytical sweeps use $10,000$ Monte Carlo trials per point, and baseband neural benchmarks evaluate $500$ independent impaired frames ($128,000$ bits) per SNR/velocity point.

1. **Secrecy Rate Collapse Under Practical Impairments (Fig. 1 & Fig. 2):** At $20\text{ dB}$ transmit SNR, the ideal SISO NOMA-ANI baseline achieves $R_s = 0.8306\text{ bps/Hz}$. Introducing realistic UAV impairments ($\sigma_e = 0.10$, $v = 10\text{ m/s}$, $\xi = 0.05$) reduces $R_s$ by $88.6\%$ to $0.0947\text{ bps/Hz}$. Fig. 2 confirms linear sensitivity to residual SIC factor $\xi \in [0, 0.20]$ across CSI estimation error levels $\sigma_e \in [0, 0.30]$.
2. **Baseband BER Reduction via Deep-SIC (Fig. 3):** Under $v = 15\text{ m/s}$ and $\pm 350\text{ Hz}$ CFO in the balanced ANI regime ($\beta = 0.05$), classical analytical SIC hits an interference-limited error floor of $0.1411$ at $20\text{ dB}$ and $0.1314$ at $25\text{ dB}$. Proposed Deep-SIC reduces User 2 BER to **$0.0695$ at $20\text{ dB}$ ($2.03\times$ reduction)** and **$0.0587$ at $25\text{ dB}$ ($2.24\times$ reduction)**, while maintaining consistent gains in the high-jamming regime ($\beta = 0.20$: $0.3058 \to 0.2761$).
3. **Doppler Velocity Resilience (Fig. 4):** At $20\text{ dB}$ SNR and $300\text{ Hz}$ CFO, increasing UAV velocity from hover ($0\text{ m/s}$) to $30\text{ m/s}$ degrades classical analytical SIC BER from $0.3383$ to $0.3525$, whereas Deep-SIC remains velocity-invariant at **$0.2806$ BER**.
4. **Spatial Secrecy Topology (Fig. 5):** Sweeping the UAV across a $300\text{ m} \times 300\text{ m}$ plane at $H = 100\text{ m}$ reveals a peak spatial secrecy rate of **$0.3964\text{ bps/Hz}$** positioned asymmetrically toward the far legitimate user and away from passive eavesdropper clusters, providing direct waypoints for autonomous trajectory optimization.

---

## V. Conclusion and Hardware-in-the-Loop Roadmap
This work demonstrated that accounting for imperfect CSI, Jakes Doppler aging, and residual SIC is essential for realistic UAV NOMA-ANI physical-layer security design, and showed that a lightweight two-stage 1D-CNN Deep-SIC receiver reduces strong-user baseband BER by over $2.2\times$ under severe Doppler and CFO impairments. Future work at C.R.E.A.T.E. Lab deploys the exported `single`-precision transceiver and TensorRT-compiled Deep-SIC engine onto an NVIDIA Jetson 16GB + Pixhawk 2.4.8 + ADALM-Pluto SDR flight testbed.

---

## References
[1] Q. Wu, Y. Zeng, and R. Zhang, "Joint trajectory and communication design for multi-UAV enabled wireless networks," *IEEE Trans. Wireless Commun.*, vol. 17, no. 3, pp. 2109–2121, Mar. 2018.  
[2] P. Joy and Ragesh G K, "Physical layer security in UAV-assisted NOMA networks with artificial noise injection," in *Proc. IEEE ICTEST*, 2025.  
[3] Y. Liu, Z. Qin, M. Elkashlan, Y. Gao, and L. Hanzo, "Enhancing the physical layer security of non-orthogonal multiple access in large-scale networks," *IEEE Trans. Wireless Commun.*, vol. 16, no. 3, pp. 1656–1672, Mar. 2017.  
[4] W. C. Jakes, *Microwave Mobile Communications*. New York, NY, USA: IEEE Press, 1994.  
[5] S. Goel and R. Negi, "Guaranteeing secrecy using artificial noise," *IEEE Trans. Wireless Commun.*, vol. 7, no. 6, pp. 2180–2189, Jun. 2008.


### Updated RTX 4050 Dilated 1D-ResNet + SE Benchmark (512,000 Unique Full-RF Frames)
- **Architecture:** Two-Stage Cascaded Dilated 1D-ResNet + Squeeze-and-Excitation (SE) Attention (`541,716` parameters, `1,058.0 KB` FP16), trained via parallel `parfor` full-AD9361 + blind Zadoff-Chu waveform streaming across `512,000` unique impaired frames (`SNR in [5, 27] dB`, `v in [0, 30] m/s`, `CFO in [-450, 450] Hz`, `alpha_1 in [0.60, 0.85]`, `beta in [0.05, 0.25]`).
- **Closed-Loop Secrecy & BER Performance (`beta = 0.15`, `v = 12 m/s`, Full AD9361 RF + Blind Zadoff-Chu Sync):**
  - `5 dB`: Full-RF BER `0.2032 -> 0.1697` | Effective Secrecy Rate $R_{s,\text{eff}}$: `0.0000 -> 0.0377 bps/Hz`
  - `10 dB`: Full-RF BER `0.1356 -> 0.0874` | Effective Secrecy Rate $R_{s,\text{eff}}$: `0.2390 -> 0.6841 bps/Hz`
  - `15 dB`: Full-RF BER `0.0887 -> 0.0468` | Effective Secrecy Rate $R_{s,\text{eff}}$: `0.6686 -> 1.2681 bps/Hz`
  - `20 dB`: Full-RF BER `0.0741 -> 0.0307` (`-58.6%`) | Effective Secrecy Rate $R_{s,\text{eff}}$: `0.8234 -> 1.5946 bps/Hz` (`+93.7%`)
  - `25 dB`: Full-RF BER `0.0760 -> 0.0331` | Effective Secrecy Rate $R_{s,\text{eff}}$: `0.8069 -> 1.5403 bps/Hz`
- **Local RTX 4050 GPU Execution Latency:** `4514.5 us/frame` (`Batch=1`, `dlaccelerate`) and **`66.2 us/frame`** (`Batch=64` burst streaming), achieving **4.8x real-time headroom** relative to the `320.0 us` air-interface frame duration.
