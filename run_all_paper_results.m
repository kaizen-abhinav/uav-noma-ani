function results = run_all_paper_results()
% RUN_ALL_PAPER_RESULTS Single deterministic master pipeline generating the sole
% canonical dataset (results/data/unified_paper_results.mat) and all 8
% publication figures (Fig1-Fig8 as matching 300-DPI PNG + vector PDF pairs)
% under one unified topology, CFO budget, SNR reference, and eve_sic = true.

    close all;
    p = get_sim_params();
    projRoot = fileparts(mfilename('fullpath'));
    addpath(genpath(projRoot));
    dataDir = fullfile(projRoot, 'results', 'data');
    figDir  = fullfile(projRoot, 'results', 'figures');
    if ~exist(dataDir, 'dir'), mkdir(dataDir); end
    if ~exist(figDir, 'dir'), mkdir(figDir); end

    set(0, 'DefaultAxesFontName', 'Times New Roman', 'DefaultAxesFontSize', 10);

    %% 0. Load Trained Native QPSK & 16-QAM Checkpoints + Programmatic Complexity
    qpskCkpt  = load(fullfile(dataDir, 'deepsic_net.mat'), 'net');
    qam16Ckpt = load(fullfile(dataDir, 'deepsic_net_16qam.mat'), 'net');
    net_qpsk  = qpskCkpt.net;
    net_16qam = qam16Ckpt.net;

    comp_qpsk  = compute_network_complexity(net_qpsk);
    comp_16qam = compute_network_complexity(net_16qam);
    fprintf('=== Master Paper Pipeline Started ===\n');
    fprintf('  QPSK  Model: %d params | %.1f KB FP16 | %.2f MMACs | %.2f MFLOPs (2*MAC)\n', ...
        comp_qpsk.nParams, comp_qpsk.fp16_kb, comp_qpsk.macs/1e6, comp_qpsk.mflops);
    fprintf('  16QAM Model: %d params | %.1f KB FP16 | %.2f MMACs | %.2f MFLOPs (2*MAC)\n', ...
        comp_16qam.nParams, comp_16qam.fp16_kb, comp_16qam.macs/1e6, comp_16qam.mflops);

    %% 1. Unified Near-Eve MISO (Nt=4, K=2) Analytical Engine (eve_sic=true)
    nMc = p.mc_trials; % 10,000 trials/point
    snr_g_qpsk  = 5:5:25;
    snr_g_qam16 = 10:5:35;
    sigma_e_pil = p.sigma_e; % 0.08
    snr_pil_dB  = -20 * log10(sigma_e_pil); % 21.9382 dB pilot SNR
    L_hist      = 8;
    max_orth_err = 0;

    speeds_f6 = [0, 12, 24];
    rho_preds = zeros(size(speeds_f6));
    for sv = 1:numel(speeds_f6)
        f_d_s = (speeds_f6(sv) * p.fc) / p.c;
        rho_preds(sv) = compute_wiener_rho(f_d_s, p.csi_delay, L_hist, snr_pil_dB, 1);
    end
    rho_pred_12 = rho_preds(2);

    % Base CRN channel draws for MISO (Nt=4) and SISO (Nt=1) under unified topology p
    rng(p.eval_seed + 10, 'twister');
    ch_miso_base = generate_uav_channels(p, nMc, struct('sigma_e', 0.0, 'uav_speed', 0.0, 'num_tx_ant', p.num_tx_ant_miso));
    rng(p.eval_seed + 11, 'twister');
    E_miso_unit = (randn(nMc, p.num_users, p.num_tx_ant_miso) + 1j * randn(nMc, p.num_users, p.num_tx_ant_miso)) / sqrt(2);
    rng(p.eval_seed + 12, 'twister');
    ch_siso_base = generate_uav_channels(p, nMc, struct('sigma_e', 0.0, 'uav_speed', 0.0, 'num_tx_ant', 1));
    rng(p.eval_seed + 13, 'twister');
    E_siso_unit = (randn(nMc, p.num_users, 1) + 1j * randn(nMc, p.num_users, 1)) / sqrt(2);

    ch_ref_om = ch_miso_base.omega_users;
    nv_20     = (p.P_total * mean(ch_ref_om)) / 10^(20 / 10);

    f_d_12       = (12.0 * p.fc) / p.c;
    rho_raw_12   = besselj(0, 2 * pi * f_d_12 * p.csi_delay) * sqrt(1 - sigma_e_pil^2);
    ch_th_id     = ch_miso_base;
    ch_th_pred   = apply_crn_rho(ch_miso_base, E_miso_unit, rho_pred_12, besselj(0, 2*pi*f_d_12*p.csi_delay), f_d_12);
    ch_th_raw    = apply_crn_rho(ch_miso_base, E_miso_unit, rho_raw_12,  besselj(0, 2*pi*f_d_12*p.csi_delay), f_d_12);
    ch_siso_pred = apply_crn_rho(ch_siso_base, E_siso_unit, rho_pred_12, besselj(0, 2*pi*f_d_12*p.csi_delay), f_d_12);

    % --- Fig 5 & Fig 6: Near-Eve Adaptive ANI (beta = 0:0.05:0.90, CRN + Exact Reuse) ---
    beta_th_g = 0.0:0.05:0.90;
    fig5.beta_grid = beta_th_g;
    fig5.rs_ideal  = zeros(size(beta_th_g));
    fig5.rs_pred   = zeros(size(beta_th_g));
    fig5.rs_raw    = zeros(size(beta_th_g));

    for b = 1:numel(beta_th_g)
        m_id = compute_secrecy_metrics(ch_th_id,   p, struct('beta_ani', beta_th_g(b), 'xi_sic', 0.0,       'sigma_n2', nv_20, 'eve_sic', true));
        m_pr = compute_secrecy_metrics(ch_th_pred, p, struct('beta_ani', beta_th_g(b), 'xi_sic', p.xi_sic,  'sigma_n2', nv_20, 'eve_sic', true));
        m_rw = compute_secrecy_metrics(ch_th_raw,  p, struct('beta_ani', beta_th_g(b), 'xi_sic', p.xi_sic,  'sigma_n2', nv_20, 'eve_sic', true));
        fig5.rs_ideal(b) = m_id.R_sec;
        fig5.rs_pred(b)  = m_pr.R_sec;
        fig5.rs_raw(b)   = m_rw.R_sec;
        max_orth_err = max([max_orth_err, m_id.max_nullspace_err, m_pr.max_nullspace_err, m_rw.max_nullspace_err]);
    end
    [fig5.max_rs_pred, idx_f5]  = max(fig5.rs_pred);
    fig5.opt_beta_pred = beta_th_g(idx_f5);
    [fig5.max_rs_raw,  idx_f5r] = max(fig5.rs_raw);
    fig5.opt_beta_raw  = beta_th_g(idx_f5r);

    % Spatial Secrecy Map (21 x 21 grid, 2000 CRN trials per cell)
    grid_xy = -150:15:150;
    nG = numel(grid_xy);
    fig5.grid_xy = grid_xy;
    fig5.rs_map  = zeros(nG, nG);
    rng(p.eval_seed + 555, 'twister');
    nMap = 2000;
    g_u_map = (randn(nMap, p.num_users, p.num_tx_ant_miso) + 1j * randn(nMap, p.num_users, p.num_tx_ant_miso)) / sqrt(2);
    g_e_map = (randn(nMap, p.num_eves,  p.num_tx_ant_miso) + 1j * randn(nMap, p.num_eves,  p.num_tx_ant_miso)) / sqrt(2);
    E_u_map = (randn(nMap, p.num_users, p.num_tx_ant_miso) + 1j * randn(nMap, p.num_users, p.num_tx_ant_miso)) / sqrt(2);
    rho_0 = 10^(p.rho_0_dB / 10);
    for ix = 1:nG
        for iy = 1:nG
            pos_uav = [grid_xy(ix), grid_xy(iy)];
            du = sqrt(p.H_uav^2 + sum((p.pos_users - pos_uav).^2, 2));
            de = sqrt(p.H_uav^2 + sum((p.pos_eves  - pos_uav).^2, 2));
            om_u = rho_0 ./ (du.^2); om_e = rho_0 ./ (de.^2);
            H_u = g_u_map .* reshape(sqrt(om_u), 1, p.num_users, 1);
            H_e = g_e_map .* reshape(sqrt(om_e), 1, p.num_eves,  1);
            ch_xy = struct('num_tx_ant', p.num_tx_ant_miso, 'H_users', H_u, 'H_eves', H_e, ...
                'h_users', sqrt(sum(abs(H_u).^2, 3)), 'h_eves', sqrt(sum(abs(H_e).^2, 3)), ...
                'omega_users', om_u.', 'omega_eves', om_e.', 'f_d', f_d_12, ...
                'rho_d', rho_pred_12, 'rho_eff', rho_pred_12, 'sigma_err_sq', om_u.'*(1 - rho_pred_12^2));
            ch_xy.H_users_hat = rho_pred_12 * H_u + E_u_map .* reshape(sqrt(om_u.'*(1 - rho_pred_12^2)), 1, p.num_users, 1);
            ch_xy.h_users_hat = sqrt(sum(abs(ch_xy.H_users_hat).^2, 3));
            m_xy = compute_secrecy_metrics(ch_xy, p, struct('beta_ani', fig5.opt_beta_pred, 'xi_sic', p.xi_sic, 'sigma_n2', nv_20, 'eve_sic', true));
            fig5.rs_map(iy, ix) = m_xy.R_sec;
        end
    end

    % --- Fig 6: Speed-Dependent Tradeoff (Reuses EXACT v=12 m/s curve from Fig 5) ---
    fig6.beta_grid   = beta_th_g;
    fig6.speeds      = speeds_f6;
    fig6.rho_preds   = rho_preds;
    fig6.rs_pred_mat = zeros(numel(speeds_f6), numel(beta_th_g));
    fig6.rs_raw_12   = fig5.rs_raw;
    fig6.opt_betas   = zeros(size(speeds_f6));
    fig6.max_rs      = zeros(size(speeds_f6));
    for sv = 1:numel(speeds_f6)
        if speeds_f6(sv) == 12
            fig6.rs_pred_mat(sv, :) = fig5.rs_pred;
        else
            fd_s = (speeds_f6(sv) * p.fc) / p.c;
            ch_sp = apply_crn_rho(ch_miso_base, E_miso_unit, rho_preds(sv), besselj(0, 2*pi*fd_s*p.csi_delay), fd_s);
            for b = 1:numel(beta_th_g)
                m_sp = compute_secrecy_metrics(ch_sp, p, struct('beta_ani', beta_th_g(b), 'xi_sic', p.xi_sic, 'sigma_n2', nv_20, 'eve_sic', true));
                fig6.rs_pred_mat(sv, b) = m_sp.R_sec;
            end
        end
        [fig6.max_rs(sv), bi] = max(fig6.rs_pred_mat(sv, :));
        fig6.opt_betas(sv) = beta_th_g(bi);
    end

    % --- Fig 1: Unified Near-Eve MISO (Nt=4, eve_sic=true) vs SISO SNR Sweep ---
    beta_op_miso = fig5.opt_beta_pred;
    fig1.snr_g = snr_g_qpsk;
    fig1.beta_op_miso = beta_op_miso;
    fig1.r_leg_miso_noani  = zeros(size(snr_g_qpsk)); fig1.r_eve_miso_noani  = zeros(size(snr_g_qpsk)); fig1.rs_miso_noani  = zeros(size(snr_g_qpsk));
    fig1.r_leg_miso_wiener = zeros(size(snr_g_qpsk)); fig1.r_eve_miso_wiener = zeros(size(snr_g_qpsk)); fig1.rs_miso_wiener = zeros(size(snr_g_qpsk));
    fig1.rs_miso_raw       = zeros(size(snr_g_qpsk)); fig1.rs_siso_keyed     = zeros(size(snr_g_qpsk));

    for i = 1:numel(snr_g_qpsk)
        nv = (p.P_total * mean(ch_ref_om)) / 10^(snr_g_qpsk(i)/10);
        m_m0 = compute_secrecy_metrics(ch_th_pred,   p, struct('beta_ani', 0.0,          'xi_sic', p.xi_sic, 'sigma_n2', nv, 'eve_sic', true));
        m_mw = compute_secrecy_metrics(ch_th_pred,   p, struct('beta_ani', beta_op_miso, 'xi_sic', p.xi_sic, 'sigma_n2', nv, 'eve_sic', true));
        m_mr = compute_secrecy_metrics(ch_th_raw,    p, struct('beta_ani', beta_op_miso, 'xi_sic', p.xi_sic, 'sigma_n2', nv, 'eve_sic', true));
        m_sk = compute_secrecy_metrics(ch_siso_pred, p, struct('beta_ani', beta_op_miso, 'xi_sic', p.xi_sic, 'sigma_n2', nv, 'eve_sic', true, 'an_mode', 'siso_keyed'));

        fig1.r_leg_miso_noani(i)  = m_m0.R_leg_sum;
        fig1.r_eve_miso_noani(i)  = m_m0.R_eve_sum;
        fig1.rs_miso_noani(i)     = m_m0.R_sec;

        fig1.r_leg_miso_wiener(i) = m_mw.R_leg_sum;
        fig1.r_eve_miso_wiener(i) = m_mw.R_eve_sum;
        fig1.rs_miso_wiener(i)    = m_mw.R_sec;

        fig1.rs_miso_raw(i)       = m_mr.R_sec;
        fig1.rs_siso_keyed(i)     = m_sk.R_sec;
    end

    % --- Fig 2: CRN Imperfect SIC (xi) vs Pilot CSI Error (sigma_e) ---
    fig2.sigma_e_grid = p.sigma_e_grid;
    fig2.xi_grid      = p.xi_grid;
    fig2.rs_xi_matrix = zeros(numel(p.sigma_e_grid), numel(p.xi_grid));
    for s_i = 1:numel(p.sigma_e_grid)
        se = p.sigma_e_grid(s_i);
        if se == 0, snr_p_i = 120; else, snr_p_i = -20 * log10(se); end
        rp_i = compute_wiener_rho(f_d_12, p.csi_delay, L_hist, snr_p_i, 1);
        ch_s = apply_crn_rho(ch_miso_base, E_miso_unit, rp_i, besselj(0, 2*pi*f_d_12*p.csi_delay), f_d_12);
        for x_i = 1:numel(p.xi_grid)
            m_sx = compute_secrecy_metrics(ch_s, p, struct('beta_ani', beta_op_miso, 'xi_sic', p.xi_grid(x_i), 'sigma_n2', nv_20, 'eve_sic', true));
            fig2.rs_xi_matrix(s_i, x_i) = m_sx.R_sec;
        end
    end
    fprintf('[OK] Analytical MISO (Nt=4, eve_sic=true) sweeps complete | Max ||H_leg*W_AN||_F = %.2e\n', max_orth_err);

    %% 2. Unified Baseband Waveform I/Q Evaluations (1,000 frames/point, Unified Topology & M=2 Eves)
    nFrames = 1000;
    fprintf('\n=== Running Unified Baseband Waveform Evaluations (%d frames/point) ===\n', nFrames);

    pt_anchor = eval_waveform_point(net_qpsk, p, 20, 12.0, 0.15, p.alpha_noma, 4, nFrames, p.eval_seed + 4);

    % --- Fig 3 & Fig 8: QPSK SNR Sweep (BOTH U1 and U2 BER + s=1 GMI + Rs_eff) ---
    fig3.snr_g = snr_g_qpsk;
    for i = 1:numel(snr_g_qpsk)
        if snr_g_qpsk(i) == 20
            r15 = pt_anchor;
        else
            r15 = eval_waveform_point(net_qpsk, p, snr_g_qpsk(i), 12.0, 0.15, p.alpha_noma, 4, nFrames, p.eval_seed + 100 + i);
        end
        r05 = eval_waveform_point(net_qpsk, p, snr_g_qpsk(i), 12.0, 0.05, p.alpha_noma, 4, nFrames, p.eval_seed + 200 + i);

        fig3.ber_u1_zf_15(i)    = r15.ber_u1_zf;    fig3.ber_u2_zf_15(i)    = r15.ber_u2_zf;
        fig3.ber_u1_lmmse_15(i) = r15.ber_u1_lmmse; fig3.ber_u2_lmmse_15(i) = r15.ber_u2_lmmse;
        fig3.ber_u1_jml_15(i)   = r15.ber_u1_jml;   fig3.ber_u2_jml_15(i)   = r15.ber_u2_jml;
        fig3.ber_u1_deep_15(i)  = r15.ber_u1_deep;  fig3.ber_u2_deep_15(i)  = r15.ber_u2_deep;

        fig3.ber_u1_zf_05(i)    = r05.ber_u1_zf;    fig3.ber_u2_zf_05(i)    = r05.ber_u2_zf;
        fig3.ber_u1_lmmse_05(i) = r05.ber_u1_lmmse; fig3.ber_u2_lmmse_05(i) = r05.ber_u2_lmmse;
        fig3.ber_u1_jml_05(i)   = r05.ber_u1_jml;   fig3.ber_u2_jml_05(i)   = r05.ber_u2_jml;
        fig3.ber_u1_deep_05(i)  = r05.ber_u1_deep;  fig3.ber_u2_deep_05(i)  = r05.ber_u2_deep;

        fig8.snr_g(i)            = snr_g_qpsk(i);
        fig8.gmi_u1_zf(i)        = r15.gmi_u1_zf;    fig8.gmi_u2_zf(i)    = r15.gmi_u2_zf;
        fig8.gmi_u1_lmmse(i)     = r15.gmi_u1_lmmse; fig8.gmi_u2_lmmse(i) = r15.gmi_u2_lmmse;
        fig8.gmi_u1_jml(i)       = r15.gmi_u1_jml;   fig8.gmi_u2_jml(i)   = r15.gmi_u2_jml;
        fig8.gmi_u1_deep(i)      = r15.gmi_u1_deep;  fig8.gmi_u2_deep(i)  = r15.gmi_u2_deep;
        fig8.r_eve_u1(i)         = r15.r_eve_u1;     fig8.r_eve_u2(i)     = r15.r_eve_u2;
        fig8.rs_eff_zf(i)        = r15.rs_eff_zf;
        fig8.rs_eff_lmmse(i)     = r15.rs_eff_lmmse;
        fig8.rs_eff_jml(i)       = r15.rs_eff_jml;
        fig8.rs_eff_deep(i)      = r15.rs_eff_deep;
        fig8.sync_detect_qpsk(i) = r15.sync_detect;

        fprintf('  [QPSK b=0.15] SNR %2d dB (Sync %.1f%%) | U1 BER ZF/LM/JML/Deep: %.4f/%.4f/%.4f/%.4f | U2 BER: %.4f/%.4f/%.4f/%.4f | Rs_eff: %.4f/%.4f/%.4f/%.4f\n', ...
            snr_g_qpsk(i), 100*r15.sync_detect, ...
            r15.ber_u1_zf, r15.ber_u1_lmmse, r15.ber_u1_jml, r15.ber_u1_deep, ...
            r15.ber_u2_zf, r15.ber_u2_lmmse, r15.ber_u2_jml, r15.ber_u2_deep, ...
            r15.rs_eff_zf, r15.rs_eff_lmmse, r15.rs_eff_jml, r15.rs_eff_deep);
    end

    % --- Fig 4: CRN Doppler Velocity Resilience (BOTH U1 and U2 BER, CRN seed = eval_seed + 4) ---
    spd_g = [0 6 12 18 24 30];
    fig4.spd_g = spd_g;
    for i = 1:numel(spd_g)
        if spd_g(i) == 12
            rv = pt_anchor;
        else
            rv = eval_waveform_point(net_qpsk, p, 20, spd_g(i), 0.15, p.alpha_noma, 4, nFrames, p.eval_seed + 4);
        end
        fig4.ber_u1_zf(i)    = rv.ber_u1_zf;    fig4.ber_u2_zf(i)    = rv.ber_u2_zf;
        fig4.ber_u1_lmmse(i) = rv.ber_u1_lmmse; fig4.ber_u2_lmmse(i) = rv.ber_u2_lmmse;
        fig4.ber_u1_jml(i)   = rv.ber_u1_jml;   fig4.ber_u2_jml(i)   = rv.ber_u2_jml;
        fig4.ber_u1_deep(i)  = rv.ber_u1_deep;  fig4.ber_u2_deep(i)  = rv.ber_u2_deep;
        fprintf('  [Doppler CRN] v=%2d m/s | U1 BER: %.4f/%.4f/%.4f/%.4f | U2 BER: %.4f/%.4f/%.4f/%.4f\n', ...
            spd_g(i), rv.ber_u1_zf, rv.ber_u1_lmmse, rv.ber_u1_jml, rv.ber_u1_deep, ...
            rv.ber_u2_zf, rv.ber_u2_lmmse, rv.ber_u2_jml, rv.ber_u2_deep);
    end

    % --- Fig 7: Native 16-QAM Practical SNR Range (10:5:35 dB, alpha_1 = 0.92, BOTH BER + Sum GMI) ---
    fig7.snr_g = snr_g_qam16;
    for i = 1:numel(snr_g_qam16)
        r16 = eval_waveform_point(net_16qam, p, snr_g_qam16(i), 12.0, 0.15, p.alpha_noma_16qam, 16, nFrames, p.eval_seed + 400 + i);
        fig7.ber_u1_zf(i)         = r16.ber_u1_zf;    fig7.ber_u2_zf(i)    = r16.ber_u2_zf;
        fig7.ber_u1_lmmse(i)      = r16.ber_u1_lmmse; fig7.ber_u2_lmmse(i) = r16.ber_u2_lmmse;
        fig7.ber_u1_jml(i)        = r16.ber_u1_jml;   fig7.ber_u2_jml(i)   = r16.ber_u2_jml;
        fig7.ber_u1_deep(i)       = r16.ber_u1_deep;  fig7.ber_u2_deep(i)  = r16.ber_u2_deep;
        fig7.gmi_u1_jml(i)        = r16.gmi_u1_jml;   fig7.gmi_u2_jml(i)   = r16.gmi_u2_jml;
        fig7.gmi_u1_deep(i)       = r16.gmi_u1_deep;  fig7.gmi_u2_deep(i)  = r16.gmi_u2_deep;
        fig7.gmi_sum_zf(i)        = r16.gmi_sum_zf;
        fig7.gmi_sum_lmmse(i)     = r16.gmi_sum_lmmse;
        fig7.gmi_sum_jml(i)       = r16.gmi_sum_jml;
        fig7.gmi_sum_deep(i)      = r16.gmi_sum_deep;
        fig7.sync_detect_16qam(i) = r16.sync_detect;
        if snr_g_qam16(i) == 20, pt_16_20 = r16; end
        fprintf('  [16-QAM a1=0.92] SNR %2d dB (Sync %.1f%%) | U1 BER: %.4f/%.4f/%.4f/%.4f | U2 BER: %.4f/%.4f/%.4f/%.4f | Sum GMI: %.3f/%.3f/%.3f/%.3f\n', ...
            snr_g_qam16(i), 100*r16.sync_detect, ...
            r16.ber_u1_zf, r16.ber_u1_lmmse, r16.ber_u1_jml, r16.ber_u1_deep, ...
            r16.ber_u2_zf, r16.ber_u2_lmmse, r16.ber_u2_jml, r16.ber_u2_deep, ...
            r16.gmi_sum_zf, r16.gmi_sum_lmmse, r16.gmi_sum_jml, r16.gmi_sum_deep);
    end

    %% 3. Measured Rapp PA Telemetry & GPU Inference Latency
    pa_telemetry.qpsk  = struct('active_rms', pt_anchor.tx_active_rms, 'max_peak', pt_anchor.tx_max_peak, ...
        'clip_frac', pt_anchor.tx_clip_frac, 'pa_comp_dB', pt_anchor.pa_comp_dB, 'pa_evm_dB', pt_anchor.pa_evm_dB);
    pa_telemetry.qam16 = struct('active_rms', pt_16_20.tx_active_rms, 'max_peak', pt_16_20.tx_max_peak, ...
        'clip_frac', pt_16_20.tx_clip_frac, 'pa_comp_dB', pt_16_20.pa_comp_dB, 'pa_evm_dB', pt_16_20.pa_evm_dB);
    fprintf('\n=== Measured Rapp PA & DAC Telemetry ===\n');
    fprintf('  QPSK  : activeRMS=%.4f | maxPeak=%.4f | clipFrac=%.4f%% | PA_comp=%.3f dB | PA_EVM=%.2f dB\n', ...
        pa_telemetry.qpsk.active_rms, pa_telemetry.qpsk.max_peak, 100*pa_telemetry.qpsk.clip_frac, ...
        pa_telemetry.qpsk.pa_comp_dB, pa_telemetry.qpsk.pa_evm_dB);
    fprintf('  16-QAM: activeRMS=%.4f | maxPeak=%.4f | clipFrac=%.4f%% | PA_comp=%.3f dB | PA_EVM=%.2f dB\n', ...
        pa_telemetry.qam16.active_rms, pa_telemetry.qam16.max_peak, 100*pa_telemetry.qam16.clip_frac, ...
        pa_telemetry.qam16.pa_comp_dB, pa_telemetry.qam16.pa_evm_dB);

    nTot = p.n_pilot_syms + p.n_data_syms;
    air_frame_us = (nTot * p.sps / p.fs) * 1e6;
    useGPU = canUseGPU();
    xOne = dlarray(zeros(1, nTot, 7, 1, 'single'), 'SSCB');
    xB64 = dlarray(zeros(1, nTot, 7, 64, 'single'), 'SSCB');
    if useGPU
        g = gpuDevice;
        xOneG = gpuArray(xOne); xB64G = gpuArray(xB64);
        for w = 1:25, predict(net_qpsk, xOneG); end
        wait(g);
        t0 = tic; for r = 1:400, predict(net_qpsk, xOneG); end; wait(g);
        lat_b1_us = (toc(t0) / 400) * 1e6;

        for w = 1:15, predict(net_qpsk, xB64G); end
        wait(g);
        t1 = tic; for r = 1:100, predict(net_qpsk, xB64G); end; wait(g);
        lat_b64_us = (toc(t1) / (100 * 64)) * 1e6;
        devName = g.Name;
    else
        for w = 1:10, predict(net_qpsk, xOne); end
        t0 = tic; for r = 1:100, predict(net_qpsk, xOne); end
        lat_b1_us = (toc(t0) / 100) * 1e6;
        for w = 1:5, predict(net_qpsk, xB64); end
        t1 = tic; for r = 1:20, predict(net_qpsk, xB64); end
        lat_b64_us = (toc(t1) / (20 * 64)) * 1e6;
        devName = 'CPU';
    end
    latency = struct('device', devName, 'air_frame_us', air_frame_us, ...
        'batch1_us', lat_b1_us, 'batch1_ms', lat_b1_us/1000, ...
        'batch64_us_per_frame', lat_b64_us, 'batch64_buffer_delay_ms', (64*air_frame_us)/1000);

    fprintf('\n=== GPU Inference Latency (%s) ===\n', devName);
    fprintf('  Single-Frame GPU Inference Latency (Batch=1): %.3f ms (%.1f us)\n', latency.batch1_ms, latency.batch1_us);
    fprintf('  Batched Throughput (Batch=64, 20.48 ms buffer): %.1f us/frame\n', latency.batch64_us_per_frame);

    %% 4. Save Sole Canonical Dataset (unified_paper_results.mat) & Export Fig1-Fig8
    results.params       = p;
    results.comp_qpsk    = comp_qpsk;
    results.comp_16qam   = comp_16qam;
    results.pa_telemetry = pa_telemetry;
    results.latency      = latency;
    results.max_orth_err = max_orth_err;
    results.fig1 = fig1; results.fig2 = fig2; results.fig3 = fig3; results.fig4 = fig4;
    results.fig5 = fig5; results.fig6 = fig6; results.fig7 = fig7; results.fig8 = fig8;

    save(fullfile(dataDir, 'unified_paper_results.mat'), 'results');
    fprintf('[OK] Saved sole unified dataset: %s\n', fullfile(dataDir, 'unified_paper_results.mat'));

    export_all_figures(results, p, figDir);
end

function ch_out = apply_crn_rho(ch_base, E_unit, rho_eff, rho_d, f_d)
    ch_out = ch_base;
    err_var = ch_base.omega_users .* max(0, 1 - rho_eff^2);
    err_sc  = reshape(sqrt(err_var), 1, numel(err_var), 1);
    ch_out.H_users_hat = rho_eff .* ch_base.H_users + E_unit .* err_sc;
    if ch_base.num_tx_ant == 1
        ch_out.h_users_hat = ch_out.H_users_hat(:, :, 1);
    else
        ch_out.h_users_hat = sqrt(sum(abs(ch_out.H_users_hat).^2, 3));
    end
    ch_out.f_d          = f_d;
    ch_out.rho_d        = rho_d;
    ch_out.rho_eff      = rho_eff;
    ch_out.sigma_err_sq = err_var;
end

function export_all_figures(R, p, figDir)
    % Fig 1: Unified Near-Eve MISO (Nt=4, eve_sic=true) Secrecy vs SNR
    f1 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 430]);
    subplot(1, 2, 1); hold on; grid on;
    plot(R.fig1.snr_g, R.fig1.r_leg_miso_noani,  'b-o',  'LineWidth', 1.8, 'DisplayName', 'Legit Sum (No ANI, \beta=0)');
    plot(R.fig1.snr_g, R.fig1.r_leg_miso_wiener, 'b--s', 'LineWidth', 1.9, 'DisplayName', sprintf('Legit Sum (Wiener AN, \\beta=%.2f)', R.fig1.beta_op_miso));
    plot(R.fig1.snr_g, R.fig1.r_eve_miso_noani,  'r-^',  'LineWidth', 1.8, 'DisplayName', 'SIC-Eve Sum (No ANI, \beta=0)');
    plot(R.fig1.snr_g, R.fig1.r_eve_miso_wiener, 'r--v', 'LineWidth', 1.9, 'DisplayName', sprintf('SIC-Eve Sum (Wiener AN, \\beta=%.2f)', R.fig1.beta_op_miso));
    xlabel('Transmit SNR (dB)'); ylabel('Achievable Sum Rate (bps/Hz)');
    title('(a) MISO (N_t=4, K=2) Legitimate vs. SIC-Eve Rates'); legend('Location', 'northwest');
    subplot(1, 2, 2); hold on; grid on;
    plot(R.fig1.snr_g, R.fig1.rs_siso_keyed,  'c-.^', 'LineWidth', 1.8, 'DisplayName', sprintf('SISO Keyed-AN (\\beta=%.2f, Wiener)', R.fig1.beta_op_miso));
    plot(R.fig1.snr_g, R.fig1.rs_miso_noani,  'k--o', 'LineWidth', 1.8, 'DisplayName', 'MISO No-ANI (N_t=4, \beta=0)');
    plot(R.fig1.snr_g, R.fig1.rs_miso_raw,    'r:d',  'LineWidth', 1.9, 'DisplayName', 'MISO Null-Space AN (Raw Aging — Stale CSI)');
    plot(R.fig1.snr_g, R.fig1.rs_miso_wiener, 'g-s',  'LineWidth', 2.2, 'DisplayName', sprintf('MISO Null-Space AN + Wiener CSI (\\beta=%.2f)', R.fig1.beta_op_miso));
    ylim([0 max(R.fig1.rs_miso_wiener)*1.28]);
    xlabel('Transmit SNR (dB)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    title('(b) Near-Eve SIC Threat: Null-Space AN + Wiener CSI'); legend('Location', 'northwest');
    save_pair(f1, figDir, 'Fig1_SecrecyRate_vs_SNR');

    % Fig 2: CRN Imperfect SIC & Pilot CSI Error
    f2 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 640 450]); hold on; grid on;
    mk = {'-o', '-s', '-^', '-d', '-v'};
    for si = 1:numel(R.fig2.sigma_e_grid)
        plot(R.fig2.xi_grid, R.fig2.rs_xi_matrix(si, :), mk{si}, 'LineWidth', 1.8, 'MarkerSize', 5, ...
            'DisplayName', sprintf('\\sigma_e = %.2f', R.fig2.sigma_e_grid(si)));
    end
    xlabel('Residual SIC Imperfection Factor (\xi)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    title(sprintf('MISO (N_t=4) Imperfect SIC & CSI Sensitivity (Wiener, \\beta=%.2f)', R.fig1.beta_op_miso));
    legend('Location', 'northeast');
    save_pair(f2, figDir, 'Fig2_Imperfect_SIC_CSI');

    % Fig 3: Two-Panel QPSK Full-RF BER vs SNR (Weak User U1 & Strong User U2)
    f3 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 440]);
    subplot(1, 2, 1); hold on; grid on;
    semilogy(R.fig3.snr_g, R.fig3.ber_u1_zf_15,    'r:o',  'LineWidth', 1.5, 'DisplayName', '1-Tap ZF (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u1_lmmse_15, 'r--s', 'LineWidth', 1.6, 'DisplayName', 'LMMSE Hard-SIC (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u1_jml_15,   'k-.^', 'LineWidth', 1.8, 'DisplayName', 'LMMSE+DD-CFO+Joint-ML (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u1_deep_15,  'b-o',  'LineWidth', 2.2, 'DisplayName', 'Deep-SIC Stage-1 (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u1_deep_05,  'g-d',  'LineWidth', 1.8, 'DisplayName', 'Deep-SIC Stage-1 (\beta=0.05)');
    set(gca, 'YScale', 'log'); yticks([0.02 0.05 0.1 0.2 0.3 0.5]); yticklabels({'0.02','0.05','0.10','0.20','0.30','0.50'}); ylim([0.02 0.50]);
    xlabel('Transmit SNR (dB)'); ylabel('Weak User (U1) BER');
    title('(a) Weak User (U1) Full-RF BER (QPSK, v=12 m/s)'); legend('Location', 'southwest');

    subplot(1, 2, 2); hold on; grid on;
    semilogy(R.fig3.snr_g, R.fig3.ber_u2_zf_15,    'r:o',  'LineWidth', 1.5, 'DisplayName', '1-Tap ZF (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u2_lmmse_15, 'r--s', 'LineWidth', 1.6, 'DisplayName', 'LMMSE Hard-SIC (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u2_jml_15,   'k-.^', 'LineWidth', 1.8, 'DisplayName', 'LMMSE+DD-CFO+Joint-ML (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u2_deep_15,  'b-o',  'LineWidth', 2.2, 'DisplayName', 'Deep-SIC Stage-2 (\beta=0.15)');
    semilogy(R.fig3.snr_g, R.fig3.ber_u2_deep_05,  'g-d',  'LineWidth', 1.8, 'DisplayName', 'Deep-SIC Stage-2 (\beta=0.05)');
    set(gca, 'YScale', 'log'); yticks([0.02 0.05 0.1 0.2 0.3 0.5]); yticklabels({'0.02','0.05','0.10','0.20','0.30','0.50'}); ylim([0.02 0.50]);
    xlabel('Transmit SNR (dB)'); ylabel('Strong User (U2) BER');
    title('(b) Strong User (U2) Full-RF BER (QPSK, v=12 m/s)'); legend('Location', 'southwest');
    save_pair(f3, figDir, 'Fig3_DeepSIC_vs_Classical_BER');

    % Fig 4: Two-Panel CRN Doppler Velocity Resilience (U1 & U2 BER)
    f4 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 430]);
    subplot(1, 2, 1); hold on; grid on;
    plot(R.fig4.spd_g, R.fig4.ber_u1_zf,    'r:o',  'LineWidth', 1.6, 'DisplayName', '1-Tap ZF');
    plot(R.fig4.spd_g, R.fig4.ber_u1_lmmse, 'r--s', 'LineWidth', 1.7, 'DisplayName', 'LMMSE Hard-SIC');
    plot(R.fig4.spd_g, R.fig4.ber_u1_jml,   'k-.^', 'LineWidth', 1.9, 'DisplayName', 'LMMSE+DD-CFO+Joint-ML');
    plot(R.fig4.spd_g, R.fig4.ber_u1_deep,  'b-o',  'LineWidth', 2.2, 'DisplayName', 'Deep-SIC Stage-1');
    ylim([0 max(R.fig4.ber_u1_zf)*1.25]);
    xlabel('UAV Velocity v (m/s)'); ylabel('Weak User (U1) Full-RF BER @ 20 dB');
    title('(a) U1 Doppler Resilience (CRN)'); legend('Location', 'northwest');

    subplot(1, 2, 2); hold on; grid on;
    plot(R.fig4.spd_g, R.fig4.ber_u2_zf,    'r:o',  'LineWidth', 1.6, 'DisplayName', '1-Tap ZF');
    plot(R.fig4.spd_g, R.fig4.ber_u2_lmmse, 'r--s', 'LineWidth', 1.7, 'DisplayName', 'LMMSE Hard-SIC');
    plot(R.fig4.spd_g, R.fig4.ber_u2_jml,   'k-.^', 'LineWidth', 1.9, 'DisplayName', 'LMMSE+DD-CFO+Joint-ML');
    plot(R.fig4.spd_g, R.fig4.ber_u2_deep,  'b-o',  'LineWidth', 2.2, 'DisplayName', 'Deep-SIC Stage-2');
    ylim([0 max(R.fig4.ber_u2_zf)*1.25]);
    xlabel('UAV Velocity v (m/s)'); ylabel('Strong User (U2) Full-RF BER @ 20 dB');
    title('(b) U2 Doppler Resilience (CRN)'); legend('Location', 'northwest');
    save_pair(f4, figDir, 'Fig4_Doppler_Velocity_Resilience');

    % Fig 5: Adaptive ANI & Smooth Spatial Secrecy Map
    f5 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 430]);
    subplot(1, 2, 1); hold on; grid on;
    plot(R.fig5.beta_grid, R.fig5.rs_ideal, 'b-o',  'LineWidth', 1.8, 'DisplayName', 'Ideal CSI/SIC (MISO N_t=4)');
    plot(R.fig5.beta_grid, R.fig5.rs_pred,  'g-s',  'LineWidth', 2.0, 'DisplayName', sprintf('Imperfect CSI + Wiener (\\beta^*=%.2f)', R.fig5.opt_beta_pred));
    plot(R.fig5.beta_grid, R.fig5.rs_raw,   'r--^', 'LineWidth', 1.7, 'DisplayName', sprintf('Imperfect CSI Raw Aging (\\beta^*=%.2f)', R.fig5.opt_beta_raw));
    xline(R.fig5.opt_beta_pred, ':k', 'LineWidth', 1.3, 'HandleVisibility', 'off');
    ylim([0 6.8]);
    xlabel('ANI Power Fraction (\beta)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    title('(a) Near-Eve SIC Threat: MISO (N_t=4) Adaptive ANI'); legend('Location', 'northwest');
    subplot(1, 2, 2);
    contourf(R.fig5.grid_xy, R.fig5.grid_xy, R.fig5.rs_map, 16, 'LineColor', 'none', 'HandleVisibility', 'off'); colorbar; hold on;
    plot(p.pos_users(:,1), p.pos_users(:,2), 'ko', 'MarkerFaceColor', 'g', 'MarkerSize', 8, 'DisplayName', 'Legitimate GUs');
    plot(p.pos_eves(:,1),  p.pos_eves(:,2),  'kx', 'LineWidth', 2.2, 'MarkerSize', 9, 'DisplayName', 'Eavesdroppers');
    xlabel('UAV X Position (m)'); ylabel('UAV Y Position (m)');
    title(sprintf('(b) Spatial Map R_s (Null-Space Jams Eves, \\beta^*=%.2f)', R.fig5.opt_beta_pred));
    legend('Location', 'southwest');
    save_pair(f5, figDir, 'Fig5_AdaptiveANI_and_SpatialMap');

    % Fig 6: Interior Optimal ANI Across UAV Speeds (Exact v=12 Match with Fig 5)
    f6 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 680 460]); hold on; grid on;
    cols = {'b-o', 'g-s', 'm-^'};
    for sv = 1:numel(R.fig6.speeds)
        b_opt = R.fig6.opt_betas(sv);
        tag = sprintf('Interior \\beta^*=%.2f', b_opt);
        plot(R.fig6.beta_grid, R.fig6.rs_pred_mat(sv, :), cols{sv}, 'LineWidth', 1.8, ...
            'DisplayName', sprintf('v=%d m/s + Wiener (\\rho=%.3f, %s)', R.fig6.speeds(sv), R.fig6.rho_preds(sv), tag));
    end
    plot(R.fig6.beta_grid, R.fig6.rs_raw_12, 'r--d', 'LineWidth', 1.6, 'DisplayName', 'v=12 m/s Raw Aging (No Predictor)');
    ylim([0 4.5]);
    xlabel('ANI Power Fraction (\beta)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    title('MISO (N_t=4) Near-Eve SIC Threat: ANI Tradeoff Across UAV Speeds'); legend('Location', 'northwest');
    save_pair(f6, figDir, 'Fig6_Interior_Optimal_ANI');

    % Fig 7: Native 16-QAM Extended Practical SNR Scaling (10:5:35 dB, alpha_1 = 0.92)
    f7 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 430]);
    subplot(1, 2, 1); hold on; grid on;
    semilogy(R.fig7.snr_g, R.fig7.ber_u1_jml,   'k-.^', 'LineWidth', 1.7, 'DisplayName', 'U1: LMMSE+DD-CFO+Joint-ML');
    semilogy(R.fig7.snr_g, R.fig7.ber_u1_deep,  'b-o',  'LineWidth', 2.0, 'DisplayName', 'U1: Native 16-QAM Deep-SIC');
    semilogy(R.fig7.snr_g, R.fig7.ber_u2_zf,    'r:s',  'LineWidth', 1.5, 'DisplayName', 'U2: 1-Tap ZF');
    semilogy(R.fig7.snr_g, R.fig7.ber_u2_lmmse, 'm--s', 'LineWidth', 1.6, 'DisplayName', 'U2: LMMSE Hard-SIC');
    semilogy(R.fig7.snr_g, R.fig7.ber_u2_jml,   'c-.d', 'LineWidth', 1.8, 'DisplayName', 'U2: LMMSE+DD-CFO+Joint-ML');
    semilogy(R.fig7.snr_g, R.fig7.ber_u2_deep,  'g-s',  'LineWidth', 2.2, 'DisplayName', 'U2: Native 16-QAM Deep-SIC');
    set(gca, 'YScale', 'log'); yticks([0.02 0.05 0.1 0.2 0.3 0.5]); yticklabels({'0.02','0.05','0.10','0.20','0.30','0.50'}); ylim([0.02 0.55]);
    xlabel('Transmit SNR (dB)'); ylabel('16-QAM Full-RF BER');
    title('(a) Native 16-QAM U1 & U2 BER (\alpha_1=0.92, v=12 m/s)'); legend('Location', 'southwest');

    subplot(1, 2, 2); hold on; grid on;
    plot(R.fig7.snr_g, R.fig7.gmi_sum_zf,    'r:s',  'LineWidth', 1.6, 'DisplayName', '1-Tap ZF');
    plot(R.fig7.snr_g, R.fig7.gmi_sum_lmmse, 'm--s', 'LineWidth', 1.7, 'DisplayName', 'LMMSE Hard-SIC');
    plot(R.fig7.snr_g, R.fig7.gmi_sum_jml,   'c-.d', 'LineWidth', 1.9, 'DisplayName', 'LMMSE+DD-CFO+Joint-ML');
    plot(R.fig7.snr_g, R.fig7.gmi_sum_deep,  'g-s',  'LineWidth', 2.2, 'DisplayName', 'Native 16-QAM Deep-SIC');
    xlabel('Transmit SNR (dB)'); ylabel('Uncalibrated s=1 Sum GMI (bps/Hz)');
    title('(b) Native 16-QAM Sum BICM-GMI (U1 + U2)'); legend('Location', 'northwest');
    save_pair(f7, figDir, 'Fig7_QPSK_vs_16QAM_DeepSIC');

    % Fig 8: Closed-Loop QPSK Empirical GMI (U1 & U2) & Net Secrecy Rate Rs_eff
    f8 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 430]);
    subplot(1, 2, 1); hold on; grid on;
    plot(R.fig8.snr_g, R.fig8.gmi_u1_jml,   'k-.^', 'LineWidth', 1.7, 'DisplayName', 'U1: LMMSE+DD-CFO+Joint-ML');
    plot(R.fig8.snr_g, R.fig8.gmi_u1_deep,  'b-o',  'LineWidth', 2.0, 'DisplayName', 'U1: Deep-SIC');
    plot(R.fig8.snr_g, R.fig8.gmi_u2_lmmse, 'm--s', 'LineWidth', 1.6, 'DisplayName', 'U2: LMMSE Hard-SIC');
    plot(R.fig8.snr_g, R.fig8.gmi_u2_jml,   'c-.d', 'LineWidth', 1.8, 'DisplayName', 'U2: LMMSE+DD-CFO+Joint-ML');
    plot(R.fig8.snr_g, R.fig8.gmi_u2_deep,  'g-s',  'LineWidth', 2.2, 'DisplayName', sprintf('U2: Deep-SIC (%.1fK)', R.comp_qpsk.nParams/1000));
    xlabel('Transmit SNR (dB)'); ylabel('Uncalibrated s=1 GMI (bps/Hz)');
    title('(a) QPSK Per-User Empirical GMI (v=12 m/s, \beta=0.15)'); legend('Location', 'southeast');

    subplot(1, 2, 2); hold on; grid on;
    plot(R.fig8.snr_g, R.fig8.rs_eff_zf,    'r:o',  'LineWidth', 1.5, 'DisplayName', '1-Tap ZF Classical SIC');
    plot(R.fig8.snr_g, R.fig8.rs_eff_lmmse, 'r--o', 'LineWidth', 1.6, 'DisplayName', 'Multi-Tap LMMSE Hard-SIC');
    plot(R.fig8.snr_g, R.fig8.rs_eff_jml,   'k-.^', 'LineWidth', 1.8, 'DisplayName', 'LMMSE + DD-CFO + Joint-ML');
    plot(R.fig8.snr_g, R.fig8.rs_eff_deep,  'b-s',  'LineWidth', 2.2, 'DisplayName', sprintf('Dilated 1D-ResNet+SE (%.1fK)', R.comp_qpsk.nParams/1000));
    xlabel('Transmit SNR (dB)'); ylabel('Empirical Sum Secrecy Rate R_{s,eff} (bps/Hz)');
    title('(b) Empirical Sum Secrecy (U1+U2 vs. M=2 SIC-Eve)'); legend('Location', 'northwest');
    save_pair(f8, figDir, 'Fig8_ClosedLoop_Effective_Secrecy');
    fprintf('[OK] Exported all 8 unified figures (.png + .pdf) to %s\n', figDir);
end

function save_pair(figH, figDir, baseName)
    exportgraphics(figH, fullfile(figDir, [baseName '.png']), 'Resolution', 300);
    exportgraphics(figH, fullfile(figDir, [baseName '.pdf']), 'ContentType', 'vector');
    close(figH);
end
