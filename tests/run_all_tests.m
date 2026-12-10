function run_all_tests()
% RUN_ALL_TESTS Hardened physical, DSP, ML, anti-leak, and cross-artifact suite.

    projRoot = fileparts(fileparts(mfilename('fullpath')));
    addpath(genpath(projRoot));
    fprintf('=== Running CREATE Lab NOMA-ANI Integrity Tests ===\n');
    params = get_sim_params();
    assert(params.alpha_noma_16qam(1) > 0.90, 'Config Failed: 16-QAM alpha_1 must exceed 0.90.');
    assert(isequal(params.pos_users, [-120, 0; 45, 0]) && isequal(params.pos_eves, [20, 15; -40, -35]), ...
        'Config Failed: Topology mismatch.');

    rng(params.seed, 'twister');
    ch_ref = generate_uav_channels(params, 10);
    sigma_n2_20dB = (params.P_total * mean(ch_ref.omega_users)) / 10^(20 / 10);

    %% Test 1: Perfect CSI & Hover Boundary Condition
    ov1 = struct('sigma_e', 0, 'uav_speed', 0);
    ch1 = generate_uav_channels(params, 1000, ov1);
    assert(abs(ch1.rho_d - 1.0) < 1e-12, 'Test 1 Failed: rho_d must be 1 at v=0.');
    assert(max(ch1.sigma_err_sq) < 1e-15, 'Test 1 Failed: CSI error variance must be 0.');
    assert(max(abs(ch1.h_users(:) - ch1.h_users_hat(:))) < 1e-12, 'Test 1 Failed: h_hat != h_true.');
    fprintf('[PASS] Test 1: Perfect CSI & Hover Boundary Condition\n');

    %% Test 2: Imperfect SIC Monotonicity
    rng(params.seed, 'twister');
    ch2 = generate_uav_channels(params, 5000, struct('sigma_e', 0.05, 'uav_speed', 5));
    m_perf_sic = compute_secrecy_metrics(ch2, params, struct('xi_sic', 0.0,  'sigma_n2', sigma_n2_20dB));
    m_imp_sic  = compute_secrecy_metrics(ch2, params, struct('xi_sic', 0.15, 'sigma_n2', sigma_n2_20dB));
    assert(m_perf_sic.R_sec > 0.2, 'Test 2 Failed: Baseline Rs must be positive.');
    assert(m_imp_sic.R_sec < m_perf_sic.R_sec, 'Test 2 Failed: Imperfect SIC must reduce secrecy rate.');
    assert(m_imp_sic.sop >= m_perf_sic.sop, 'Test 2 Failed: Imperfect SIC must increase or maintain SOP.');
    fprintf('[PASS] Test 2: Imperfect SIC Monotonicity (Rs: %.4f -> %.4f bps/Hz)\n', m_perf_sic.R_sec, m_imp_sic.R_sec);

    %% Test 3: ANI Wiretap Suppression
    rng(params.seed, 'twister');
    ch3 = generate_uav_channels(params, 5000, struct('sigma_e', 0, 'uav_speed', 0));
    m_no_ani   = compute_secrecy_metrics(ch3, params, struct('beta_ani', 0.0,  'xi_sic', 0.0, 'sigma_n2', sigma_n2_20dB));
    m_with_ani = compute_secrecy_metrics(ch3, params, struct('beta_ani', 0.20, 'xi_sic', 0.0, 'sigma_n2', sigma_n2_20dB));
    assert(m_with_ani.R_leg_sum < m_no_ani.R_leg_sum, 'Test 3 Failed: ANI power split must trade off sum throughput.');
    assert(all(m_with_ani.rate_eves(:) < m_no_ani.rate_eves(:)), 'Test 3 Failed: ANI must strictly degrade Eve wiretap capacity.');
    fprintf('[PASS] Test 3: ANI Wiretap Suppression (Eve Rate: %.4f -> %.4f bps/Hz)\n', ...
        m_no_ani.R_eve_sum, m_with_ani.R_eve_sum);

    %% Test 4: Doppler Aging Impact
    rng(params.seed, 'twister');
    ch_hover = generate_uav_channels(params, 5000, struct('sigma_e', 0, 'uav_speed', 0));
    rng(params.seed, 'twister');
    ch_fast  = generate_uav_channels(params, 5000, struct('sigma_e', 0, 'uav_speed', 30));
    m_hover = compute_secrecy_metrics(ch_hover, params, struct('xi_sic', 0.05, 'sigma_n2', sigma_n2_20dB));
    m_fast  = compute_secrecy_metrics(ch_fast,  params, struct('xi_sic', 0.05, 'sigma_n2', sigma_n2_20dB));
    assert(m_fast.R_sec < m_hover.R_sec, 'Test 4 Failed: High UAV Doppler speed must degrade secrecy rate.');
    fprintf('[PASS] Test 4: Doppler Aging Impact (Hover: %.4f -> 30 m/s: %.4f bps/Hz)\n', m_hover.R_sec, m_fast.R_sec);

    %% Test 5: Genuine MISO Null-Space Orthogonality, Orthonormality & Unit Beamformer
    rng(params.eval_seed, 'twister');
    ch_miso = generate_uav_channels(params, 1000, struct('num_tx_ant', 4, 'sigma_e', 0.05, 'uav_speed', 12));
    m_miso = compute_secrecy_metrics(ch_miso, params, struct('beta_ani', 0.15, 'xi_sic', 0.02, 'sigma_n2', sigma_n2_20dB, 'eve_sic', true));
    assert(m_miso.max_nullspace_err < 1e-10, 'Test 5 Failed: ||H_leg * W_AN||_F exceeded 1e-10.');
    assert(m_miso.max_wan_orth_err  < 1e-12, 'Test 5 Failed: ||W_AN^H * W_AN - I||_F exceeded 1e-12.');
    assert(m_miso.max_w_norm_err    < 1e-12, 'Test 5 Failed: |norm(w) - 1| exceeded 1e-12.');
    ch_bad = generate_uav_channels(params, 10, struct('num_tx_ant', 2));
    threw = false;
    try
        compute_secrecy_metrics(ch_bad, params, struct('an_mode', 'miso_nullspace'));
    catch
        threw = true;
    end
    assert(threw, 'Test 5 Failed: Nt=2, K=2 must be rejected for MISO null-space AN.');
    fprintf('[PASS] Test 5: MISO (Nt=4, K=2) Null-Space (||H*W||=%.2e, ||W^H W-I||=%.2e, |w|-1=%.2e)\n', ...
        m_miso.max_nullspace_err, m_miso.max_wan_orth_err, m_miso.max_w_norm_err);

    %% Test 6: Jakes LTV Doppler Waveform ACF vs J0 (Flat & 3-Tap Full-RF)
    rng(params.eval_seed, 'twister');
    spd_t = 30.0; fD_t = (spd_t * params.fc) / params.c;
    dummyWav = complex(ones(8001, 1, 'single'));
    nTrialsAcf = 2500;
    dt_idx = [1, 1001, 2001, 4001, 6001, 8001];
    dt_sec = (dt_idx - 1) / params.fs;
    rho_0 = 10^(params.rho_0_dB / 10);
    d_u = sqrt(params.H_uav^2 + sum((params.pos_users - params.pos_uav).^2, 2));
    om_u = rho_0 ./ (d_u.^2);
    g_u1 = sqrt(om_u(1) / mean(om_u));
    pdp = sqrt([1.0, 0.063, 0.016]); pdp = pdp / norm(pdp);

    acf_flat = zeros(1, numel(dt_idx));
    acf_tap1 = zeros(1, numel(dt_idx));
    acf_tap2 = zeros(1, numel(dt_idx));
    for tr = 1:nTrialsAcf
        [~, ~, ~, chF] = apply_rf_impairments(dummyWav, params, ...
            struct('uav_speed', spd_t, 'cfo_hz', 0, 'enable_rf', false, 'async_frame', false, 'synth_eve_wav', false));
        hF = double(chF.h1_taps(dt_idx, 1)) / g_u1;
        acf_flat = acf_flat + real(hF.' .* conj(hF(1)));

        [~, ~, ~, chM] = apply_rf_impairments(dummyWav, params, ...
            struct('uav_speed', spd_t, 'cfo_hz', 0, 'enable_rf', true, 'async_frame', false, 'synth_eve_wav', false));
        hM1 = double(chM.h1_taps(dt_idx, 1)) / (g_u1 * pdp(1));
        hM2 = double(chM.h1_taps(dt_idx, 2)) / (g_u1 * pdp(2));
        acf_tap1 = acf_tap1 + real(hM1.' .* conj(hM1(1)));
        acf_tap2 = acf_tap2 + real(hM2.' .* conj(hM2(1)));
    end
    j0_ref = besselj(0, 2 * pi * fD_t * dt_sec);
    err_flat = max(abs(acf_flat / nTrialsAcf - j0_ref));
    err_tap1 = max(abs(acf_tap1 / nTrialsAcf - j0_ref));
    err_tap2 = max(abs(acf_tap2 / nTrialsAcf - j0_ref));
    assert(err_flat < 0.06 && err_tap1 < 0.06 && err_tap2 < 0.06, ...
        sprintf('Test 6 Failed: Jakes ACF err flat=%.4f, tap1=%.4f, tap2=%.4f.', err_flat, err_tap1, err_tap2));
    fprintf('[PASS] Test 6: Waveform Jakes LTV ACF vs J0 (flat=%.4f, RF tap1=%.4f, tap2=%.4f)\n', err_flat, err_tap1, err_tap2);

    %% Test 7: predict_jakes_csi Wiener Correlation & MSE Beats Zero-Order Hold
    rng(params.eval_seed, 'twister');
    L_h = 8; Tf = params.csi_delay; fD_w = (20.0 * params.fc) / params.c;
    t_full = (0:L_h) * Tf;
    N_w = 2000;
    h_seq = zeros(N_w, L_h + 1);
    for tr = 1:N_w
        h_seq(tr, :) = generate_jakes_sos(1, t_full, fD_w, 16).';
    end
    snr_p_dB = 20;
    h_noisy_hist = h_seq(:, 1:L_h) + sqrt(10^(-snr_p_dB/10)/2)*(randn(N_w, L_h) + 1j*randn(N_w, L_h));
    [h_pred, rho_pred] = predict_jakes_csi(h_noisy_hist, fD_w, Tf, snr_p_dB, 1);
    rho_cf = compute_wiener_rho(fD_w, Tf, L_h, snr_p_dB, 1);
    assert(abs(rho_pred - rho_cf) < 1e-12, 'Test 7 Failed: Closed-form rho_pred mismatch.');
    mse_wiener = mean(abs(h_seq(:, end) - h_pred).^2);
    mse_zoh    = mean(abs(h_seq(:, end) - h_noisy_hist(:, end)).^2);
    assert(mse_wiener < mse_zoh, 'Test 7 Failed: Wiener predictor must beat zero-order hold.');
    fprintf('[PASS] Test 7: Wiener Jakes Predictor (rho=%.4f, MSE: %.4f < ZOH %.4f)\n', rho_pred, mse_wiener, mse_zoh);

    %% Test 8: Multi-Tap ZC CFO, Full-RF Rayleigh +-350 Hz Tracking & Tamper-Invariant txMeta
    Np = params.n_pilot_syms; Rs = params.fs / params.sps;
    rrc = rcosdesign(params.rrc_rolloff, params.rrc_span, params.sps, 'sqrt');
    pilots = exp(-1j*pi*(0:Np-1)'.*((0:Np-1)'+mod(Np,2))/Np);
    rng(params.eval_seed + 8, 'twister');
    e_1tap_mp = []; e_4tap_mp = []; e_dd_awgn = [];
    idx1 = (1:Np-1).' / Rs; dfs_t = linspace(-350, 350, 71);
    for f = 1:80
        h_mp = pdp(:) .* (randn(3, 1) + 1j * randn(3, 1)) / sqrt(2);
        tx_p = upfirdn([pilots; randn(params.n_data_syms, 1)], rrc, params.sps, 1);
        y_mp = filter(h_mp, 1, tx_p) + sqrt(10^(-4.0)/2)*(randn(size(tx_p))+1j*randn(size(tx_p)));
        mf_p = upfirdn(y_mp, rrc, 1, params.sps);
        sym_p = mf_p(params.rrc_span+1 : params.rrc_span+Np);
        [~, i1] = max(abs(pilots(2:Np)' * (sym_p(2:Np) .* exp(-1j*2*pi*idx1*dfs_t))));
        e_1tap_mp(end+1) = dfs_t(i1); %#ok<AGROW>
        [df4, ~] = estimate_pilot_cfo_4tap(sym_p, pilots, Np, Rs, params.cfo_hz_max);
        e_4tap_mp(end+1) = df4; %#ok<AGROW>
    end
    assert(sqrt(mean(e_4tap_mp.^2)) < 0.7 * sqrt(mean(e_1tap_mp.^2)), ...
        'Test 8 Failed: 4-tap ZC CFO must substantially reduce multipath CFO RMSE vs 1-tap.');

    b1d = randi([0 1], params.n_data_syms*2, 1); b2d = randi([0 1], params.n_data_syms*2, 1);
    [tx_d, mt_d] = noma_ani_tx(b1d, b2d, params, struct('beta_ani', 0.15));
    for f = 1:60
        nv_d = (sqrt(params.sps)*params.tx_sample_rms_qpsk)^2 / 10^(25/10);
        rx_d = double(tx_d) + sqrt(nv_d/2)*(randn(size(tx_d))+1j*randn(size(tx_d)));
        [eq_d, ~, ~, dfp_d] = lmmse_equalize_frame(rx_d, mt_d, params, 0.15);
        [~, dfr_d] = dd_cfo_track(eq_d, double(mt_d.pilots), 0.15, params.alpha_noma, 4, Np, Rs);
        e_dd_awgn(end+1) = dfp_d + dfr_d; %#ok<AGROW>
    end
    rmse_dd_det = sqrt(mean(e_dd_awgn.^2));
    assert(rmse_dd_det < 25.0, sprintf('Test 8 Failed: Deterministic DD-CFO RMSE %.2f Hz >= 25 Hz.', rmse_dd_det));

    % Realistic Full-RF Rayleigh + +-350 Hz CFO benchmark at 25 dB, v=12 m/s
    e_rf_pil = []; e_rf_dd = [];
    for f = 1:100
        cfo_inj = (2 * rand - 1) * params.cfo_hz_max;
        [~, r2_c] = apply_rf_impairments(tx_d, params, struct('snr_dB', 25, 'uav_speed', 12, ...
            'cfo_hz', cfo_inj, 'enable_rf', true, 'async_frame', true));
        [s2_c, ~] = sync_and_extract_frame(r2_c, mt_d, params);
        [eq_c, ~, ~, dfp_c] = lmmse_equalize_frame(s2_c, mt_d, params, 0.15);
        [~, dfr_c] = dd_cfo_track(eq_c, double(mt_d.pilots), 0.15, params.alpha_noma, 4, Np, Rs);
        e_rf_pil(end+1) = dfp_c - cfo_inj; %#ok<AGROW>
        e_rf_dd(end+1)  = (dfp_c + dfr_c) - cfo_inj; %#ok<AGROW>
    end
    assert(median(abs(e_rf_dd)) < median(abs(e_rf_pil)) && median(abs(e_rf_dd)) < 60, ...
        'Test 8 Failed: Full-RF Rayleigh DD-CFO must beat pilot-only median error (<60 Hz).');

    % Structural + active txMeta tamper invariance check
    forbid = {'scaleFactor','txGain','s1','s2','zcSyncRef','alpha_noma','beta_ani','mod_order'};
    for k = 1:numel(forbid)
        assert(~isfield(mt_d, forbid{k}), sprintf('Test 8 Failed: Forbidden field %s in txMeta.', forbid{k}));
    end
    mt_tamper = mt_d;
    mt_tamper.scaleFactor = 999.0; mt_tamper.txGain = 999.0;
    mt_tamper.s1 = complex(ones(params.n_data_syms,1)); mt_tamper.s2 = complex(-ones(params.n_data_syms,1));
    ref_st = classical_sic_rx(s2_c, s2_c, mt_d, params, struct('beta_ani', 0.15));
    tam_st = classical_sic_rx(s2_c, s2_c, mt_tamper, params, struct('beta_ani', 0.15));
    ref_x  = prepare_deepsic_frame(s2_c, mt_d, params, struct('beta_ani', 0.15));
    tam_x  = prepare_deepsic_frame(s2_c, mt_tamper, params, struct('beta_ani', 0.15));
    tamp_diff = max(abs(ref_st.p2_jml - tam_st.p2_jml), [], 'all') + max(abs(ref_x(:) - tam_x(:)));
    assert(tamp_diff == 0 && isequal(size(ref_x), [1, Np + params.n_data_syms, 7]) && all(isfinite(ref_x(:))), ...
        'Test 8 Failed: Active txMeta tamper check or feature shape failed.');
    fprintf('[PASS] Test 8: ZC 4-Tap (%.1f->%.1f Hz), Full-RF DD-CFO (med %.1f Hz, RMSE %.1f Hz), Det %.1f Hz, Tamper=0.00e+00\n', ...
        sqrt(mean(e_1tap_mp.^2)), sqrt(mean(e_4tap_mp.^2)), median(abs(e_rf_dd)), sqrt(mean(e_rf_dd.^2)), rmse_dd_det);

    %% Test 9: Rapp PA Nonlinearity & Linear Es/N0 Calibration (QPSK & 16-QAM)
    u1_rel_dB = 10 * log10(om_u(1) / mean(om_u));
    pa_str = '';
    for m_t = [4, 16]
        rng(params.eval_seed + 90 + m_t, 'twister');
        kb_t = log2(m_t);
        if m_t == 16
            al_t = params.alpha_noma_16qam;
            txG_t = sqrt(params.sps) * params.tx_sample_rms_16qam;
        else
            al_t = params.alpha_noma;
            txG_t = sqrt(params.sps) * params.tx_sample_rms_qpsk;
        end
        evm_acc = 0; clip_acc = 0; sigP = 0; noiP = 0;
        for f = 1:150
            b1t = randi([0 1], params.n_data_syms*kb_t, 1);
            b2t = randi([0 1], params.n_data_syms*kb_t, 1);
            [txP, mtP] = noma_ani_tx(b1t, b2t, params, struct('beta_ani', 0.15, 'alpha_noma', al_t, 'mod_order', m_t));
            [~, ~, ~, stP] = apply_rf_impairments(txP, params, struct('snr_dB', 20, 'uav_speed', 0, ...
                'cfo_hz', 0, 'enable_rf', true, 'async_frame', false, 'mod_order', m_t));
            evm_acc  = evm_acc + 10^(double(stP.pa_evm_dB)/10);
            clip_acc = clip_acc + mtP.clipFrac;

            [r1L, ~, ~, stL] = apply_rf_impairments(txP, params, struct('snr_dB', 20, 'uav_speed', 0, ...
                'cfo_hz', 0, 'enable_rf', false, 'async_frame', false, 'mod_order', m_t));
            mfL = upfirdn(double(r1L), double(mtP.rrcFilt), 1, params.sps);
            symL = mfL(params.rrc_span+1 : params.rrc_span+Np);
            s_ref = txG_t * double(stL.h1_true) * double(mtP.pilots);
            sigP = sigP + mean(abs(s_ref(3:end)).^2);
            noiP = noiP + mean(abs(symL(3:end) - s_ref(3:end)).^2);
        end
        m_evm = 10 * log10(evm_acc / 150);
        m_clp = clip_acc / 150;
        m_esn = 10 * log10(sigP / noiP);
        assert(m_evm > -30 && m_evm < -12, sprintf('Test 9 Failed: %d-QAM PA EVM %.2f out of [-30,-12].', m_t, m_evm));
        assert(m_clp > 0 && m_clp < 0.01, sprintf('Test 9 Failed: %d-QAM Clip %.5f out of (0,0.01).', m_t, m_clp));
        assert(abs(m_esn - (20.0 + u1_rel_dB)) <= 0.5, sprintf('Test 9 Failed: %d-QAM Es/N0 %.2f.', m_t, m_esn));
        pa_str = [pa_str, sprintf('%dQ[EVM=%.2fdB,Clip=%.3f%%,Es=%.2fdB] ', m_t, m_evm, 100*m_clp, m_esn)]; %#ok<AGROW>
    end
    % Issue #2 regression: 4-output calls without synth_eve_wav=false must populate rxEve
    [r1_reg, ~, rE_reg, ~] = apply_rf_impairments(txP, params, struct('snr_dB', 20, 'enable_rf', true, 'async_frame', false));
    assert(~isempty(rE_reg) && numel(rE_reg) == numel(r1_reg), 'Test 9 Failed: 4-output apply_rf_impairments returned empty rxEve.');
    [~, ~, rE_skip, ~] = apply_rf_impairments(txP, params, struct('snr_dB', 20, 'enable_rf', true, 'async_frame', false, 'synth_eve_wav', false));
    assert(isempty(rE_skip), 'Test 9 Failed: explicit synth_eve_wav=false must return empty rxEve.');
    fprintf('[PASS] Test 9: Active PA & Es/N0: %s\n', strtrim(pa_str));

    %% Test 10: Blind Sync Timing, Receiver Hierarchy & GMI >= BSC_MI (QPSK & 16-QAM)
    dataDir = fullfile(projRoot, 'results', 'data');
    qpskFile  = fullfile(dataDir, 'deepsic_net.mat');
    qam16File = fullfile(dataDir, 'deepsic_net_16qam.mat');
    assert(exist(qpskFile, 'file') == 2 && exist(qam16File, 'file') == 2, 'Test 10 Failed: Missing checkpoints.');
    nQ = load(qpskFile, 'net', 'stats'); n16 = load(qam16File, 'net', 'stats');

    % Verify blind sync sample timing error median < 0.5 samples at 10-25 dB
    rng(params.eval_seed + 900, 'twister');
    [txSync, mtSync] = noma_ani_tx(b1d, b2d, params, struct('beta_ani', 0.15));
    for snr_s = [10, 20]
        terr = zeros(1, 100);
        for f = 1:100
            [r1s, ~, ~, sts] = apply_rf_impairments(txSync, params, struct('snr_dB', snr_s, 'uav_speed', 12, ...
                'cfo_hz', (2*rand-1)*params.cfo_hz_max, 'enable_rf', true, 'async_frame', true));
            [~, sss] = sync_and_extract_frame(r1s, mtSync, params);
            terr(f) = abs(sss.estStartIdx - sts.true_start_idx);
        end
        assert(median(terr) <= 0.5, sprintf('Test 10 Failed: Sync timing median %.2f at %d dB.', median(terr), snr_s));
    end

    r_q5    = eval_waveform_point(nQ.net,  params, 5,  12.0, 0.15, params.alpha_noma,       4,  250, params.eval_seed + 901);
    r_q20   = eval_waveform_point(nQ.net,  params, 20, 12.0, 0.15, params.alpha_noma,       4,  250, params.eval_seed + 902);
    r_16_10 = eval_waveform_point(n16.net, params, 10, 12.0, 0.15, params.alpha_noma_16qam, 16, 250, params.eval_seed + 903);
    r_16_30 = eval_waveform_point(n16.net, params, 30, 12.0, 0.15, params.alpha_noma_16qam, 16, 250, params.eval_seed + 904);

    assert(r_q20.ber_u2_jml <= r_q20.ber_u2_lmmse + 1e-4 && r_q20.ber_u2_lmmse <= r_q20.ber_u2_zf + 1e-4, ...
        'Test 10 Failed: QPSK 20 dB U2 classical hierarchy violated.');
    assert(r_16_30.ber_u2_jml <= r_16_30.ber_u2_lmmse + 1e-4 && r_16_30.ber_u2_lmmse <= r_16_30.ber_u2_zf + 1e-4, ...
        'Test 10 Failed: 16-QAM 30 dB U2 classical hierarchy violated.');
    assert(r_q20.ber_u2_deep < r_q20.ber_u2_jml && r_16_30.ber_u2_deep < r_16_30.ber_u2_jml, ...
        'Test 10 Failed: Deep-SIC must beat Joint-ML on QPSK 20 dB and 16-QAM 30 dB U2.');
    assert(r_q20.ber_u1_deep < r_q5.ber_u1_deep && r_q20.ber_u2_deep < r_q5.ber_u2_deep && ...
           r_16_30.ber_u1_deep < r_16_10.ber_u1_deep && r_16_30.ber_u2_deep < r_16_10.ber_u2_deep, ...
        'Test 10 Failed: U1/U2 BER not monotonic.');
    assert(r_q5.sync_detect > 0.90, sprintf('Test 10 Failed: 5 dB sync_detect = %.3f <= 0.90.', r_q5.sync_detect));

    bsc_mi = @(e) max(0, 1 + e.*log2(max(e,1e-12)) + (1-e).*log2(max(1-e,1e-12)));
    pts = {r_q5, 2; r_q20, 2; r_16_10, 4; r_16_30, 4};
    min_margin = Inf;
    for ptIdx = 1:size(pts, 1)
        rr = pts{ptIdx, 1}; kb = pts{ptIdx, 2};
        margins = [ ...
            rr.gmi_u1_zf    - kb*bsc_mi(rr.ber_u1_zf),    rr.gmi_u2_zf    - kb*bsc_mi(rr.ber_u2_zf), ...
            rr.gmi_u1_lmmse - kb*bsc_mi(rr.ber_u1_lmmse), rr.gmi_u2_lmmse - kb*bsc_mi(rr.ber_u2_lmmse), ...
            rr.gmi_u1_jml   - kb*bsc_mi(rr.ber_u1_jml),   rr.gmi_u2_jml   - kb*bsc_mi(rr.ber_u2_jml), ...
            rr.gmi_u1_deep  - kb*bsc_mi(rr.ber_u1_deep),  rr.gmi_u2_deep  - kb*bsc_mi(rr.ber_u2_deep)];
        min_margin = min([min_margin, margins]);
    end
    assert(min_margin >= -0.02, sprintf('Test 10 Failed: GMI < BSC_MI (min margin %.4f < -0.02).', min_margin));
    fprintf('[PASS] Test 10: Hierarchy, Sync@5dB=%.1f%%, Min(GMI-BSC)=%+.4f\n', 100*r_q5.sync_detect, min_margin);

    %% Test 11: Unified Paper Invariants, Freshness & Live Validation Seed Parity
    uniFile = fullfile(dataDir, 'unified_paper_results.mat');
    if exist(uniFile, 'file') == 2
        S = load(uniFile, 'results'); R = S.results;
        assert(~isfield(R.fig8, 'ber_u2_deep') && ~isfield(R.fig8, 'ber_u1_deep'), 'Test 11 Failed: Dead fig8.ber_*_deep field present.');
        assert(R.fig1.rs_miso_wiener(R.fig1.snr_g == 20) > R.fig1.rs_miso_noani(R.fig1.snr_g == 20), ...
            'Test 11 Failed: Fig 1 Wiener MISO must beat No-ANI at 20 dB.');
        assert(all(diff(R.fig2.rs_xi_matrix, 1, 1) <= 1e-12, 'all') && all(diff(R.fig2.rs_xi_matrix, 1, 2) <= 1e-12, 'all'), ...
            'Test 11 Failed: Fig 2 not monotonic.');
        assert(max(abs(R.fig3.ber_u2_deep_15(R.fig3.snr_g == 20) - R.fig4.ber_u2_deep(R.fig4.spd_g == 12))) < 1e-12, ...
            'Test 11 Failed: Fig 3/4 anchor mismatch.');
        assert(all(diff(R.fig4.ber_u2_deep) >= -0.001) && all(diff(R.fig4.ber_u2_jml) >= -0.001), ...
            'Test 11 Failed: Fig 4 artificial velocity dip > 0.001.');
        assert(max(abs(R.fig5.rs_pred - R.fig6.rs_pred_mat(R.fig6.speeds == 12, :))) < 1e-12, ...
            'Test 11 Failed: Fig 5 and Fig 6 v=12 m/s curves differ.');
        assert(all(R.fig7.ber_u2_deep(4:end) < R.fig7.ber_u2_jml(4:end)) && ...
               all(R.fig7.ber_u2_jml(3:end) <= R.fig7.ber_u2_lmmse(3:end) + 1e-4) && ...
               all(diff(R.fig7.gmi_sum_deep) > 0) && all(R.fig7.gmi_sum_deep > R.fig7.gmi_sum_jml), ...
            'Test 11 Failed: Fig 7 hierarchy or GMI monotonicity failed.');

        % GMI >= BSC_MI across ALL Fig 8 & Fig 7 unified 1000-frame operating points
        min_uni_m = Inf;
        for si = 1:numel(R.fig8.snr_g)
            mm = [ ...
                R.fig8.gmi_u1_zf(si)    - 2*bsc_mi(R.fig3.ber_u1_zf_15(si)),    R.fig8.gmi_u2_zf(si)    - 2*bsc_mi(R.fig3.ber_u2_zf_15(si)), ...
                R.fig8.gmi_u1_lmmse(si) - 2*bsc_mi(R.fig3.ber_u1_lmmse_15(si)), R.fig8.gmi_u2_lmmse(si) - 2*bsc_mi(R.fig3.ber_u2_lmmse_15(si)), ...
                R.fig8.gmi_u1_jml(si)   - 2*bsc_mi(R.fig3.ber_u1_jml_15(si)),   R.fig8.gmi_u2_jml(si)   - 2*bsc_mi(R.fig3.ber_u2_jml_15(si)), ...
                R.fig8.gmi_u1_deep(si)  - 2*bsc_mi(R.fig3.ber_u1_deep_15(si)),  R.fig8.gmi_u2_deep(si)  - 2*bsc_mi(R.fig3.ber_u2_deep_15(si))];
            min_uni_m = min([min_uni_m, mm]);
        end
        for si = 1:numel(R.fig7.snr_g)
            mm7 = [ ...
                R.fig7.gmi_sum_zf(si)    - 4*(bsc_mi(R.fig7.ber_u1_zf(si))    + bsc_mi(R.fig7.ber_u2_zf(si))), ...
                R.fig7.gmi_sum_lmmse(si) - 4*(bsc_mi(R.fig7.ber_u1_lmmse(si)) + bsc_mi(R.fig7.ber_u2_lmmse(si))), ...
                R.fig7.gmi_sum_jml(si)   - 4*(bsc_mi(R.fig7.ber_u1_jml(si))   + bsc_mi(R.fig7.ber_u2_jml(si))), ...
                R.fig7.gmi_sum_deep(si)  - 4*(bsc_mi(R.fig7.ber_u1_deep(si))  + bsc_mi(R.fig7.ber_u2_deep(si)))];
            min_uni_m = min([min_uni_m, mm7]);
        end
        assert(min_uni_m >= -0.02, sprintf('Test 11 Failed: Unified GMI < BSC_MI (%.4f < -0.02).', min_uni_m));

        % Timestamp ordering: src/*.m < checkpoints < unified_paper_results.mat
        srcCheck = {'config/get_sim_params.m', 'src/channel/apply_rf_impairments.m', ...
            'src/phy/sync_and_extract_frame.m', 'src/phy/lmmse_equalize_frame.m', ...
            'src/phy/dd_cfo_track.m', 'src/ml/prepare_deepsic_frame.m', 'src/ml/train_deepsic_rtx_streaming.m'};
        tQ = dir(qpskFile).datenum; t16 = dir(qam16File).datenum; tU = dir(uniFile).datenum;
        for ci = 1:numel(srcCheck)
            ts = dir(fullfile(projRoot, srcCheck{ci})).datenum;
            assert(ts < tQ && ts < t16, sprintf('Test 11 Failed: Checkpoint older than %s.', srcCheck{ci}));
        end
        assert(tQ < tU && t16 < tU, 'Test 11 Failed: unified_paper_results.mat older than checkpoints.');

        % Live validation seed parity against stored checkpoint stats
        for m_v = [4, 16]
            pv = params; pv.mod_order = m_v; kb_v = log2(m_v);
            if m_v == 16, ck = n16; else, ck = nQ; end
            [Xv, Yv] = synth_deepsic_batch(pv, 1024, pv.seed + 500 + m_v, 0);
            dlXv = dlarray(Xv, 'SSCB');
            if canUseGPU(), dlXv = gpuArray(dlXv); end
            dlPredV = predict(ck.net, dlXv);
            yPV = gather(extractdata(dlPredV(:, Np+1:end, :, :)));
            yTV = Yv(:, Np+1:end, :, :);
            v1 = mean((yPV(:, :, 1:kb_v, :) > 0.5) ~= (yTV(:, :, 1:kb_v, :) > 0.5), 'all');
            v2 = mean((yPV(:, :, kb_v+1:end, :) > 0.5) ~= (yTV(:, :, kb_v+1:end, :) > 0.5), 'all');
            assert(abs(v1 - ck.stats.valBerU1Hist(end)) < 1e-6 && abs(v2 - ck.stats.valBerU2Hist(end)) < 1e-6, ...
                sprintf('Test 11 Failed: %d-QAM live val parity mismatch.', m_v));
        end
        fprintf('[PASS] Test 11: Unified Paper Invariants (Min GMI-BSC=%+.4f, Freshness & Val Parity OK)\n', min_uni_m);
    else
        fprintf('[INFO] Test 11 skipped (unified_paper_results.mat not yet generated).\n');
    end

    fprintf('=== ALL INTEGRITY TESTS PASSED ===\n');
end