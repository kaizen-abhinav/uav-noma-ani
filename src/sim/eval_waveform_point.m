function res = eval_waveform_point(net, params, snr_dB, spd_ms, beta_op, alpha_vec, mod_ord, nFrames, seedVal)
% EVAL_WAVEFORM_POINT Unified, deterministic, oracle-free waveform evaluation
% across 1-Tap ZF, Multi-Tap LMMSE Hard-SIC, Multi-Tap LMMSE + DD-CFO + Joint-ML,
% and native Deep-SIC for BOTH U1 and U2, using uncalibrated (s=1) GMI and
% worst-case M=2 SIC-capable Eves (eve_sic = true).

    if nargin < 9 || isempty(seedVal)
        seedVal = params.eval_seed;
    end
    rng(seedVal, 'twister');

    p_loc = params;
    p_loc.mod_order = mod_ord;
    Np = p_loc.n_pilot_syms;
    Nd = p_loc.n_data_syms;
    nTot = Np + Nd;
    kb = log2(mod_ord);
    nb = Nd * kb;

    X_u1 = zeros(1, nTot, 7, nFrames, 'single');
    X_u2 = zeros(1, nTot, 7, nFrames, 'single');
    B1_t = zeros(nb, nFrames);
    B2_t = zeros(nb, nFrames);
    P1_zf = zeros(nb, nFrames); P2_zf = zeros(nb, nFrames);
    P1_lm = zeros(nb, nFrames); P2_lm = zeros(nb, nFrames);
    P1_jm = zeros(nb, nFrames); P2_jm = zeros(nb, nFrames);
    re1_acc = 0; re2_acc = 0;
    det1_cnt = 0; det2_cnt = 0;
    clip_acc = 0; comp_acc = 0; evm_lin_acc = 0; rms_acc = 0; max_pk = 0;

    txOv = struct('beta_ani', beta_op, 'alpha_noma', alpha_vec, 'mod_order', mod_ord);

    for f = 1:nFrames
        b1 = randi([0 1], nb, 1);
        b2 = randi([0 1], nb, 1);
        B1_t(:, f) = b1;
        B2_t(:, f) = b2;

        [txWav, txMeta] = noma_ani_tx(b1, b2, p_loc, txOv);
        chOv = struct('snr_dB', snr_dB, 'uav_speed', spd_ms, ...
            'cfo_hz', (2 * rand - 1) * p_loc.cfo_hz_max, 'enable_rf', true, ...
            'async_frame', true, 'mod_order', mod_ord, 'synth_eve_wav', false);
        [rx1_a, rx2_a, ~, chSt] = apply_rf_impairments(txWav, p_loc, chOv);
        [rx1_s, ss1] = sync_and_extract_frame(rx1_a, txMeta, p_loc);
        [rx2_s, ss2] = sync_and_extract_frame(rx2_a, txMeta, p_loc);

        det1_cnt = det1_cnt + double(ss1.detected);
        det2_cnt = det2_cnt + double(ss2.detected);
        txD = double(txWav);
        act = txD(p_loc.rrc_span*p_loc.sps + 1 : end - p_loc.rrc_span*p_loc.sps);
        rms_acc     = rms_acc + sqrt(mean(abs(act).^2));
        max_pk      = max(max_pk, max(abs(txD)));
        clip_acc    = clip_acc + txMeta.clipFrac;
        comp_acc    = comp_acc + double(chSt.pa_comp_dB);
        evm_lin_acc = evm_lin_acc + 10^(double(chSt.pa_evm_dB) / 10);

        rxOv = struct('beta_ani', beta_op, 'alpha_noma', alpha_vec, 'mod_order', mod_ord);
        rxSt = classical_sic_rx(rx1_s, rx2_s, txMeta, p_loc, rxOv);
        P1_zf(:, f) = double(rxSt.p1_zf);
        P2_zf(:, f) = double(rxSt.p2_zf);
        P1_lm(:, f) = double(rxSt.p1_lmmse);
        P2_lm(:, f) = double(rxSt.p2_lmmse);
        P1_jm(:, f) = double(rxSt.p1_jml);
        P2_jm(:, f) = double(rxSt.p2_jml);

        % Worst-case M=2 SIC-capable distortionless-RX Eve bound (eve_sic = true)
        he_pows = double(chSt.he_pow_total); % [1 x M]
        nv_sym  = double(chSt.noise_var_sym);
        sinr_e1 = max((he_pows * alpha_vec(1) * (1 - beta_op)) ./ ...
                      (he_pows * alpha_vec(2) * (1 - beta_op) + he_pows * beta_op + nv_sym));
        sinr_e2 = max((he_pows * alpha_vec(2) * (1 - beta_op)) ./ ...
                      (he_pows * beta_op + nv_sym));
        re1_acc = re1_acc + log2(1 + sinr_e1);
        re2_acc = re2_acc + log2(1 + sinr_e2);

        X_u1(:, :, :, f) = prepare_deepsic_frame(rx1_s, txMeta, p_loc, txOv);
        X_u2(:, :, :, f) = prepare_deepsic_frame(rx2_s, txMeta, p_loc, txOv);
    end

    if canUseGPU()
        dlX1 = gpuArray(dlarray(X_u1, 'SSCB'));
        dlX2 = gpuArray(dlarray(X_u2, 'SSCB'));
    else
        dlX1 = dlarray(X_u1, 'SSCB');
        dlX2 = dlarray(X_u2, 'SSCB');
    end
    dlY1 = predict(net, dlX1);
    dlY2 = predict(net, dlX2);
    yP1 = gather(extractdata(dlY1(:, Np+1:end, 1:kb, :)));
    yP2 = gather(extractdata(dlY2(:, Np+1:end, kb+1:end, :)));
    P1_d = double(reshape(permute(yP1, [3 2 1 4]), nb, nFrames));
    P2_d = double(reshape(permute(yP2, [3 2 1 4]), nb, nFrames));

    res.ber_u1_zf    = mean((P1_zf > 0.5) ~= (B1_t > 0.5), 'all');
    res.ber_u2_zf    = mean((P2_zf > 0.5) ~= (B2_t > 0.5), 'all');
    res.ber_u1_lmmse = mean((P1_lm > 0.5) ~= (B1_t > 0.5), 'all');
    res.ber_u2_lmmse = mean((P2_lm > 0.5) ~= (B2_t > 0.5), 'all');
    res.ber_u1_jml   = mean((P1_jm > 0.5) ~= (B1_t > 0.5), 'all');
    res.ber_u2_jml   = mean((P2_jm > 0.5) ~= (B2_t > 0.5), 'all');
    res.ber_u1_deep  = mean((P1_d  > 0.5) ~= (B1_t > 0.5), 'all');
    res.ber_u2_deep  = mean((P2_d  > 0.5) ~= (B2_t > 0.5), 'all');

    % Exact uncalibrated (s = 1) empirical BICM-GMI
    res.gmi_u1_zf    = compute_empirical_gmi(B1_t, P1_zf, kb);
    res.gmi_u2_zf    = compute_empirical_gmi(B2_t, P2_zf, kb);
    res.gmi_u1_lmmse = compute_empirical_gmi(B1_t, P1_lm, kb);
    res.gmi_u2_lmmse = compute_empirical_gmi(B2_t, P2_lm, kb);
    res.gmi_u1_jml   = compute_empirical_gmi(B1_t, P1_jm, kb);
    res.gmi_u2_jml   = compute_empirical_gmi(B2_t, P2_jm, kb);
    res.gmi_u1_deep  = compute_empirical_gmi(B1_t, P1_d,  kb);
    res.gmi_u2_deep  = compute_empirical_gmi(B2_t, P2_d,  kb);

    res.gmi_sum_zf    = res.gmi_u1_zf    + res.gmi_u2_zf;
    res.gmi_sum_lmmse = res.gmi_u1_lmmse + res.gmi_u2_lmmse;
    res.gmi_sum_jml   = res.gmi_u1_jml   + res.gmi_u2_jml;
    res.gmi_sum_deep  = res.gmi_u1_deep  + res.gmi_u2_deep;

    res.r_eve_u1  = re1_acc / nFrames;
    res.r_eve_u2  = re2_acc / nFrames;
    res.r_eve_sum = res.r_eve_u1 + res.r_eve_u2;

    res.rs_eff_zf    = max(0, res.gmi_u1_zf    - res.r_eve_u1) + max(0, res.gmi_u2_zf    - res.r_eve_u2);
    res.rs_eff_lmmse = max(0, res.gmi_u1_lmmse - res.r_eve_u1) + max(0, res.gmi_u2_lmmse - res.r_eve_u2);
    res.rs_eff_jml   = max(0, res.gmi_u1_jml   - res.r_eve_u1) + max(0, res.gmi_u2_jml   - res.r_eve_u2);
    res.rs_eff_deep  = max(0, res.gmi_u1_deep  - res.r_eve_u1) + max(0, res.gmi_u2_deep  - res.r_eve_u2);

    res.sync_detect = (det1_cnt + det2_cnt) / (2 * nFrames);

    res.tx_active_rms  = rms_acc / nFrames;
    res.tx_max_peak    = max_pk;
    res.tx_clip_frac   = clip_acc / nFrames;
    res.pa_comp_dB     = comp_acc / nFrames;
    res.pa_evm_dB      = 10 * log10(evm_lin_acc / nFrames);
end
