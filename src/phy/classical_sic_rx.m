function rxStats = classical_sic_rx(rxU1, rxU2, txMeta, params, overrides)
% CLASSICAL_SIC_RX Oracle-free classical NOMA-ANI receiver suite implementing:
%   1. 1-Tap ZF + 4-Tap LS Pilot CFO + 2-Component Outlier-Mixture Hard-SIC
%   2. Multi-Tap LMMSE Hard-SIC + 2-Component Outlier-Mixture Hard-SIC
%   3. Multi-Tap LMMSE + Soft DD-CFO + Exact M^2 Joint-ML (no isotropic EM loop)

    if nargin < 5, overrides = struct(); end
    beta  = get_field_or(overrides, 'beta_ani', params.beta_ani);
    alpha = get_field_or(overrides, 'alpha_noma', params.alpha_noma);
    M_ord = get_field_or(overrides, 'mod_order', params.mod_order);
    sps   = params.sps;
    span  = params.rrc_span;
    Np    = txMeta.n_pilot;
    Nd    = txMeta.n_data;
    rrc   = double(txMeta.rrcFilt);
    pilots = double(txMeta.pilots);
    z_ani  = double(txMeta.z_ani);
    Rs     = params.fs / sps;

    [c_const, c_bits] = get_constellation_lut(M_ord);
    kb = log2(M_ord);

    %% 1. 1-Tap ZF Classical SIC
    mf1 = upfirdn(double(rxU1), rrc, 1, sps);
    mf2 = upfirdn(double(rxU2), rrc, 1, sps);
    sym1 = mf1(span+1 : span+Np+Nd);
    sym2 = mf2(span+1 : span+Np+Nd);

    [p1_zf] = run_1tap_zf_rx(sym1, pilots, z_ani, beta, alpha, M_ord, Np, Nd, Rs, params, c_const, c_bits, 1);
    [p2_zf] = run_1tap_zf_rx(sym2, pilots, z_ani, beta, alpha, M_ord, Np, Nd, Rs, params, c_const, c_bits, 2);

    %% 2. Fair Multi-Tap LMMSE Hard-SIC (2-Component Outlier-Mixture U2 Likelihood)
    [eq1_lm, ~, ~, ~, eq_nv1, sig_eq1, vch1] = lmmse_equalize_frame(rxU1, txMeta, params, beta);
    [eq2_lm, ~, ~, ~, eq_nv2, sig_eq2, vch2] = lmmse_equalize_frame(rxU2, txMeta, params, beta);

    var_pa = get_pa_payload_var(params, beta, alpha, M_ord, pilots, rrc);
    [t_pil, t_data_rms] = get_frame_timing_consts(Np, Nd, Rs);
    fi_pil = sum((2 * pi * t_pil).^2);
    vphi_pil1 = (2 * pi * t_data_rms)^2 * (sig_eq1 / (2 * max(fi_pil, 1e-12)));
    vphi_pil2 = (2 * pi * t_data_rms)^2 * (sig_eq2 / (2 * max(fi_pil, 1e-12)));

    sig_hs1 = sig_eq1 + vch1 + var_pa + (1 - beta) * vphi_pil1;
    sig_hs2 = sig_eq2 + vch2 + var_pa + (1 - beta) * vphi_pil2;

    [p1_lmmse, ~] = decode_hard_sic(eq1_lm(Np+1:end), sig_hs1, beta, alpha, M_ord, Nd, kb, c_const, c_bits, 1);
    [~, p2_lmmse] = decode_hard_sic(eq2_lm(Np+1:end), sig_hs2, beta, alpha, M_ord, Nd, kb, c_const, c_bits, 2);

    %% 3. Multi-Tap LMMSE + Soft DD-CFO + Exact M^2 Joint-ML (DoF + PA + ChErr + Phase-Jitter Calibrated)
    [eq1_dd, ~, sig_pil_dd1, var_phi1] = dd_cfo_track(eq1_lm, pilots, beta, alpha, M_ord, Np, Rs);
    [eq2_dd, ~, sig_pil_dd2, var_phi2] = dd_cfo_track(eq2_lm, pilots, beta, alpha, M_ord, Np, Rs);

    sig_jml1 = max(eq_nv1, sig_pil_dd1) + vch1 + var_pa + (1 - beta) * var_phi1;
    sig_jml2 = max(eq_nv2, sig_pil_dd2) + vch2 + var_pa + (1 - beta) * var_phi2;

    [p1_jml, ~] = joint_ml_soft_demod(eq1_dd(Np+1:end), beta, alpha, M_ord, sig_jml1, c_const, c_bits);
    [~, p2_jml] = joint_ml_soft_demod(eq2_dd(Np+1:end), beta, alpha, M_ord, sig_jml2, c_const, c_bits);

    rxStats.p1_zf    = single(p1_zf);
    rxStats.p2_zf    = single(p2_zf);
    rxStats.p1_lmmse = single(p1_lmmse);
    rxStats.p2_lmmse = single(p2_lmmse);
    rxStats.p1_jml   = single(p1_jml);
    rxStats.p2_jml   = single(p2_jml);
end

function [p1_prob, p2_prob] = decode_hard_sic(yd, sig_eq, beta, alpha, M_ord, Nd, kb, c_const, c_bits, userIdx)
% Exact U1 log-sum-exp LLR treating U2 as Gaussian interference, and for U2
% exact 2-component outlier-mixture likelihood accounting for discrete s1 jumps.
    g1 = sqrt(max((1 - beta) * alpha(1), 1e-6));
    g2 = sqrt(max((1 - beta) * alpha(2), 1e-6));

    sig1_eff = max(sig_eq + (1 - beta) * alpha(2), 1e-4);
    d2_1 = abs(yd(:) - (g1 * c_const).').^2; % [Nd x M]
    ll_1 = -d2_1 / sig1_eff;
    p1_mat = zeros(Nd, kb);
    for k = 1:kb
        m0 = (c_bits(:, k) == 0);
        llr1 = logsumexp_rows(ll_1(:, m0)) - logsumexp_rows(ll_1(:, ~m0));
        p1_mat(:, k) = 1 ./ (1 + exp(max(min(llr1, 30), -30)));
    end
    p1_prob = reshape(p1_mat.', [], 1);

    if userIdx == 1
        p2_prob = [];
        return;
    end

    % Symbol posteriors P(s1 = c_const(m) | yd) from U1 bit probabilities
    P_sym1 = ones(Nd, M_ord);
    for k = 1:kb
        bk = c_bits(:, k).';
        P_sym1 = P_sym1 .* (p1_mat(:, k) .* bk + (1 - p1_mat(:, k)) .* (1 - bk));
    end
    [~, m_hat] = max(P_sym1, [], 2);
    s1_remod = c_const(m_hat);
    p_c1 = max(min(P_sym1(sub2ind([Nd, M_ord], (1:Nd).', m_hat)), 1 - 1e-6), 1e-6);
    p_e1 = 1 - p_c1;

    % Conditional constellation jump energy E[|s1 - s1_hat|^2 | s1 ~= s1_hat]
    err_sq_all = sum(P_sym1 .* abs(c_const.' - s1_remod).^2, 2);
    cond_err_sq = err_sq_all ./ max(p_e1, 1e-6);

    y2 = (yd(:) - g1 * s1_remod) / g2;
    sig2_clean = max(sig_eq / max((1 - beta) * alpha(2), 1e-6), 1e-4);
    sig_out    = 1.0 + (alpha(1) / max(alpha(2), 1e-6)) * cond_err_sq; % [Nd x 1]
    sig_mix    = sig2_clean + sig_out;

    % 2-component outlier-mixture log-likelihood: p(y2 | s2)
    log_c1 = log(p_c1) - log(sig2_clean) - abs(y2 - c_const.').^2 / sig2_clean; % [Nd x M]
    log_c2 = repmat(log(p_e1) - log(sig_mix) - (abs(y2).^2) ./ sig_mix, 1, M_ord);
    mx_12  = max(log_c1, log_c2);
    ll_2   = mx_12 + log(exp(log_c1 - mx_12) + exp(log_c2 - mx_12));

    p2_mat = zeros(Nd, kb);
    for k = 1:kb
        m0 = (c_bits(:, k) == 0);
        llr2 = logsumexp_rows(ll_2(:, m0)) - logsumexp_rows(ll_2(:, ~m0));
        p2_mat(:, k) = 1 ./ (1 + exp(max(min(llr2, 30), -30)));
    end
    p2_prob = reshape(p2_mat.', [], 1);
end

function p_out = run_1tap_zf_rx(sym, pilots, z_ani, beta, alpha, M_ord, Np, Nd, Rs, params, c_const, c_bits, userIdx)
    [~, sym_c] = estimate_pilot_cfo_4tap(sym, pilots, Np, Rs, params.cfo_hz_max);
    h_est = mean(sym_c(3:Np-1) ./ pilots(3:Np-1));
    if abs(h_est) < 1e-9, h_est = 1e-9 + 0j; end

    Mp_zf = Np - 3;
    sig_eq_zf = max(mean(abs((sym_c(3:Np-1) / h_est) - pilots(3:Np-1)).^2) * (Mp_zf / max(Mp_zf - 1, 1)), 1e-4);
    var_ch_zf = sig_eq_zf / Mp_zf;
    var_pa = get_pa_payload_var(params, beta, alpha, M_ord, pilots, rrc_from_params(params));
    [t_pil, t_data_rms] = get_frame_timing_consts(Np, Nd, Rs);
    vphi_zf = (2 * pi * t_data_rms)^2 * (sig_eq_zf / (2 * max(sum((2 * pi * t_pil).^2), 1e-12)));
    sig_tot_zf = sig_eq_zf + var_ch_zf + var_pa + (1 - beta) * vphi_zf;

    yd = (sym_c(Np+1:end) - h_est * z_ani) / h_est;
    kb = log2(M_ord);
    [p1_prob, p2_prob] = decode_hard_sic(yd, sig_tot_zf, beta, alpha, M_ord, Nd, kb, c_const, c_bits, userIdx);
    if userIdx == 1
        p_out = p1_prob;
    else
        p_out = p2_prob;
    end
end

function rrc = rrc_from_params(params)
    persistent c_key c_rrc
    key = [params.rrc_rolloff, params.rrc_span, params.sps];
    if isempty(c_key) || ~isequal(c_key, key)
        c_rrc = rcosdesign(params.rrc_rolloff, params.rrc_span, params.sps, 'sqrt');
        c_key = key;
    end
    rrc = c_rrc;
end

function [t_pil, t_data_rms] = get_frame_timing_consts(Np, Nd, Rs)
    t_mid = (Np - 1) / 2;
    t_pil = ((2:Np-2).' - t_mid) / Rs;
    t_data = ((Np:Np+Nd-1).' - t_mid) / Rs;
    t_data_rms = sqrt(mean(t_data.^2));
end

function var_pa = get_pa_payload_var(params, beta, alpha, M_ord, pilots, rrc)
% Deterministic Rapp PA + DAC payload EVM relative to constant-modulus ZC
% pilots, computed once from fixed TX hardware specs (zero per-frame oracle).
    persistent cache
    key = sprintf('M%d_b%.3f_a%.3f_p%.2f_A%.3f_c%.3f_r%.3f', M_ord, beta, alpha(1), ...
        params.pa_smoothness, params.pa_sat_level, params.dac_clip_level, ...
        ifelse_val(M_ord == 16, params.tx_sample_rms_16qam, params.tx_sample_rms_qpsk));
    if ~isempty(cache) && isfield(cache, 'key') && strcmp(cache.key, key)
        var_pa = cache.val;
        return;
    end
    stRng = rng;
    rng(99991, 'twister');
    sps = params.sps; Np = numel(pilots); Nd = params.n_data_syms;
    rms_t = ifelse_val(M_ord == 16, params.tx_sample_rms_16qam, params.tx_sample_rms_qpsk);
    txGain = sqrt(sps) * rms_t;
    kb = log2(M_ord);
    acc = zeros(40, 1); nS = numel(acc);
    pdp = sqrt([1.0, 0.063, 0.016]); pdp = (pdp / norm(pdp)).';
    for s = 1:nS
        s1 = qammod(randi([0 1], Nd*kb, 1), M_ord, 'InputType', 'bit', 'UnitAveragePower', true);
        s2 = qammod(randi([0 1], Nd*kb, 1), M_ord, 'InputType', 'bit', 'UnitAveragePower', true);
        z  = sqrt(beta) * (randn(Nd, 1) + 1j * randn(Nd, 1)) / sqrt(2);
        xn = sqrt(1 - beta) * (sqrt(alpha(1))*s1 + sqrt(alpha(2))*s2);
        txUp = upfirdn([pilots; xn + z], rrc, sps, 1) * txGain;
        cl = params.dac_clip_level;
        txC = complex(max(min(real(txUp), cl), -cl), max(min(imag(txUp), cl), -cl));
        txPA = iqimbal(txC ./ ((1 + (abs(txC) / params.pa_sat_level).^(2 * params.pa_smoothness)).^(1 / (2 * params.pa_smoothness))), 0.25, 3.0);
        hm = pdp .* (randn(3, 1) + 1j * randn(3, 1)) / sqrt(2);
        rxP = iqimbal(filter(hm, 1, txPA), 0.20, -2.5);
        mt_c = struct('pilots', single(pilots), 'rrcFilt', single(rrc), 'z_ani', single(z), 'n_pilot', Np, 'n_data', Nd);
        [eq_c, ~, ~, ~, ~, sig_c] = lmmse_equalize_frame(single(rxP), mt_c, params, beta);
        acc(s) = max(mean(abs(eq_c(Np+1:end) - xn).^2) - sig_c, 0);
    end
    var_pa = median(acc);
    rng(stRng);
    cache.key = key; cache.val = var_pa;
end

function out = ifelse_val(cond, a, b)
    if cond, out = a; else, out = b; end
end

function [p1_prob, p2_prob] = joint_ml_soft_demod(y_data, beta, alpha, M_ord, sig_eff, c_const, c_bits)
% Exact symbol-by-symbol Joint-ML log-sum-exp marginalization using
% calibrated post-equalization + residual phase-jitter variance (no EM loop).
    kb = log2(M_ord);
    Nd = numel(y_data);
    [I, J] = ndgrid(1:M_ord, 1:M_ord);
    c_joint = sqrt(max(1 - beta, 1e-6)) * (sqrt(alpha(1)) * c_const(I(:)) + sqrt(alpha(2)) * c_const(J(:)));
    B_joint = [c_bits(I(:), :), c_bits(J(:), :)];

    d2 = abs(y_data(:) - c_joint.').^2; % [Nd x M^2]
    ll = -d2 / max(sig_eff, 1e-4);

    p1_mat = zeros(Nd, kb);
    p2_mat = zeros(Nd, kb);
    for k = 1:kb
        m0 = (B_joint(:, k) == 0);
        llr1 = logsumexp_rows(ll(:, m0)) - logsumexp_rows(ll(:, ~m0));
        p1_mat(:, k) = 1 ./ (1 + exp(max(min(llr1, 30), -30)));

        m0_2 = (B_joint(:, kb + k) == 0);
        llr2 = logsumexp_rows(ll(:, m0_2)) - logsumexp_rows(ll(:, ~m0_2));
        p2_mat(:, k) = 1 ./ (1 + exp(max(min(llr2, 30), -30)));
    end
    p1_prob = reshape(p1_mat.', [], 1);
    p2_prob = reshape(p2_mat.', [], 1);
end

function [c_const, c_bits] = get_constellation_lut(M_ord)
    persistent lut_4_c lut_4_b lut_16_c lut_16_b
    if M_ord == 4
        if isempty(lut_4_c)
            lut_4_c = qammod((0:3).', 4, 'UnitAveragePower', true);
            lut_4_b = zeros(4, 2);
            for i = 1:4, lut_4_b(i, :) = qamdemod(lut_4_c(i), 4, 'OutputType', 'bit', 'UnitAveragePower', true).'; end
        end
        c_const = lut_4_c; c_bits = lut_4_b;
    elseif M_ord == 16
        if isempty(lut_16_c)
            lut_16_c = qammod((0:15).', 16, 'UnitAveragePower', true);
            lut_16_b = zeros(16, 4);
            for i = 1:16, lut_16_b(i, :) = qamdemod(lut_16_c(i), 16, 'OutputType', 'bit', 'UnitAveragePower', true).'; end
        end
        c_const = lut_16_c; c_bits = lut_16_b;
    else
        c_const = qammod((0:M_ord-1).', M_ord, 'UnitAveragePower', true);
        kb = log2(M_ord); c_bits = zeros(M_ord, kb);
        for i = 1:M_ord, c_bits(i, :) = qamdemod(c_const(i), M_ord, 'OutputType', 'bit', 'UnitAveragePower', true).'; end
    end
end

function out = logsumexp_rows(A)
    mx = max(A, [], 2);
    out = mx + log(sum(exp(A - mx), 2));
end