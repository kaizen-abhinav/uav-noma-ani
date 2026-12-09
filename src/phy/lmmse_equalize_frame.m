function [eq_all, h_est, sig_n, df_est, eq_noise_var, sig_eq_pil, var_ch_est] = lmmse_equalize_frame(rxAligned, txMeta, params, beta)
% LMMSE_EQUALIZE_FRAME Oracle-free matched filtering, joint 4-tap LS pilot CFO
% estimation, Bayesian-regularized + James-Stein shrunk 4-tap channel estimation,
% keyed-AN subtraction, 7-tap error-aware LMMSE equalization, and DoF-corrected
% post-equalization variance estimation.

    Np = txMeta.n_pilot;
    Nd = txMeta.n_data;
    nTot = Np + Nd;
    sps = params.sps;
    span = params.rrc_span;
    Rs = params.fs / sps;
    pilots = double(txMeta.pilots);
    z_ani = double(txMeta.z_ani);
    rrc = double(txMeta.rrcFilt);

    mf = upfirdn(double(rxAligned), rrc, 1, sps);
    sym = mf(span+1 : span+nTot);

    L_pre = 1; L_post = 2; L = L_pre + 1 + L_post;
    [df_est, sym_cfo, P, PtP, PtP_inv_Pt] = estimate_pilot_cfo_4tap(sym, pilots, Np, Rs, params.cfo_hz_max);

    y_seg = sym_cfo(L_post + 1 : Np - L_pre);
    Mp = numel(y_seg);
    h_ls = PtP_inv_Pt * y_seg;
    sig_n_raw = mean(abs(y_seg - P * h_ls).^2);
    sig_n = max(sig_n_raw * (Mp / max(Mp - L, 1)), 1e-6);

    % Unbiased tap power + Bayesian MMSE + James-Stein positive-part shrinkage
    ph_pow = max(real(sum(abs(h_ls).^2)) - L * sig_n / Mp, 0.05 * max(real(sum(abs(h_ls).^2)), 1e-6));
    prior_inv = diag(1 ./ ([0.015, 1.0, 0.065, 0.018] * ph_pow));
    A_h = (PtP / sig_n) + prior_inv;
    C_h = inv(A_h);
    h_est = A_h \ ((P' * y_seg) / sig_n);
    for k_off = [1, 3, 4]
        tau_js = max(0, 1 - 2.0 * real(C_h(k_off, k_off)) / max(abs(h_est(k_off))^2, 1e-12));
        h_est(k_off) = h_est(k_off) * tau_js;
    end
    var_ch_est = real(trace(C_h)) / max(real(sum(abs(h_est).^2)), 1e-6);

    z_pad = [zeros(Np, 1); z_ani];
    z_conv_full = conv(z_pad, h_est);
    z_conv = z_conv_full(L_pre + 1 : L_pre + nTot);
    sym_clean = sym_cfo - z_conv;

    Leq = 7; d = 4;
    Hc = zeros(Leq, Leq + L - 1);
    h_row = fliplr(h_est.');
    for r = 1:Leq
        Hc(r, r : r + L - 1) = h_row;
    end
    col_c = d + L_post;
    Px = max(1 - beta, 0.1);
    % Channel estimation error covariance ridge scaled by shrunk tap activity
    c_diag = real(diag(C_h));
    c_err_pow = c_diag(2) + sum(c_diag([1 3 4]) .* (abs(h_est([1 3 4])) > 0));
    w_mmse = (Px * (Hc * Hc' + c_err_pow * eye(Leq)) + sig_n * eye(Leq)) \ (Px * Hc(:, col_c));
    mu = real(w_mmse' * Hc(:, col_c));
    w_eq = w_mmse / max(mu, 1e-6);
    eq_noise_var = real(w_eq' * w_eq) * sig_n;

    ypad = [zeros(d - 1, 1); sym_clean; zeros(Leq - d, 1)];
    eq_all = zeros(nTot, 1);
    for k = 1:nTot
        eq_all(k) = w_eq' * ypad(k : k + Leq - 1);
    end

    % Unbiased DoF-corrected post-equalization pilot residual variance
    eff_dof = min(real(trace((PtP / sig_n) * C_h)), Mp - 2);
    pil_res = mean(abs(eq_all(L_post+1 : Np-L_pre) - pilots(L_post+1 : Np-L_pre)).^2);
    pil_res_unbiased = pil_res * (Mp / max(Mp - eff_dof, 1));
    sig_eq_pil = max([eq_noise_var, pil_res_unbiased, 1e-4]);
end
