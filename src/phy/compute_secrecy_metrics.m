function metrics = compute_secrecy_metrics(ch, params, overrides)
% COMPUTE_SECRECY_METRICS Evaluates exact NOMA-ANI legitimate, eavesdropper,
% and secrecy rates under imperfect CSI, Doppler aging, and residual SIC.
%
% Modes:
%   - 'siso_keyed'     (N_t = 1): Pre-shared AN key; legitimate users cancel
%                                 known AN leaving (1 - rho_eff^2)*P_ani leakage.
%   - 'miso_nullspace' (N_t > K): Zero-key MISO SVD null-space W_AN (N_t x (N_t-K))
%                                 and unit-norm beamformer w (N_t x 1).

    if nargin < 3, overrides = struct(); end
    P_total  = get_field_or(overrides, 'P_total', params.P_total);
    beta     = get_field_or(overrides, 'beta_ani', params.beta_ani);
    alpha    = get_field_or(overrides, 'alpha_noma', params.alpha_noma);
    sigma_n2 = get_field_or(overrides, 'sigma_n2', params.sigma_n2);
    xi_sic   = get_field_or(overrides, 'xi_sic', params.xi_sic);
    R_th     = get_field_or(overrides, 'R_th', params.R_th);
    eve_sic  = get_field_or(overrides, 'eve_sic', false);

    if isfield(ch, 'num_tx_ant')
        num_tx_ant = ch.num_tx_ant;
    else
        num_tx_ant = get_field_or(overrides, 'num_tx_ant', 1);
    end
    if isfield(overrides, 'an_mode')
        an_mode = lower(overrides.an_mode);
    elseif num_tx_ant > 1
        an_mode = 'miso_nullspace';
    else
        an_mode = 'siso_keyed';
    end

    [num_trials, K] = size(ch.h_users);
    M = size(ch.h_eves, 2);
    P_data = (1 - beta) * P_total;
    P_ani  = beta * P_total;
    rho_eff_sq = ch.rho_eff^2;
    max_nullspace_err = 0;
    max_wan_orth_err  = 0;
    max_w_norm_err    = 0;

    if strcmp(an_mode, 'miso_nullspace')
        assert(num_tx_ant > K, 'MISO null-space AN strictly requires num_tx_ant > K (e.g. Nt=4, K=2).');
        assert(isfield(ch, 'H_users') && size(ch.H_users, 3) == num_tx_ant, ...
            'ch.H_users must be [num_trials x K x Nt] for MISO null-space mode.');

        d_null = num_tx_ant - K;
        sinr_users = zeros(num_trials, K);
        sinr_eves  = zeros(num_trials, K);

        H_u_true = ch.H_users;
        H_u_hat  = ch.H_users_hat;
        H_e_true = ch.H_eves;

        for t = 1:num_trials
            H_hat_t = squeeze(H_u_hat(t, :, :));
            H_tru_t = squeeze(H_u_true(t, :, :));
            if K == 1, H_hat_t = H_hat_t.'; H_tru_t = H_tru_t.'; end
            norms_sq = sum(abs(H_hat_t).^2, 2);
            [~, s_idx] = sort(norms_sq, 'ascend');
            H_hat_s = H_hat_t(s_idx, :);
            H_tru_s = H_tru_t(s_idx, :);

            H_leg_hat = conj(H_hat_s);
            [~, ~, V] = svd(H_leg_hat);
            W_AN = V(:, K+1 : num_tx_ant);

            orth_err = norm(H_leg_hat * W_AN, 'fro');
            if orth_err > max_nullspace_err
                max_nullspace_err = orth_err;
            end
            wan_err = norm(W_AN' * W_AN - eye(d_null), 'fro');
            if wan_err > max_wan_orth_err
                max_wan_orth_err = wan_err;
            end

            h_dirs = zeros(num_tx_ant, K);
            for k = 1:K
                hk_hat = H_hat_s(k, :).';
                hk_norm = norm(hk_hat);
                if hk_norm > 1e-15
                    h_dirs(:, k) = hk_hat / hk_norm;
                else
                    h_dirs(1, k) = 1.0;
                end
            end
            w = sum(h_dirs, 2);
            w_norm = norm(w);
            if w_norm > 1e-15
                w = w / w_norm;
            else
                w = zeros(num_tx_ant, 1); w(1) = 1.0;
            end
            wn_err = abs(norm(w, 2) - 1.0);
            if wn_err > max_w_norm_err
                max_w_norm_err = wn_err;
            end

            for i = 1:K
                hi_true = H_tru_s(i, :).';
                hi_hat  = H_hat_s(i, :).';
                g_hat_eff  = abs(ch.rho_eff * (hi_hat' * w))^2;
                e_tilde    = hi_true - ch.rho_eff * hi_hat;
                csi_err_p  = abs(e_tilde' * w)^2 * P_data;
                ani_leak_p = (norm(hi_true' * W_AN, 2)^2) * (P_ani / d_null);

                sig_p = g_hat_eff * alpha(i) * P_data;
                if i > 1
                    sic_res_p = xi_sic * g_hat_eff * sum(alpha(1:i-1)) * P_data;
                else
                    sic_res_p = 0;
                end
                if i < K
                    noma_int_p = g_hat_eff * sum(alpha(i+1:K)) * P_data;
                else
                    noma_int_p = 0;
                end
                sinr_users(t, i) = sig_p / (sic_res_p + noma_int_p + csi_err_p + ani_leak_p + sigma_n2);
            end

            for m = 1:M
                hm = squeeze(H_e_true(t, m, :));
                gm_sig = abs(hm' * w)^2;
                gm_an  = (norm(hm' * W_AN, 2)^2) * (P_ani / d_null);
                for i = 1:K
                    if eve_sic && i > 1
                        int_other = 0;
                    else
                        int_other = gm_sig * (sum(alpha) - alpha(i)) * P_data;
                    end
                    s_em = (gm_sig * alpha(i) * P_data) / (int_other + gm_an + sigma_n2);
                    if s_em > sinr_eves(t, i)
                        sinr_eves(t, i) = s_em;
                    end
                end
            end
        end
    else
        assert(num_tx_ant == 1, 'SISO keyed-AN mode requires num_tx_ant == 1.');
        h_hat_sq = abs(ch.h_users_hat).^2;
        [h_hat_sorted, sort_idx] = sort(h_hat_sq, 2, 'ascend');

        omega_mat = repmat(ch.omega_users, num_trials, 1);
        err_mat   = repmat(ch.sigma_err_sq, num_trials, 1);
        lin_idx   = sub2ind([num_trials, K], repmat((1:num_trials)', 1, K), sort_idx);

        omega_sorted = omega_mat(lin_idx);
        err_sorted   = err_mat(lin_idx);

        sinr_users = zeros(num_trials, K);
        for i = 1:K
            sig_power = h_hat_sorted(:, i) .* rho_eff_sq .* alpha(i) .* P_data;
            if i > 1
                sic_res_power = xi_sic .* h_hat_sorted(:, i) .* rho_eff_sq .* sum(alpha(1:i-1)) .* P_data;
            else
                sic_res_power = 0;
            end
            if i < K
                noma_int_power = h_hat_sorted(:, i) .* rho_eff_sq .* sum(alpha(i+1:K)) .* P_data;
            else
                noma_int_power = 0;
            end
            csi_err_power  = err_sorted(:, i) .* P_data;
            ani_leak_power = omega_sorted(:, i) .* (1 - rho_eff_sq) .* P_ani;
            sinr_users(:, i) = sig_power ./ (sic_res_power + noma_int_power + csi_err_power + ani_leak_power + sigma_n2);
        end

        h_eve_sq = abs(ch.h_eves).^2;
        sinr_eves = zeros(num_trials, K);
        for i = 1:K
            if eve_sic && i > 1
                alpha_other = 0;
            else
                alpha_other = sum(alpha) - alpha(i);
            end
            sinr_eve_all = (h_eve_sq .* alpha(i) .* P_data) ./ ...
                           (h_eve_sq .* alpha_other .* P_data + h_eve_sq .* P_ani + sigma_n2);
            sinr_eves(:, i) = max(sinr_eve_all, [], 2);
        end
    end

    rate_users = log2(1 + sinr_users);
    rate_eves  = log2(1 + sinr_eves);

    secrecy_rate_users = max(0, rate_users - rate_eves);
    sum_secrecy_rate   = sum(secrecy_rate_users, 2);

    metrics.R_u1                = mean(rate_users(:, 1));
    metrics.R_u2                = mean(rate_users(:, min(2, K)));
    metrics.R_leg_sum           = mean(sum(rate_users, 2));
    metrics.R_eve_u1            = mean(rate_eves(:, 1));
    metrics.R_eve_u2            = mean(rate_eves(:, min(2, K)));
    metrics.R_eve_sum           = mean(sum(rate_eves, 2));
    metrics.R_sec               = mean(sum_secrecy_rate);

    metrics.sinr_users          = sinr_users;
    metrics.sinr_eves           = sinr_eves;
    metrics.rate_users          = rate_users;
    metrics.rate_eves           = rate_eves;
    metrics.secrecy_rate_users  = secrecy_rate_users;
    metrics.sop                 = mean(sum_secrecy_rate < R_th);
    metrics.an_mode             = an_mode;
    metrics.num_tx_ant          = num_tx_ant;
    metrics.max_nullspace_err   = max_nullspace_err;
    metrics.max_wan_orth_err    = max_wan_orth_err;
    metrics.max_w_norm_err      = max_w_norm_err;
end
