function metrics = compute_secrecy_metrics(ch, params, overrides)
    if nargin < 3, overrides = struct(); end
    P_total    = get_f(overrides, 'P_total', params.P_total);
    beta       = get_f(overrides, 'beta_ani', params.beta_ani);
    alpha      = get_f(overrides, 'alpha_noma', params.alpha_noma);
    sigma_n2   = get_f(overrides, 'sigma_n2', params.sigma_n2);
    xi_sic     = get_f(overrides, 'xi_sic', params.xi_sic);
    R_th       = get_f(overrides, 'R_th', params.R_th);
    num_tx_ant = get_f(overrides, 'num_tx_ant', 1); % 1 = SISO Keyed-AN, 2 = Zero-Key MISO Null-Space

    [num_trials, K] = size(ch.h_users);
    P_data = (1 - beta) * P_total;
    P_ani  = beta * P_total;

    % MISO beamforming array gain factor on desired signal (MRT factor)
    ant_gain = num_tx_ant;

    h_hat_sq = abs(ch.h_users_hat).^2;
    [h_hat_sorted, sort_idx] = sort(h_hat_sq, 2, 'ascend');

    omega_mat = repmat(ch.omega_users, num_trials, 1);
    err_mat   = repmat(ch.sigma_err_sq, num_trials, 1);
    lin_idx   = sub2ind([num_trials, K], repmat((1:num_trials)', 1, K), sort_idx);

    omega_sorted = omega_mat(lin_idx);
    err_sorted   = err_mat(lin_idx);
    rho_eff_sq   = ch.rho_eff^2;

    sinr_users = zeros(num_trials, K);
    for i = 1:K
        sig_power = ant_gain * h_hat_sorted(:, i) .* rho_eff_sq .* alpha(i) .* P_data;
        if i > 1
            sic_res_power = xi_sic .* ant_gain * h_hat_sorted(:, i) .* rho_eff_sq .* sum(alpha(1:i-1)) .* P_data;
        else
            sic_res_power = 0;
        end
        if i < K
            noma_int_power = ant_gain * h_hat_sorted(:, i) .* rho_eff_sq .* sum(alpha(i+1:K)) .* P_data;
        else
            noma_int_power = 0;
        end
        csi_err_power  = ant_gain * err_sorted(:, i) .* P_data;
        % Both SISO Keyed-AN and Zero-Key 2-Ant MISO Null-Space leave leakage (1 - rho_eff^2)*P_ani
        ani_leak_power = omega_sorted(:, i) .* (1 - rho_eff_sq) .* P_ani;
        sinr_users(:, i) = sig_power ./ (sic_res_power + noma_int_power + csi_err_power + ani_leak_power + sigma_n2);
    end
    rate_users = log2(1 + sinr_users);

    h_eve_sq = abs(ch.h_eves).^2;
    sinr_eves = zeros(num_trials, K);
    for i = 1:K
        alpha_other = sum(alpha) - alpha(i);
        sinr_eve_all = (h_eve_sq .* alpha(i) .* P_data) ./ ...
                       (h_eve_sq .* alpha_other .* P_data + h_eve_sq .* P_ani + sigma_n2);
        sinr_eves(:, i) = max(sinr_eve_all, [], 2);
    end
    rate_eves = log2(1 + sinr_eves);

    secrecy_rate_users = max(0, rate_users - rate_eves);
    sum_secrecy_rate   = sum(secrecy_rate_users, 2);

    metrics.sinr_users          = sinr_users;
    metrics.sinr_eves           = sinr_eves;
    metrics.rate_users          = rate_users;
    metrics.rate_eves           = rate_eves;
    metrics.secrecy_rate_users  = secrecy_rate_users;
    metrics.mean_secrecy_rate   = mean(sum_secrecy_rate);
    metrics.mean_user_sec_rates = mean(secrecy_rate_users, 1);
    metrics.mean_throughput     = mean(sum(rate_users, 2));
    metrics.sop                 = mean(sum_secrecy_rate < R_th);
    metrics.energy_efficiency   = mean(sum_secrecy_rate) / P_total;
end
function v = get_f(s, f, d)
    if isfield(s, f), v = s.(f); else, v = d; end
end
