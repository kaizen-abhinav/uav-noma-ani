function ch = generate_uav_channels(params, num_trials, overrides)
% GENERATE_UAV_CHANNELS Generates composite air-to-ground Rayleigh UAV channels
% with 3D path loss, Jakes Doppler aging, and Gauss-Markov CSI error.
% Supports both SISO (N_t = 1) and MISO (N_t > K).

    if nargin < 3, overrides = struct(); end
    sigma_e    = get_field_or(overrides, 'sigma_e', params.sigma_e);
    uav_speed  = get_field_or(overrides, 'uav_speed', params.uav_speed);
    pos_uav    = get_field_or(overrides, 'pos_uav', params.pos_uav);
    num_tx_ant = get_field_or(overrides, 'num_tx_ant', 1);

    K = params.num_users;
    M = params.num_eves;
    rho_0 = 10^(params.rho_0_dB / 10);

    % 1. Large-Scale Path Loss (3D Euclidean Distance)
    d_users = sqrt(params.H_uav^2 + sum((params.pos_users - pos_uav).^2, 2));
    d_eves  = sqrt(params.H_uav^2 + sum((params.pos_eves  - pos_uav).^2, 2));
    omega_users = rho_0 ./ (d_users.^2);
    omega_eves  = rho_0 ./ (d_eves.^2);

    % 2. Small-Scale Rayleigh Fading across [num_trials x Nodes x N_t]
    g_users = (randn(num_trials, K, num_tx_ant) + 1j * randn(num_trials, K, num_tx_ant)) / sqrt(2);
    g_eves  = (randn(num_trials, M, num_tx_ant) + 1j * randn(num_trials, M, num_tx_ant)) / sqrt(2);

    H_users = g_users .* reshape(sqrt(omega_users), 1, K, 1);
    H_eves  = g_eves  .* reshape(sqrt(omega_eves),  1, M, 1);

    % 3. Jakes Doppler Channel Aging & Gauss-Markov CSI Estimation Error
    f_d = (uav_speed * params.fc) / params.c;
    if isfield(overrides, 'rho_d_override') && ~isempty(overrides.rho_d_override)
        rho_d = overrides.rho_d_override;
    else
        rho_d = besselj(0, 2 * pi * f_d * params.csi_delay);
    end
    rho_eff = rho_d * sqrt(max(0, 1 - sigma_e^2));

    err_var_users_vec = omega_users.' .* max(0, 1 - rho_eff^2);
    z_err = (randn(num_trials, K, num_tx_ant) + 1j * randn(num_trials, K, num_tx_ant)) / sqrt(2);
    E_users = z_err .* reshape(sqrt(err_var_users_vec), 1, K, 1);
    H_users_hat = rho_eff .* H_users + E_users;

    ch.num_tx_ant    = num_tx_ant;
    ch.H_users       = H_users;
    ch.H_users_hat   = H_users_hat;
    ch.H_eves        = H_eves;
    if num_tx_ant == 1
        ch.h_users     = H_users(:, :, 1);
        ch.h_users_hat = H_users_hat(:, :, 1);
        ch.h_eves      = H_eves(:, :, 1);
    else
        ch.h_users     = sqrt(sum(abs(H_users).^2, 3));
        ch.h_users_hat = sqrt(sum(abs(H_users_hat).^2, 3));
        ch.h_eves      = sqrt(sum(abs(H_eves).^2, 3));
    end
    ch.omega_users   = omega_users.';
    ch.omega_eves    = omega_eves.';
    ch.f_d           = f_d;
    ch.rho_d         = rho_d;
    ch.rho_eff       = rho_eff;
    ch.sigma_err_sq  = err_var_users_vec;
end
