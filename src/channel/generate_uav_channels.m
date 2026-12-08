function ch = generate_uav_channels(params, num_trials, overrides)
% GENERATE_UAV_CHANNELS Generates composite air-to-ground UAV channels with
% large-scale path loss, small-scale fading, Jakes Doppler aging, and CSI error.
%
% Inputs:
%   params     - Struct from get_sim_params()
%   num_trials - Number of Monte Carlo realizations
%   overrides  - Optional struct to override sigma_e, uav_speed, fading_type, pos_uav
%
% Output:
%   ch         - Struct containing true channels (h_users, h_eves), estimated
%                channels (h_users_hat), large-scale variances (omega_users,
%                omega_eves), and effective correlation/error metrics.

if nargin < 3
    overrides = struct();
end

sigma_e     = get_field_or(overrides, 'sigma_e', params.sigma_e);
uav_speed   = get_field_or(overrides, 'uav_speed', params.uav_speed);
fading_type = get_field_or(overrides, 'fading_type', params.fading_type);
pos_uav     = get_field_or(overrides, 'pos_uav', params.pos_uav);

K = params.num_users;
M = params.num_eves;
rho_0 = 10^(params.rho_0_dB / 10);

%% 1. Large-Scale Path Loss (3D Euclidean Distance)
d_users = sqrt(params.H_uav^2 + sum((params.pos_users - pos_uav).^2, 2)); % [K x 1]
d_eves  = sqrt(params.H_uav^2 + sum((params.pos_eves  - pos_uav).^2, 2)); % [M x 1]

omega_users = rho_0 ./ (d_users.^2); % [K x 1]
omega_eves  = rho_0 ./ (d_eves.^2);  % [M x 1]

%% 2. Small-Scale Fading (Rayleigh or Rician)
g_users = sample_small_scale(K, num_trials, fading_type, params.rician_K_dB);
g_eves  = sample_small_scale(M, num_trials, fading_type, params.rician_K_dB);

% True instantaneous complex channels: [num_trials x K] and [num_trials x M]
h_users = (sqrt(omega_users.') .* g_users);
h_eves  = (sqrt(omega_eves.')  .* g_eves);

%% 3. Jakes Doppler Channel Aging & Gauss-Markov CSI Estimation Error
f_d = (uav_speed * params.fc) / params.c;
rho_d = besselj(0, 2 * pi * f_d * params.csi_delay);
rho_eff = rho_d * sqrt(max(0, 1 - sigma_e^2));

% Innovation noise e_i ~ CN(0, Omega_i * (1 - rho_eff^2))
err_var_users = omega_users.' .* max(0, 1 - rho_eff^2);
z_err = (randn(num_trials, K) + 1j * randn(num_trials, K)) / sqrt(2);
e_users = sqrt(err_var_users) .* z_err;

% Backward Gauss-Markov CSI relationship: h_hat = rho_eff * h_true + e_tilde
% Guarantees E[|h_hat|^2] = Omega_i and E[h_true * conj(h_hat)] = rho_eff * Omega_i
h_users_hat = rho_eff .* h_users + e_users;

%% Pack Output Struct
ch.h_users       = h_users;
ch.h_users_hat   = h_users_hat;
ch.h_eves        = h_eves;
ch.omega_users   = omega_users.';
ch.omega_eves    = omega_eves.';
ch.f_d           = f_d;
ch.rho_d         = rho_d;
ch.rho_eff       = rho_eff;
ch.sigma_err_sq  = err_var_users;
end

function g = sample_small_scale(num_nodes, num_trials, fading_type, K_dB)
nlos = (randn(num_trials, num_nodes) + 1j * randn(num_trials, num_nodes)) / sqrt(2);
switch lower(fading_type)
    case 'rayleigh'
        g = nlos;
    case 'rician'
        K_lin = 10^(K_dB / 10);
        los_phase = exp(1j * 2 * pi * rand(num_trials, num_nodes));
        g = sqrt(K_lin / (K_lin + 1)) .* los_phase + sqrt(1 / (K_lin + 1)) .* nlos;
    otherwise
        error('Unsupported fading_type: %s', fading_type);
end
end

function val = get_field_or(s, fieldName, defaultVal)
if isfield(s, fieldName)
    val = s.(fieldName);
else
    val = defaultVal;
end
end