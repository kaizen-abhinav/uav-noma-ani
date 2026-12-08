clear; clc; close all;
params = get_sim_params();
rng(params.seed, 'twister');
fprintf('Running Step 1 Monte Carlo Engine (%d trials per point)...\n', params.mc_trials);

ch_ref = generate_uav_channels(params, 10);
omega_ref = mean(ch_ref.omega_users);

%% Study A: Secrecy Rate vs. Average Transmit SNR (0 to 25 dB)
n_snr = numel(params.snr_dB_grid);
rs_noma_only  = zeros(1, n_snr);
rs_ideal_ani  = zeros(1, n_snr);
rs_imp_ani    = zeros(1, n_snr);
sop_ideal_ani = zeros(1, n_snr);
sop_imp_ani   = zeros(1, n_snr);

for idx = 1:n_snr
    snr_lin = 10^(params.snr_dB_grid(idx) / 10);
    sigma_n2_curr = (params.P_total * omega_ref) / snr_lin;
    ch_id = generate_uav_channels(params, params.mc_trials, struct('sigma_e', 0, 'uav_speed', 0));
    m0 = compute_secrecy_metrics(ch_id, params, struct('beta_ani', 0, 'xi_sic', 0, 'sigma_n2', sigma_n2_curr));
    rs_noma_only(idx) = m0.mean_secrecy_rate;
    m1 = compute_secrecy_metrics(ch_id, params, struct('beta_ani', 0.20, 'xi_sic', 0, 'sigma_n2', sigma_n2_curr));
    rs_ideal_ani(idx)  = m1.mean_secrecy_rate;
    sop_ideal_ani(idx) = m1.sop;
    ch_imp = generate_uav_channels(params, params.mc_trials, struct('sigma_e', 0.10, 'uav_speed', 10));
    m2 = compute_secrecy_metrics(ch_imp, params, struct('beta_ani', 0.20, 'xi_sic', 0.05, 'sigma_n2', sigma_n2_curr));
    rs_imp_ani(idx)  = m2.mean_secrecy_rate;
    sop_imp_ani(idx) = m2.sop;
end

%% Study B: Secrecy Rate & SOP vs. Imperfect SIC (xi_sic) across CSI Error (sigma_e)
sigma_n2_op = (params.P_total * omega_ref) / 10^(20 / 10);
n_sig = numel(params.sigma_e_grid);
n_xi  = numel(params.xi_grid);
rs_xi_matrix  = zeros(n_sig, n_xi);
sop_xi_matrix = zeros(n_sig, n_xi);

for s_i = 1:n_sig
    ch_s = generate_uav_channels(params, params.mc_trials, struct('sigma_e', params.sigma_e_grid(s_i), 'uav_speed', 5));
    for x_i = 1:n_xi
        m_sx = compute_secrecy_metrics(ch_s, params, struct('xi_sic', params.xi_grid(x_i), 'sigma_n2', sigma_n2_op));
        rs_xi_matrix(s_i, x_i)  = m_sx.mean_secrecy_rate;
        sop_xi_matrix(s_i, x_i) = m_sx.sop;
    end
end

%% Study C: UAV Speed / Doppler Aging Sweep (0 to 30 m/s)
n_spd = numel(params.speed_grid);
rs_speed_perf_sic = zeros(1, n_spd);
rs_speed_imp_sic  = zeros(1, n_spd);

for v_i = 1:n_spd
    ch_v = generate_uav_channels(params, params.mc_trials, struct('sigma_e', 0.05, 'uav_speed', params.speed_grid(v_i)));
    mv0 = compute_secrecy_metrics(ch_v, params, struct('xi_sic', 0.0,  'sigma_n2', sigma_n2_op));
    mv1 = compute_secrecy_metrics(ch_v, params, struct('xi_sic', 0.08, 'sigma_n2', sigma_n2_op));
    rs_speed_perf_sic(v_i) = mv0.mean_secrecy_rate;
    rs_speed_imp_sic(v_i)  = mv1.mean_secrecy_rate;
end

%% Save Verified Results
results_step1 = struct('snr_dB', params.snr_dB_grid, 'rs_noma_only', rs_noma_only, 'rs_ideal_ani', rs_ideal_ani, 'rs_imp_ani', rs_imp_ani, 'sop_ideal_ani', sop_ideal_ani, 'sop_imp_ani', sop_imp_ani, 'sigma_e_grid', params.sigma_e_grid, 'xi_grid', params.xi_grid, 'rs_xi_matrix', rs_xi_matrix, 'sop_xi_matrix', sop_xi_matrix, 'speed_grid', params.speed_grid, 'rs_speed_perf_sic', rs_speed_perf_sic, 'rs_speed_imp_sic', rs_speed_imp_sic);
projRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataDir  = fullfile(projRoot, 'results', 'data');
if ~exist(dataDir, 'dir'), mkdir(dataDir); end
save(fullfile(dataDir, 'step1_mc_results.mat'), 'results_step1', 'params');
fprintf('[OK] Saved results to %s\n', fullfile(dataDir, 'step1_mc_results.mat'));

%% Diagnostic Plots
figure('Name', 'Step 1 Verified Monte Carlo Results', 'Position', [100 100 1100 420]);
subplot(1, 3, 1);
plot(params.snr_dB_grid, rs_noma_only, '--s', 'LineWidth', 1.5); hold on;
plot(params.snr_dB_grid, rs_ideal_ani, '-o',  'LineWidth', 1.5);
plot(params.snr_dB_grid, rs_imp_ani,   '-^',  'LineWidth', 1.5);
grid on; xlabel('SNR (dB)'); ylabel('Sum Secrecy Rate (bps/Hz)');
title('Secrecy Rate vs. SNR');
legend('NOMA Only (Ideal)', 'NOMA-ANI (Ideal 2025)', 'NOMA-ANI (Imperfect CSI/SIC)', 'Location', 'northwest');

subplot(1, 3, 2);
for s_i = 1:n_sig
    plot(params.xi_grid, rs_xi_matrix(s_i, :), '-o', 'LineWidth', 1.4, 'DisplayName', sprintf('\\\\sigma_e = %.2f', params.sigma_e_grid(s_i))); hold on;
end
grid on; xlabel('Residual SIC Factor (\\xi)'); ylabel('Sum Secrecy Rate (bps/Hz)');
title('Imperfect SIC & CSI Impact (20 dB)'); legend('Location', 'southwest');

subplot(1, 3, 3);
plot(params.speed_grid, rs_speed_perf_sic, '-o', 'LineWidth', 1.5); hold on;
plot(params.speed_grid, rs_speed_imp_sic,  '-s', 'LineWidth', 1.5);
grid on; xlabel('UAV Velocity v (m/s)'); ylabel('Sum Secrecy Rate (bps/Hz)');
title('Doppler Aging Impact (20 dB)'); legend('Perfect SIC (\\xi=0)', 'Imperfect SIC (\\xi=0.08)', 'Location', 'southwest');
