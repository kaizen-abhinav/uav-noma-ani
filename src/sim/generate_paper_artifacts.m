function generate_paper_artifacts()
    clear; clc; close all;
    p = get_sim_params();
    projRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    dataDir  = fullfile(projRoot, 'results', 'data');
    figDir   = fullfile(projRoot, 'results', 'figures');
    if ~exist(figDir, 'dir'), mkdir(figDir); end

    load(fullfile(dataDir, 'step1_mc_results.mat'), 'results_step1');
    load(fullfile(dataDir, 'step2_waveform_results.mat'), 'results_step2');
    load(fullfile(dataDir, 'step2_improved_results.mat'), 'results_improved');

    %% 1. Near-Eve Threat Regime: Optimal Adaptive ANI (beta* > 0) when Eve is Closer than Bob
    p_threat = p;
    p_threat.pos_users = [-120, 0; 45, 0];
    p_threat.pos_eves  = [20, 15; -40, -35]; % Eve 1 closer to UAV than User 2
    ch_ref = generate_uav_channels(p_threat, 10);
    sigma_n2_20dB = (p_threat.P_total * mean(ch_ref.omega_users)) / 10^(20 / 10);
    beta_grid = 0.0:0.025:0.40;
    rs_threat_ideal = zeros(size(beta_grid));
    rs_threat_imp   = zeros(size(beta_grid));
    sop_threat_imp  = zeros(size(beta_grid));

    rng(p.seed, 'twister');
    ch_th_id  = generate_uav_channels(p_threat, 10000, struct('sigma_e', 0, 'uav_speed', 0));
    ch_th_imp = generate_uav_channels(p_threat, 10000, struct('sigma_e', 0.08, 'uav_speed', 8));
    for b = 1:numel(beta_grid)
        m_id  = compute_secrecy_metrics(ch_th_id,  p_threat, struct('beta_ani', beta_grid(b), 'xi_sic', 0.0,  'sigma_n2', sigma_n2_20dB));
        m_imp = compute_secrecy_metrics(ch_th_imp, p_threat, struct('beta_ani', beta_grid(b), 'xi_sic', 0.04, 'sigma_n2', sigma_n2_20dB));
        rs_threat_ideal(b) = m_id.mean_secrecy_rate;
        rs_threat_imp(b)   = m_imp.mean_secrecy_rate;
        sop_threat_imp(b)  = m_imp.sop;
    end
    [max_rs_th, opt_b_idx] = max(rs_threat_imp);
    opt_beta_threat = beta_grid(opt_b_idx);

    %% 2. 2D Spatial Secrecy Rate Heatmap across UAV XY Plane (H = 100 m)
    grid_xy = -150:15:150;
    nG = numel(grid_xy);
    rs_map_imp = zeros(nG, nG);
    for ix = 1:nG
        for iy = 1:nG
            ch_xy = generate_uav_channels(p_threat, 1500, struct('pos_uav', [grid_xy(ix), grid_xy(iy)], 'sigma_e', 0.08, 'uav_speed', 8));
            m_xy  = compute_secrecy_metrics(ch_xy, p_threat, struct('beta_ani', opt_beta_threat, 'xi_sic', 0.04, 'sigma_n2', sigma_n2_20dB));
            rs_map_imp(iy, ix) = m_xy.mean_secrecy_rate;
        end
    end

    %% Export Publication-Grade IEEE Figures (300 DPI PNG + Vector PDF)
    set(0, 'DefaultAxesFontName', 'Times New Roman', 'DefaultAxesFontSize', 10);

    % Fig 1: Sum Secrecy Rate vs SNR
    f1 = figure('Units', 'inches', 'Position', [1 1 4.5 3.4], 'Theme', 'light', 'Color', 'w');
    plot(results_step1.snr_dB, results_step1.rs_noma_only, '--ks', 'LineWidth', 1.4, 'MarkerSize', 5); hold on;
    plot(results_step1.snr_dB, results_step1.rs_ideal_ani, '-bo',  'LineWidth', 1.5, 'MarkerSize', 5);
    plot(results_step1.snr_dB, results_step1.rs_imp_ani,   '-r^',  'LineWidth', 1.5, 'MarkerSize', 5);
    grid on; xlabel('Average Transmit SNR (dB)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    legend('NOMA Only (Ideal)', 'NOMA-ANI (Ideal Baseline)', 'NOMA-ANI (Imperfect CSI/SIC)', 'Location', 'northwest');
    exportgraphics(f1, fullfile(figDir, 'Fig1_SecrecyRate_vs_SNR.png'), 'Resolution', 300);
    exportgraphics(f1, fullfile(figDir, 'Fig1_SecrecyRate_vs_SNR.pdf'), 'ContentType', 'vector');

    % Fig 2: Joint Impact of Imperfect SIC (xi) and CSI Error (sigma_e)
    f2 = figure('Units', 'inches', 'Position', [1 1 4.5 3.4], 'Theme', 'light', 'Color', 'w');
    markers = {'-o', '-s', '-^', '-d', '-v'};
    for s_i = 1:numel(results_step1.sigma_e_grid)
        plot(results_step1.xi_grid, results_step1.rs_xi_matrix(s_i, :), markers{s_i}, 'LineWidth', 1.4, 'MarkerSize', 5, ...
            'DisplayName', sprintf('\\sigma_e = %.2f', results_step1.sigma_e_grid(s_i))); hold on;
    end
    grid on; xlabel('Residual SIC Imperfection Factor (\xi)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    legend('Location', 'northeast');
    exportgraphics(f2, fullfile(figDir, 'Fig2_Imperfect_SIC_CSI.png'), 'Resolution', 300);
    exportgraphics(f2, fullfile(figDir, 'Fig2_Imperfect_SIC_CSI.pdf'), 'ContentType', 'vector');

    % Fig 3: Dual-Regime Baseband BER (Classical SIC vs Deep-SIC CNN)
    f3 = figure('Units', 'inches', 'Position', [1 1 4.5 3.4], 'Theme', 'light', 'Color', 'w');
    semilogy(results_improved.snr_grid, results_improved.ber_u2_class_05, '-rs', 'LineWidth', 1.5, 'MarkerSize', 5); hold on;
    semilogy(results_improved.snr_grid, results_improved.ber_u2_deep_05,  '-bo', 'LineWidth', 1.6, 'MarkerSize', 5);
    semilogy(results_improved.snr_grid, results_improved.ber_u2_class_20, '--r^', 'LineWidth', 1.3, 'MarkerSize', 5);
    semilogy(results_improved.snr_grid, results_improved.ber_u2_deep_20,  '--gv', 'LineWidth', 1.4, 'MarkerSize', 5);
    grid on; xlabel('Average Transmit SNR (dB)'); ylabel('Strong User (U2) Bit Error Rate');
    legend('Classical SIC (\beta = 0.05)', 'Proposed Deep-SIC (\beta = 0.05)', ...
           'Classical SIC (\beta = 0.20)', 'Proposed Deep-SIC (\beta = 0.20)', 'Location', 'southwest');
    exportgraphics(f3, fullfile(figDir, 'Fig3_DeepSIC_vs_Classical_BER.png'), 'Resolution', 300);
    exportgraphics(f3, fullfile(figDir, 'Fig3_DeepSIC_vs_Classical_BER.pdf'), 'ContentType', 'vector');

    % Fig 4: Doppler Resilience Across UAV Velocity (0 to 30 m/s)
    f4 = figure('Units', 'inches', 'Position', [1 1 4.5 3.4], 'Theme', 'light', 'Color', 'w');
    plot(results_step2.spd_grid, results_step2.ber_u2_spd_class, '-rs', 'LineWidth', 1.5, 'MarkerSize', 5); hold on;
    plot(results_step2.spd_grid, results_step2.ber_u2_spd_deep,  '-bo', 'LineWidth', 1.6, 'MarkerSize', 5);
    grid on; xlabel('UAV Velocity v (m/s)'); ylabel('Strong User (U2) BER (20 dB SNR)');
    ylim auto;
    legend('Classical Analytical SIC', 'Proposed Deep-SIC CNN', 'Location', 'northwest');
    exportgraphics(f4, fullfile(figDir, 'Fig4_Doppler_Velocity_Resilience.png'), 'Resolution', 300);
    exportgraphics(f4, fullfile(figDir, 'Fig4_Doppler_Velocity_Resilience.pdf'), 'ContentType', 'vector');

    % Fig 5: Near-Eve Optimal ANI Power Splitting & Spatial Secrecy Map
    f5 = figure('Units', 'inches', 'Position', [1 1 8.8 3.4], 'Theme', 'light', 'Color', 'w');
    subplot(1, 2, 1);
    plot(beta_grid, rs_threat_ideal, '-bo', 'LineWidth', 1.5, 'MarkerSize', 4); hold on;
    plot(beta_grid, rs_threat_imp,   '-rs', 'LineWidth', 1.5, 'MarkerSize', 4);
    xline(opt_beta_threat, '--k', sprintf('\\beta* = %.3f', opt_beta_threat), 'LineWidth', 1.2);
    grid on; xlabel('ANI Power Fraction (\beta)'); ylabel('Sum Secrecy Rate R_s (bps/Hz)');
    title('(a) Optimal ANI Allocation (Near-Eve Threat)');
    legend('Ideal CSI/SIC', 'Imperfect CSI/SIC', 'Location', 'northeast');

    subplot(1, 2, 2);
    contourf(grid_xy, grid_xy, rs_map_imp, 16, 'LineColor', 'none'); colorbar; hold on;
    plot(p_threat.pos_users(:,1), p_threat.pos_users(:,2), 'wo', 'MarkerFaceColor', 'g', 'MarkerSize', 7);
    plot(p_threat.pos_eves(:,1),  p_threat.pos_eves(:,2),  'wx', 'LineWidth', 2, 'MarkerSize', 8);
    xlabel('UAV X Position (m)'); ylabel('UAV Y Position (m)');
    title('(b) Spatial Secrecy Map R_s (H = 100 m)');
    legend('R_s (bps/Hz)', 'Legitimate GUs', 'Eavesdroppers', 'Location', 'southwest');
    exportgraphics(f5, fullfile(figDir, 'Fig5_AdaptiveANI_and_SpatialMap.png'), 'Resolution', 300);
    exportgraphics(f5, fullfile(figDir, 'Fig5_AdaptiveANI_and_SpatialMap.pdf'), 'ContentType', 'vector');

    %% Print Master Results Summary for IEEE Manuscript
    fprintf('\n================ MASTER IEEE MANUSCRIPT METRICS SUMMARY ================\n');
    fprintf('1. SISO NOMA-ANI Baseline Rs @ 20 dB (Ideal)       : %.4f bps/Hz\n', results_step1.rs_ideal_ani(9));
    fprintf('2. SISO NOMA-ANI Rs @ 20 dB (Imperfect CSI/SIC)   : %.4f bps/Hz\n', results_step1.rs_imp_ani(9));
    fprintf('3. Near-Eve Threat Optimal ANI Fraction (beta*)   : %.3f (Max Rs = %.4f bps/Hz)\n', opt_beta_threat, max_rs_th);
    fprintf('4. Baseband BER @ 20 dB (beta=0.05) Class -> Deep : %.4f -> %.4f (%.2fx reduction)\n', ...
        results_improved.ber_u2_class_05(4), results_improved.ber_u2_deep_05(4), ...
        results_improved.ber_u2_class_05(4) / results_improved.ber_u2_deep_05(4));
    fprintf('5. Baseband BER @ 25 dB (beta=0.05) Class -> Deep : %.4f -> %.4f (%.2fx reduction)\n', ...
        results_improved.ber_u2_class_05(5), results_improved.ber_u2_deep_05(5), ...
        results_improved.ber_u2_class_05(5) / results_improved.ber_u2_deep_05(5));
    fprintf('6. High-Speed (30 m/s) BER Class -> Deep-SIC      : %.4f -> %.4f\n', ...
        results_step2.ber_u2_spd_class(end), results_step2.ber_u2_spd_deep(end));
    fprintf('7. Peak Spatial Secrecy Rate over 300x300m Grid   : %.4f bps/Hz\n', max(rs_map_imp(:)));
    fprintf('[OK] Saved 5 IEEE 300-DPI PNG & Vector PDF figures to: %s\n', figDir);
end
