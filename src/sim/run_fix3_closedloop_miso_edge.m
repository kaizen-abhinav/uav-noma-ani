function run_fix3_closedloop_miso_edge()
    clear; clc; close all;
    p = get_sim_params();
    projRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    dataDir  = fullfile(projRoot, 'results', 'data');
    figDir   = fullfile(projRoot, 'results', 'figures');
    load(fullfile(dataDir, 'deepsic_net.mat'), 'net');

    %% PART A: Zero-Key 2-Antenna MISO Null-Space Beamforming Verification (No Shared Seed)
    rng(p.seed, 'twister');
    ch_ref = generate_uav_channels(p, 10);
    sigma_n2_20dB = (p.P_total * mean(ch_ref.omega_users)) / 10^(20 / 10);
    [~, rho_pred] = predict_jakes_csi(1.0, 12.0, p);
    ch_miso = generate_uav_channels(p, 10000, struct('sigma_e', 0.08, 'uav_speed', 12.0));
    ch_miso.rho_eff = rho_pred * sqrt(1 - 0.08^2);

    beta_grid = 0.0:0.05:0.40;
    rs_miso = zeros(size(beta_grid));
    for b = 1:numel(beta_grid)
        m = compute_secrecy_metrics(ch_miso, p, struct('beta_ani', beta_grid(b), 'xi_sic', 0.03, 'sigma_n2', sigma_n2_20dB, 'num_tx_ant', 2));
        rs_miso(b) = m.mean_secrecy_rate;
    end
    [max_rs_miso, idx_m] = max(rs_miso);
    fprintf('=== FIX #3A: Zero-Key 2-Antenna MISO Null-Space + Kalman Predictor (v=12 m/s) ===\n');
    fprintf('  No-ANI (beta=0): %.4f bps/Hz -> Optimal Zero-Key MISO beta* = %.2f (Rs = %.4f bps/Hz)\n', ...
        rs_miso(1), beta_grid(idx_m), max_rs_miso);

    %% PART B: Closed-Loop Empirical Effective Secrecy Throughput (Rs_eff) Under Full AD9361 + Blind Sync
    snr_grid = 5:5:25;
    nSnr = numel(snr_grid);
    nTest = 400;
    Np = p.n_pilot_syms; Nd = p.n_data_syms; nTot = Np + Nd;
    k_bps = log2(p.mod_order); nBits = Nd * k_bps; halfP = floor(Np / 2);
    alpha_vec = p.alpha_noma; beta_op = 0.15;

    ber_u2_class_rf = zeros(1, nSnr);
    ber_u2_deep_rf  = zeros(1, nSnr);
    rs_eff_class    = zeros(1, nSnr);
    rs_eff_deep     = zeros(1, nSnr);

    fprintf('\n=== FIX #3B: Closed-Loop Empirical Effective Secrecy Rate (Full AD9361 + Blind Sync) ===\n');
    for s = 1:nSnr
        err_c = 0; err_d = 0; bler_c = 0; bler_d = 0;
        X_b = zeros(1, nTot, 7, nTest, 'single');
        B2_t = zeros(nBits, nTest);
        eve_cap_acc = 0;
        for f = 1:nTest
            b1 = randi([0 1], nBits, 1); b2 = randi([0 1], nBits, 1);
            B2_t(:, f) = b2;
            txOv = struct('beta_ani', beta_op, 'alpha_noma', alpha_vec);
            [txWav, txMeta] = noma_ani_tx(b1, b2, p, txOv);
            chOv = struct('snr_dB', snr_grid(s), 'uav_speed', 12.0, 'cfo_hz', (2*rand - 1)*300, ...
                          'enable_rf', true, 'async_frame', true);
            [rx1_a, rx2_a, ~, chSt] = apply_rf_impairments(txWav, p, chOv);
            [rx1_s, ~] = sync_and_extract_frame(rx1_a, txMeta, p);
            [rx2_s, ~] = sync_and_extract_frame(rx2_a, txMeta, p);
            [~, b2_c, ~] = classical_sic_rx(rx1_s, rx2_s, txMeta, p, txOv);
            e_bits_c = sum(b2 ~= b2_c);
            err_c = err_c + e_bits_c;
            if (e_bits_c / nBits) > 0.08, bler_c = bler_c + 1; end % Rate-1/2 FEC packet outage threshold
            he_sq = abs(double(chSt.he_true))^2; nv = double(chSt.noise_var);
            sinr_e2 = (he_sq * alpha_vec(2) * (1 - beta_op)) / (he_sq * alpha_vec(1) * (1 - beta_op) + he_sq * beta_op + nv);
            eve_cap_acc = eve_cap_acc + log2(1 + sinr_e2);
            mf = upfirdn(double(rx2_s), double(txMeta.rrcFilt), 1, p.sps);
            syms = mf(p.rrc_span+1 : p.rrc_span+nTot) / double(txMeta.scaleFactor);
            pilots = double(txMeta.pilots);
            p_ls = syms(1:Np) ./ pilots;
            dphi_est = angle(sum(conj(p_ls(1:halfP)) .* p_ls(halfP+1:2*halfP))) / halfP;
            syms_cfo = syms .* exp(-1j * dphi_est * (0:nTot-1).');
            h_ls = mean(syms_cfo(1:Np) ./ pilots);
            syms_clean = syms_cfo - h_ls * [zeros(Np, 1); double(txMeta.z_ani)];
            syms_eq = (conj(h_ls) / (abs(h_ls)^2 + 0.01)) * syms_clean;
            syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));
            b1_c = qamdemod(syms_eq / sqrt((1 - beta_op)*alpha_vec(1)), p.mod_order, 'OutputType', 'bit', 'UnitAveragePower', true);
            s1_h = qammod(b1_c, p.mod_order, 'InputType', 'bit', 'UnitAveragePower', true); s1_h(1:Np) = pilots;
            y_sic = (syms_eq - sqrt((1 - beta_op)*alpha_vec(1)) * s1_h) / sqrt((1 - beta_op)*alpha_vec(2));
            y_sic = complex(max(min(real(y_sic), 4), -4), max(min(imag(y_sic), 4), -4));
            p_err = zeros(nTot, 1); p_err(1:Np) = syms_eq(1:Np) - pilots;
            X_b(1, :, 1, f) = single(real(syms_eq)); X_b(1, :, 2, f) = single(imag(syms_eq));
            X_b(1, :, 3, f) = single(real(y_sic));   X_b(1, :, 4, f) = single(imag(y_sic));
            X_b(1, :, 5, f) = single(real(p_err));   X_b(1, :, 6, f) = single(imag(p_err));
            X_b(1, :, 7, f) = single(alpha_vec(1));
        end
        dlY = predict(net, dlarray(X_b, 'SSCB'));
        yProb = extractdata(dlY(:, Np+1:end, :, :));
        for f = 1:nTest
            p2_m = squeeze(yProb(1, :, k_bps+1:end, f));
            b2_d = reshape((p2_m > 0.5).', [], 1);
            e_bits_d = sum(B2_t(:, f) ~= b2_d);
            err_d = err_d + e_bits_d;
            if (e_bits_d / nBits) > 0.08, bler_d = bler_d + 1; end
        end
        ber_u2_class_rf(s) = err_c / (nTest * nBits);
        ber_u2_deep_rf(s)  = err_d / (nTest * nBits);
        % Exact inverse-Q QPSK empirical SINR for both receivers (identical yardstick)
        sinr_emp_c = max(0.05, 2 * (erfcinv(2 * min(ber_u2_class_rf(s), 0.49)))^2);
        sinr_emp_d = max(0.05, 2 * (erfcinv(2 * min(ber_u2_deep_rf(s),  0.49)))^2);
        cap_e2 = eve_cap_acc / nTest;
        rs_eff_class(s) = max(0, log2(1 + sinr_emp_c) * (1 - bler_c/nTest) - cap_e2);
        rs_eff_deep(s)  = max(0, min(2.0, log2(1 + sinr_emp_d)) * (1 - bler_d/nTest) - cap_e2);
        fprintf('  SNR %2d dB | Full-RF BER: %.4f -> %.4f | Closed-Loop Rs_eff: %.4f -> %.4f bps/Hz\n', ...
            snr_grid(s), ber_u2_class_rf(s), ber_u2_deep_rf(s), rs_eff_class(s), rs_eff_deep(s));
    end

    %% PART C: Batch=1 Streaming Latency & ONNX Export for NVIDIA Jetson TensorRT
    fprintf('\n=== FIX #3C: Batch=1 Streaming Latency & ONNX Graph Export ===\n');
    xOne = dlarray(zeros(1, nTot, 7, 1, 'single'), 'SSCB');
    for w = 1:20, predict(net, xOne); end
    t0 = tic; for r = 1:500, predict(net, xOne); end
    batch1_us = (toc(t0) / 500) * 1e6;
    fprintf('  True Batch=1 Single-Frame Latency (MATLAB CPU): %.1f us/frame\n', batch1_us);

    onnxPath = fullfile(dataDir, 'deepsic_v3.onnx');
    try
        exportONNXNetwork(net, onnxPath);
        fprintf('  [OK] Exported TensorRT-ready ONNX model to: %s\n', onnxPath);
    catch ME
        fprintf('  [INFO] ONNX export note: %s\n', ME.message);
    end

    %% Export Figure 8: Full-RF Baseband BER & Closed-Loop Effective Secrecy Throughput
    set(0, 'DefaultAxesFontName', 'Times New Roman', 'DefaultAxesFontSize', 10);
    f8 = figure('Units', 'inches', 'Position', [1 1 8.8 3.5], 'Color', 'w');
    subplot(1, 2, 1);
    semilogy(snr_grid, ber_u2_class_rf, '-rs', 'LineWidth', 1.5, 'MarkerSize', 5); hold on;
    semilogy(snr_grid, ber_u2_deep_rf,  '-bo', 'LineWidth', 1.6, 'MarkerSize', 5);
    grid on; xlabel('Average Transmit SNR (dB)'); ylabel('Strong User (U2) Bit Error Rate');
    title('(a) Full AD9361 RF + Blind Sync BER');
    legend('Classical SIC (PA+IQ+3Tap+Sync)', 'Deep-SIC V3 (PA+IQ+3Tap+Sync)', 'Location', 'southwest');

    subplot(1, 2, 2);
    plot(snr_grid, rs_eff_class, '-rs', 'LineWidth', 1.5, 'MarkerSize', 5); hold on;
    plot(snr_grid, rs_eff_deep,  '-bo', 'LineWidth', 1.6, 'MarkerSize', 5);
    grid on; xlabel('Average Transmit SNR (dB)'); ylabel('Effective Secrecy Rate R_{s,eff} (bps/Hz)');
    title('(b) Closed-Loop Effective Secrecy Throughput');
    legend('Classical Analytical SIC', 'Proposed Deep-SIC V3', 'Location', 'northwest');
    exportgraphics(f8, fullfile(figDir, 'Fig8_ClosedLoop_Effective_Secrecy.png'), 'Resolution', 300);
    exportgraphics(f8, fullfile(figDir, 'Fig8_ClosedLoop_Effective_Secrecy.pdf'), 'ContentType', 'vector');
    fprintf('[OK] Saved Fig8 (300-DPI PNG + Vector PDF) to %s\n', figDir);
end
