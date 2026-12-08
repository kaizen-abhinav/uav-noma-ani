function run_step2_improved_benchmark()
    p = get_sim_params();
    [net, ~] = train_deepsic_model(p, 20000, 25);

    projRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    dataDir  = fullfile(projRoot, 'results', 'data');

    snr_grid = 5:5:25;
    nSnr = numel(snr_grid);
    nTest = 500;
    ber_u2_class_05 = zeros(1, nSnr);
    ber_u2_deep_05  = zeros(1, nSnr);
    ber_u2_class_20 = zeros(1, nSnr);
    ber_u2_deep_20  = zeros(1, nSnr);

    fprintf('\n=== Dual-Regime Baseband Benchmark (Balanced beta=0.05 vs High-ANI beta=0.20) ===\n');
    for s = 1:nSnr
        [ber_u2_class_05(s), ber_u2_deep_05(s)] = eval_regime(net, p, snr_grid(s), 0.05, 15.0, 350, nTest);
        [ber_u2_class_20(s), ber_u2_deep_20(s)] = eval_regime(net, p, snr_grid(s), 0.20, 15.0, 350, nTest);
        fprintf('SNR %2d dB | [beta=0.05] Class: %.4f -> Deep-SIC: %.4f | [beta=0.20] Class: %.4f -> Deep-SIC: %.4f\n', ...
            snr_grid(s), ber_u2_class_05(s), ber_u2_deep_05(s), ber_u2_class_20(s), ber_u2_deep_20(s));
    end

    ch_ref = generate_uav_channels(p, 10);
    sigma_n2_20dB = (p.P_total * mean(ch_ref.omega_users)) / 10^(20 / 10);
    beta_sweep = 0.0:0.025:0.35;
    rs_beta_ideal = zeros(size(beta_sweep));
    rs_beta_imp   = zeros(size(beta_sweep));

    ch_id  = generate_uav_channels(p, 10000, struct('sigma_e', 0, 'uav_speed', 0));
    ch_imp = generate_uav_channels(p, 10000, struct('sigma_e', 0.08, 'uav_speed', 8));

    for b_i = 1:numel(beta_sweep)
        m_id  = compute_secrecy_metrics(ch_id,  p, struct('beta_ani', beta_sweep(b_i), 'xi_sic', 0.0,  'sigma_n2', sigma_n2_20dB));
        m_imp = compute_secrecy_metrics(ch_imp, p, struct('beta_ani', beta_sweep(b_i), 'xi_sic', 0.04, 'sigma_n2', sigma_n2_20dB));
        rs_beta_ideal(b_i) = m_id.mean_secrecy_rate;
        rs_beta_imp(b_i)   = m_imp.mean_secrecy_rate;
    end

    [max_rs_imp, best_idx] = max(rs_beta_imp);
    fprintf('[ADAPTIVE ANI] Optimal beta under Imperfect CSI/SIC: %.3f (Max Rs = %.4f bps/Hz)\n', ...
        beta_sweep(best_idx), max_rs_imp);

    results_improved = struct('snr_grid', snr_grid, ...
        'ber_u2_class_05', ber_u2_class_05, 'ber_u2_deep_05', ber_u2_deep_05, ...
        'ber_u2_class_20', ber_u2_class_20, 'ber_u2_deep_20', ber_u2_deep_20, ...
        'beta_sweep', beta_sweep, 'rs_beta_ideal', rs_beta_ideal, 'rs_beta_imp', rs_beta_imp, ...
        'opt_beta_imp', beta_sweep(best_idx));
    save(fullfile(dataDir, 'step2_improved_results.mat'), 'results_improved');

    figure('Name', 'Improved Dual-Regime Deep-SIC & Adaptive ANI', 'Position', [100 100 1050 430]);
    subplot(1, 2, 1);
    semilogy(snr_grid, ber_u2_class_05, '-rs', 'LineWidth', 1.6); hold on;
    semilogy(snr_grid, ber_u2_deep_05,  '-bo', 'LineWidth', 1.6);
    semilogy(snr_grid, ber_u2_class_20, '--r^', 'LineWidth', 1.3);
    semilogy(snr_grid, ber_u2_deep_20,  '--gv', 'LineWidth', 1.3);
    grid on; xlabel('SNR (dB)'); ylabel('User 2 (SIC) Bit Error Rate');
    title('Deep-SIC vs. Classical SIC (Dual ANI Regimes)');
    legend('Classical SIC (\beta=0.05)', 'Deep-SIC CNN (\beta=0.05)', ...
           'Classical SIC (\beta=0.20)', 'Deep-SIC CNN (\beta=0.20)', 'Location', 'southwest');

    subplot(1, 2, 2);
    plot(beta_sweep, rs_beta_ideal, '-o', 'LineWidth', 1.5); hold on;
    plot(beta_sweep, rs_beta_imp,   '-s', 'LineWidth', 1.6);
    xline(beta_sweep(best_idx), '--k', sprintf('Optimal \\beta* = %.2f', beta_sweep(best_idx)), 'LineWidth', 1.2);
    grid on; xlabel('Artificial Noise Power Fraction (\beta)'); ylabel('Sum Secrecy Rate (bps/Hz)');
    title('ANI Power-Splitting Tradeoff (20 dB SNR)');
    legend('Ideal CSI/SIC', 'Imperfect CSI (\sigma_e=0.08, v=8 m/s, \xi=0.04)', 'Location', 'northeast');
end

function [ber_c, ber_d] = eval_regime(net, params, snr_dB, beta_val, spd, max_cfo, nFrames)
    Np = params.n_pilot_syms; Nd = params.n_data_syms; nTot = Np + Nd;
    k_bps = log2(params.mod_order); nBits = Nd * k_bps;
    halfP = floor(Np / 2);
    err_c = 0; err_d = 0;
    X_b = zeros(1, nTot, 4, nFrames, 'single');
    B2_t = zeros(nBits, nFrames);
    txOv.beta_ani = beta_val;
    for f = 1:nFrames
        b1 = randi([0 1], nBits, 1);
        b2 = randi([0 1], nBits, 1);
        B2_t(:, f) = b2;
        [txWav, txMeta] = noma_ani_tx(b1, b2, params, txOv);
        chOv = struct('snr_dB', snr_dB, 'uav_speed', spd, 'cfo_hz', (2*rand - 1)*max_cfo);
        [rx1, rx2, ~, ~] = apply_rf_impairments(txWav, params, chOv);
        [~, b2_c, ~] = classical_sic_rx(rx1, rx2, txMeta, params, txOv);
        err_c = err_c + sum(b2 ~= b2_c);
        mf = upfirdn(double(rx2), double(txMeta.rrcFilt), 1, params.sps);
        syms = mf(params.rrc_span+1 : params.rrc_span+nTot) / double(txMeta.scaleFactor);
        pilots = double(txMeta.pilots);
        p_ls = syms(1:Np) ./ pilots;
        dphi_est = angle(sum(conj(p_ls(1:halfP)) .* p_ls(halfP+1:2*halfP))) / halfP;
        syms_cfo = syms .* exp(-1j * dphi_est * (0:nTot-1).');
        h_ls = mean(syms_cfo(1:Np) ./ pilots);
        syms_eq = (conj(h_ls) / (abs(h_ls)^2 + 0.015)) * syms_cfo;
        syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));
        p_err = zeros(nTot, 1); p_err(1:Np) = syms_eq(1:Np) - pilots;
        X_b(1, :, 1, f) = single(real(syms_eq));
        X_b(1, :, 2, f) = single(imag(syms_eq));
        X_b(1, :, 3, f) = single(real(p_err));
        X_b(1, :, 4, f) = single(imag(p_err));
    end
    dlY = predict(net, dlarray(X_b, 'SSCB'));
    yProb = extractdata(dlY(:, Np+1:end, :, :));
    for f = 1:nFrames
        p2_m = squeeze(yProb(1, :, k_bps+1:end, f));
        b2_d = reshape((p2_m > 0.5).', [], 1);
        err_d = err_d + sum(B2_t(:, f) ~= b2_d);
    end
    ber_c = err_c / (nFrames * nBits);
    ber_d = err_d / (nFrames * nBits);
end
