%% run_step2_waveform_ber.m
% End-to-End Baseband I/Q Benchmark: Classical Analytical SIC vs. 1D-CNN Deep-SIC
clear; clc; close all;
params = get_sim_params();
rng(params.seed + 99, 'twister');

projRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataDir  = fullfile(projRoot, 'results', 'data');
load(fullfile(dataDir, 'deepsic_net.mat'), 'net');

Np         = params.n_pilot_syms;
Nd         = params.n_data_syms;
nTotalSyms = Np + Nd;
k_bps      = log2(params.mod_order);
nBitsUser  = Nd * k_bps;
sps        = params.sps;
span       = params.rrc_span;
halfP      = floor(Np / 2);
nTestFrames = 500; % Frames per sweep point

%% Sweep 1: BER vs. SNR (5 to 25 dB) under Realistic Flight (v = 15 m/s, CFO = +/- 350 Hz)
snr_grid = 5:5:25;
nSnr = numel(snr_grid);
ber_u1_class = zeros(1, nSnr);
ber_u2_class = zeros(1, nSnr);
ber_u1_deep  = zeros(1, nSnr);
ber_u2_deep  = zeros(1, nSnr);

fprintf('Running Sweep 1: Baseband I/Q BER vs. SNR (%d frames/point)...\n', nTestFrames);
for s = 1:nSnr
    err_u1_c = 0; err_u2_c = 0; err_u1_d = 0; err_u2_d = 0;
    X_batch = zeros(1, nTotalSyms, 7, nTestFrames, 'single');
    B1_true = zeros(nBitsUser, nTestFrames);
    B2_true = zeros(nBitsUser, nTestFrames);

    for f = 1:nTestFrames
        b1 = randi([0 1], nBitsUser, 1);
        b2 = randi([0 1], nBitsUser, 1);
        B1_true(:, f) = b1; B2_true(:, f) = b2;
        [txWav, txMeta] = noma_ani_tx(b1, b2, params);

        ov.snr_dB    = snr_grid(s);
        ov.uav_speed = 15.0;
        ov.cfo_hz    = (2 * rand - 1) * 350;
        [rx1, rx2, ~, ~] = apply_rf_impairments(txWav, params, ov);

        % 1. Classical Analytical SIC
        [b1_c, b2_c, ~] = classical_sic_rx(rx1, rx2, txMeta, params);
        err_u1_c = err_u1_c + sum(b1 ~= b1_c);
        err_u2_c = err_u2_c + sum(b2 ~= b2_c);

        % 2. Prepare Normalized Input for Deep-SIC (User 2 receiver)
        mf = upfirdn(double(rx2), double(txMeta.rrcFilt), 1, sps);
        syms = mf(span+1 : span+nTotalSyms) / double(txMeta.scaleFactor);
        pilots = double(txMeta.pilots);
        p_ls = syms(1:Np) ./ pilots;
        dphi_est = angle(sum(conj(p_ls(1:halfP)) .* p_ls(halfP+1:2*halfP))) / halfP;
        syms_cfo = syms .* exp(-1j * dphi_est * (0:nTotalSyms-1).');
        h_ls = mean(syms_cfo(1:Np) ./ pilots);
        syms_eq = (conj(h_ls) / (abs(h_ls)^2 + 0.02)) * syms_cfo;
        syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));
        p_err = zeros(nTotalSyms, 1);
        p_err(1:Np) = syms_eq(1:Np) - pilots;
        X_batch(1, :, 1, f) = single(real(syms_eq));
        X_batch(1, :, 2, f) = single(imag(syms_eq));
        X_batch(1, :, 3, f) = single(real(p_err));
        X_batch(1, :, 4, f) = single(imag(p_err));
    end

    % Batched Deep-SIC Inference
    dlY = predict(net, dlarray(X_batch, 'SSCB'));
    yProb = extractdata(dlY(:, Np+1:end, :, :)); % [1 x Nd x 2*k_bps x nTestFrames]
    for f = 1:nTestFrames
        p1_mat = squeeze(yProb(1, :, 1:k_bps, f));
        p2_mat = squeeze(yProb(1, :, k_bps+1:end, f));
        b1_d = reshape((p1_mat > 0.5).', [], 1);
        b2_d = reshape((p2_mat > 0.5).', [], 1);
        err_u1_d = err_u1_d + sum(B1_true(:, f) ~= b1_d);
        err_u2_d = err_u2_d + sum(B2_true(:, f) ~= b2_d);
    end

    totBits = nTestFrames * nBitsUser;
    ber_u1_class(s) = err_u1_c / totBits;
    ber_u2_class(s) = err_u2_c / totBits;
    ber_u1_deep(s)  = err_u1_d / totBits;
    ber_u2_deep(s)  = err_u2_d / totBits;
    fprintf('  SNR %2d dB | Classical U2-SIC BER: %.4f -> Deep-SIC U2 BER: %.4f (U1: %.4f -> %.4f)\n', ...
        snr_grid(s), ber_u2_class(s), ber_u2_deep(s), ber_u1_class(s), ber_u1_deep(s));
end

%% Sweep 2: BER vs. UAV Speed / Doppler (0 to 30 m/s) at Fixed 20 dB SNR
spd_grid = params.speed_grid;
nSpd = numel(spd_grid);
ber_u2_spd_class = zeros(1, nSpd);
ber_u2_spd_deep  = zeros(1, nSpd);

fprintf('\nRunning Sweep 2: Baseband I/Q BER vs. UAV Speed (%d frames/point)...\n', nTestFrames);
for v = 1:nSpd
    err_u2_c = 0; err_u2_d = 0;
    X_batch = zeros(1, nTotalSyms, 7, nTestFrames, 'single');
    B2_true = zeros(nBitsUser, nTestFrames);

    for f = 1:nTestFrames
        b1 = randi([0 1], nBitsUser, 1);
        b2 = randi([0 1], nBitsUser, 1);
        B2_true(:, f) = b2;
        [txWav, txMeta] = noma_ani_tx(b1, b2, params);

        ov.snr_dB    = 20.0;
        ov.uav_speed = spd_grid(v);
        ov.cfo_hz    = 300;
        [rx1, rx2, ~, ~] = apply_rf_impairments(txWav, params, ov);

        [~, b2_c, ~] = classical_sic_rx(rx1, rx2, txMeta, params);
        err_u2_c = err_u2_c + sum(b2 ~= b2_c);

        mf = upfirdn(double(rx2), double(txMeta.rrcFilt), 1, sps);
        syms = mf(span+1 : span+nTotalSyms) / double(txMeta.scaleFactor);
        pilots = double(txMeta.pilots);
        p_ls = syms(1:Np) ./ pilots;
        dphi_est = angle(sum(conj(p_ls(1:halfP)) .* p_ls(halfP+1:2*halfP))) / halfP;
        syms_cfo = syms .* exp(-1j * dphi_est * (0:nTotalSyms-1).');
        h_ls = mean(syms_cfo(1:Np) ./ pilots);
        syms_eq = (conj(h_ls) / (abs(h_ls)^2 + 0.02)) * syms_cfo;
        syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));
        p_err = zeros(nTotalSyms, 1);
        p_err(1:Np) = syms_eq(1:Np) - pilots;
        X_batch(1, :, 1, f) = single(real(syms_eq));
        X_batch(1, :, 2, f) = single(imag(syms_eq));
        X_batch(1, :, 3, f) = single(real(p_err));
        X_batch(1, :, 4, f) = single(imag(p_err));
    end

    dlY = predict(net, dlarray(X_batch, 'SSCB'));
    yProb = extractdata(dlY(:, Np+1:end, :, :));
    for f = 1:nTestFrames
        p2_mat = squeeze(yProb(1, :, k_bps+1:end, f));
        b2_d = reshape((p2_mat > 0.5).', [], 1);
        err_u2_d = err_u2_d + sum(B2_true(:, f) ~= b2_d);
    end

    totBits = nTestFrames * nBitsUser;
    ber_u2_spd_class(v) = err_u2_c / totBits;
    ber_u2_spd_deep(v)  = err_u2_d / totBits;
    fprintf('  Speed %2d m/s | Classical U2-SIC BER: %.4f -> Deep-SIC U2 BER: %.4f\n', ...
        spd_grid(v), ber_u2_spd_class(v), ber_u2_spd_deep(v));
end

%% Save Step 2 Results & Plot Head-to-Head Comparison
results_step2 = struct('snr_grid', snr_grid, 'ber_u1_class', ber_u1_class, 'ber_u2_class', ber_u2_class, ...
    'ber_u1_deep', ber_u1_deep, 'ber_u2_deep', ber_u2_deep, 'spd_grid', spd_grid, ...
    'ber_u2_spd_class', ber_u2_spd_class, 'ber_u2_spd_deep', ber_u2_spd_deep);
save(fullfile(dataDir, 'step2_waveform_results.mat'), 'results_step2');

figure('Name', 'Step 2: Classical SIC vs Deep-SIC Baseband BER', 'Position', [120 120 980 420]);
subplot(1, 2, 1);
semilogy(snr_grid, ber_u2_class, '-rs', 'LineWidth', 1.6); hold on;
semilogy(snr_grid, ber_u2_deep,  '-bo', 'LineWidth', 1.6);
semilogy(snr_grid, ber_u1_class, '--r^', 'LineWidth', 1.2);
semilogy(snr_grid, ber_u1_deep,  '--gv', 'LineWidth', 1.2);
grid on; xlabel('SNR (dB)'); ylabel('Bit Error Rate (BER)');
title('Baseband BER vs. SNR (v=15 m/s, CFO)');
legend('Classical SIC (U2 Strong)', 'Deep-SIC CNN (U2 Strong)', 'Classical Direct (U1 Weak)', 'Deep-SIC CNN (U1 Weak)', 'Location', 'southwest');

subplot(1, 2, 2);
plot(spd_grid, ber_u2_spd_class, '-rs', 'LineWidth', 1.6); hold on;
plot(spd_grid, ber_u2_spd_deep,  '-bo', 'LineWidth', 1.6);
grid on; xlabel('UAV Velocity v (m/s)'); ylabel('User 2 (SIC) BER');
title('SIC Resilience vs. UAV Speed (20 dB SNR, 300 Hz CFO)');
legend('Classical Analytical SIC', 'Proposed Deep-SIC CNN', 'Location', 'northwest');
