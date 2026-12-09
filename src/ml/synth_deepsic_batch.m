function [Xb, Yb] = synth_deepsic_batch(p, B, baseSeed, stepIdx)
% SYNTH_DEEPSIC_BATCH Deterministic parallel synthesis of canonical
% 7-channel training/validation batches for QPSK and native 16-QAM Deep-SIC.

    Np = p.n_pilot_syms; Nd = p.n_data_syms; nTot = Np + Nd;
    k_bps = log2(p.mod_order); nBits = Nd * k_bps;
    Xb = zeros(1, nTot, 7, B, 'single');
    Yb = zeros(1, nTot, 2*k_bps, B, 'single');
    mod_ord = p.mod_order;
    cfo_max = p.cfo_hz_max;
    parfor f = 1:B
        rng(baseSeed + stepIdx * B + f, 'twister');
        if mod_ord == 16
            snr = 6 + 32 * (rand^0.75); % [6, 38] dB covers [10, 35] dB eval
            a1  = 0.88 + 0.07 * rand;   % [0.88, 0.95] centered around alpha_1 = 0.92
        else
            snr = 2 + 26 * (rand^0.75); % [2, 28] dB covers [5, 25] dB eval
            a1  = 0.65 + 0.25 * rand;   % [0.65, 0.90] centered around alpha_1 = 0.75
        end
        spd = 30 * rand;
        cfo = (2 * rand - 1) * cfo_max;
        beta = 0.02 + 0.23 * rand;
        alpha_v = [a1, 1 - a1];

        b1 = randi([0 1], nBits, 1);
        b2 = randi([0 1], nBits, 1);
        txOv = struct('beta_ani', beta, 'alpha_noma', alpha_v, 'mod_order', mod_ord);
        [txWav, txMeta] = noma_ani_tx(b1, b2, p, txOv);

        chOv = struct('snr_dB', snr, 'uav_speed', spd, 'cfo_hz', cfo, ...
            'enable_rf', true, 'async_frame', true, 'mod_order', mod_ord);
        [rx1_a, rx2_a] = apply_rf_impairments(txWav, p, chOv);

        if rand < 0.30
            [rx_s, ~] = sync_and_extract_frame(rx1_a, txMeta, p);
        else
            [rx_s, ~] = sync_and_extract_frame(rx2_a, txMeta, p);
        end
        Xb(1, :, :, f) = prepare_deepsic_frame(rx_s, txMeta, p, txOv);

        y_f = zeros(1, nTot, 2*k_bps, 'single');
        y_f(1, Np+1:end, 1:k_bps) = single(reshape(b1, k_bps, Nd).');
        y_f(1, Np+1:end, k_bps+1:end) = single(reshape(b2, k_bps, Nd).');
        Yb(1, :, :, f) = y_f;
    end
end