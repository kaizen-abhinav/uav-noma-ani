function [rxU1, rxU2, rxEve, chState] = apply_rf_impairments(txWaveform, params, overrides)
% APPLY_RF_IMPAIRMENTS Applies AD9361 RF impairments (Rapp PA, TX/RX I/Q
% imbalance), asynchronous Farrow delay, Zheng-Xiao Jakes/Clarke 3-tap LTV
% multipath fading, CFO, and mean(omega_users)-normalized AWGN.
% Skips synthesizing rxEve waveform when nargout < 3 while always returning
% exact M=2 eavesdropper channel powers in chState.he_pow_total [1 x 2].

    if nargin < 3, overrides = struct(); end
    snr_dB      = get_field_or(overrides, 'snr_dB', 20.0);
    uav_speed   = get_field_or(overrides, 'uav_speed', params.uav_speed);
    cfo_hz      = get_field_or(overrides, 'cfo_hz', (2*rand - 1) * params.cfo_hz_max);
    enable_rf   = get_field_or(overrides, 'enable_rf', true);
    async_frame = get_field_or(overrides, 'async_frame', false);
    t_offset    = get_field_or(overrides, 't_offset', 0.0);
    mod_ord     = get_field_or(overrides, 'mod_order', params.mod_order);

    if mod_ord == 16
        target_rms = params.tx_sample_rms_16qam;
    else
        target_rms = params.tx_sample_rms_qpsk;
    end
    txGain = get_field_or(overrides, 'tx_gain', sqrt(params.sps) * target_rms);

    txDbl = double(txWaveform);

    if enable_rf
        p_rapp = params.pa_smoothness;
        A_sat  = params.pa_sat_level;
        tx_pa  = txDbl ./ ((1 + (abs(txDbl) / A_sat).^(2 * p_rapp)).^(1 / (2 * p_rapp)));
        pa_comp_dB = 10 * log10(mean(abs(tx_pa).^2) / max(mean(abs(txDbl).^2), 1e-12));
        g_pa = (tx_pa' * txDbl) / max(txDbl' * txDbl, 1e-12);
        pa_evm_dB = 10 * log10(mean(abs(tx_pa - g_pa * txDbl).^2) / max(mean(abs(g_pa * txDbl).^2), 1e-12));
        tx_rf = iqimbal(tx_pa, 0.25, 3.0);
    else
        pa_comp_dB = 0.0;
        pa_evm_dB  = -Inf;
        tx_rf = txDbl;
    end

    if async_frame
        n_idle_pre  = randi([25, 90]);
        n_idle_post = 40;
        frac_delay  = (rand - 0.5) * 0.9;
        persistent vfd_tx
        if isempty(vfd_tx)
            vfd_tx = dsp.VariableFractionalDelay('InterpolationMethod', 'Farrow');
        else
            reset(vfd_tx);
        end
        tx_padded = [zeros(n_idle_pre, 1); tx_rf; zeros(n_idle_post, 1)];
        tx_delayed = vfd_tx(tx_padded, frac_delay + 2.0);
        true_start_idx = n_idle_pre + 2 + 1;
    else
        tx_delayed     = tx_rf;
        true_start_idx = 1;
    end

    N_samp = numel(tx_delayed);
    t_vec  = t_offset + (0:N_samp-1).' / params.fs;

    % Unified path-loss normalization matching analytical mean(omega_users) SNR reference
    rho_0 = 10^(params.rho_0_dB / 10);
    d_u = sqrt(params.H_uav^2 + sum((params.pos_users - params.pos_uav).^2, 2));
    d_e = sqrt(params.H_uav^2 + sum((params.pos_eves  - params.pos_uav).^2, 2));
    omega_u = rho_0 ./ (d_u.^2);
    omega_e = rho_0 ./ (d_e.^2);
    omega_mean = mean(omega_u);

    gain_u1   = sqrt(omega_u(1) / omega_mean);
    gain_u2   = sqrt(omega_u(2) / omega_mean);
    gain_eves = sqrt(omega_e ./ omega_mean); % [M x 1]

    f_d = (uav_speed * params.fc) / params.c;
    M_sos = 16;
    M_eves = numel(gain_eves);

    if enable_rf
        pdp = sqrt([1.0, 0.063, 0.016]);
        pdp = pdp / norm(pdp);
        h1_taps = generate_jakes_sos(3, t_vec, f_d, M_sos) .* (pdp .* gain_u1);
        h2_taps = generate_jakes_sos(3, t_vec, f_d, M_sos) .* (pdp .* gain_u2);
        he_pow_total = zeros(1, M_eves);
        he_taps_1 = [];
        for m = 1:M_eves
            hm = generate_jakes_sos(3, t_vec, f_d, M_sos) .* (pdp .* gain_eves(m));
            he_pow_total(m) = mean(sum(abs(hm(true_start_idx:end, :)).^2, 2));
            if m == 1, he_taps_1 = hm; end
        end

        y1_mp = apply_ltv_3tap(tx_delayed, h1_taps);
        y2_mp = apply_ltv_3tap(tx_delayed, h2_taps);
    else
        h1_taps = generate_jakes_sos(1, t_vec, f_d, M_sos) * gain_u1;
        h2_taps = generate_jakes_sos(1, t_vec, f_d, M_sos) * gain_u2;
        he_pow_total = zeros(1, M_eves);
        he_taps_1 = [];
        for m = 1:M_eves
            hm = generate_jakes_sos(1, t_vec, f_d, M_sos) * gain_eves(m);
            he_pow_total(m) = mean(abs(hm(true_start_idx:end, 1)).^2);
            if m == 1, he_taps_1 = hm; end
        end

        y1_mp = h1_taps(:, 1) .* tx_delayed;
        y2_mp = h2_taps(:, 1) .* tx_delayed;
    end

    cfo_rot = exp(1j * 2 * pi * cfo_hz * t_vec);

    % Calibrated symbol-rate Es/N0 relative to mean(omega_users)
    Es_tx = txGain^2;
    noise_var = Es_tx / (10^(snr_dB / 10));
    n1 = sqrt(noise_var / 2) * (randn(N_samp, 1) + 1j * randn(N_samp, 1));
    n2 = sqrt(noise_var / 2) * (randn(N_samp, 1) + 1j * randn(N_samp, 1));

    rx1_raw = y1_mp .* cfo_rot + n1;
    rx2_raw = y2_mp .* cfo_rot + n2;

    if enable_rf
        rx1_raw = iqimbal(rx1_raw, 0.20, -2.5);
        rx2_raw = iqimbal(rx2_raw, 0.20, -2.5);
    end

    rxU1 = single(rx1_raw);
    rxU2 = single(rx2_raw);

    if (nargout == 3) || get_field_or(overrides, 'synth_eve_wav', false)
        if enable_rf
            ye_mp = apply_ltv_3tap(tx_delayed, he_taps_1);
        else
            ye_mp = he_taps_1(:, 1) .* tx_delayed;
        end
        ne = sqrt(noise_var / 2) * (randn(N_samp, 1) + 1j * randn(N_samp, 1));
        rxe_raw = ye_mp .* cfo_rot + ne;
        if enable_rf
            rxe_raw = iqimbal(rxe_raw, 0.20, -2.5);
        end
        rxEve = single(rxe_raw);
    else
        rxEve = single([]);
    end

    chState.h1_true        = single(h1_taps(true_start_idx, 1));
    chState.h1_taps        = single(h1_taps);
    chState.he_pow_total   = single(he_pow_total); % [1 x M] worst-case M=2 Eves
    chState.true_start_idx = true_start_idx;
    chState.noise_var_sym  = single(noise_var / Es_tx);
    chState.pa_comp_dB     = single(pa_comp_dB);
    chState.pa_evm_dB      = single(pa_evm_dB);
end

function y = apply_ltv_3tap(x, h_taps)
    x1 = [0; x(1:end-1)];
    x2 = [0; 0; x(1:end-2)];
    y = h_taps(:, 1) .* x + h_taps(:, 2) .* x1 + h_taps(:, 3) .* x2;
end
