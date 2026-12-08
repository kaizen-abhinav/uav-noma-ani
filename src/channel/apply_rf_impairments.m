function [rxU1, rxU2, rxEve, chState] = apply_rf_impairments(txWaveform, params, overrides)
    if nargin < 3, overrides = struct(); end
    snr_dB      = get_f(overrides, 'snr_dB', 20.0);
    uav_speed   = get_f(overrides, 'uav_speed', params.uav_speed);
    cfo_hz      = get_f(overrides, 'cfo_hz', (2*rand - 1) * params.cfo_hz_max);
    enable_rf   = get_f(overrides, 'enable_rf', true);
    async_frame = get_f(overrides, 'async_frame', false);

    txDbl = double(txWaveform);

    if enable_rf
        pa = comm.MemorylessNonlinearity('Method', 'Rapp model', ...
            'Smoothness', 2.0, 'OutputSaturationLevel', 0.85);
        tx_pa = pa(txDbl);
        tx_rf = iqimbal(tx_pa, 0.25, 3.0);
    else
        tx_rf = txDbl;
    end

    if async_frame
        n_idle_pre  = randi([25, 90]);
        n_idle_post = 40;
        frac_delay  = (rand - 0.5) * 0.9;
        vfd = dsp.VariableFractionalDelay('InterpolationMethod', 'Farrow');
        tx_padded = [zeros(n_idle_pre, 1); tx_rf; zeros(n_idle_post, 1)];
        tx_delayed = vfd(tx_padded, frac_delay + 2.0);
        true_start_idx = n_idle_pre + 2 + 1;
    else
        n_idle_pre     = 0;
        frac_delay     = 0;
        tx_delayed     = tx_rf;
        true_start_idx = 1;
    end

    N_samp = numel(tx_delayed);
    t_vec  = (0:N_samp-1).' / params.fs;

    d_u = sqrt(params.H_uav^2 + sum((params.pos_users - params.pos_uav).^2, 2));
    d_e = sqrt(params.H_uav^2 + sum((params.pos_eves  - params.pos_uav).^2, 2));
    gain_u1  = 1.0;
    gain_u2  = (d_u(1) / d_u(2));
    gain_eve = (d_u(1) / min(d_e));

    if enable_rf
        pdp = sqrt([1.0, 0.063, 0.016]);
        pdp = pdp / norm(pdp);
        h1_vec = [pdp(1)*(randn+1j*randn)/sqrt(2); pdp(2)*(randn+1j*randn)/sqrt(2); pdp(3)*(randn+1j*randn)/sqrt(2)] * gain_u1;
        h2_vec = [pdp(1)*(randn+1j*randn)/sqrt(2); pdp(2)*(randn+1j*randn)/sqrt(2); pdp(3)*(randn+1j*randn)/sqrt(2)] * gain_u2;
        he_vec = [pdp(1)*(randn+1j*randn)/sqrt(2); pdp(2)*(randn+1j*randn)/sqrt(2); pdp(3)*(randn+1j*randn)/sqrt(2)] * gain_eve;
        y1_mp = filter(h1_vec, 1, tx_delayed);
        y2_mp = filter(h2_vec, 1, tx_delayed);
        ye_mp = filter(he_vec, 1, tx_delayed);
        h1_0 = h1_vec(1); h2_0 = h2_vec(1); he_0 = he_vec(1);
    else
        h1_0 = gain_u1  * (randn + 1j*randn)/sqrt(2);
        h2_0 = gain_u2  * (randn + 1j*randn)/sqrt(2);
        he_0 = gain_eve * (randn + 1j*randn)/sqrt(2);
        y1_mp = h1_0 * tx_delayed;
        y2_mp = h2_0 * tx_delayed;
        ye_mp = he_0 * tx_delayed;
    end

    f_d = (uav_speed * params.fc) / params.c;
    doppler_cfo = exp(1j * 2 * pi * (cfo_hz + 0.25 * f_d) * t_vec);

    sig_pow_u1 = mean(abs(txDbl).^2) * (gain_u1^2);
    noise_var  = sig_pow_u1 / (10^(snr_dB / 10));
    n1 = sqrt(noise_var/2) * (randn(N_samp, 1) + 1j*randn(N_samp, 1));
    n2 = sqrt(noise_var/2) * (randn(N_samp, 1) + 1j*randn(N_samp, 1));
    ne = sqrt(noise_var/2) * (randn(N_samp, 1) + 1j*randn(N_samp, 1));

    rx1_raw = y1_mp .* doppler_cfo + n1;
    rx2_raw = y2_mp .* doppler_cfo + n2;
    rxe_raw = ye_mp .* doppler_cfo + ne;

    if enable_rf
        rx1_raw = iqimbal(rx1_raw, 0.20, -2.5);
        rx2_raw = iqimbal(rx2_raw, 0.20, -2.5);
        rxe_raw = iqimbal(rxe_raw, 0.20, -2.5);
    end

    rxU1  = single(rx1_raw);
    rxU2  = single(rx2_raw);
    rxEve = single(rxe_raw);

    chState.h1_true        = single(h1_0);
    chState.h2_true        = single(h2_0);
    chState.he_true        = single(he_0);
    chState.cfo_hz         = single(cfo_hz);
    chState.true_start_idx = true_start_idx;
    chState.frac_delay     = frac_delay;
    chState.noise_var      = single(noise_var);
end
function v = get_f(s, f, d)
    if isfield(s, f), v = s.(f); else, v = d; end
end
