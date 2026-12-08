function [X_iq, Y_bits, metaInfo] = generate_iq_dataset(params, numFrames)
    if nargin < 2, numFrames = 20000; end
    Np         = params.n_pilot_syms;
    Nd         = params.n_data_syms;
    nTotalSyms = Np + Nd;
    k_bps      = log2(params.mod_order);
    nBitsUser  = Nd * k_bps;
    bitsPerSym = 2 * k_bps;

    X_iq   = zeros(1, nTotalSyms, 7, numFrames, 'single');
    Y_bits = zeros(1, nTotalSyms, bitsPerSym, numFrames, 'single');

    sps   = params.sps;
    span  = params.rrc_span;
    halfP = floor(Np / 2);

    for n = 1:numFrames
        b1 = randi([0 1], nBitsUser, 1);
        b2 = randi([0 1], nBitsUser, 1);
        a1 = 0.60 + 0.25 * rand; % Dynamic alpha_1 in [0.60, 0.85]
        alpha_vec = [a1, 1 - a1];
        beta_val  = 0.05 + 0.25 * rand;
        txOv = struct('beta_ani', beta_val, 'alpha_noma', alpha_vec);
        [txWav, txMeta] = noma_ani_tx(b1, b2, params, txOv);

        chOv = struct('snr_dB', 5 + 22*(rand^0.75), 'uav_speed', 30*rand, ...
            'cfo_hz', (2*rand - 1)*params.cfo_hz_max, 'enable_rf', true, 'async_frame', true);
        [~, rx2_async, ~, ~] = apply_rf_impairments(txWav, params, chOv);
        [rx2, ~] = sync_and_extract_frame(rx2_async, txMeta, params);

        mf = upfirdn(double(rx2), double(txMeta.rrcFilt), 1, sps);
        syms = mf(span+1 : span+nTotalSyms) / double(txMeta.scaleFactor);

        pilots = double(txMeta.pilots);
        p_ls = syms(1:Np) ./ pilots;
        dphi_est = angle(sum(conj(p_ls(1:halfP)) .* p_ls(halfP+1:2*halfP))) / halfP;
        syms_cfo = syms .* exp(-1j * dphi_est * (0:nTotalSyms-1).');

        h_ls = mean(syms_cfo(1:Np) ./ pilots);
        z_pad = [zeros(Np, 1); double(txMeta.z_ani)];
        syms_clean = syms_cfo - h_ls * z_pad;

        syms_eq = (conj(h_ls) / (abs(h_ls)^2 + 0.01)) * syms_clean;
        syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));

        b1_c = qamdemod(syms_eq / sqrt((1 - beta_val)*alpha_vec(1)), params.mod_order, 'OutputType', 'bit', 'UnitAveragePower', true);
        s1_h = qammod(b1_c, params.mod_order, 'InputType', 'bit', 'UnitAveragePower', true);
        s1_h(1:Np) = pilots;
        y_sic = (syms_eq - sqrt((1 - beta_val)*alpha_vec(1)) * s1_h) / sqrt((1 - beta_val)*alpha_vec(2));
        y_sic = complex(max(min(real(y_sic), 4), -4), max(min(imag(y_sic), 4), -4));

        p_err = zeros(nTotalSyms, 1); p_err(1:Np) = syms_eq(1:Np) - pilots;

        X_iq(1, :, 1, n) = single(real(syms_eq));
        X_iq(1, :, 2, n) = single(imag(syms_eq));
        X_iq(1, :, 3, n) = single(real(y_sic));
        X_iq(1, :, 4, n) = single(imag(y_sic));
        X_iq(1, :, 5, n) = single(real(p_err));
        X_iq(1, :, 6, n) = single(imag(p_err));
        X_iq(1, :, 7, n) = single(a1);

        Y_bits(1, Np+1:end, 1:k_bps, n)         = single(reshape(reshape(b1, k_bps, Nd).', 1, Nd, k_bps));
        Y_bits(1, Np+1:end, k_bps+1:2*k_bps, n) = single(reshape(reshape(b2, k_bps, Nd).', 1, Nd, k_bps));
    end
    metaInfo.numFrames = numFrames; metaInfo.nBitsUser = nBitsUser; metaInfo.nTotalSyms = nTotalSyms; metaInfo.Np = Np; metaInfo.Nd = Nd;
end
