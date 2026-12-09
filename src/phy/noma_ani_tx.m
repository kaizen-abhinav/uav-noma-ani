function [txWaveform, txMeta] = noma_ani_tx(bitsU1, bitsU2, params, overrides)
% NOMA_ANI_TX Pulse-shaped NOMA-ANI baseband transmitter with fixed
% sqrt(sps)-compensated RMS scaling and clean receiver metadata (zero ground-truth
% s1/s2 or txGain leaks).

    if nargin < 4, overrides = struct(); end
    beta  = get_field_or(overrides, 'beta_ani', params.beta_ani);
    alpha = get_field_or(overrides, 'alpha_noma', params.alpha_noma);
    M_ord = get_field_or(overrides, 'mod_order', params.mod_order);

    s1 = qammod(bitsU1, M_ord, 'InputType', 'bit', 'UnitAveragePower', true);
    s2 = qammod(bitsU2, M_ord, 'InputType', 'bit', 'UnitAveragePower', true);

    x_noma = sqrt(1 - beta) * (sqrt(alpha(1)) * s1 + sqrt(alpha(2)) * s2);
    z_ani  = sqrt(beta) * (randn(size(s1)) + 1j * randn(size(s1))) / sqrt(2);
    payloadSyms = x_noma + z_ani;

    Np = params.n_pilot_syms;
    persistent c_key c_pilots c_rrc
    key = [params.rrc_rolloff, params.rrc_span, params.sps, Np];
    if isempty(c_key) || ~isequal(c_key, key)
        n_idx = (0:Np-1).';
        c_pilots = exp(-1j * pi * 1 * n_idx .* (n_idx + mod(Np, 2)) / Np);
        c_rrc = rcosdesign(params.rrc_rolloff, params.rrc_span, params.sps, 'sqrt');
        c_key = key;
    end
    pilots = c_pilots;
    rrcFilt = c_rrc;

    frameSyms = [pilots; payloadSyms];
    txUp = upfirdn(frameSyms, rrcFilt, params.sps, 1);

    if M_ord == 16
        target_rms = params.tx_sample_rms_16qam;
    else
        target_rms = params.tx_sample_rms_qpsk;
    end
    txGain = get_field_or(overrides, 'tx_gain', sqrt(params.sps) * target_rms);

    txScaled = txUp * txGain;
    clipLim = get_field_or(overrides, 'dac_clip_level', params.dac_clip_level);
    clippedMask = (abs(real(txScaled)) > clipLim) | (abs(imag(txScaled)) > clipLim);
    txClipped = complex(max(min(real(txScaled), clipLim), -clipLim), ...
                        max(min(imag(txScaled), clipLim), -clipLim));
    txWaveform = single(txClipped);

    % Strict receiver/sync/telemetry metadata only (no s1/s2, txGain, or unused fields)
    txMeta.pilots   = single(pilots);
    txMeta.rrcFilt  = single(rrcFilt);
    txMeta.z_ani    = single(z_ani);
    txMeta.n_pilot  = Np;
    txMeta.n_data   = numel(s1);
    txMeta.clipFrac = mean(clippedMask);
end
