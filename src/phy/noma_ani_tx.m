function [txWaveform, txMeta] = noma_ani_tx(bitsU1, bitsU2, params, overrides)
    if nargin < 4, overrides = struct(); end
    beta  = get_f(overrides, 'beta_ani', params.beta_ani);
    alpha = get_f(overrides, 'alpha_noma', params.alpha_noma);
    M_ord = params.mod_order;
    k_bps = log2(M_ord);

    s1 = qammod(bitsU1, M_ord, 'InputType', 'bit', 'UnitAveragePower', true);
    s2 = qammod(bitsU2, M_ord, 'InputType', 'bit', 'UnitAveragePower', true);

    x_noma = sqrt(1 - beta) * (sqrt(alpha(1)) * s1 + sqrt(alpha(2)) * s2);
    z_ani  = sqrt(beta) * (randn(size(s1)) + 1j * randn(size(s1))) / sqrt(2);
    payloadSyms = x_noma + z_ani;

    Np = params.n_pilot_syms;
    n_idx = (0:Np-1).';
    pilots = exp(-1j * pi * 1 * n_idx .* (n_idx + mod(Np, 2)) / Np);
    frameSyms = [pilots; payloadSyms];

    rrcFilt = rcosdesign(params.rrc_rolloff, params.rrc_span, params.sps, 'sqrt');
    txUp = upfirdn(frameSyms, rrcFilt, params.sps, 1);

    zcUp = upfirdn(pilots, rrcFilt, params.sps, 1);
    zcSyncRef = zcUp(params.rrc_span*params.sps/2 + 1 : end - params.rrc_span*params.sps/2);

    peakVal = max(abs(txUp));
    scaleFactor = params.dac_backoff / max(peakVal, 1e-6);
    txWaveform = single(txUp * scaleFactor);

    txMeta.pilots      = single(pilots);
    txMeta.zcSyncRef   = single(zcSyncRef);
    txMeta.s1          = single(s1);
    txMeta.s2          = single(s2);
    txMeta.z_ani       = single(z_ani);
    txMeta.rrcFilt     = single(rrcFilt);
    txMeta.scaleFactor = single(scaleFactor);
    txMeta.n_pilot     = Np;
    txMeta.n_data      = numel(s1);
    txMeta.k_bps       = k_bps;
end
function v = get_f(s, f, d)
    if isfield(s, f), v = s.(f); else, v = d; end
end
