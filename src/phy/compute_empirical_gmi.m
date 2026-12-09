function [gmi_bps_hz, bsc_mi_bps_hz, bit_mis] = compute_empirical_gmi(trueBits, probBit1, k_bps)
% COMPUTE_EMPIRICAL_GMI Exact uncalibrated (s = 1) empirical BICM Generalized
% Mutual Information from ground-truth bits and soft posterior probabilities
% Pr(b=1 | y), strictly bounded in [0, k_bps].
% Never fits temperature s on the evaluation batch.

    b = double(trueBits(:));
    p = double(probBit1(:));
    assert(numel(b) == numel(p), 'trueBits and probBit1 must have identical length.');
    assert(mod(numel(b), k_bps) == 0, 'Bit length must be divisible by k_bps.');

    epsP = 1e-7;
    p = min(max(p, epsP), 1 - epsP);
    logits = log(p ./ (1 - p)); % positive => bit 1

    b_mat = reshape(b, k_bps, []);       % [k_bps x N_syms]
    L_mat = reshape(logits, k_bps, []);  % [k_bps x N_syms]

    sgn = 2 * b_mat - 1; % +1 for b=1, -1 for b=0
    arg = -sgn .* L_mat; % -(2b-1)*L
    bce_bits = (max(arg, 0) + log1p(exp(-abs(arg)))) / log(2);
    bit_mis = max(0, min(1, 1 - mean(bce_bits, 2))).';
    gmi_bps_hz = min(k_bps, max(0, sum(bit_mis)));

    % Hard-decision BSC mutual information bound
    ber = mean((p > 0.5) ~= (b > 0.5));
    ber_c = min(max(ber, 1e-9), 1 - 1e-9);
    if ber == 0 || ber == 1
        h2 = 0;
    else
        h2 = -(ber_c * log2(ber_c) + (1 - ber_c) * log2(1 - ber_c));
    end
    bsc_mi_bps_hz = max(0, k_bps * (1 - h2));
end
