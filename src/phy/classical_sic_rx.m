function [bitsU1_hat, bitsU2_hat, rxStats] = classical_sic_rx(rxU1, rxU2, txMeta, params, overrides)
    if nargin < 5, overrides = struct(); end
    beta  = get_f(overrides, 'beta_ani', params.beta_ani);
    alpha = get_f(overrides, 'alpha_noma', params.alpha_noma);
    M_ord = params.mod_order;
    sps   = params.sps;
    span  = params.rrc_span;
    Np    = txMeta.n_pilot;
    Nd    = txMeta.n_data;
    halfP = floor(Np / 2);
    rrc   = double(txMeta.rrcFilt);
    scale = double(txMeta.scaleFactor);

    mf1 = upfirdn(double(rxU1), rrc, 1, sps);
    mf2 = upfirdn(double(rxU2), rrc, 1, sps);
    sym1 = mf1(span+1 : span+Np+Nd) / scale;
    sym2 = mf2(span+1 : span+Np+Nd) / scale;

    pilots = double(txMeta.pilots);
    % Identical pilot-aided coarse CFO estimation & derotation as Deep-SIC
    p1_ls = sym1(1:Np) ./ pilots;
    dphi1 = angle(sum(conj(p1_ls(1:halfP)) .* p1_ls(halfP+1:2*halfP))) / halfP;
    sym1 = sym1 .* exp(-1j * dphi1 * (0:Np+Nd-1).');

    p2_ls = sym2(1:Np) ./ pilots;
    dphi2 = angle(sum(conj(p2_ls(1:halfP)) .* p2_ls(halfP+1:2*halfP))) / halfP;
    sym2 = sym2 .* exp(-1j * dphi2 * (0:Np+Nd-1).');

    h1_est = mean(sym1(1:Np) ./ pilots);
    h2_est = mean(sym2(1:Np) ./ pilots);

    z_ani = double(txMeta.z_ani);
    y1_data = sym1(Np+1 : end) - h1_est * z_ani;
    y2_data = sym2(Np+1 : end) - h2_est * z_ani;

    eq1 = y1_data / (h1_est * sqrt((1 - beta) * alpha(1)));
    bitsU1_hat = qamdemod(eq1, M_ord, 'OutputType', 'bit', 'UnitAveragePower', true);

    eq2_for_u1 = y2_data / (h2_est * sqrt((1 - beta) * alpha(1)));
    bitsU1_at_u2 = qamdemod(eq2_for_u1, M_ord, 'OutputType', 'bit', 'UnitAveragePower', true);
    s1_remod = qammod(bitsU1_at_u2, M_ord, 'InputType', 'bit', 'UnitAveragePower', true);

    y2_cancelled = y2_data - h2_est * sqrt((1 - beta) * alpha(1)) * s1_remod;
    eq2 = y2_cancelled / (h2_est * sqrt((1 - beta) * alpha(2)));
    bitsU2_hat = qamdemod(eq2, M_ord, 'OutputType', 'bit', 'UnitAveragePower', true);

    rxStats.h1_est = single(h1_est);
    rxStats.h2_est = single(h2_est);
end
function v = get_f(s, f, d)
    if isfield(s, f), v = s.(f); else, v = d; end
end
