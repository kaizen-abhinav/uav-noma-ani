function X = prepare_deepsic_frame(rxAligned, txMeta, params, overrides)
% PREPARE_DEEPSIC_FRAME Single canonical oracle-free feature pipeline for
% both Deep-SIC training and evaluation. Uses blind pilot LMMSE + DD-CFO
% tracking (matching the strongest classical frontend) and extract_deepsic_features.

    if nargin < 4, overrides = struct(); end
    if isfield(overrides, 'beta_ani'), beta = overrides.beta_ani; else, beta = params.beta_ani; end
    if isfield(overrides, 'alpha_noma'), alpha = overrides.alpha_noma; else, alpha = params.alpha_noma; end
    if isfield(overrides, 'mod_order'), M_ord = overrides.mod_order; else, M_ord = params.mod_order; end

    Np = txMeta.n_pilot;
    nTot = Np + txMeta.n_data;
    pilots = double(txMeta.pilots);
    Rs = params.fs / params.sps;

    [eq_lm, ~, ~, ~, ~] = lmmse_equalize_frame(rxAligned, txMeta, params, beta);
    [syms_eq, ~, ~] = dd_cfo_track(eq_lm, pilots, beta, alpha, M_ord, Np, Rs);
    syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));

    b1_coarse = qamdemod(syms_eq / sqrt(max((1 - beta) * alpha(1), 1e-6)), M_ord, ...
        'OutputType', 'bit', 'UnitAveragePower', true);
    s1_hard = qammod(b1_coarse, M_ord, 'InputType', 'bit', 'UnitAveragePower', true);
    s1_hard(1:Np) = pilots;

    y_sic = (syms_eq - sqrt((1 - beta) * alpha(1)) * s1_hard) / sqrt(max((1 - beta) * alpha(2), 1e-6));
    y_sic = complex(max(min(real(y_sic), 4), -4), max(min(imag(y_sic), 4), -4));

    p_err = zeros(nTot, 1);
    p_err(1:Np) = syms_eq(1:Np) - pilots;

    X = extract_deepsic_features(syms_eq, y_sic, p_err, alpha(1));
end
