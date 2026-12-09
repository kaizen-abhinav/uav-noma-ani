function [df_est, sym_cfo, P, PtP, PtP_inv_Pt] = estimate_pilot_cfo_4tap(sym, pilots, Np, Rs, cfo_max)
% ESTIMATE_PILOT_CFO_4TAP Joint multi-tap LS 1D frequency search over the Zadoff-Chu
% preamble using precomputed 4-tap Toeplitz projection Q = P*(P'*P + R_reg)^(-1)*P',
% eliminating multipath group-delay bias on ZC chirps.

    if nargin < 5 || isempty(cfo_max), cfo_max = 350; end
    nTot = numel(sym);
    L_pre = 1; L_post = 2; L = L_pre + 1 + L_post;

    persistent c_key c_P c_PtP c_PtP_inv_Pt c_Q c_idx4 c_dfs1 c_E1 c_step
    key = [Np, Rs, cfo_max, real(pilots(2)), imag(pilots(2))];
    if isempty(c_key) || ~isequal(c_key, key)
        M_p = Np - L + 1;
        c_P = zeros(M_p, L);
        for k = 1:M_p
            idx0 = k + L_post;
            c_P(k, :) = pilots(idx0 + L_pre : -1 : idx0 - L_post).';
        end
        c_PtP = c_P' * c_P;
        c_PtP_inv_Pt = (c_PtP + 1e-3 * eye(L)) \ c_P';
        Wp = diag(1 ./ [0.08, 1.0, 0.12, 0.04]);
        c_Q = c_P * ((c_PtP + 0.3 * Wp) \ c_P');
        c_idx4 = (L_post : Np - L_pre - 1).' / Rs;
        c_dfs1 = linspace(-cfo_max, cfo_max, 41);
        c_step = c_dfs1(2) - c_dfs1(1);
        c_E1 = exp(-1j * 2 * pi * c_idx4 * c_dfs1);
        c_key = key;
    end

    P = c_P; PtP = c_PtP; PtP_inv_Pt = c_PtP_inv_Pt;
    y_seg = sym(L_post + 1 : Np - L_pre);

    Y1 = y_seg .* c_E1;
    scores1 = real(sum(conj(Y1) .* (c_Q * Y1), 1));
    [~, bi1] = max(scores1);
    df0 = c_dfs1(bi1);

    dfs2 = linspace(max(-cfo_max, df0 - c_step), min(cfo_max, df0 + c_step), 25);
    Y2 = y_seg .* exp(-1j * 2 * pi * c_idx4 * dfs2);
    scores2 = real(sum(conj(Y2) .* (c_Q * Y2), 1));
    [~, bi2] = max(scores2);
    df_est = dfs2(bi2);

    % Parabolic sub-grid refinement
    if bi2 > 1 && bi2 < numel(dfs2)
        ym = scores2(bi2 - 1); y0 = scores2(bi2); yp = scores2(bi2 + 1);
        den = 2 * (ym - 2*y0 + yp);
        if abs(den) > 1e-12
            step2 = dfs2(2) - dfs2(1);
            df_est = df_est + max(min((ym - yp) / den, 0.5), -0.5) * step2;
        end
    end

    sym_cfo = sym .* exp(-1j * 2 * pi * df_est * (0:nTot-1).' / Rs);
end
