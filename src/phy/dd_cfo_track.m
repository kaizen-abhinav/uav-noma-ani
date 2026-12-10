function [eq_dd, df_res_hz, sig_pil_dd, var_phi_cfo] = dd_cfo_track(eq_all, pilots, beta, alpha, M_ord, Np, Rs)
% DD_CFO_TRACK Oracle-free 3-pass soft Decision-Directed residual CFO tracker.
% Pass 1 tracks U1 + pilots over [-400, 400] Hz using soft U1 MMSE expectations;
% Passes 2 and 3 track exact M^2 joint-constellation soft MMSE expectations
% E[sqrt(1-beta)*(sqrt(a1)*s1 + sqrt(a2)*s2) | y] over [-250, 250] and
% [-40, 40] Hz so uncertain inner U2 symbols never inject hard-decision errors.

    nTot = numel(eq_all);
    Nd = nTot - Np;
    t_rel = ((0:nTot-1).' - (Np - 1) / 2) / Rs;
    eq_curr = eq_all;
    df_res_hz = 0;

    c_u = get_const_lut(M_ord);
    g1 = sqrt(max((1 - beta) * alpha(1), 1e-6));
    g2 = sqrt(max((1 - beta) * alpha(2), 1e-6));
    [I, J] = ndgrid(1:M_ord, 1:M_ord);
    c_joint = g1 * c_u(I(:)) + g2 * c_u(J(:));

    Mp = Np - 3;
    dof_scale = Mp / max(Mp - 4, 1);
    sig_pil = max(mean(abs(eq_all(3:Np-1) - pilots(3:Np-1)).^2) * dof_scale, 1e-3);

    for pass = 1:3
        yd = eq_curr(Np+1:end);
        if pass == 1
            % Soft U1 MMSE expectation (treating U2 + residual as Gaussian interference)
            sig1 = max(sig_pil + (1 - beta) * alpha(2), 1e-3);
            d2_1 = abs(yd - (g1 * c_u).').^2; % [Nd x M]
            ll_1 = -d2_1 / sig1;
            ll_1 = ll_1 - max(ll_1, [], 2);
            W1 = exp(ll_1);
            W1 = W1 ./ sum(W1, 2);
            x_d_ref = g1 * (W1 * c_u);
            dfs = linspace(-400, 400, 65);
        else
            % Exact M^2 joint posterior soft expectation (zero hard-slice U2 bias)
            sig_j = max(mean(abs(eq_curr(3:Np-1) - pilots(3:Np-1)).^2) * dof_scale, 1e-3);
            d2_j = abs(yd - c_joint.').^2; % [Nd x M^2]
            ll_j = -d2_j / sig_j;
            ll_j = ll_j - max(ll_j, [], 2);
            Wj = exp(ll_j);
            Wj = Wj ./ sum(Wj, 2);
            x_d_ref = Wj * c_joint;
            if pass == 2
                dfs = linspace(-250, 250, 41);
            else
                dfs = linspace(-40, 40, 33);
            end
        end

        x_ref = [pilots; x_d_ref];
        prod_seq = conj(x_ref) .* eq_curr;
        scores = real(sum(prod_seq .* exp(-1j * 2 * pi * t_rel * dfs), 1));
        [~, best_idx] = max(scores);
        df_res_hz = df_res_hz + dfs(best_idx);
        eq_curr = eq_all .* exp(-1j * 2 * pi * df_res_hz * t_rel);
    end

    eq_dd = eq_curr;
    sig_pil_dd = max(mean(abs(eq_dd(3:Np-1) - pilots(3:Np-1)).^2) * (Mp / max(Mp - 3, 1)), 1e-4);

    % Residual CFO Fisher variance + empirical two-half LTV gain/phase drift across payload
    t_data_rms = sqrt(mean(t_rel(Np+1:end).^2));
    denom_fi = sum(abs(x_ref).^2 .* (2 * pi * t_rel).^2);
    var_df = (sig_pil_dd / 2) / max(denom_fi, 1e-6);
    var_cfo_crb = (2 * pi * t_data_rms)^2 * var_df;

    xd_r = x_d_ref;
    yd_d = eq_dd(Np+1:end);
    nQ = 4; qLen = floor(Nd / nQ);
    var_ltv_emp = 0;
    for q = 1:nQ
        iq = (q-1)*qLen + 1 : min(q*qLen, Nd);
        pw_q = max(sum(abs(xd_r(iq)).^2), 1e-6);
        cq = sum(conj(xd_r(iq)) .* yd_d(iq)) / pw_q;
        var_ltv_emp = var_ltv_emp + max(abs(1 - cq)^2 - sig_pil_dd / pw_q, 0);
    end
    var_ltv_emp = var_ltv_emp / nQ;

    var_phi_cfo = var_cfo_crb + var_ltv_emp;
end

function c_u = get_const_lut(M_ord)
    persistent c4 c16
    if M_ord == 4
        if isempty(c4), c4 = qammod((0:3).', 4, 'UnitAveragePower', true); end
        c_u = c4;
    elseif M_ord == 16
        if isempty(c16), c16 = qammod((0:15).', 16, 'UnitAveragePower', true); end
        c_u = c16;
    else
        c_u = qammod((0:M_ord-1).', M_ord, 'UnitAveragePower', true);
    end
end