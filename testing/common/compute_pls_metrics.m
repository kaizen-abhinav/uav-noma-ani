function metrics = compute_pls_metrics(decOut, B1_ref, B2_ref, eqStats, eveStats, beta_ani, params)
% COMPUTE_PLS_METRICS Unified physical-layer security & reliability evaluator
% computing BER, BLER, payload+pilot EVM (dB), uncalibrated (s=1) GMI,
% Goodput (reliable Bob rate), Secrecy Gap, Effective Secrecy Throughput (EST),
% and Secrecy Outage Probability (SOP) across all 4 decoders.
%
% Strict Non-Inflation Policy:
%   When Node C telemetry is unavailable, stale, or in active 'jammer' mode,
%   r_eve_u1/u2/sum, sec_gap_*, est_*, and sop_* are strictly reported as NaN
%   (never silently zeroed to inflate Bob's raw rate into fake secrecy).

    decNames = {'zf', 'lmmse', 'jml', 'deep'};
    nFrames = size(B1_ref, 2);
    nb      = size(B1_ref, 1);
    Nd      = params.n_data_syms;
    k_bps   = round(nb / Nd);
    R_th    = params.R_th;

    metrics = struct();
    metrics.nFrames  = nFrames;
    metrics.k_bps    = k_bps;
    metrics.beta_ani = beta_ani;

    metrics.evm_u1_dB     = get_evm_fld(eqStats, 'evm_u1_dB');
    metrics.evm_u2_dB     = get_evm_fld(eqStats, 'evm_u2_dB');
    metrics.evm_pil_u1_dB = get_evm_fld(eqStats, 'evm_pil_u1_dB');
    metrics.evm_pil_u2_dB = get_evm_fld(eqStats, 'evm_pil_u2_dB');

    % Validate freshness, passive-Eve state, and valid numeric scalars (JSON null -> [])
    isEvePassiveFresh = isstruct(eveStats) && ...
        isfield(eveStats, 'gmi_eve_u1') && isfield(eveStats, 'gmi_eve_u2') && ...
        is_valid_scalar(eveStats.gmi_eve_u1) && is_valid_scalar(eveStats.gmi_eve_u2) && ...
        (~isfield(eveStats, 'mode') || strcmpi(char(string(eveStats.mode)), 'eve')) && ...
        (~isfield(eveStats, 'stale') || isempty(eveStats.stale) || ~logical(eveStats.stale));

    if isEvePassiveFresh
        r_eve_u1  = double(eveStats.gmi_eve_u1);
        r_eve_u2  = double(eveStats.gmi_eve_u2);
        r_eve_sum = r_eve_u1 + r_eve_u2;
    else
        r_eve_u1  = NaN;
        r_eve_u2  = NaN;
        r_eve_sum = NaN;
    end
    metrics.r_eve_u1  = r_eve_u1;
    metrics.r_eve_u2  = r_eve_u2;
    metrics.r_eve_sum = r_eve_sum;
    metrics.eveValid  = isEvePassiveFresh;

    for idx = 1:numel(decNames)
        dn = decNames{idx};
        P1 = double(decOut.(['p1_' dn]));
        P2 = double(decOut.(['p2_' dn]));

        err1_mat = ((P1 > 0.5) ~= (B1_ref > 0.5));
        err2_mat = ((P2 > 0.5) ~= (B2_ref > 0.5));

        ber1 = mean(err1_mat, 'all');
        ber2 = mean(err2_mat, 'all');
        bler1_vec = any(err1_mat, 1);
        bler2_vec = any(err2_mat, 1);
        bler1 = mean(bler1_vec);
        bler2 = mean(bler2_vec);
        bler_joint = mean(bler1_vec | bler2_vec);

        gmi1 = compute_empirical_gmi(B1_ref, P1, k_bps);
        gmi2 = compute_empirical_gmi(B2_ref, P2, k_bps);
        gmi_sum = gmi1 + gmi2;

        % Reliable packet goodput (well-defined even during jamming/Eve offline)
        goodput = (1 - bler1) * gmi1 + (1 - bler2) * gmi2;

        if isEvePassiveFresh
            sec_gap_u1  = max(0, gmi1 - r_eve_u1);
            sec_gap_u2  = max(0, gmi2 - r_eve_u2);
            sec_gap_sum = sec_gap_u1 + sec_gap_u2;

            rs_frames = zeros(1, nFrames);
            for f = 1:nFrames
                gf1 = compute_empirical_gmi(B1_ref(:, f), P1(:, f), k_bps);
                gf2 = compute_empirical_gmi(B2_ref(:, f), P2(:, f), k_bps);
                rs_frames(f) = max(0, gf1 - r_eve_u1) + max(0, gf2 - r_eve_u2);
            end
            % EST = sum_k (1 - BLER_k) * [GMI_k - R_e,k]^+
            est_bps_hz = (1 - bler1) * sec_gap_u1 + (1 - bler2) * sec_gap_u2;
            sop = mean(rs_frames < R_th);
        else
            sec_gap_u1  = NaN;
            sec_gap_u2  = NaN;
            sec_gap_sum = NaN;
            est_bps_hz  = NaN;
            sop         = NaN;
        end

        metrics.(['ber_u1_' dn])     = ber1;
        metrics.(['ber_u2_' dn])     = ber2;
        metrics.(['bler_u1_' dn])    = bler1;
        metrics.(['bler_u2_' dn])    = bler2;
        metrics.(['bler_joint_' dn]) = bler_joint;
        metrics.(['gmi_u1_' dn])     = gmi1;
        metrics.(['gmi_u2_' dn])     = gmi2;
        metrics.(['gmi_sum_' dn])    = gmi_sum;
        metrics.(['goodput_' dn])    = goodput;
        metrics.(['sec_gap_u1_' dn]) = sec_gap_u1;
        metrics.(['sec_gap_u2_' dn]) = sec_gap_u2;
        metrics.(['sec_gap_' dn])    = sec_gap_sum;
        metrics.(['est_' dn])        = est_bps_hz;
        metrics.(['sop_' dn])        = sop;
    end
end

function tf = is_valid_scalar(v)
    tf = ~isempty(v) && isnumeric(v) && isscalar(v) && isfinite(double(v));
end

function v = get_evm_fld(s, fn)
    if isstruct(s) && isfield(s, fn) && is_valid_scalar(s.(fn))
        v = double(s.(fn));
    else
        v = NaN;
    end
end
