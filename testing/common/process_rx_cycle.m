function cycleOut = process_rx_cycle(rxCh1_u2, rxCh2_u1, txBundle, nets, opts)
% PROCESS_RX_CYCLE Unified cycle decoder shared by Bob (Dual-Ch USRP) and
% passive Eve (Single-Ch Pluto). Executes ZC preamble detection, fractional
% Farrow frame sync, cyclic frame alignment, 4-decoder benchmark (1-Tap ZF,
% LMMSE Hard-SIC, DD-CFO Joint-ML, Native Deep-SIC), and PLS metrics.
%
% Optimizations:
%   - Supports max_frames_per_cycle cap (e.g. 10 for responsive 5 Hz GUI, 50 for full campaigns)
%   - Eliminates redundant multi-pass equalization probes (probes strong Ch1 once for cyclic shift)
%   - Single-channel fast path when blind_eve=true: runs sync, equalization, classical SIC,
%     and Deep-SIC predict ONCE per frame (with beta_ani=0 calibration so uncancelled AN
%     does not miscalibrate Eve's blind LLRs).
%
% Channel convention:
%   rxCh1_u2 -> Ch1 = U2 Strong (or single-channel Eve capture)
%   rxCh2_u1 -> Ch2 = U1 Weak   (unused when blind_eve=true)

    if nargin < 5 || isempty(opts), opts = struct(); end
    zcThresh   = get_opt(opts, 'zc_thresh', 0.15);
    blindEve   = logical(get_opt(opts, 'blind_eve', false));
    eveStats   = get_opt(opts, 'eveStats', []);
    maxEvalFrm = get_opt(opts, 'max_frames_per_cycle', txBundle.nFrames);

    p        = txBundle.p;
    txOv     = txBundle.txOv;
    gt       = txBundle.gt;
    B1_t     = txBundle.B1_t;
    B2_t     = txBundle.B2_t;
    frameLen = txBundle.frameLen;
    nTxF     = txBundle.nFrames;

    Np   = p.n_pilot_syms;
    Nd   = p.n_data_syms;
    nTot = Np + Nd;
    kb   = log2(txOv.mod_order);
    nb   = Nd * kb;
    Rs   = p.fs / p.sps;

    if txOv.mod_order == 16
        net = nets.qam16;
    else
        net = nets.qpsk;
    end

    rx1Vec = single(rxCh1_u2(:));
    if blindEve || isempty(rxCh2_u1)
        rx2Vec = single([]);
    else
        rx2Vec = single(rxCh2_u1(:));
    end
    N_tot = numel(rx1Vec);

    refMeta = gt(1).txMeta;
    candStarts = find_zc_starts(rx1Vec, rx2Vec, refMeta, p, frameLen, zcThresh);
    nCandAll   = numel(candStarts);
    nCand      = min(nCandAll, maxEvalFrm);
    syncFrameLen = (Np + Nd + p.rrc_span) * p.sps;
    winPadPre  = 24;
    winPadPost = 40;

    [Z_bank, X_bank] = get_frame_banks(txBundle);

    keyProbeMeta = refMeta;
    keyProbeMeta.z_ani = complex(zeros(size(refMeta.z_ani), 'like', refMeta.z_ani));

    % Blind Eve decoder overrides: beta_ani = 0 so noise estimator does not shrink uncancelled AN
    eveOv = txOv;
    eveOv.beta_ani = 0.0;

    r_u2_cell    = cell(1, nCand);
    r_u1_cell    = cell(1, nCand);
    eq_eve_cell  = cell(1, nCand);
    cfo_eve_cell = zeros(1, nCand);
    candPos      = zeros(1, nCand);
    candPk       = zeros(1, nCand);
    validMask    = false(1, nCand);
    scoreMat     = zeros(nTxF, nCand);

    for k = 1:nCand
        i0 = max(1, candStarts(k) - winPadPre);
        i1 = min(N_tot, i0 + syncFrameLen + winPadPre + winPadPost);
        if (i1 - i0 + 1) < (syncFrameLen + 8)
            continue;
        end

        win_u2 = rx1Vec(i0:i1);
        [r_u2_s, ss_u2] = sync_and_extract_frame(win_u2, refMeta, p);
        if blindEve
            pkMax = ss_u2.peakMetric;
            if (pkMax <= zcThresh) || numel(r_u2_s) < syncFrameLen
                continue;
            end
            r_u1_s = r_u2_s;
            [eq_p, ~, ~, df_p] = lmmse_equalize_frame(r_u2_s, keyProbeMeta, p, 0.0);
            [eq_dd, df_r]      = dd_cfo_track(eq_p, double(refMeta.pilots), 0.0, txOv.alpha_noma, txOv.mod_order, Np, Rs);
            e_probe = eq_dd(Np+1:end);
            scoreMat(:, k) = abs(X_bank' * (e_probe / (norm(e_probe) + 1e-12))).^2;
            eq_eve_cell{k}  = eq_dd;
            cfo_eve_cell(k) = df_p + df_r;
        else
            win_u1 = rx2Vec(i0:i1);
            [r_u1_s, ss_u1] = sync_and_extract_frame(win_u1, refMeta, p);
            pkMax = max(ss_u2.peakMetric, ss_u1.peakMetric);
            if (pkMax <= zcThresh) || numel(r_u2_s) < syncFrameLen || numel(r_u1_s) < syncFrameLen
                continue;
            end
            % Probe strong channel (Ch1 = U2) once with z_ani=0 for cyclic frame alignment
            [eq_p, ~, ~, df_p] = lmmse_equalize_frame(r_u2_s, keyProbeMeta, p, txOv.beta_ani);
            [eq_dd, df_r]      = dd_cfo_track(eq_p, double(refMeta.pilots), txOv.beta_ani, txOv.alpha_noma, txOv.mod_order, Np, Rs);
            e_probe = eq_dd(Np+1:end);
            if txOv.beta_ani > 1e-6
                scoreMat(:, k) = abs(Z_bank' * (e_probe / (norm(e_probe) + 1e-12))).^2;
            else
                scoreMat(:, k) = abs(X_bank' * (e_probe / (norm(e_probe) + 1e-12))).^2;
                eq_eve_cell{k}  = eq_dd;
                cfo_eve_cell(k) = df_p + df_r;
            end
        end

        validMask(k) = true;
        candPos(k)   = candStarts(k);
        candPk(k)    = pkMax;
        r_u2_cell{k} = r_u2_s;
        r_u1_cell{k} = r_u1_s;
    end

    validIdx = find(validMask);
    nValid   = numel(validIdx);

    cycleOut = struct();
    cycleOut.nCand        = nCandAll;
    cycleOut.nValidFrames = nValid;
    cycleOut.syncRate     = nValid / max(min(txBundle.nFrames, maxEvalFrm), 1);

    if nValid == 0
        cycleOut.valid          = false;
        cycleOut.matchedIds     = [];
        cycleOut.eq_u1          = [];
        cycleOut.eq_u2          = [];
        cycleOut.meanPeakMetric = 0;
        cycleOut.meanCfoEstHz   = 0;
        cycleOut.metrics        = empty_metrics_struct();
        return;
    end

    % Joint multi-frame cyclic alignment across captured frames (+17 dB sequence gain)
    relSteps = round((candPos(validIdx) - candPos(validIdx(1))) / frameLen);
    bestShift = 0; bestSum = -Inf;
    for sh = 0:(nTxF - 1)
        fSeq = mod(sh + relSteps, nTxF) + 1;
        linIdx = sub2ind([nTxF, nCand], fSeq, validIdx);
        sTot = sum(scoreMat(linIdx));
        if sTot > bestSum
            bestSum = sTot;
            bestShift = sh;
        end
    end
    candIds = mod(bestShift + relSteps, nTxF) + 1;

    P1_zf = zeros(nb, nValid); P2_zf = zeros(nb, nValid);
    P1_lm = zeros(nb, nValid); P2_lm = zeros(nb, nValid);
    P1_jm = zeros(nb, nValid); P2_jm = zeros(nb, nValid);
    B1_ref = zeros(nb, nValid); B2_ref = zeros(nb, nValid);
    X_u1   = zeros(1, nTot, 7, nValid, 'single');
    if ~blindEve
        X_u2 = zeros(1, nTot, 7, nValid, 'single');
    end

    cfoAcc      = zeros(1, nValid);
    evmPayU1Acc = zeros(1, nValid);
    evmPayU2Acc = zeros(1, nValid);
    evmPilU1Acc = zeros(1, nValid);
    evmPilU2Acc = zeros(1, nValid);
    eqU1_last   = [];
    eqU2_last   = [];

    g1Nom = sqrt(max(1 - txOv.beta_ani, 1e-6) * txOv.alpha_noma(1));
    g2Nom = sqrt(max(1 - txOv.beta_ani, 1e-6) * txOv.alpha_noma(2));

    for v = 1:nValid
        k      = validIdx(v);
        fHat   = candIds(v);
        r_u2_s = r_u2_cell{k};
        r_u1_s = r_u1_cell{k};

        B1_ref(:, v) = B1_t(:, fHat);
        B2_ref(:, v) = B2_t(:, fHat);

        s1True = qammod(B1_t(:, fHat), txOv.mod_order, 'InputType', 'bit', 'UnitAveragePower', true);
        s2True = qammod(B2_t(:, fHat), txOv.mod_order, 'InputType', 'bit', 'UnitAveragePower', true);
        xIdeal = g1Nom * s1True + g2Nom * s2True;

        if blindEve
            rxOvDec = eveOv;
            decMeta = keyProbeMeta;
            eq_u2_fin = eq_eve_cell{k};
            eq_u1_fin = eq_u2_fin;
            cfoAcc(v) = cfo_eve_cell(k);
        else
            rxOvDec = txOv;
            decMeta = gt(fHat).txMeta;
            if isempty(eq_eve_cell{k})
                [eq_u2_dec, ~, ~, df_u2_d] = lmmse_equalize_frame(r_u2_s, decMeta, p, txOv.beta_ani);
                [eq_u2_fin, df_r2] = dd_cfo_track(eq_u2_dec, double(decMeta.pilots), txOv.beta_ani, txOv.alpha_noma, txOv.mod_order, Np, Rs);
                cfo_u2 = df_u2_d + df_r2;
            else
                eq_u2_fin = eq_eve_cell{k};
                cfo_u2    = cfo_eve_cell(k);
            end
            [eq_u1_dec, ~, ~, df_u1_d] = lmmse_equalize_frame(r_u1_s, decMeta, p, txOv.beta_ani);
            [eq_u1_fin, df_r1] = dd_cfo_track(eq_u1_dec, double(decMeta.pilots), txOv.beta_ani, txOv.alpha_noma, txOv.mod_order, Np, Rs);
            cfoAcc(v) = 0.5 * (cfo_u2 + df_u1_d + df_r1);
        end

        pilRef = double(decMeta.pilots(3:Np-1));
        evmPilU1Acc(v) = 10 * log10(max(mean(abs(eq_u1_fin(3:Np-1) - pilRef).^2), 1e-8));
        evmPilU2Acc(v) = 10 * log10(max(mean(abs(eq_u2_fin(3:Np-1) - pilRef).^2), 1e-8));

        % Post-equalization payload EVM (U1) & post-ideal-SIC payload EVM (U2)
        pay1 = eq_u1_fin(Np+1:end);
        pay2_sic = (eq_u2_fin(Np+1:end) - g1Nom * s1True) / max(g2Nom, 1e-6);
        evmPayU1Acc(v) = 10 * log10(max(mean(abs(pay1 - xIdeal).^2) / max(mean(abs(xIdeal).^2), 1e-8), 1e-8));
        evmPayU2Acc(v) = 10 * log10(max(mean(abs(pay2_sic - s2True).^2), 1e-8));

        eqU1_last = pay1;
        eqU2_last = eq_u2_fin(Np+1:end);

        % classical_sic_rx signature: (rxU1 [weak=Ch2], rxU2 [strong=Ch1], txMeta, params, overrides)
        rxSt = classical_sic_rx(r_u1_s, r_u2_s, decMeta, p, rxOvDec);
        P1_zf(:, v) = double(rxSt.p1_zf);
        P2_zf(:, v) = double(rxSt.p2_zf);
        P1_lm(:, v) = double(rxSt.p1_lmmse);
        P2_lm(:, v) = double(rxSt.p2_lmmse);
        P1_jm(:, v) = double(rxSt.p1_jml);
        P2_jm(:, v) = double(rxSt.p2_jml);

        X_u1(:, :, :, v) = prepare_deepsic_frame(r_u1_s, decMeta, p, rxOvDec);
        if ~blindEve
            X_u2(:, :, :, v) = prepare_deepsic_frame(r_u2_s, decMeta, p, rxOvDec);
        end
    end

    % Deep-SIC batch inference (single pass when single-channel Eve; dual pass for dual-ch Bob)
    if canUseGPU()
        dlX1 = gpuArray(dlarray(X_u1, 'SSCB'));
    else
        dlX1 = dlarray(X_u1, 'SSCB');
    end
    dlY1 = predict(net, dlX1);
    yP1  = gather(extractdata(dlY1(:, Np+1:end, 1:kb, :)));
    if blindEve
        yP2 = gather(extractdata(dlY1(:, Np+1:end, kb+1:end, :)));
    else
        if canUseGPU()
            dlX2 = gpuArray(dlarray(X_u2, 'SSCB'));
        else
            dlX2 = dlarray(X_u2, 'SSCB');
        end
        dlY2 = predict(net, dlX2);
        yP2  = gather(extractdata(dlY2(:, Np+1:end, kb+1:end, :)));
    end
    P1_d = double(reshape(permute(yP1, [3 2 1 4]), nb, nValid));
    P2_d = double(reshape(permute(yP2, [3 2 1 4]), nb, nValid));

    decOut = struct('p1_zf', P1_zf, 'p2_zf', P2_zf, ...
                    'p1_lmmse', P1_lm, 'p2_lmmse', P2_lm, ...
                    'p1_jml', P1_jm, 'p2_jml', P2_jm, ...
                    'p1_deep', P1_d, 'p2_deep', P2_d);
    eqStats = struct('evm_u1_dB', mean(evmPayU1Acc), 'evm_u2_dB', mean(evmPayU2Acc), ...
                     'evm_pil_u1_dB', mean(evmPilU1Acc), 'evm_pil_u2_dB', mean(evmPilU2Acc));

    cycleOut.valid          = true;
    cycleOut.matchedIds     = candIds;
    cycleOut.eq_u1          = eqU1_last;
    cycleOut.eq_u2          = eqU2_last;
    cycleOut.meanPeakMetric = mean(candPk(validIdx));
    cycleOut.meanCfoEstHz   = mean(cfoAcc);
    cycleOut.metrics        = compute_pls_metrics(decOut, B1_ref, B2_ref, eqStats, eveStats, txOv.beta_ani, p);
end

function starts = find_zc_starts(rx1, rx2, txMeta, params, frameLen, zcThresh)
    persistent zcCache
    key = [params.rrc_rolloff, params.rrc_span, params.sps, numel(txMeta.pilots)];
    if isempty(zcCache) || ~isequal(zcCache.key, key)
        rrc    = double(txMeta.rrcFilt(:));
        pilots = double(txMeta.pilots(:));
        rc2    = conv(rrc, rrc);
        zc2    = upfirdn(pilots, rc2, params.sps, 1);
        trim   = params.rrc_span * params.sps;
        ref_lp = zc2(trim + 1 : end - trim);
        zcCache.key  = key;
        zcCache.rrc  = rrc;
        zcCache.ref  = ref_lp;
        zcCache.refE = sum(abs(ref_lp).^2);
        zcCache.L    = numel(ref_lp);
    end

    m1 = zc_metric(double(rx1(:)), zcCache.rrc, zcCache.ref, zcCache.refE, zcCache.L);
    if isempty(rx2)
        mComb = m1;
    else
        m2 = zc_metric(double(rx2(:)), zcCache.rrc, zcCache.ref, zcCache.refE, zcCache.L);
        mComb = max(m1, m2);
    end

    minSep     = round(0.78 * frameLen);
    halfOffset = params.rrc_span * params.sps / 2;
    starts = [];
    mWork = mComb;
    while true
        [pkVal, pkIdx] = max(mWork);
        if pkVal <= zcThresh
            break;
        end
        starts(end + 1) = max(1, pkIdx - halfOffset); %#ok<AGROW>
        i0 = max(1, pkIdx - minSep);
        i1 = min(numel(mWork), pkIdx + minSep);
        mWork(i0:i1) = 0;
    end
    starts = sort(starts);
end

function metric = zc_metric(rxDbl, rrc, ref_lp, refE, L_ref)
    rx_lp  = conv(rxDbl, rrc, 'same');
    xc     = conv(rx_lp, flipud(conj(ref_lp)), 'valid');
    winPow = conv(abs(rx_lp).^2, ones(L_ref, 1), 'valid');
    metric = (abs(xc).^2) ./ (winPow * refE + 1e-12);
end

function [Z_bank, X_bank] = get_frame_banks(txBundle)
    persistent bankCache
    sigKey = [txBundle.txOv.mod_order, txBundle.txOv.beta_ani, txBundle.txOv.alpha_noma, txBundle.nFrames];
    if ~isempty(bankCache) && isequal(bankCache.key, sigKey)
        Z_bank = bankCache.Z;
        X_bank = bankCache.X;
        return;
    end
    Nd = txBundle.p.n_data_syms;
    nF = txBundle.nFrames;
    M  = txBundle.txOv.mod_order;
    a  = txBundle.txOv.alpha_noma;
    Z  = zeros(Nd, nF);
    X  = zeros(Nd, nF);
    for f = 1:nF
        zf = double(txBundle.gt(f).txMeta.z_ani(:));
        Z(:, f) = zf / (norm(zf) + 1e-12);
        s1 = qammod(txBundle.B1_t(:, f), M, 'InputType', 'bit', 'UnitAveragePower', true);
        s2 = qammod(txBundle.B2_t(:, f), M, 'InputType', 'bit', 'UnitAveragePower', true);
        xf = sqrt(a(1)) * s1 + sqrt(a(2)) * s2;
        X(:, f) = xf / (norm(xf) + 1e-12);
    end
    bankCache.key = sigKey;
    bankCache.Z   = Z;
    bankCache.X   = X;
    Z_bank = Z;
    X_bank = X;
end

function val = get_opt(s, name, defaultVal)
    if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

function m = empty_metrics_struct()
    m = struct('nFrames', 0, 'evm_u1_dB', NaN, 'evm_u2_dB', NaN, ...
        'evm_pil_u1_dB', NaN, 'evm_pil_u2_dB', NaN, ...
        'r_eve_u1', NaN, 'r_eve_u2', NaN, 'r_eve_sum', NaN, 'eveValid', false);
    dns = {'zf', 'lmmse', 'jml', 'deep'};
    for i = 1:numel(dns)
        d = dns{i};
        m.(['ber_u1_' d]) = 0.5; m.(['ber_u2_' d]) = 0.5;
        m.(['bler_u1_' d]) = 1;  m.(['bler_u2_' d]) = 1; m.(['bler_joint_' d]) = 1;
        m.(['gmi_u1_' d]) = 0;   m.(['gmi_u2_' d]) = 0; m.(['gmi_sum_' d]) = 0;
        m.(['goodput_' d]) = 0;
        m.(['sec_gap_u1_' d]) = NaN; m.(['sec_gap_u2_' d]) = NaN; m.(['sec_gap_' d]) = NaN;
        m.(['est_' d]) = NaN; m.(['sop_' d]) = NaN;
    end
end
