function evalRes = ota_rx_capture_and_eval(rxCaptureMatPath, cfgOverrides)
% OTA_RX_CAPTURE_AND_EVAL Capture nCaptures = 60 contiguous dual-channel
% USRP B210 bursts centered at (fc + staticCfoTrimHz), verify overruns == 0
% and ADC headroom [0.15, 0.85], save ota/ota_rx_capture.mat, synchronize frames,
% match keyed-AN frame indices, and evaluate 1-Tap ZF, LMMSE Hard-SIC,
% LMMSE + DD-CFO + Joint-ML, and Deep-SIC (BER & s=1 GMI for U1 and U2).

    if nargin < 1, rxCaptureMatPath = ''; end
    if nargin < 2, cfgOverrides = struct(); end

    cfg = ota_config(cfgOverrides);
    if ~isfile(cfg.gtFile)
        error('ota_rx_capture_and_eval:MissingGT', 'Missing TX ground truth file: %s', cfg.gtFile);
    end
    gtData = load(cfg.gtFile);
    p        = gtData.p;
    txOv     = gtData.txOv;
    B1_t     = gtData.B1_t;
    B2_t     = gtData.B2_t;
    gt       = gtData.gt;
    frameLen = gtData.frameLen;

    if isfile(cfg.cfoTrimFile)
        trimData = load(cfg.cfoTrimFile, 'staticCfoTrimHz');
        staticCfoTrimHz = trimData.staticCfoTrimHz;
    else
        warning('ota_rx_capture_and_eval:NoTrimFile', ...
            'Missing %s; defaulting staticCfoTrimHz = 0 Hz.', cfg.cfoTrimFile);
        staticCfoTrimHz = 0;
    end

    nCaptures = cfg.rxNumCaptures; % 60

    if isempty(rxCaptureMatPath)
        if isfield(cfg, 'rxSerial') && strlength(string(cfg.rxSerial)) > 0
            rxSerial = detect_b210_serial(cfg.rxSerial);
        else
            rxSerial = detect_b210_serial("");
        end

        rx = comm.SDRuReceiver( ...
            'Platform',              'B210', ...
            'SerialNum',             char(rxSerial), ...
            'ChannelMapping',        [1 2], ...
            'ReceiveAntennaPort',    'RX2', ...
            'CenterFrequency',       cfg.fc + staticCfoTrimHz, ...
            'LocalOscillatorOffset', 0, ...
            'MasterClockRate',       cfg.masterClockRate, ...
            'DecimationFactor',      cfg.interpDecimFactor, ...
            'Gain',                  cfg.rxGain, ...
            'OutputDataType',        'single', ...
            'SamplesPerFrame',       frameLen, ...
            'EnableBurstMode',       true, ...
            'NumFramesInBurst',      nCaptures);
        cleanupGuard = onCleanup(@() safe_release(rx)); %#ok<NASGU>

        % Discard 1 warmup burst so RF PLL/AGC settles cleanly before capture
        for w = 1:nCaptures
            rx();
        end

        rxMat = complex(zeros(frameLen, 2, nCaptures, 'single'));
        totalOverruns = 0;
        for c = 1:nCaptures
            [chunk, len, ov] = rx();
            nTake = min(len, frameLen);
            rxMat(1:nTake, :, c) = chunk(1:nTake, 1:2);
            totalOverruns = totalOverruns + double(ov);
        end
        clear cleanupGuard;

        peakCh1 = double(max(abs(rxMat(:, 1, :)), [], 'all'));
        peakCh2 = double(max(abs(rxMat(:, 2, :)), [], 'all'));
        fcApplied = cfg.fc + staticCfoTrimHz;
        rxSerialStr = char(rxSerial); %#ok<NASGU>
        capturedAt = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')); %#ok<NASGU>

        save(cfg.rxCaptureFile, 'rxMat', 'totalOverruns', 'peakCh1', 'peakCh2', ...
            'staticCfoTrimHz', 'fcApplied', 'nCaptures', 'frameLen', 'rxSerialStr', 'capturedAt');
        fprintf('[OTA-RX] Saved %dx2x%d capture -> %s\n', frameLen, nCaptures, cfg.rxCaptureFile);
    else
        capData = load(rxCaptureMatPath);
        rxMat = capData.rxMat;
        totalOverruns = capData.totalOverruns;
        peakCh1 = capData.peakCh1;
        peakCh2 = capData.peakCh2;
        nCaptures = size(rxMat, 3);
    end

    headroomOk = (peakCh1 >= 0.15 && peakCh1 <= 0.85) && (peakCh2 >= 0.15 && peakCh2 <= 0.85);
    fprintf('[OTA-RX] Overruns=%d | ADC Peaks Ch1=%.4f Ch2=%.4f (Headroom [0.15,0.85]: %s)\n', ...
        totalOverruns, peakCh1, peakCh2, ternary_str(headroomOk, 'OK', 'OUT_OF_RANGE'));
    if totalOverruns ~= 0
        warning('ota_rx_capture_and_eval:Overruns', 'Nonzero RX overruns (%d) detected during capture.', totalOverruns);
    end
    if ~headroomOk
        warning('ota_rx_capture_and_eval:Headroom', ...
            'ADC peak (%.4f, %.4f) outside recommended headroom [0.15, 0.85]. Adjust rxGain.', peakCh1, peakCh2);
    end

    %% 1. Detect Candidate Frames Across Concatenated Contiguous RX Stream
    rxCh1 = reshape(rxMat(:, 1, :), [], 1);
    rxCh2 = reshape(rxMat(:, 2, :), [], 1);
    N_tot = numel(rxCh1);

    refMeta = gt(1).txMeta;
    candStarts = find_zc_frame_starts(rxCh1, rxCh2, refMeta, p, frameLen);
    nCand = numel(candStarts);
    syncFrameLen = (p.n_pilot_syms + p.n_data_syms + p.rrc_span) * p.sps;
    winPadPre  = 24;
    winPadPost = 40;

    nTxFrames = numel(gt);
    Np = p.n_pilot_syms;
    Nd = p.n_data_syms;
    nTot = Np + Nd;
    kb = log2(txOv.mod_order);
    nb = Nd * kb;
    Rs = p.fs / p.sps;

    % Precompute keyed-AN signature bank [Nd x nTxFrames] for frame index ID
    Z_bank = zeros(Nd, nTxFrames);
    for f = 1:nTxFrames
        zf = double(gt(f).txMeta.z_ani(:));
        Z_bank(:, f) = zf / (norm(zf) + 1e-12);
    end
    keyProbeMeta = refMeta;
    keyProbeMeta.z_ani = complex(zeros(size(refMeta.z_ani), 'like', refMeta.z_ani));

    %% 2. Load Native Trained Deep-SIC Checkpoint
    dataDir = fullfile(cfg.projRoot, 'results', 'data');
    if txOv.mod_order == 16
        ckptPath = fullfile(dataDir, 'deepsic_net_16qam.mat');
    else
        ckptPath = fullfile(dataDir, 'deepsic_net.mat');
    end
    ckpt = load(ckptPath, 'net');
    net = ckpt.net;

    %% 3. Synchronize, Identify Keyed Frame Index, and Run Classical + Feature Prep
    matchedIdx = zeros(1, nCand);
    syncValid  = false(1, nCand);
    rxAligned1 = cell(1, nCand);
    rxAligned2 = cell(1, nCand);

    X_u1 = zeros(1, nTot, 7, nCand, 'single');
    X_u2 = zeros(1, nTot, 7, nCand, 'single');
    P1_zf = zeros(nb, nCand); P2_zf = zeros(nb, nCand);
    P1_lm = zeros(nb, nCand); P2_lm = zeros(nb, nCand);
    P1_jm = zeros(nb, nCand); P2_jm = zeros(nb, nCand);
    B1_ref = zeros(nb, nCand); B2_ref = zeros(nb, nCand);

    nValid = 0;
    for k = 1:nCand
        i0 = max(1, candStarts(k) - winPadPre);
        i1 = min(N_tot, i0 + syncFrameLen + winPadPre + winPadPost);
        if (i1 - i0 + 1) < (syncFrameLen + 8)
            continue;
        end

        win1 = rxCh1(i0:i1);
        win2 = rxCh2(i0:i1);
        [r1_s, ss1] = sync_and_extract_frame(win1, refMeta, p);
        [r2_s, ss2] = sync_and_extract_frame(win2, refMeta, p);
        if ~(ss1.detected || ss2.detected) || numel(r1_s) < syncFrameLen || numel(r2_s) < syncFrameLen
            continue;
        end

        % Equalize payload blindly (without subtracting any z_ani yet) and identify frame via z_ani key
        eq1_lm = lmmse_equalize_frame(r1_s, keyProbeMeta, p, txOv.beta_ani);
        eq2_lm = lmmse_equalize_frame(r2_s, keyProbeMeta, p, txOv.beta_ani);
        eq1_dd = dd_cfo_track(eq1_lm, double(keyProbeMeta.pilots), txOv.beta_ani, txOv.alpha_noma, txOv.mod_order, Np, Rs);
        eq2_dd = dd_cfo_track(eq2_lm, double(keyProbeMeta.pilots), txOv.beta_ani, txOv.alpha_noma, txOv.mod_order, Np, Rs);

        e1 = eq1_dd(Np+1:end);
        e2 = eq2_dd(Np+1:end);
        scores = abs(Z_bank' * (e1 / (norm(e1) + 1e-12))).^2 + ...
                 abs(Z_bank' * (e2 / (norm(e2) + 1e-12))).^2;
        [~, fHat] = max(scores);

        nValid = nValid + 1;
        matchedIdx(nValid) = fHat;
        syncValid(nValid)  = true;
        rxAligned1{nValid} = r1_s;
        rxAligned2{nValid} = r2_s;
        B1_ref(:, nValid)  = B1_t(:, fHat);
        B2_ref(:, nValid)  = B2_t(:, fHat);

        frameMeta = gt(fHat).txMeta;
        rxSt = classical_sic_rx(r1_s, r2_s, frameMeta, p, txOv);
        P1_zf(:, nValid) = double(rxSt.p1_zf);
        P2_zf(:, nValid) = double(rxSt.p2_zf);
        P1_lm(:, nValid) = double(rxSt.p1_lmmse);
        P2_lm(:, nValid) = double(rxSt.p2_lmmse);
        P1_jm(:, nValid) = double(rxSt.p1_jml);
        P2_jm(:, nValid) = double(rxSt.p2_jml);

        X_u1(:, :, :, nValid) = prepare_deepsic_frame(r1_s, frameMeta, p, txOv);
        X_u2(:, :, :, nValid) = prepare_deepsic_frame(r2_s, frameMeta, p, txOv);
    end

    if nValid == 0
        error('ota_rx_capture_and_eval:NoFrames', ...
            'Zero valid frames synchronized across %d capture bursts (Peak=%.4f/%.4f).', ...
            nCaptures, peakCh1, peakCh2);
    end

    matchedIdx = matchedIdx(1:nValid);
    B1_ref = B1_ref(:, 1:nValid);
    B2_ref = B2_ref(:, 1:nValid);
    P1_zf  = P1_zf(:, 1:nValid);  P2_zf = P2_zf(:, 1:nValid);
    P1_lm  = P1_lm(:, 1:nValid);  P2_lm = P2_lm(:, 1:nValid);
    P1_jm  = P1_jm(:, 1:nValid);  P2_jm = P2_jm(:, 1:nValid);
    X_u1   = X_u1(:, :, :, 1:nValid);
    X_u2   = X_u2(:, :, :, 1:nValid);

    %% 4. Batched Deep-SIC Inference
    if canUseGPU()
        dlX1 = gpuArray(dlarray(X_u1, 'SSCB'));
        dlX2 = gpuArray(dlarray(X_u2, 'SSCB'));
    else
        dlX1 = dlarray(X_u1, 'SSCB');
        dlX2 = dlarray(X_u2, 'SSCB');
    end
    dlY1 = predict(net, dlX1);
    dlY2 = predict(net, dlX2);
    yP1  = gather(extractdata(dlY1(:, Np+1:end, 1:kb, :)));
    yP2  = gather(extractdata(dlY2(:, Np+1:end, kb+1:end, :)));
    P1_d = double(reshape(permute(yP1, [3 2 1 4]), nb, nValid));
    P2_d = double(reshape(permute(yP2, [3 2 1 4]), nb, nValid));

    %% 5. Compute Real-Air BER and Uncalibrated (s=1) Empirical GMI
    evalRes = struct();
    evalRes.nValidFrames    = nValid;
    evalRes.matchedFrameIds = matchedIdx;
    evalRes.totalOverruns   = totalOverruns;
    evalRes.peakCh1         = peakCh1;
    evalRes.peakCh2         = peakCh2;
    evalRes.headroomOk      = headroomOk;
    evalRes.staticCfoTrimHz = staticCfoTrimHz;

    evalRes.ber_u1_zf    = mean((P1_zf > 0.5) ~= (B1_ref > 0.5), 'all');
    evalRes.ber_u2_zf    = mean((P2_zf > 0.5) ~= (B2_ref > 0.5), 'all');
    evalRes.ber_u1_lmmse = mean((P1_lm > 0.5) ~= (B1_ref > 0.5), 'all');
    evalRes.ber_u2_lmmse = mean((P2_lm > 0.5) ~= (B2_ref > 0.5), 'all');
    evalRes.ber_u1_jml   = mean((P1_jm > 0.5) ~= (B1_ref > 0.5), 'all');
    evalRes.ber_u2_jml   = mean((P2_jm > 0.5) ~= (B2_ref > 0.5), 'all');
    evalRes.ber_u1_deep  = mean((P1_d  > 0.5) ~= (B1_ref > 0.5), 'all');
    evalRes.ber_u2_deep  = mean((P2_d  > 0.5) ~= (B2_ref > 0.5), 'all');

    evalRes.gmi_u1_zf    = compute_empirical_gmi(B1_ref, P1_zf, kb);
    evalRes.gmi_u2_zf    = compute_empirical_gmi(B2_ref, P2_zf, kb);
    evalRes.gmi_u1_lmmse = compute_empirical_gmi(B1_ref, P1_lm, kb);
    evalRes.gmi_u2_lmmse = compute_empirical_gmi(B2_ref, P2_lm, kb);
    evalRes.gmi_u1_jml   = compute_empirical_gmi(B1_ref, P1_jm, kb);
    evalRes.gmi_u2_jml   = compute_empirical_gmi(B2_ref, P2_jm, kb);
    evalRes.gmi_u1_deep  = compute_empirical_gmi(B1_ref, P1_d,  kb);
    evalRes.gmi_u2_deep  = compute_empirical_gmi(B2_ref, P2_d,  kb);

    fprintf('\n=== Over-The-Air Real-Air Evaluation (%d/%d frames synced, Mod=%d-QAM, beta=%.2f) ===\n', ...
        nValid, nCaptures, txOv.mod_order, txOv.beta_ani);
    fprintf('  %-26s | %-10s | %-10s | %-10s | %-10s\n', 'Receiver', 'U1 BER', 'U2 BER', 'U1 GMI', 'U2 GMI');
    fprintf('  %s\n', repmat('-', 1, 76));
    fprintf('  %-26s | %.5f    | %.5f    | %.4f     | %.4f\n', '1-Tap ZF + Hard-SIC', ...
        evalRes.ber_u1_zf, evalRes.ber_u2_zf, evalRes.gmi_u1_zf, evalRes.gmi_u2_zf);
    fprintf('  %-26s | %.5f    | %.5f    | %.4f     | %.4f\n', 'Multi-Tap LMMSE Hard-SIC', ...
        evalRes.ber_u1_lmmse, evalRes.ber_u2_lmmse, evalRes.gmi_u1_lmmse, evalRes.gmi_u2_lmmse);
    fprintf('  %-26s | %.5f    | %.5f    | %.4f     | %.4f\n', 'LMMSE + DD-CFO + Joint-ML', ...
        evalRes.ber_u1_jml, evalRes.ber_u2_jml, evalRes.gmi_u1_jml, evalRes.gmi_u2_jml);
    fprintf('  %-26s | %.5f    | %.5f    | %.4f     | %.4f\n', 'Native Deep-SIC', ...
        evalRes.ber_u1_deep, evalRes.ber_u2_deep, evalRes.gmi_u1_deep, evalRes.gmi_u2_deep);
end

function starts = find_zc_frame_starts(rx1, rx2, txMeta, params, frameLen)
    rrc    = double(txMeta.rrcFilt(:));
    pilots = double(txMeta.pilots(:));
    rc2    = conv(rrc, rrc);
    zc2    = upfirdn(pilots, rc2, params.sps, 1);
    trim   = params.rrc_span * params.sps;
    ref_lp = zc2(trim + 1 : end - trim);
    refE   = sum(abs(ref_lp).^2);
    L_ref  = numel(ref_lp);

    m1 = compute_zc_metric(double(rx1(:)), rrc, ref_lp, refE, L_ref);
    m2 = compute_zc_metric(double(rx2(:)), rrc, ref_lp, refE, L_ref);
    mComb = max(m1, m2);

    minSep = round(0.8 * frameLen);
    halfOffset = params.rrc_span * params.sps / 2;
    starts = [];
    mWork = mComb;
    while true
        [pkVal, pkIdx] = max(mWork);
        if pkVal <= 0.22
            break;
        end
        starts(end + 1) = max(1, pkIdx - halfOffset); %#ok<AGROW>
        i0 = max(1, pkIdx - minSep);
        i1 = min(numel(mWork), pkIdx + minSep);
        mWork(i0:i1) = 0;
    end
    starts = sort(starts);
end

function metric = compute_zc_metric(rxDbl, rrc, ref_lp, refE, L_ref)
    rx_lp  = conv(rxDbl, rrc, 'same');
    xc     = conv(rx_lp, flipud(conj(ref_lp)), 'valid');
    winPow = conv(abs(rx_lp).^2, ones(L_ref, 1), 'valid');
    metric = (abs(xc).^2) ./ (winPow * refE + 1e-12);
end

function serialOut = detect_b210_serial(preferredSerial)
    radios = findsdru;
    b210Idx = find(arrayfun(@(r) strcmp(r.Platform, 'B210') && strcmp(r.Status, 'Success'), radios));
    if isempty(b210Idx)
        error('ota_rx_capture_and_eval:NoUSRP', 'No active NI USRP B210 detected by findsdru.');
    end
    prefChar = char(string(preferredSerial));
    if ~isempty(prefChar)
        matchIdx = b210Idx(arrayfun(@(i) strcmp(radios(i).SerialNum, prefChar), b210Idx));
        if ~isempty(matchIdx)
            serialOut = string(radios(matchIdx(1)).SerialNum);
            return;
        end
    end
    serialOut = string(radios(b210Idx(1)).SerialNum);
end

function out = ternary_str(cond, a, b)
    if cond, out = a; else, out = b; end
end

function safe_release(obj)
    try
        if ~isempty(obj)
            release(obj);
        end
    catch
    end
end
