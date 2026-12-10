function txStats = ota_tx_stream(maxBursts, cfgOverrides)
% OTA_TX_STREAM Generate 50 deterministic NOMA-ANI frames (rng(9001,'twister')),
% scale peaks within [-0.95, 0.95], append guardLen = 128 zeros, save
% ota/ota_tx_groundtruth.mat, and stream cyclically over comm.SDRuTransmitter
% (EnableBurstMode = false, NumFramesInBurst = 10) with an onCleanup release guard.

    if nargin < 1 || isempty(maxBursts), maxBursts = Inf; end
    if nargin < 2, cfgOverrides = struct(); end

    cfg = ota_config(cfgOverrides);
    p   = get_sim_params();
    p.mod_order = cfg.mod_order;
    txOv = cfg.txOv;

    nFrames  = cfg.nFrames;
    guardLen = cfg.guardLen;
    kb = log2(cfg.mod_order);
    nb = kb * p.n_data_syms;

    rng(9001, 'twister');
    B1_t = zeros(nb, nFrames);
    B2_t = zeros(nb, nFrames);
    gt = repmat(struct('txMeta', [], 'scaleFactor', single(1), 'peakBeforeScale', single(0)), nFrames, 1);

    txFrameCell = cell(nFrames, 1);
    maxPeakAfter = 0;
    for f = 1:nFrames
        b1 = randi([0 1], nb, 1);
        b2 = randi([0 1], nb, 1);
        B1_t(:, f) = b1;
        B2_t(:, f) = b2;

        [txWav, txMeta] = noma_ani_tx(b1, b2, p, txOv);
        pk = max(max(abs(real(txWav))), max(abs(imag(txWav))));
        scaleFactor = single(0.95 / max(double(pk), 1e-12));
        txScaled = single(txWav * scaleFactor);
        maxPeakAfter = max(maxPeakAfter, double(max(max(abs(real(txScaled))), max(abs(imag(txScaled))))));

        txPkt = [txScaled; complex(zeros(guardLen, 1, 'single'))];
        txFrameCell{f} = txPkt;

        gt(f).txMeta = txMeta;
        gt(f).scaleFactor = scaleFactor;
        gt(f).peakBeforeScale = single(pk);
    end

    frameLen = numel(txFrameCell{1});
    txFrameMat = complex(zeros(frameLen, nFrames, 'single'));
    for f = 1:nFrames
        txFrameMat(:, f) = txFrameCell{f};
    end

    save(cfg.gtFile, 'p', 'txOv', 'B1_t', 'B2_t', 'gt', 'guardLen', 'frameLen', 'cfg');
    fprintf('[OTA-TX] Saved %d deterministic frames (frameLen=%d, guard=%d, maxCompPeak=%.4f) -> %s\n', ...
        nFrames, frameLen, guardLen, maxPeakAfter, cfg.gtFile);

    txSerial = detect_b210_serial(cfg.txSerial);
    tx = comm.SDRuTransmitter( ...
        'Platform',              'B210', ...
        'SerialNum',             char(txSerial), ...
        'ChannelMapping',        1, ...
        'CenterFrequency',       cfg.fc, ...
        'LocalOscillatorOffset', 0, ...
        'MasterClockRate',       cfg.masterClockRate, ...
        'InterpolationFactor',   cfg.interpDecimFactor, ...
        'Gain',                  cfg.txGain, ...
        'EnableBurstMode',       false);
%         'NumFramesInBurst',      cfg.txNumFramesInBurst);
    cleanupGuard = onCleanup(@() safe_release(tx)); %#ok<NASGU>

    txFullCycle = txFrameMat(:);
    fprintf('[OTA-TX] Streaming on B210 Serial=%s | fc=%.3f GHz | Gain=%g dB | Cycle=%d samples (%d frames), Burst=%d cycles...\n', ...
        char(txSerial), cfg.fc / 1e9, cfg.txGain, numel(txFullCycle), nFrames, cfg.txNumFramesInBurst);
    if isinf(maxBursts)
        fprintf('[OTA-TX] Continuous TX active. Press Ctrl+C to stop cleanly...\n');
    else
        fprintf('[OTA-TX] Bounded self-test active (maxSteps=%d)...\n', maxBursts);
    end

    stepIdx = 0;
    warmupSteps = 2 * cfg.txNumFramesInBurst;
    totalUnderruns = 0;
    postWarmupUnderruns = 0;

    while stepIdx < maxBursts
        stepIdx = stepIdx + 1;
        und = double(tx(txFullCycle));
        totalUnderruns = totalUnderruns + und;
        if stepIdx > warmupSteps
            postWarmupUnderruns = postWarmupUnderruns + und;
        end
        if mod(stepIdx, 100) == 0 || stepIdx == maxBursts
            fprintf('[OTA-TX] Step %d | TotalUnderruns=%d | PostWarmupUnderruns=%d\n', ...
                stepIdx, totalUnderruns, postWarmupUnderruns);
        end
    end

    txStats = struct('stepsSent', stepIdx, 'totalUnderruns', totalUnderruns, ...
        'postWarmupUnderruns', postWarmupUnderruns, 'frameLen', frameLen, ...
        'maxCompPeak', maxPeakAfter, 'txSerial', char(txSerial));
end

function serialOut = detect_b210_serial(preferredSerial)
    radios = findsdru;
    b210Idx = find(arrayfun(@(r) strcmp(r.Platform, 'B210') && strcmp(r.Status, 'Success'), radios));
    if isempty(b210Idx)
        error('ota_tx_stream:NoUSRP', 'No active NI USRP B210 detected by findsdru.');
    end
    prefChar = char(string(preferredSerial));
    matchIdx = b210Idx(arrayfun(@(i) strcmp(radios(i).SerialNum, prefChar), b210Idx));
    if ~isempty(matchIdx)
        serialOut = string(radios(matchIdx(1)).SerialNum);
    else
        serialOut = string(radios(b210Idx(1)).SerialNum);
    end
end

function safe_release(obj)
    try
        if ~isempty(obj)
            release(obj);
        end
    catch
    end
end
