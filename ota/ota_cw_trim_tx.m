function ota_cw_trim_tx(maxSteps, cfgOverrides)
% OTA_CW_TRIM_TX Auto-detect connected USRP B210 via findsdru and transmit a
% continuous 50 kHz CW calibration tone on ChannelMapping = 1 (RF 0: TX/RX)
% until interrupted (Ctrl+C), with an onCleanup release guard.

    if nargin < 1 || isempty(maxSteps), maxSteps = Inf; end
    if nargin < 2, cfgOverrides = struct(); end

    cfg = ota_config(cfgOverrides);
    txSerial = detect_b210_serial(cfg.txSerial);

    tx = comm.SDRuTransmitter( ...
        'Platform',              'B210', ...
        'SerialNum',             char(txSerial), ...
        'ChannelMapping',        1, ...
        'CenterFrequency',       cfg.fc, ...
        'LocalOscillatorOffset', 0, ...
        'MasterClockRate',       cfg.masterClockRate, ...
        'InterpolationFactor',   cfg.interpDecimFactor, ...
        'Gain',                  cfg.cwTxGain);
    cleanupGuard = onCleanup(@() safe_release(tx)); %#ok<NASGU>

    spf = 4096;
    dPhi = 2 * pi * cfg.cwToneHz / cfg.fs;
    nIdx = (0:spf-1).';
    amp = 0.5;
    phi0 = 0;
    stepIdx = 0;

    fprintf('[CW-TX] B210 Serial=%s | fc=%.3f GHz | fs=%.2f MHz | Tone=+%.1f kHz | Gain=%g dB\n', ...
        char(txSerial), cfg.fc / 1e9, cfg.fs / 1e6, cfg.cwToneHz / 1e3, cfg.cwTxGain);
    if isinf(maxSteps)
        fprintf('[CW-TX] Transmitting 50 kHz CW tone continuously. Press Ctrl+C to stop cleanly...\n');
    else
        fprintf('[CW-TX] Transmitting %d bounded CW frames (%d samples each)...\n', maxSteps, spf);
    end

    while stepIdx < maxSteps
        toneVec = complex(single(amp * exp(1j * (phi0 + dPhi * nIdx))));
        tx(toneVec);
        phi0 = mod(phi0 + dPhi * spf, 2 * pi);
        stepIdx = stepIdx + 1;
    end
end

function serialOut = detect_b210_serial(preferredSerial)
    radios = findsdru;
    b210Idx = find(arrayfun(@(r) strcmp(r.Platform, 'B210') && strcmp(r.Status, 'Success'), radios));
    if isempty(b210Idx)
        error('ota_cw_trim_tx:NoUSRP', 'No active NI USRP B210 detected by findsdru.');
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
