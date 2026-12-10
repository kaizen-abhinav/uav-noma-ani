function staticCfoTrimHz = ota_cw_trim_rx(cfgOverrides)
% OTA_CW_TRIM_RX Capture N = 65536 samples of the 50 kHz CW calibration tone
% on ChannelMapping = 1 (RX2, Gain = 25), measure the Hann-windowed FFT peak
% offset relative to 50 kHz, print staticCfoTrimHz, and save ota/ota_cfo_trim.mat.

    if nargin < 1, cfgOverrides = struct(); end
    cfg = ota_config(cfgOverrides);

    if isfield(cfg, 'rxSerial') && strlength(string(cfg.rxSerial)) > 0
        rxSerial = detect_b210_serial(cfg.rxSerial);
    else
        rxSerial = detect_b210_serial("");
    end

    N = cfg.cwNumSamples; % 65536
    spf = 4096;
    nBursts = round(N / spf);
    if nBursts * spf ~= N
        error('ota_cw_trim_rx:BadLength', 'cwNumSamples (%d) must be a multiple of %d.', N, spf);
    end

    rx = comm.SDRuReceiver( ...
        'Platform',              'B210', ...
        'SerialNum',             char(rxSerial), ...
        'ChannelMapping',        1, ...
        'ReceiveAntennaPort',    'RX2', ...
        'CenterFrequency',       cfg.fc, ...
        'LocalOscillatorOffset', 0, ...
        'MasterClockRate',       cfg.masterClockRate, ...
        'DecimationFactor',      cfg.interpDecimFactor, ...
        'Gain',                  cfg.rxGain(1), ...
        'OutputDataType',        'single', ...
        'SamplesPerFrame',       spf, ...
        'EnableBurstMode',       true, ...
        'NumFramesInBurst',      nBursts);
    cleanupGuard = onCleanup(@() safe_release(rx)); %#ok<NASGU>

    % Flush one initial burst so PLL and RX front-end stabilize before capture
    for w = 1:nBursts
        rx();
    end

    rxBuf = complex(zeros(N, 1, 'single'));
    overruns = 0;
    for b = 1:nBursts
        [chunk, len, ov] = rx();
        idx0 = (b - 1) * spf + 1;
        rxBuf(idx0 : idx0 + min(len, spf) - 1) = chunk(1:min(len, spf));
        overruns = overruns + double(ov);
    end

    % Hann-windowed FFT with DC removal and parabolic sub-bin refinement
    x = double(rxBuf(:));
    peakAmp = max(abs(x));
    x = x - mean(x);
    w = 0.5 * (1 - cos(2 * pi * (0:N-1).' / N));
    spec = fftshift(fft(x .* w, N));
    magSpec = abs(spec);
    fAxis = (-N/2 : N/2 - 1).' * (cfg.fs / N);

    searchMask = (abs(fAxis) > 1e3) & (abs(fAxis - cfg.cwToneHz) <= 100e3);
    maskedMag = magSpec;
    maskedMag(~searchMask) = 0;
    [peakVal, peakIdx] = max(maskedMag);

    df = cfg.fs / N;
    if peakIdx > 1 && peakIdx < N
        yM1 = log(max(magSpec(peakIdx - 1), 1e-12));
        y0  = log(max(magSpec(peakIdx),     1e-12));
        yP1 = log(max(magSpec(peakIdx + 1), 1e-12));
        denom = 2 * (yM1 - 2 * y0 + yP1);
        if abs(denom) > 1e-12
            deltaBin = max(min((yM1 - yP1) / denom, 0.5), -0.5);
        else
            deltaBin = 0;
        end
    else
        deltaBin = 0;
    end

    fPeakHz = fAxis(peakIdx) + deltaBin * df;
    staticCfoTrimHz = fPeakHz - cfg.cwToneHz;
    noiseFloorMag = median(magSpec(abs(fAxis) > 1e3));
    toneSnrDb = 20 * log10(max(peakVal, 1e-12) / max(noiseFloorMag, 1e-12));

    fprintf('[CW-RX] B210 Serial=%s | N=%d | Overruns=%d | PeakAmp=%.4f\n', ...
        char(rxSerial), N, overruns, peakAmp);
    fprintf('[CW-RX] Measured Tone Peak=%.2f Hz (SNR~%.1f dB above median) | staticCfoTrimHz = %+.2f Hz\n', ...
        fPeakHz, toneSnrDb, staticCfoTrimHz);
    if toneSnrDb < 25
        warning('ota_cw_trim_rx:LowToneSNR', ...
            'CW tone SNR (%.1f dB) is low; verify TX CW laptop is actively transmitting.', toneSnrDb);
    end

    fc = cfg.fc;
    fs = cfg.fs;
    toneHz = cfg.cwToneHz;
    rxSerialStr = char(rxSerial); %#ok<NASGU>
    capturedAt = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')); %#ok<NASGU>
    save(cfg.cfoTrimFile, 'staticCfoTrimHz', 'fPeakHz', 'toneHz', 'toneSnrDb', ...
        'fc', 'fs', 'N', 'rxSerialStr', 'peakAmp', 'overruns', 'capturedAt');
    fprintf('[CW-RX] Saved trim to %s\n', cfg.cfoTrimFile);
end

function serialOut = detect_b210_serial(preferredSerial)
    radios = findsdru;
    b210Idx = find(arrayfun(@(r) strcmp(r.Platform, 'B210') && strcmp(r.Status, 'Success'), radios));
    if isempty(b210Idx)
        error('ota_cw_trim_rx:NoUSRP', 'No active NI USRP B210 detected by findsdru.');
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

function safe_release(obj)
    try
        if ~isempty(obj)
            release(obj);
        end
    catch
    end
end
