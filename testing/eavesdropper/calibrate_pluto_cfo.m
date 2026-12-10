function plutoCfoTrimHz = calibrate_pluto_cfo(cfgOverrides)
% CALIBRATE_PLUTO_CFO Standalone ADALM-PLUTO CW-tone crystal CFO trim estimator
% for Laptop C (mirroring ota/ota_cw_trim_rx.m). Captures N = 65536 samples of
% the 50 kHz CW calibration tone transmitted by Laptop A's ota_cw_trim_tx,
% measures peak offset up to +/-100 kHz via Hann-windowed FFT + parabolic
% refinement, prints tone SNR and offset, and saves ota_pluto_cfo_trim.mat.

    if nargin < 1, cfgOverrides = struct(); end
    eveDir      = fileparts(mfilename('fullpath'));
    testingRoot = fileparts(eveDir);
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, fullfile(repoRoot, 'config'), genpath(fullfile(repoRoot, 'src')), ...
        fullfile(repoRoot, 'ota'), genpath(testingRoot));

    if isempty(which('comm.SDRRxPluto')) && exist('comm.SDRRxPluto', 'class') == 0
        error('calibrate_pluto_cfo:MissingPlutoSupport', ...
            'Communications Toolbox Support Package for Analog Devices ADALM-Pluto Radio is required.');
    end

    cfg  = ota_config(cfgOverrides);
    lp   = jsondecode(fileread(fullfile(eveDir, 'live_params.json')));
    plutoId = char(string(get_f_cal(lp, 'pluto_id', 'usb:0')));
    rxGain  = min(max(double(get_f_cal(cfgOverrides, 'rxGain', 30)), 0), 73);

    N = cfg.cwNumSamples; % 65536
    spf = 4096;
    nBursts = round(N / spf);

    rx = comm.SDRRxPluto( ...
        'RadioID',            plutoId, ...
        'CenterFrequency',    cfg.fc, ...
        'BasebandSampleRate', cfg.fs, ...
        'GainSource',         'Manual', ...
        'Gain',               rxGain, ...
        'SamplesPerFrame',    spf, ...
        'OutputDataType',     'single');
    cleanupGuard = onCleanup(@() safe_pluto_release(rx)); %#ok<NASGU>

    % Flush initial frames so PLL/AGC stabilizes
    for w = 1:nBursts
        rx();
    end

    rxBuf = complex(zeros(N, 1, 'single'));
    overruns = 0;
    for b = 1:nBursts
        [chunk, datavalid, ov] = rx();
        if datavalid
            idx0 = (b - 1) * spf + 1;
            nTake = min(numel(chunk), spf);
            rxBuf(idx0 : idx0 + nTake - 1) = chunk(1:nTake);
        end
        overruns = overruns + double(ov);
    end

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
    plutoCfoTrimHz = fPeakHz - cfg.cwToneHz;
    noiseFloorMag = median(magSpec(abs(fAxis) > 1e3));
    toneSnrDb = 20 * log10(max(peakVal, 1e-12) / max(noiseFloorMag, 1e-12));

    fprintf('[PLUTO-CAL] RadioID=%s | N=%d | Overruns=%d | PeakAmp=%.4f\n', ...
        plutoId, N, overruns, peakAmp);
    fprintf('[PLUTO-CAL] Measured Tone Peak=%.2f Hz (SNR~%.1f dB) | plutoCfoTrimHz = %+.2f Hz\n', ...
        fPeakHz, toneSnrDb, plutoCfoTrimHz);
    if toneSnrDb < 25
        warning('calibrate_pluto_cfo:LowToneSNR', ...
            'CW tone SNR (%.1f dB) is low; verify Laptop A ota_cw_trim_tx is running.', toneSnrDb);
    end

    outPath = fullfile(eveDir, 'ota_pluto_cfo_trim.mat');
    fc = cfg.fc; fs = cfg.fs; toneHz = cfg.cwToneHz; %#ok<NASGU>
    capturedAt = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')); %#ok<NASGU>
    save(outPath, 'plutoCfoTrimHz', 'fPeakHz', 'toneHz', 'toneSnrDb', ...
        'fc', 'fs', 'N', 'plutoId', 'peakAmp', 'overruns', 'capturedAt');
    fprintf('[PLUTO-CAL] Saved trim -> %s\n', outPath);
end

function val = get_f_cal(s, fn, defVal)
    if isstruct(s) && isfield(s, fn) && ~isempty(s.(fn))
        val = s.(fn);
    else
        val = defVal;
    end
end

function safe_pluto_release(obj)
    if isempty(obj) || (isa(obj, 'handle') && ~isvalid(obj)), return; end
    try, release(obj); catch ME, warning('calibrate_pluto_cfo:Rel', '%s', ME.message); end
    if ~isa(obj, 'handle') || isvalid(obj)
        try, delete(obj); catch ME, warning('calibrate_pluto_cfo:Del', '%s', ME.message); end
    end
end
