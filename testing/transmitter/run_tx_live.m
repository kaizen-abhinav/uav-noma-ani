function txSummary = run_tx_live(maxCycles, showGui)
% RUN_TX_LIVE Indefinite Laptop A NOMA-ANI transmitter runner (NI USRP-2901
% Serial 3273224, EnableBurstMode=false, or "sim" backend) with live UDP
% cmd_id/ACK control, 0.5 s live_params.json hot-reloading, optional
% TX-emulated Jakes Doppler fading (HIL mobility), fixed-size history ring
% buffer, ~5 Hz display, CSV/JSONL logging, and onCleanup protection.

    if nargin < 1 || isempty(maxCycles), maxCycles = Inf; end
    if nargin < 2 || isempty(showGui), showGui = true; end

    txDir       = fileparts(mfilename('fullpath'));
    testingRoot = fileparts(txDir);
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, fullfile(repoRoot, 'config'), genpath(fullfile(repoRoot, 'src')), ...
        fullfile(repoRoot, 'ota'), genpath(testingRoot));

    jsonPath = fullfile(txDir, 'live_params.json');
    watcher  = watch_live_params(jsonPath, 0.5);
    lp       = watcher.get();

    logger = cli_telemetry('tx_live', fullfile(testingRoot, 'logs'), 10);
    logCleanup = onCleanup(@() logger.close()); %#ok<NASGU>

    bus = udp_testbed_bus(lp.udp_ctrl_port);
    busCleanup = onCleanup(@() bus.close()); %#ok<NASGU>

    rxAckHost = get_host_field(lp, 'rx_host', '127.0.0.1');
    ackPort   = get_field_tx(lp, 'ack_udp_port', 51005);

    txBundle = build_tx_cycle(lp.beta_ani, lp.alpha_noma, lp.mod_order, struct(), 0, 0);
    baseTxCycle = txBundle.txBaseCycle;
    dev = sdr_backend('tx_usrp', lp.backend, txBundle.cfg, struct( ...
        'serial', lp.txSerial, 'txGain', lp.txGain, 'mod_order', lp.mod_order, ...
        'cfo_inject_hz', lp.cfo_inject_hz, 'paused', lp.paused));
    devCleanup = onCleanup(@() dev.release()); %#ok<NASGU>

    H = double(get_field_tx(lp, 'historyCycles', 500));
    ring = struct('H', H, 'count', 0, 'ptr', 0, 'cycleNum', NaN(1,H), ...
        'peakAmp', NaN(1,H), 'underruns', NaN(1,H), 'txGain', NaN(1,H));

    stopRequested = false;
    gui = setup_tx_gui(showGui, @() request_stop(), lp);
    figCleanup = onCleanup(@() close_gui_safely(gui)); %#ok<NASGU>

    nfft = 2048;
    hannWin = 0.5 * (1 - cos(2 * pi * (0:nfft-1).' / nfft));
    fsMHz = txBundle.cfg.fs / 1e6;
    fAxisMHz = (-nfft/2 : nfft/2 - 1) * (fsMHz / nfft);
    tAxisMs  = (0 : numel(txBundle.txFullCycle) - 1) / (txBundle.cfg.fs / 1e3);

    cfoPhase = 0;
    cycleLen = numel(txBundle.txFullCycle);
    cycDurSec = cycleLen / txBundle.cfg.fs;
    tDopOffset = 0;
    cycleIdx = 0;
    totalUnderruns = 0;
    postWarmupUnderruns = 0;
    renderTimer = tic;

    fprintf('\n[TX-LIVE] Backend=%s | Serial=%s | fc=%.3f GHz | Cycle=%d samples (%.2f ms)\n', ...
        lp.backend, char(string(lp.txSerial)), txBundle.cfg.fc / 1e9, cycleLen, 1e3*cycDurSec);
    fprintf('[TX-LIVE] LAN: Ctrl listen port=%d | Sending ACKs -> %s:%d (tx_host=%s)\n', ...
        bus.port, rxAckHost, ackPort, get_host_field(lp, 'tx_host', '127.0.0.1'));
    fprintf('  Cycle |  Gain |  beta | Mod |  CFO(Hz) | v(m/s) | Paused | Underruns | PeakAmp\n');

    while cycleIdx < maxCycles && ~stopRequested
        cycleIdx = cycleIdx + 1;
        prevMod   = lp.mod_order;
        prevBeta  = lp.beta_ani;
        prevAlpha = lp.alpha_noma(:)';
        prevGain  = lp.txGain;
        prevSpd   = lp.uav_speed_mps;

        % 1. Poll live_params.json (~0.5 s cadence) & non-blocking UDP control queue
        [lpJson, jsonChanged] = watcher.poll();
        if jsonChanged
            lp = merge_ctrl_params(lp, lpJson);
        end
        msgs = bus.poll();
        for m = 1:numel(msgs)
            msg = msgs{m};
            if isstruct(msg) && isfield(msg, 'cmd')
                switch lower(char(string(msg.cmd)))
                    case 'stop'
                        stopRequested = true;
                        send_tx_ack(bus, msg, lp, rxAckHost, ackPort);
                    case 'set_params'
                        lp = merge_ctrl_params(lp, msg);
                        send_tx_ack(bus, msg, lp, rxAckHost, ackPort);
                end
            end
        end
        if stopRequested, break; end

        % 2. Rebuild deterministic base cycle ONLY when mod/beta/alpha changed; apply lightweight HIL Doppler (< 5 ms)
        alphaCurr = double(lp.alpha_noma(:)');
        wfChanged = (lp.mod_order ~= prevMod) || (abs(lp.beta_ani - prevBeta) > 1e-9) || ...
            (numel(alphaCurr) ~= numel(prevAlpha)) || any(abs(alphaCurr - prevAlpha) > 1e-9);
        if wfChanged
            txBundle    = build_tx_cycle(lp.beta_ani, alphaCurr, lp.mod_order, struct(), 0, 0);
            baseTxCycle = txBundle.txBaseCycle;
        end
        if abs(lp.uav_speed_mps - prevSpd) > 1e-6 && lp.uav_speed_mps <= 1e-6
            tDopOffset = 0;
        end
        if abs(lp.txGain - prevGain) > 1e-6
            dev.setGain(lp.txGain);
        end

        % 3. Apply pause state, lightweight HIL Doppler, and optional CFO offset seamlessly
        if logical(lp.paused)
            txSig = complex(zeros(cycleLen, 1, 'single'));
        else
            if lp.uav_speed_mps > 1e-6
                txSig = apply_hil_doppler(baseTxCycle, lp.uav_speed_mps, txBundle.cfg.fs, txBundle.cfg.fc, tDopOffset);
                tDopOffset = tDopOffset + cycDurSec;
            else
                txSig = baseTxCycle;
            end
            if abs(lp.cfo_inject_hz) > 1e-6
                tCyc = (0:cycleLen-1).' / txBundle.cfg.fs;
                ph = cfoPhase + 2 * pi * lp.cfo_inject_hz * tCyc;
                txSig = single(double(txSig) .* exp(1j * ph));
                cfoPhase = mod(cfoPhase + 2 * pi * lp.cfo_inject_hz * cycDurSec, 2 * pi);
            end
        end

        und = dev.step(txSig);
        totalUnderruns = totalUnderruns + und;
        if cycleIdx > 5
            postWarmupUnderruns = postWarmupUnderruns + und;
        end

        pkAmp = double(max(abs(txSig)));
        ptr = mod(cycleIdx - 1, H) + 1;
        ring.count = min(ring.count + 1, H);
        ring.ptr   = ptr;
        ring.cycleNum(ptr)  = cycleIdx;
        ring.peakAmp(ptr)   = pkAmp;
        ring.underruns(ptr) = totalUnderruns;
        ring.txGain(ptr)    = lp.txGain;

        rec = struct('cycle', cycleIdx, 'txGain', lp.txGain, 'beta_ani', lp.beta_ani, ...
            'mod_order', lp.mod_order, 'cfo_inject_hz', lp.cfo_inject_hz, ...
            'uav_speed_mps', lp.uav_speed_mps, 'paused', double(lp.paused), ...
            'underruns', totalUnderruns, 'peakAmp', pkAmp);
        cliStr = sprintf('  %5d | %5.1f | %5.2f | %3d | %8.1f | %6.1f | %6d | %9d | %.4f', ...
            cycleIdx, lp.txGain, lp.beta_ani, lp.mod_order, lp.cfo_inject_hz, ...
            lp.uav_speed_mps, double(lp.paused), totalUnderruns, pkAmp);
        logger.log(rec, cliStr);

        % 4. ~5 Hz decoupled UI rendering
        if showGui && isvalid(gui.fig) && (toc(renderTimer) >= 0.20 || cycleIdx == 1)
            renderTimer = tic;
            seg = double(txSig(1:nfft));
            psd = 20 * log10(max(abs(fftshift(fft(seg .* hannWin, nfft))) / nfft, 1e-6));
            set(gui.hPsd, 'XData', fAxisMHz, 'YData', psd);
            subIdx = 1:4:2000;
            set(gui.hEnv, 'XData', tAxisMs(subIdx), 'YData', abs(double(txSig(subIdx))));
            set(gui.hTxt, 'String', sprintf(['Alice TX (%s) | Cycle #%d\nfc=%.3f GHz | Gain=%.1f dB\n' ...
                'beta=%.2f | alpha=[%.2f %.2f]\nMod=%d-QAM | CFO=%+.1f Hz\nHIL v=%.1f m/s\nPaused=%d | Underruns=%d'], ...
                upper(lp.backend), cycleIdx, txBundle.cfg.fc/1e9, lp.txGain, ...
                lp.beta_ani, alphaCurr(1), alphaCurr(2), lp.mod_order, lp.cfo_inject_hz, ...
                lp.uav_speed_mps, double(lp.paused), totalUnderruns));
            drawnow limitrate;
        elseif showGui && ~isvalid(gui.fig)
            break;
        end
    end

    txSummary = struct('cyclesSent', cycleIdx, 'totalUnderruns', totalUnderruns, ...
        'postWarmupUnderruns', postWarmupUnderruns, 'csvLog', logger.csvPath, ...
        'ring', ring, 'finalParams', lp);

    dev.release();
    bus.close();
    logger.close();
    close_gui_safely(gui);
    if showGui, drawnow; end

    function request_stop()
        stopRequested = true;
    end
end

function send_tx_ack(bus, msg, lp, defHost, defPort)
    if isfield(msg, 'cmd_id')
        rHost = get_field_tx(msg, 'reply_host', defHost);
        rPort = get_field_tx(msg, 'reply_port', defPort);
        ackPkt = struct('ack', true, 'role', 'tx', 'cmd_id', msg.cmd_id, ...
            'txGain', lp.txGain, 'beta_ani', lp.beta_ani, 'mod_order', lp.mod_order, ...
            'uav_speed_mps', lp.uav_speed_mps, 'cfo_inject_hz', lp.cfo_inject_hz);
        bus.send(ackPkt, rHost, rPort);
    end
end

function lp = merge_ctrl_params(lp, upd)
    flds = {'txGain', 'beta_ani', 'alpha_noma', 'mod_order', 'cfo_inject_hz', 'uav_speed_mps', 'paused'};
    for k = 1:numel(flds)
        fn = flds{k};
        if isfield(upd, fn) && ~isempty(upd.(fn))
            lp.(fn) = upd.(fn);
        end
    end
end

function v = get_field_tx(s, fn, defVal)
    if isstruct(s) && isfield(s, fn) && ~isempty(s.(fn))
        v = s.(fn);
    else
        v = defVal;
    end
end

function h = get_host_field(lp, key, defHost)
    h = defHost;
    if isfield(lp, 'hw_hosts') && isstruct(lp.hw_hosts) && isfield(lp.hw_hosts, key)
        h = char(string(lp.hw_hosts.(key)));
    end
end

function gui = setup_tx_gui(showGui, onStopCb, lp)
    gui = struct('fig', [], 'hPsd', [], 'hEnv', [], 'hTxt', []);
    if ~showGui, return; end

    gui.fig = figure('Name', sprintf('Laptop A — Alice TX Live (%s)', upper(lp.backend)), ...
        'Theme', 'light', 'Color', 'w', 'Position', [80, 140, 900, 420], 'NumberTitle', 'off', ...
        'CloseRequestFcn', @(~,~) on_close());
    tl = tiledlayout(gui.fig, 1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

    ax1 = nexttile(tl, 1);
    gui.hPsd = plot(ax1, 0, 0, 'Color', [0 0.447 0.741], 'LineWidth', 1.2);
    grid(ax1, 'on'); xlabel(ax1, 'Baseband Freq (MHz)'); ylabel(ax1, 'Magnitude (dB)');
    title(ax1, 'TX Baseband Spectrum'); ylim(ax1, [-95 5]); xlim(ax1, [-1 1]);

    ax2 = nexttile(tl, 2);
    gui.hEnv = plot(ax2, 0, 0, 'Color', [0.85 0.325 0.098], 'LineWidth', 1.0); hold(ax2, 'on');
    yline(ax2, 0.95, 'r--', 'LineWidth', 1.0);
    grid(ax2, 'on'); xlabel(ax2, 'Time (ms)'); ylabel(ax2, '|x(t)|');
    title(ax2, 'TX Envelope & +/-0.95 Peak Guard'); ylim(ax2, [0 1.05]);

    ax3 = nexttile(tl, 3);
    axis(ax3, 'off');
    gui.hTxt = text(ax3, 0.05, 0.80, 'Initializing TX...', 'FontName', 'FixedWidth', ...
        'FontSize', 10, 'VerticalAlignment', 'top');
    uicontrol(gui.fig, 'Style', 'pushbutton', 'String', 'STOP TX', ...
        'Units', 'normalized', 'Position', [0.76, 0.08, 0.18, 0.12], ...
        'BackgroundColor', [0.85 0.25 0.25], 'ForegroundColor', 'w', 'FontWeight', 'bold', ...
        'Callback', @(~,~) onStopCb());

    function on_close()
        onStopCb();
        delete(gui.fig);
    end
end

function close_gui_safely(gui)
    if ~isempty(gui.fig) && isvalid(gui.fig)
        try
            delete(gui.fig);
        catch
        end
    end
end
