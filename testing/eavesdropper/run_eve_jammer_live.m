function eveSummary = run_eve_jammer_live(maxCycles, showGui, simControl)
% RUN_EVE_JAMMER_LIVE Dual-mode Laptop C ADALM-PLUTO runner ("hw" or "sim"):
%   - mode="eve"    : Blind passive eavesdropper (NO z_ani key, beta_ani=0 noise
%                     calibration) on single-channel fast path, streaming live
%                     GMI/BER telemetry to Bob.
%   - mode="jammer" : Active jammer generating equal-RMS (0.35) "barrage",
%                     "chirp", or "cw_pilot" waveforms with true hardware RF
%                     gain stepping (plutoTxGain = jammer_ref_gain_db + jsr_db).
% Performs explicit onCleanup teardown + 0.5 s libiio USB settle on mode switch.

    if nargin < 1 || isempty(maxCycles), maxCycles = Inf; end
    if nargin < 2 || isempty(showGui), showGui = true; end
    if nargin < 3, simControl = struct(); end

    eveDir      = fileparts(mfilename('fullpath'));
    testingRoot = fileparts(eveDir);
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, fullfile(repoRoot, 'config'), genpath(fullfile(repoRoot, 'src')), ...
        fullfile(repoRoot, 'ota'), genpath(testingRoot));

    jsonPath = fullfile(eveDir, 'live_params.json');
    watcher  = watch_live_params(jsonPath, 0.5);
    lp       = watcher.get();

    dataDir = fullfile(repoRoot, 'results', 'data');
    qpskCkpt  = load(fullfile(dataDir, 'deepsic_net.mat'), 'net');
    qam16Ckpt = load(fullfile(dataDir, 'deepsic_net_16qam.mat'), 'net');
    nets = struct('qpsk', qpskCkpt.net, 'qam16', qam16Ckpt.net);

    txBundle = build_tx_cycle(lp.beta_ani, lp.alpha_noma, lp.mod_order);
    cycleLen = numel(txBundle.txFullCycle);

    logger = cli_telemetry('eve_jammer_live', fullfile(testingRoot, 'logs'), 5);
    logCleanup = onCleanup(@() logger.close()); %#ok<NASGU>

    ctrlBus = udp_testbed_bus(lp.udp_ctrl_port);
    busCleanup = onCleanup(@() ctrlBus.close()); %#ok<NASGU>

    rxTargetHost = get_host_field(lp, 'rx_host', lp.rx_udp_host);
    ackPort      = get_field_ev(lp, 'ack_udp_port', 51005);

    dev = open_pluto_role(lp, txBundle.cfg, cycleLen);
    devCleanup = onCleanup(@() safe_dev_release(dev)); %#ok<NASGU>

    stopRequested = false;
    gui = setup_eve_gui(showGui, @() request_stop(), lp);
    figCleanup = onCleanup(@() close_gui_safely(gui)); %#ok<NASGU>

    H = double(lp.historyCycles);
    gmiHist = NaN(1, H);
    berHist = NaN(1, H);
    cycHist = NaN(1, H);

    cycleIdx = 0;
    lastCmdId = 0;
    renderTimer = tic;
    telPkt = struct('cycle', 0, 'cmd_id', 0, 'mode', char(string(lp.mode)), ...
        'jammer_type', char(string(lp.jammer_type)), 'jsr_db', NaN, ...
        'pluto_tx_gain_db', NaN, 'gmi_eve_u1', NaN, 'gmi_eve_u2', NaN, ...
        'gmi_eve_sum', NaN, 'ber_eve_u1', NaN, 'ber_eve_u2', NaN);

    fprintf('\n[NODE-C] Backend=%s | Mode=%s | Gain=%g dB | RefJamGain=%.1f dB | JSR=%+.1f dB\n', ...
        lp.backend, upper(lp.mode), lp.gain, get_field_ev(lp, 'jammer_ref_gain_db', -15), lp.jsr_db);
    fprintf('[NODE-C] LAN: Ctrl listen port=%d | Telemetry -> %s:%d | ACKs -> %s:%d | maxFrames=%d\n', ...
        ctrlBus.port, rxTargetHost, lp.rx_udp_port, rxTargetHost, ackPort, get_field_ev(lp, 'max_frames_per_cycle', 10));

    while cycleIdx < maxCycles && ~stopRequested
        cycleIdx = cycleIdx + 1;
        prevMode   = lower(char(string(lp.mode)));
        prevGain   = lp.gain;
        prevJsr    = lp.jsr_db;
        prevRefG   = get_field_ev(lp, 'jammer_ref_gain_db', -15);
        prevMod    = lp.mod_order;
        prevBeta   = lp.beta_ani;
        prevAlpha  = lp.alpha_noma(:)';

        % 1. Poll live_params.json (~0.5 s cadence) & non-blocking UDP control queue
        [lpNew, changed] = watcher.poll();
        if changed
            lp = merge_eve_params(lp, lpNew);
        end
        msgs = ctrlBus.poll();
        for m = 1:numel(msgs)
            msg = msgs{m};
            if isstruct(msg) && isfield(msg, 'cmd')
                switch lower(char(string(msg.cmd)))
                    case 'stop'
                        stopRequested = true;
                        send_eve_ack(ctrlBus, msg, lp, rxTargetHost, ackPort);
                    case 'set_params'
                        lp = merge_eve_params(lp, msg);
                        if isfield(msg, 'cmd_id') && ~isempty(msg.cmd_id)
                            lastCmdId = double(msg.cmd_id);
                        end
                        send_eve_ack(ctrlBus, msg, lp, rxTargetHost, ackPort);
                end
            end
        end
        if isstruct(simControl) && isfield(simControl, 'overrideParams') && isstruct(simControl.overrideParams)
            lp = merge_eve_params(lp, simControl.overrideParams);
        end
        if stopRequested, break; end

        currMode = lower(char(string(lp.mode)));
        currRefG = get_field_ev(lp, 'jammer_ref_gain_db', -15);
        if ~strcmp(currMode, prevMode)
            % Explicit USB teardown sequence preventing libiio usb:0 lock
            clear devCleanup;
            safe_dev_release(dev);
            clear dev;
            pause(0.5);
            dev = open_pluto_role(lp, txBundle.cfg, cycleLen);
            devCleanup = onCleanup(@() safe_dev_release(dev)); %#ok<NASGU>
        elseif strcmp(currMode, 'jammer') && (abs(lp.jsr_db - prevJsr) > 1e-6 || abs(currRefG - prevRefG) > 1e-6)
            dev.setGain(compute_pluto_tx_gain(currRefG, lp.jsr_db));
        elseif strcmp(currMode, 'eve') && abs(lp.gain - prevGain) > 1e-6
            dev.setGain(lp.gain);
        end

        alphaCurr = double(lp.alpha_noma(:)');
        if lp.mod_order ~= prevMod || abs(lp.beta_ani - prevBeta) > 1e-9 || ...
                numel(alphaCurr) ~= numel(prevAlpha) || any(abs(alphaCurr - prevAlpha) > 1e-9)
            txBundle = build_tx_cycle(lp.beta_ani, alphaCurr, lp.mod_order);
        end

        % 2. Execute passive Eve decode OR active Jammer transmission
        simOpts = struct('eve_gain', lp.gain, 'mod_order', lp.mod_order, ...
            'jam_active', strcmp(currMode, 'jammer'), 'jammer_type', lp.jammer_type, 'jsr_db', lp.jsr_db);
        if isstruct(simControl) && isfield(simControl, 'airOpts') && isstruct(simControl.airOpts)
            fns = fieldnames(simControl.airOpts);
            for k = 1:numel(fns)
                simOpts.(fns{k}) = simControl.airOpts.(fns{k});
            end
        end

        if strcmp(currMode, 'eve')
            rxEve = dev.step(txBundle.txFullCycle, simOpts);
            cycOut = process_rx_cycle(rxEve, [], txBundle, nets, struct( ...
                'zc_thresh', 0.15, 'blind_eve', true, ...
                'max_frames_per_cycle', get_field_ev(lp, 'max_frames_per_cycle', 10)));
            em = cycOut.metrics;

            gmi_e1 = max([em.gmi_u1_zf, em.gmi_u1_lmmse, em.gmi_u1_jml, em.gmi_u1_deep]);
            gmi_e2 = max([em.gmi_u2_zf, em.gmi_u2_lmmse, em.gmi_u2_jml, em.gmi_u2_deep]);
            ber_e1 = min([em.ber_u1_zf, em.ber_u1_lmmse, em.ber_u1_jml, em.ber_u1_deep]);
            ber_e2 = min([em.ber_u2_zf, em.ber_u2_lmmse, em.ber_u2_jml, em.ber_u2_deep]);

            telPkt = struct('cycle', cycleIdx, 'cmd_id', lastCmdId, 'mode', 'eve', ...
                'jammer_type', 'none', 'jsr_db', NaN, ...
                'gmi_eve_u1', gmi_e1, 'gmi_eve_u2', gmi_e2, 'gmi_eve_sum', gmi_e1 + gmi_e2, ...
                'ber_eve_u1', ber_e1, 'ber_eve_u2', ber_e2, ...
                'gmi_u1_zf', em.gmi_u1_zf, 'gmi_u2_zf', em.gmi_u2_zf, ...
                'gmi_u1_lmmse', em.gmi_u1_lmmse, 'gmi_u2_lmmse', em.gmi_u2_lmmse, ...
                'gmi_u1_jml', em.gmi_u1_jml, 'gmi_u2_jml', em.gmi_u2_jml, ...
                'gmi_u1_deep', em.gmi_u1_deep, 'gmi_u2_deep', em.gmi_u2_deep);
            cliStr = sprintf('  [EVE] Cyc %4d | Blind SumGMI=%.3f (U1=%.3f U2=%.3f) | BestBER U1=%.4f U2=%.4f', ...
                cycleIdx, telPkt.gmi_eve_sum, gmi_e1, gmi_e2, ber_e1, ber_e2);
        else
            jamVec = synthesize_jam_waveform(cycleLen, txBundle.cfg.fs, lp.jammer_type, 0.35, 0.95);
            plutoTxGain = compute_pluto_tx_gain(currRefG, lp.jsr_db);
            dev.step(jamVec);
            telPkt = struct('cycle', cycleIdx, 'cmd_id', lastCmdId, 'mode', 'jammer', ...
                'jammer_type', char(string(lp.jammer_type)), ...
                'jsr_db', double(lp.jsr_db), 'pluto_tx_gain_db', plutoTxGain, ...
                'gmi_eve_u1', NaN, 'gmi_eve_u2', NaN, 'gmi_eve_sum', NaN, ...
                'ber_eve_u1', NaN, 'ber_eve_u2', NaN);
            cliStr = sprintf('  [JAM] Cyc %4d | Type=%-8s | PlutoTXGain=%.1f dB | JSR=%+.1f dB Active', ...
                cycleIdx, char(string(lp.jammer_type)), plutoTxGain, lp.jsr_db);
        end

        ctrlBus.send(telPkt, rxTargetHost, lp.rx_udp_port);
        logger.log(telPkt, cliStr);

        ptr = mod(cycleIdx - 1, H) + 1;
        cycHist(ptr) = cycleIdx;
        gmiHist(ptr) = telPkt.gmi_eve_sum;
        berHist(ptr) = telPkt.ber_eve_u2;

        if showGui && isvalid(gui.fig) && (toc(renderTimer) >= 0.20 || cycleIdx == 1)
            renderTimer = tic;
            validIdx = find(~isnan(cycHist));
            [~, sIdx] = sort(cycHist(validIdx));
            ord = validIdx(sIdx);
            set(gui.hGmi, 'XData', cycHist(ord), 'YData', gmiHist(ord));
            set(gui.hBer, 'XData', cycHist(ord), 'YData', max(berHist(ord), 1e-4));
            set(gui.hTxt, 'String', sprintf('Node C (%s/%s)\nCyc=%d | RX Gain=%.1f dB\nPluto TX=%.1f dB\nEve SumGMI=%.3f\nJam=%s (%.1f dB)', ...
                upper(lp.backend), upper(currMode), cycleIdx, lp.gain, ...
                compute_pluto_tx_gain(currRefG, lp.jsr_db), telPkt.gmi_eve_sum, ...
                char(string(lp.jammer_type)), lp.jsr_db));
            drawnow limitrate;
        elseif showGui && ~isvalid(gui.fig)
            break;
        end
    end

    eveSummary = struct('cyclesRun', cycleIdx, 'lastTelemetry', telPkt, 'csvLog', logger.csvPath);

    clear devCleanup;
    safe_dev_release(dev);
    ctrlBus.close();
    logger.close();
    close_gui_safely(gui);
    if showGui, drawnow; end

    function request_stop()
        stopRequested = true;
    end
end

function dev = open_pluto_role(lp, cfg, cycleLen)
    currMode = lower(char(string(lp.mode)));
    role = ifelse_str(strcmp(currMode, 'jammer'), 'tx_pluto', 'rx_pluto');
    refGainDb = get_field_ev(lp, 'jammer_ref_gain_db', -15);
    plutoTxGain = compute_pluto_tx_gain(refGainDb, lp.jsr_db);
    dev = sdr_backend(role, lp.backend, cfg, struct( ...
        'gain', lp.gain, 'pluto_tx_gain_db', plutoTxGain, ...
        'use_cfo_trim', get_field_ev(lp, 'use_cfo_trim', true), ...
        'pluto_cfo_trim_hz', get_field_ev(lp, 'pluto_cfo_trim_hz', 0), ...
        'pluto_id', lp.pluto_id, 'cycleLen', cycleLen, ...
        'jammer_type', lp.jammer_type, 'jsr_db', lp.jsr_db, 'mod_order', lp.mod_order));
end

function gOut = compute_pluto_tx_gain(refGainDb, jsrDb)
    gOut = min(0, max(-89.75, double(refGainDb) + double(jsrDb)));
end

function send_eve_ack(bus, msg, lp, defHost, defPort)
    if isfield(msg, 'cmd_id')
        rHost = get_field_ev(msg, 'reply_host', defHost);
        rPort = get_field_ev(msg, 'reply_port', defPort);
        ackPkt = struct('ack', true, 'role', 'eve', 'cmd_id', msg.cmd_id, ...
            'mode', char(string(lp.mode)), 'jammer_type', char(string(lp.jammer_type)), ...
            'jsr_db', lp.jsr_db);
        bus.send(ackPkt, rHost, rPort);
    end
end

function lp = merge_eve_params(lp, upd)
    fns = fieldnames(upd);
    for k = 1:numel(fns)
        fn = fns{k};
        if isfield(lp, fn) || ismember(fn, {'mode', 'gain', 'use_cfo_trim', 'pluto_cfo_trim_hz', ...
                'max_frames_per_cycle', 'jammer_ref_gain_db', 'jammer_type', 'jsr_db', ...
                'beta_ani', 'alpha_noma', 'mod_order'})
            lp.(fn) = upd.(fn);
        end
    end
end

function safe_dev_release(dev)
    if ~isempty(dev) && isfield(dev, 'release')
        dev.release();
    end
end

function v = get_field_ev(s, fn, defVal)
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

function gui = setup_eve_gui(showGui, onStopCb, lp)
    gui = struct('fig', []);
    if ~showGui, return; end
    gui.fig = figure('Name', sprintf('Laptop C — Node C (%s/%s)', upper(lp.backend), upper(lp.mode)), ...
        'Theme', 'light', 'Color', 'w', 'Position', [100, 60, 860, 380], 'NumberTitle', 'off', ...
        'CloseRequestFcn', @(~,~) on_close());
    tl = tiledlayout(gui.fig, 1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

    ax1 = nexttile(tl, 1);
    gui.hGmi = plot(ax1, NaN, NaN, 'r-', 'LineWidth', 1.4);
    grid(ax1, 'on'); ylim(ax1, [0 8]); title(ax1, 'Blind Eve Sum GMI'); xlabel(ax1, 'Cycle'); ylabel(ax1, 'bps/Hz');

    ax2 = nexttile(tl, 2);
    gui.hBer = semilogy(ax2, NaN, NaN, 'b-', 'LineWidth', 1.3);
    grid(ax2, 'on'); ylim(ax2, [1e-4 1]); title(ax2, 'Blind Eve Best U2 BER'); xlabel(ax2, 'Cycle'); ylabel(ax2, 'BER');

    ax3 = nexttile(tl, 3);
    axis(ax3, 'off');
    gui.hTxt = text(ax3, 0.05, 0.80, 'Initializing Node C...', 'FontName', 'FixedWidth', 'FontSize', 10, 'VerticalAlignment', 'top');
    uicontrol(gui.fig, 'Style', 'pushbutton', 'String', 'STOP NODE C', ...
        'Units', 'normalized', 'Position', [0.76, 0.08, 0.18, 0.12], ...
        'BackgroundColor', [0.85 0.25 0.25], 'ForegroundColor', 'w', 'FontWeight', 'bold', ...
        'Callback', @(~,~) onStopCb());

    function on_close()
        onStopCb();
        delete(gui.fig);
    end
end

function out = ifelse_str(cond, a, b)
    if cond, out = a; else, out = b; end
end

function close_gui_safely(gui)
    if ~isempty(gui.fig) && isvalid(gui.fig)
        try
            delete(gui.fig);
        catch
        end
    end
end
