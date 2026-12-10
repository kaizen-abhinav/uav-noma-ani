function rxSummary = run_rx_live(maxCycles, showGui, simControl)
% RUN_RX_LIVE Indefinite Laptop B real-time 8-panel NOMA-ANI benchmark receiver
% (NI USRP-2901 Serial 327322E, Ch1=U2 Strong [62 dB], Ch2=U1 Weak [56 dB],
% EnableBurstMode=true, NumFramesInBurst=1, or "sim" backend).
% Features fixed-size ring buffers (historyCycles=500, zero RAM growth),
% maxFramesPerCycle dashboard throttle (default 10 frames/cycle for 5 Hz UI),
% Eve UDP staleness & jammer-mode Secrecy Gap NaN gating (zero fake secrecy),
% streaming CSV/JSONL logging, Snapshot/Stop buttons, and onCleanup protection.

    if nargin < 1 || isempty(maxCycles), maxCycles = Inf; end
    if nargin < 2 || isempty(showGui), showGui = true; end
    if nargin < 3, simControl = struct(); end

    rxDir       = fileparts(mfilename('fullpath'));
    testingRoot = fileparts(rxDir);
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, fullfile(repoRoot, 'config'), genpath(fullfile(repoRoot, 'src')), ...
        fullfile(repoRoot, 'ota'), genpath(testingRoot));

    jsonPath = fullfile(rxDir, 'live_params.json');
    watcher  = watch_live_params(jsonPath, 0.5);
    lp       = watcher.get();

    dataDir   = fullfile(repoRoot, 'results', 'data');
    qpskCkpt  = load(fullfile(dataDir, 'deepsic_net.mat'), 'net');
    qam16Ckpt = load(fullfile(dataDir, 'deepsic_net_16qam.mat'), 'net');
    nets      = struct('qpsk', qpskCkpt.net, 'qam16', qam16Ckpt.net);

    txBundle = load_or_build_tx_bundle(lp, repoRoot);
    cycleLen = numel(txBundle.txFullCycle);

    logger = cli_telemetry('rx_live', fullfile(testingRoot, 'logs'), 5);
    logCleanup = onCleanup(@() logger.close()); %#ok<NASGU>

    eveBus = udp_testbed_bus(lp.eve_udp_port);
    busCleanup = onCleanup(@() eveBus.close()); %#ok<NASGU>

    dev = sdr_backend('rx_usrp', lp.backend, txBundle.cfg, struct( ...
        'serial', lp.rxSerial, 'rxGain', lp.rxGain, ...
        'use_cfo_trim', lp.use_cfo_trim, 'cycleLen', cycleLen));
    devCleanup = onCleanup(@() dev.release()); %#ok<NASGU>

    H = double(lp.historyCycles);
    ring = init_ring_buffers(H);

    stopRequested = false;
    snapDir = fullfile(testingRoot, 'results', 'snapshots');
    if ~exist(snapDir, 'dir'), mkdir(snapDir); end
    gui = setup_rx_gui(showGui, H, @() request_stop(), @() save_snapshot());
    figCleanup = onCleanup(@() close_gui_safely(gui)); %#ok<NASGU>

    latestEve = struct('gmi_eve_u1', NaN, 'gmi_eve_u2', NaN, 'gmi_eve_sum', NaN, ...
        'ber_eve_u1', NaN, 'ber_eve_u2', NaN, 'mode', 'offline', 'jammer_type', 'none', 'jsr_db', -Inf, 'stale', true);
    lastEveTic = [];
    eveStaleSec = get_field_rx(lp, 'eve_stale_sec', 3.0);
    maxFrmDash  = get_field_rx(lp, 'maxFramesPerCycle', 10);

    nfft = 2048;
    hannWin = 0.5 * (1 - cos(2 * pi * (0:nfft-1).' / nfft));
    fsMHz = txBundle.cfg.fs / 1e6;
    fAxisMHz = (-nfft/2 : nfft/2 - 1) * (fsMHz / nfft);

    cycleIdx = 0;
    totalOverruns = 0;
    renderTimer = tic;

    fprintf('\n[RX-LIVE] Backend=%s | Serial=%s (Ch1=U2 Strong [%g dB], Ch2=U1 Weak [%g dB]) | fc+trim=%.6f GHz\n', ...
        lp.backend, char(string(lp.rxSerial)), lp.rxGain(1), lp.rxGain(2), (txBundle.cfg.fc + dev.staticCfoTrimHz)/1e9);
    fprintf('[RX-LIVE] LAN: Listening Eve UDP=%d (stale>%.1fs) | TX Ctrl=%s:%d | Eve Ctrl=%s:%d | maxFrames=%d\n', ...
        eveBus.port, eveStaleSec, get_host_field(lp, 'tx_host', lp.tx_ctrl_host), lp.tx_ctrl_port, ...
        get_host_field(lp, 'eve_host', lp.eve_ctrl_host), lp.eve_ctrl_port, maxFrmDash);
    fprintf('  Cyc | Sync | PkMet | CFO(Hz) | U2 BER(ZF/LM/JML/Deep)      | SumGMI(Bob/Eve/Gap)   | EST   | SOP  | Ov\n');

    while cycleIdx < maxCycles && ~stopRequested
        cycleIdx = cycleIdx + 1;
        prevMod   = lp.mod_order;
        prevBeta  = lp.beta_ani;
        prevAlpha = lp.alpha_noma(:)';
        prevGain  = lp.rxGain(:)';

        % 1. Poll live_params.json (~0.5 s cadence)
        [lpNew, changed] = watcher.poll();
        if changed
            lp = lpNew;
            eveStaleSec = get_field_rx(lp, 'eve_stale_sec', 3.0);
            maxFrmDash  = get_field_rx(lp, 'maxFramesPerCycle', 10);
        end
        if isstruct(simControl) && isfield(simControl, 'overrideParams') && isstruct(simControl.overrideParams)
            lp = merge_rx_params(lp, simControl.overrideParams);
        end

        alphaCurr = double(lp.alpha_noma(:)');
        if lp.mod_order ~= prevMod || abs(lp.beta_ani - prevBeta) > 1e-9 || ...
                numel(alphaCurr) ~= numel(prevAlpha) || any(abs(alphaCurr - prevAlpha) > 1e-9)
            txBundle = build_tx_cycle(lp.beta_ani, alphaCurr, lp.mod_order);
        end
        if numel(lp.rxGain) == 2 && any(abs(double(lp.rxGain(:)') - prevGain) > 1e-6)
            dev.setGain(double(lp.rxGain(:)'));
        end

        % Drain non-blocking Eve UDP messages & track staleness
        eveMsgs = eveBus.poll();
        for m = 1:numel(eveMsgs)
            em = eveMsgs{m};
            if isstruct(em) && isfield(em, 'mode')
                latestEve = em;
                latestEve.stale = false;
                lastEveTic = tic;
            end
        end
        if isstruct(simControl) && isfield(simControl, 'directEve') && isstruct(simControl.directEve)
            latestEve = simControl.directEve;
            latestEve.stale = false;
            lastEveTic = tic;
        end

        if isempty(lastEveTic) || toc(lastEveTic) > eveStaleSec
            latestEve.stale = true;
        end

        % 2. Acquire 1 contiguous 50-frame cycle (Ch1=U2 Strong, Ch2=U1 Weak)
        % Also injects Node C's UDP jammer setting into multi-process standalone "sim" runs
        simStepOpts = struct('rxGain', double(lp.rxGain(:)'), 'mod_order', lp.mod_order, ...
            'jam_active', (~latestEve.stale && strcmpi(char(string(latestEve.mode)), 'jammer')), ...
            'jammer_type', get_field_rx(latestEve, 'jammer_type', 'barrage'), ...
            'jsr_db', get_field_rx(latestEve, 'jsr_db', 0));
        if isstruct(simControl) && isfield(simControl, 'airOpts') && isstruct(simControl.airOpts)
            flds = fieldnames(simControl.airOpts);
            for k = 1:numel(flds)
                simStepOpts.(flds{k}) = simControl.airOpts.(flds{k});
            end
        end
        [ch1_u2, ch2_u1, ov] = dev.step(txBundle.txFullCycle, simStepOpts);
        totalOverruns = totalOverruns + ov;

        % 3. Synchronize, Decode (all 4 receivers, capped at maxFramesPerCycle for 5 Hz UI), Compute PLS Metrics
        cycOut = process_rx_cycle(ch1_u2, ch2_u1, txBundle, nets, struct( ...
            'zc_thresh', lp.zc_thresh, 'blind_eve', false, 'eveStats', latestEve, ...
            'max_frames_per_cycle', maxFrmDash));
        m = cycOut.metrics;

        % 4. Fixed-size circular ring buffers (zero allocation growth)
        ptr = mod(cycleIdx - 1, H) + 1;
        ring.count = min(ring.count + 1, H);
        ring.ptr   = ptr;
        ring.cycleNum(ptr)     = cycleIdx;
        ring.ber_u1_zf(ptr)    = m.ber_u1_zf;    ring.ber_u2_zf(ptr)    = m.ber_u2_zf;
        ring.ber_u1_lmmse(ptr) = m.ber_u1_lmmse; ring.ber_u2_lmmse(ptr) = m.ber_u2_lmmse;
        ring.ber_u1_jml(ptr)   = m.ber_u1_jml;   ring.ber_u2_jml(ptr)   = m.ber_u2_jml;
        ring.ber_u1_deep(ptr)  = m.ber_u1_deep;  ring.ber_u2_deep(ptr)  = m.ber_u2_deep;
        ring.gmi_bob(ptr)      = m.gmi_sum_deep;
        ring.gmi_jml(ptr)      = m.gmi_sum_jml;
        ring.gmi_lmmse(ptr)    = m.gmi_sum_lmmse;
        ring.gmi_eve(ptr)      = m.r_eve_sum;
        ring.sec_gap(ptr)      = m.sec_gap_deep;
        ring.est_deep(ptr)     = m.est_deep;
        ring.goodput_deep(ptr) = m.goodput_deep;
        ring.sop_deep(ptr)     = m.sop_deep;
        ring.syncMetric(ptr)   = cycOut.meanPeakMetric;
        ring.cfoEstHz(ptr)     = cycOut.meanCfoEstHz;
        ring.evmU1(ptr)        = m.evm_u1_dB;
        ring.evmU2(ptr)        = m.evm_u2_dB;

        rec = struct('cycle', cycleIdx, 'syncRate', cycOut.syncRate, ...
            'peakMetric', cycOut.meanPeakMetric, 'cfoEstHz', cycOut.meanCfoEstHz, ...
            'evm_u1_dB', m.evm_u1_dB, 'evm_u2_dB', m.evm_u2_dB, ...
            'ber_u1_deep', m.ber_u1_deep, 'ber_u2_deep', m.ber_u2_deep, ...
            'ber_u2_jml', m.ber_u2_jml, 'ber_u2_lmmse', m.ber_u2_lmmse, 'ber_u2_zf', m.ber_u2_zf, ...
            'gmi_sum_deep', m.gmi_sum_deep, 'goodput_deep', m.goodput_deep, ...
            'r_eve_sum', m.r_eve_sum, 'sec_gap_deep', m.sec_gap_deep, ...
            'est_deep', m.est_deep, 'sop_deep', m.sop_deep, 'overruns', totalOverruns);

        eveStr = ifelse_str(isnan(m.r_eve_sum), '  N/A /   N/A ', sprintf('%5.2f / %5.2f', m.r_eve_sum, m.sec_gap_deep));
        estStr = ifelse_str(isnan(m.est_deep),  '  N/A', sprintf('%5.3f', m.est_deep));
        sopStr = ifelse_str(isnan(m.sop_deep),  ' N/A', sprintf('%4.2f', m.sop_deep));
        cliStr = sprintf('  %3d | %3.0f%% | %.3f | %+7.1f | %.4f/%.4f/%.4f/%.4f | %5.2f / %s | %s | %s | %2d', ...
            cycleIdx, 100*cycOut.syncRate, cycOut.meanPeakMetric, cycOut.meanCfoEstHz, ...
            m.ber_u2_zf, m.ber_u2_lmmse, m.ber_u2_jml, m.ber_u2_deep, ...
            m.gmi_sum_deep, eveStr, estStr, sopStr, totalOverruns);
        logger.log(rec, cliStr);

        % 5. ~5 Hz decoupled 8-panel GUI rendering
        if showGui && isvalid(gui.fig) && (toc(renderTimer) >= 0.20 || cycleIdx == 1)
            renderTimer = tic;
            update_rx_gui(gui, ring, cycOut, ch1_u2, ch2_u1, hannWin, fAxisMHz, lp, totalOverruns, latestEve, txBundle.cfg);
            drawnow limitrate;
        elseif showGui && ~isvalid(gui.fig)
            break;
        end
    end

    ord = ordered_ring_indices(ring);
    rxSummary = struct( ...
        'cyclesRun', cycleIdx, ...
        'totalOverruns', totalOverruns, ...
        'lastMetrics', m, ...
        'meanSyncRate', mean(ring.syncMetric(ord) > lp.zc_thresh), ...
        'meanGmiBob', mean(ring.gmi_bob(ord), 'omitnan'), ...
        'meanGoodput', mean(ring.goodput_deep(ord), 'omitnan'), ...
        'meanSecGap', mean(ring.sec_gap(ord), 'omitnan'), ...
        'meanEst', mean(ring.est_deep(ord), 'omitnan'), ...
        'meanSop', mean(ring.sop_deep(ord), 'omitnan'), ...
        'ring', ring, ...
        'csvLog', logger.csvPath);

    dev.release();
    eveBus.close();
    logger.close();
    close_gui_safely(gui);
    if showGui, drawnow; end

    function request_stop()
        stopRequested = true;
    end

    function save_snapshot()
        ts = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
        matOut = fullfile(snapDir, ['rx_snapshot_' ts '.mat']);
        pngOut = fullfile(snapDir, ['rx_snapshot_' ts '.png']);
        snapMetrics = m; %#ok<NASGU>
        save(matOut, 'ring', 'snapMetrics', 'lp', 'latestEve', 'totalOverruns');
        if ~isempty(gui.fig) && isvalid(gui.fig)
            exportgraphics(gui.fig, pngOut, 'Resolution', 200);
        end
        fprintf('[RX-LIVE] Snapshot saved -> %s\n', pngOut);
    end
end

function txBundle = load_or_build_tx_bundle(lp, repoRoot)
    otaGtPath = fullfile(repoRoot, 'ota', 'ota_tx_groundtruth.mat');
    if strcmpi(lp.backend, 'hw') && isfile(otaGtPath) && lp.mod_order == 4 && ...
            abs(lp.beta_ani - 0.15) < 1e-9 && all(abs(double(lp.alpha_noma(:)') - [0.75, 0.25]) < 1e-9)
        gtD = load(otaGtPath);
        cfg = ota_config();
        frameMat = complex(zeros(gtD.frameLen, gtD.cfg.nFrames, 'single'));
        rngSt = rng;
        rng(9001, 'twister');
        for f = 1:gtD.cfg.nFrames
            b1 = randi([0 1], size(gtD.B1_t, 1), 1);
            b2 = randi([0 1], size(gtD.B2_t, 1), 1);
            [w, ~] = noma_ani_tx(b1, b2, gtD.p, gtD.txOv);
            frameMat(:, f) = [single(w * gtD.gt(f).scaleFactor); complex(zeros(gtD.guardLen, 1, 'single'))];
        end
        rng(rngSt);
        txBundle = struct('cfg', cfg, 'p', gtD.p, 'txOv', gtD.txOv, ...
            'B1_t', gtD.B1_t, 'B2_t', gtD.B2_t, 'gt', gtD.gt, ...
            'guardLen', gtD.guardLen, 'frameLen', gtD.frameLen, ...
            'nFrames', gtD.cfg.nFrames, 'uav_speed_mps', 0, ...
            'txFrameMat', frameMat, 'txFullCycle', frameMat(:), 'maxPeak', 0.95);
    else
        txBundle = build_tx_cycle(lp.beta_ani, lp.alpha_noma, lp.mod_order);
    end
end

function ring = init_ring_buffers(H)
    z = NaN(1, H);
    ring = struct('H', H, 'count', 0, 'ptr', 0, 'cycleNum', z, ...
        'ber_u1_zf', z, 'ber_u2_zf', z, 'ber_u1_lmmse', z, 'ber_u2_lmmse', z, ...
        'ber_u1_jml', z, 'ber_u2_jml', z, 'ber_u1_deep', z, 'ber_u2_deep', z, ...
        'gmi_bob', z, 'gmi_jml', z, 'gmi_lmmse', z, 'gmi_eve', z, ...
        'sec_gap', z, 'est_deep', z, 'goodput_deep', z, 'sop_deep', z, ...
        'syncMetric', z, 'cfoEstHz', z, 'evmU1', z, 'evmU2', z);
end

function idx = ordered_ring_indices(ring)
    if ring.count < ring.H
        idx = 1:ring.count;
    else
        idx = [ring.ptr+1 : ring.H, 1 : ring.ptr];
    end
end

function gui = setup_rx_gui(showGui, H, onStopCb, onSnapCb)
    gui = struct('fig', []);
    if ~showGui, return; end

    gui.fig = figure('Name', 'Laptop B — Bob Dual-Ch Real-Time Benchmark Dashboard (8-Panel)', ...
        'Theme', 'light', 'Color', 'w', 'Position', [40, 40, 1440, 860], 'NumberTitle', 'off', ...
        'CloseRequestFcn', @(~,~) on_close());
    tl = tiledlayout(gui.fig, 2, 4, 'Padding', 'compact', 'TileSpacing', 'compact');

    ax1 = nexttile(tl, 1);
    gui.hConst1 = plot(ax1, NaN, NaN, '.', 'Color', [0 0.447 0.741], 'MarkerSize', 7);
    grid(ax1, 'on'); axis(ax1, [-2 2 -2 2]); axis(ax1, 'square');
    title(ax1, 'P1: U_1 (Weak, Ch2) Equalized'); xlabel(ax1, 'I'); ylabel(ax1, 'Q');

    ax2 = nexttile(tl, 2);
    gui.hConst2 = plot(ax2, NaN, NaN, '.', 'Color', [0.85 0.325 0.098], 'MarkerSize', 7);
    grid(ax2, 'on'); axis(ax2, [-2 2 -2 2]); axis(ax2, 'square');
    title(ax2, 'P2: U_2 (Strong, Ch1) Equalized'); xlabel(ax2, 'I'); ylabel(ax2, 'Q');

    ax3 = nexttile(tl, 3);
    gui.hBerZf = semilogy(ax3, 1:H, NaN(1,H), '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.1); hold(ax3, 'on');
    gui.hBerLm = semilogy(ax3, 1:H, NaN(1,H), '-.', 'Color', [0.929 0.694 0.125], 'LineWidth', 1.2);
    gui.hBerJm = semilogy(ax3, 1:H, NaN(1,H), ':',  'Color', [0 0.447 0.741], 'LineWidth', 1.4);
    gui.hBerDp = semilogy(ax3, 1:H, NaN(1,H), '-',  'Color', [0.466 0.674 0.188], 'LineWidth', 1.7);
    grid(ax3, 'on'); ylim(ax3, [1e-4 1]);
    legend(ax3, {'ZF', 'LMMSE', 'JointML', 'DeepSIC'}, 'Location', 'southwest', 'FontSize', 7);
    title(ax3, 'P3: Strong User U_2 BER History'); xlabel(ax3, 'Cycle'); ylabel(ax3, 'BER');

    ax4 = nexttile(tl, 4);
    gui.hGmiBob = plot(ax4, 1:H, NaN(1,H), '-',  'Color', [0.466 0.674 0.188], 'LineWidth', 1.6); hold(ax4, 'on');
    gui.hGmiJm  = plot(ax4, 1:H, NaN(1,H), '--', 'Color', [0 0.447 0.741], 'LineWidth', 1.2);
    gui.hGmiEve = plot(ax4, 1:H, NaN(1,H), '-',  'Color', [0.85 0.2 0.2], 'LineWidth', 1.4);
    gui.hSecGap = plot(ax4, 1:H, NaN(1,H), '-.', 'Color', [0.494 0.184 0.556], 'LineWidth', 1.4);
    grid(ax4, 'on'); ylim(ax4, [0 8.5]);
    legend(ax4, {'Bob Deep', 'Bob JML', 'Eve', 'SecGap'}, 'Location', 'northwest', 'FontSize', 7);
    title(ax4, 'P4: Sum GMI & Secrecy Gap'); xlabel(ax4, 'Cycle'); ylabel(ax4, 'bps/Hz');

    ax5 = nexttile(tl, 5);
    yyaxis(ax5, 'left');
    gui.hEst = plot(ax5, 1:H, NaN(1,H), '-', 'Color', [0 0.447 0.741], 'LineWidth', 1.5);
    ylabel(ax5, 'EST / Goodput (bps/Hz)'); ylim(ax5, [0 8.5]);
    yyaxis(ax5, 'right');
    gui.hSop = plot(ax5, 1:H, NaN(1,H), '--', 'Color', [0.85 0.325 0.098], 'LineWidth', 1.3);
    ylabel(ax5, 'SOP'); ylim(ax5, [0 1.05]);
    grid(ax5, 'on'); title(ax5, 'P5: Effective Secrecy & Outage'); xlabel(ax5, 'Cycle');

    ax6 = nexttile(tl, 6);
    gui.hPsd1 = plot(ax6, 0, 0, 'Color', [0.85 0.325 0.098], 'LineWidth', 1.1); hold(ax6, 'on');
    gui.hPsd2 = plot(ax6, 0, 0, 'Color', [0 0.447 0.741], 'LineWidth', 1.1);
    grid(ax6, 'on'); xlim(ax6, [-1 1]); ylim(ax6, [-100 0]);
    legend(ax6, {'Ch1 (U2 Strong)', 'Ch2 (U1 Weak)'}, 'Location', 'northeast', 'FontSize', 7);
    title(ax6, 'P6: Dual-Ch RX Baseband PSD'); xlabel(ax6, 'Freq (MHz)'); ylabel(ax6, 'dB');

    ax7 = nexttile(tl, 7);
    yyaxis(ax7, 'left');
    gui.hSync = plot(ax7, 1:H, NaN(1,H), '-', 'Color', [0.466 0.674 0.188], 'LineWidth', 1.3);
    ylabel(ax7, 'ZC Peak Metric'); ylim(ax7, [0 1.05]);
    yyaxis(ax7, 'right');
    gui.hCfo = plot(ax7, 1:H, NaN(1,H), '.', 'Color', [0.494 0.184 0.556], 'MarkerSize', 6);
    ylabel(ax7, 'DD-CFO (Hz)');
    grid(ax7, 'on'); title(ax7, 'P7: ZC Sync & CFO Tracking'); xlabel(ax7, 'Cycle');

    ax8 = nexttile(tl, 8);
    axis(ax8, 'off');
    gui.hTel = text(ax8, 0.02, 0.96, 'Initializing RX...', 'FontName', 'FixedWidth', ...
        'FontSize', 9, 'VerticalAlignment', 'top');
    uicontrol(gui.fig, 'Style', 'pushbutton', 'String', 'SNAPSHOT', ...
        'Units', 'normalized', 'Position', [0.76, 0.04, 0.09, 0.05], ...
        'BackgroundColor', [0.15 0.55 0.82], 'ForegroundColor', 'w', 'FontWeight', 'bold', ...
        'Callback', @(~,~) onSnapCb());
    uicontrol(gui.fig, 'Style', 'pushbutton', 'String', 'STOP RX', ...
        'Units', 'normalized', 'Position', [0.87, 0.04, 0.09, 0.05], ...
        'BackgroundColor', [0.85 0.25 0.25], 'ForegroundColor', 'w', 'FontWeight', 'bold', ...
        'Callback', @(~,~) onStopCb());

    function on_close()
        onStopCb();
        delete(gui.fig);
    end
end

function update_rx_gui(gui, ring, cycOut, ch1_u2, ch2_u1, hannWin, fAxisMHz, lp, totalOv, latestEve, cfg)
    ord = ordered_ring_indices(ring);
    xAx = ring.cycleNum(ord);

    if ~isempty(cycOut.eq_u1)
        set(gui.hConst1, 'XData', real(cycOut.eq_u1), 'YData', imag(cycOut.eq_u1));
        set(gui.hConst2, 'XData', real(cycOut.eq_u2), 'YData', imag(cycOut.eq_u2));
    end

    set(gui.hBerZf, 'XData', xAx, 'YData', max(ring.ber_u2_zf(ord), 1e-4));
    set(gui.hBerLm, 'XData', xAx, 'YData', max(ring.ber_u2_lmmse(ord), 1e-4));
    set(gui.hBerJm, 'XData', xAx, 'YData', max(ring.ber_u2_jml(ord), 1e-4));
    set(gui.hBerDp, 'XData', xAx, 'YData', max(ring.ber_u2_deep(ord), 1e-4));

    set(gui.hGmiBob, 'XData', xAx, 'YData', ring.gmi_bob(ord));
    set(gui.hGmiJm,  'XData', xAx, 'YData', ring.gmi_jml(ord));
    set(gui.hGmiEve, 'XData', xAx, 'YData', ring.gmi_eve(ord));
    set(gui.hSecGap, 'XData', xAx, 'YData', ring.sec_gap(ord));

    yLeft = ring.est_deep(ord);
    if all(isnan(yLeft)), yLeft = ring.goodput_deep(ord); end
    set(gui.hEst, 'XData', xAx, 'YData', yLeft);
    set(gui.hSop, 'XData', xAx, 'YData', ring.sop_deep(ord));

    nfft = numel(hannWin);
    s1 = double(ch1_u2(1:nfft));
    s2 = double(ch2_u1(1:nfft));
    p1 = 20 * log10(max(abs(fftshift(fft(s1 .* hannWin, nfft))) / nfft, 1e-6));
    p2 = 20 * log10(max(abs(fftshift(fft(s2 .* hannWin, nfft))) / nfft, 1e-6));
    set(gui.hPsd1, 'XData', fAxisMHz, 'YData', p1);
    set(gui.hPsd2, 'XData', fAxisMHz, 'YData', p2);

    set(gui.hSync, 'XData', xAx, 'YData', ring.syncMetric(ord));
    set(gui.hCfo,  'XData', xAx, 'YData', ring.cfoEstHz(ord));

    m = cycOut.metrics;
    if isnan(m.r_eve_sum)
        secLine = sprintf('Eve=N/A (%s) | Gap=N/A\nGoodput=%.3f | EST=N/A', ...
            ifelse_str(strcmpi(char(string(latestEve.mode)), 'jammer'), 'Jamming', 'Offline'), m.goodput_deep);
    else
        secLine = sprintf('Eve=%.3f | SecGap=%.3f\nEST=%.3f | SOP=%.2f', ...
            m.r_eve_sum, m.sec_gap_deep, m.est_deep, m.sop_deep);
    end
    if isfield(latestEve, 'jsr_db') && ~isempty(latestEve.jsr_db) && isnumeric(latestEve.jsr_db) && isscalar(latestEve.jsr_db) && isfinite(double(latestEve.jsr_db))
        jsrTxt = sprintf('%.1fdB', double(latestEve.jsr_db));
    else
        jsrTxt = 'N/A';
    end
    nodeModeTxt = 'OFFLINE';
    if isfield(latestEve, 'mode') && ~isempty(latestEve.mode)
        nodeModeTxt = upper(char(string(latestEve.mode)));
    end
    nodeJamTxt = 'none';
    if isfield(latestEve, 'jammer_type') && ~isempty(latestEve.jammer_type)
        nodeJamTxt = char(string(latestEve.jammer_type));
    end
    set(gui.hTel, 'String', sprintf([ ...
        'BOB RX (%s) | Cyc #%d | Ov=%d\n' ...
        'fc=%.3fGHz | Mod=%d-QAM | b=%.2f\n' ...
        'Sync=%.0f%% (Pk=%.3f) | CFO=%+.1fHz\n' ...
        'PayEVM(dB): U1=%.1f | U2=%.1f\n' ...
        'U2 BER: ZF=%.4f LM=%.4f\n' ...
        '        JM=%.4f DP=%.4f\n' ...
        'Bob SumGMI=%.3f\n%s\n' ...
        'Node C: %s (%s JSR=%s)'], ...
        upper(lp.backend), ring.cycleNum(ring.ptr), totalOv, ...
        cfg.fc/1e9, lp.mod_order, lp.beta_ani, ...
        100*cycOut.syncRate, cycOut.meanPeakMetric, cycOut.meanCfoEstHz, ...
        m.evm_u1_dB, m.evm_u2_dB, ...
        m.ber_u2_zf, m.ber_u2_lmmse, m.ber_u2_jml, m.ber_u2_deep, ...
        m.gmi_sum_deep, secLine, ...
        nodeModeTxt, nodeJamTxt, jsrTxt));
end

function lp = merge_rx_params(lp, upd)
    fns = fieldnames(upd);
    for k = 1:numel(fns)
        lp.(fns{k}) = upd.(fns{k});
    end
end

function v = get_field_rx(s, fn, defVal)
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
