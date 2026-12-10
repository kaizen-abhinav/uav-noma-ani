function campaign = run_campaign_master(backendMode, opts)
% RUN_CAMPAIGN_MASTER Automated 7-regime PLS stress-test orchestrator across
% Alice (TX), Bob (Dual-Ch USRP Ch1=U2 Strong [62 dB], Ch2=U1 Weak [56 dB]),
% and Node C (Eve/Jammer).
%
% Features:
%   - cmd_id/ACK UDP handshake (5 s timeout, 0.5 s retry) in "hw" mode
%   - Exact two-tailed Student-t 95% confidence intervals with 0 lower-bound clamp
%   - Non-inflation H2 policy (Eve GMI / Secrecy Gap / EST / SOP = NaN during jamming/offline)
%   - Full 50-frame evaluation per cycle (max_frames_per_cycle = 50)
%   - Regime 5 TX-Emulated Jakes Doppler (HIL) in "hw" mode

    if nargin < 2 || isempty(opts), opts = struct(); end
    rxDir       = fileparts(mfilename('fullpath'));
    testingRoot = fileparts(rxDir);
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, fullfile(repoRoot, 'config'), genpath(fullfile(repoRoot, 'src')), ...
        fullfile(repoRoot, 'ota'), genpath(testingRoot));

    lpRx = jsondecode(fileread(fullfile(rxDir, 'live_params.json')));
    if nargin < 1 || isempty(backendMode)
        backendMode = lpRx.backend;
    end
    backendMode = lower(char(string(backendMode)));

    cyclesPerPt = get_opt_cm(opts, 'cyclesPerPoint', 10);
    soakCycles  = get_opt_cm(opts, 'soakCycles', max(25, 2 * cyclesPerPt));
    zcThresh    = get_opt_cm(opts, 'zc_thresh', lpRx.zc_thresh);

    resDir = fullfile(testingRoot, 'results');
    if ~exist(resDir, 'dir'), mkdir(resDir); end

    dataDir   = fullfile(repoRoot, 'results', 'data');
    qpskCkpt  = load(fullfile(dataDir, 'deepsic_net.mat'), 'net');
    qam16Ckpt = load(fullfile(dataDir, 'deepsic_net_16qam.mat'), 'net');
    nets      = struct('qpsk', qpskCkpt.net, 'qam16', qam16Ckpt.net);

    initBdl  = build_tx_cycle(0.15, [0.75, 0.25], 4);
    cycleLen = numel(initBdl.txFullCycle);

    latestEvePre = [];
    if strcmp(backendMode, 'hw')
        ctrlBus = udp_testbed_bus(lpRx.eve_udp_port);
        ackBus  = udp_testbed_bus(get_opt_cm(lpRx, 'ack_udp_port', 51005));
    else
        ctrlBus = udp_testbed_bus(0);
        ackBus  = udp_testbed_bus(0);
    end
    busCleanup1 = onCleanup(@() ctrlBus.close()); %#ok<NASGU>
    busCleanup2 = onCleanup(@() ackBus.close());  %#ok<NASGU>

    rxDev = sdr_backend('rx_usrp', backendMode, initBdl.cfg, struct( ...
        'serial', lpRx.rxSerial, 'rxGain', lpRx.rxGain, ...
        'use_cfo_trim', lpRx.use_cfo_trim, 'cycleLen', cycleLen));
    rxCleanup = onCleanup(@() rxDev.release()); %#ok<NASGU>

    if strcmp(backendMode, 'sim')
        eveDev = sdr_backend('rx_pluto', 'sim', initBdl.cfg, struct('gain', 50, 'cycleLen', cycleLen));
    else
        eveDev = [];
    end

    txHost  = get_host_cm(lpRx, 'tx_host',  get_opt_cm(lpRx, 'tx_ctrl_host', '127.0.0.1'));
    eveHost = get_host_cm(lpRx, 'eve_host', get_opt_cm(lpRx, 'eve_ctrl_host', '127.0.0.1'));
    rxHost  = get_host_cm(lpRx, 'rx_host',  '127.0.0.1');
    hwHosts = struct('tx_host', txHost, 'eve_host', eveHost, 'rx_host', rxHost);

    dopplerLabel = ifelse_cm(strcmp(backendMode, 'hw'), ...
        'TX-Emulated Jakes Doppler (HIL)', 'Software Air Jakes LTV');

    fprintf('\n=====================================================================\n');
    fprintf('  7-REGIME NOMA-ANI CAMPAIGN ORCHESTRATOR (backend=%s, %d cyc/pt)\n', ...
        upper(backendMode), cyclesPerPt);
    fprintf('  LAN: TX=%s:%d | Eve=%s:%d | Bob EvePort=%d AckPort=%d\n', ...
        txHost, lpRx.tx_ctrl_port, eveHost, lpRx.eve_ctrl_port, ctrlBus.port, ackBus.port);
    fprintf('=====================================================================\n');

    campaign = struct();
    campaign.meta = struct('backend', backendMode, 'cyclesPerPoint', cyclesPerPt, ...
        'soakCycles', soakCycles, 'framesPerCycle', initBdl.nFrames, ...
        'dopplerMode', dopplerLabel, ...
        'timestamp', char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')));

    cmdCounter = 0;
    % Keep static regimes (R1-R4, R6, R7) free of TX Doppler in "hw" mode; R5 sweeps mobility cleanly
    staticSpd = ifelse_cm(strcmp(backendMode, 'hw'), 0.0, 12.0);

    %% Regime 1: QPSK AN Power Split (beta_ani sweep 0.00 -> 0.30)
    betas = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30];
    fprintf('\n[Regime 1/7] beta_ani Sweep (QPSK, alpha=[0.75 0.25], txGain=50)\n');
    reg1Cell = cell(1, numel(betas));
    for i = 1:numel(betas)
        cmdCounter = cmdCounter + 1;
        ptCfg = struct('label', sprintf('beta=%.2f', betas(i)), 'beta_ani', betas(i), ...
            'alpha_noma', [0.75, 0.25], 'mod_order', 4, 'txGain', 50, 'cfo_inject_hz', 0, ...
            'uav_speed', staticSpd, 'nodec_mode', 'eve', 'jammer_type', 'barrage', 'jsr_db', 0);
        reg1Cell{i} = eval_campaign_point(ptCfg, cyclesPerPt, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
    end
    campaign.reg1_beta = struct('x', betas, 'points', [reg1Cell{:}]);

    %% Regime 2: TX Gain / SNR Distance Scaling (30 -> 60 dB)
    txGains = [30, 35, 40, 45, 50, 55, 60];
    fprintf('\n[Regime 2/7] TX Gain Scaling Sweep (30 -> 60 dB)\n');
    reg2Cell = cell(1, numel(txGains));
    for i = 1:numel(txGains)
        cmdCounter = cmdCounter + 1;
        ptCfg = struct('label', sprintf('txGain=%d', txGains(i)), 'beta_ani', 0.15, ...
            'alpha_noma', [0.75, 0.25], 'mod_order', 4, 'txGain', txGains(i), 'cfo_inject_hz', 0, ...
            'uav_speed', staticSpd, 'nodec_mode', 'eve', 'jammer_type', 'barrage', 'jsr_db', 0);
        reg2Cell{i} = eval_campaign_point(ptCfg, cyclesPerPt, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
    end
    campaign.reg2_txgain = struct('x', txGains, 'points', [reg2Cell{:}]);

    %% Regime 3: Modulation & NOMA Power Split Scaling (QPSK splits + Native 16-QAM)
    fprintf('\n[Regime 3/7] Modulation & NOMA Alpha Split Comparison (txGain=56)\n');
    modSpecs = { ...
        struct('label', 'QPSK 75/25',  'mod', 4,  'alpha', [0.75, 0.25]), ...
        struct('label', 'QPSK 80/20',  'mod', 4,  'alpha', [0.80, 0.20]), ...
        struct('label', 'QPSK 70/30',  'mod', 4,  'alpha', [0.70, 0.30]), ...
        struct('label', '16QAM 92/08', 'mod', 16, 'alpha', [0.92, 0.08])};
    reg3Cell = cell(1, numel(modSpecs));
    for i = 1:numel(modSpecs)
        cmdCounter = cmdCounter + 1;
        ms = modSpecs{i};
        ptCfg = struct('label', ms.label, 'beta_ani', 0.15, 'alpha_noma', ms.alpha, ...
            'mod_order', ms.mod, 'txGain', 56, 'cfo_inject_hz', 0, 'uav_speed', staticSpd, ...
            'nodec_mode', 'eve', 'jammer_type', 'barrage', 'jsr_db', 0);
        reg3Cell{i} = eval_campaign_point(ptCfg, cyclesPerPt, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
    end
    campaign.reg3_mod_alpha = struct('labels', {cellfun(@(c) c.label, modSpecs, 'UniformOutput', false)}, 'points', [reg3Cell{:}]);

    %% Regime 4: Residual CFO Stress Sweep (0 -> 750 Hz)
    cfos = [0, 100, 200, 350, 500, 750];
    fprintf('\n[Regime 4/7] Residual CFO Stress Sweep (0 -> 750 Hz)\n');
    reg4Cell = cell(1, numel(cfos));
    for i = 1:numel(cfos)
        cmdCounter = cmdCounter + 1;
        ptCfg = struct('label', sprintf('cfo=%dHz', cfos(i)), 'beta_ani', 0.15, ...
            'alpha_noma', [0.75, 0.25], 'mod_order', 4, 'txGain', 50, 'cfo_inject_hz', cfos(i), ...
            'uav_speed', staticSpd, 'nodec_mode', 'eve', 'jammer_type', 'barrage', 'jsr_db', 0);
        reg4Cell{i} = eval_campaign_point(ptCfg, cyclesPerPt, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
    end
    campaign.reg4_cfo = struct('x', cfos, 'points', [reg4Cell{:}]);

    %% Regime 5: UAV Doppler Mobility Sweep (0 -> 30 m/s)
    speeds = [0, 6, 12, 18, 24, 30];
    fprintf('\n[Regime 5/7] UAV Doppler Mobility Sweep (%s, 0 -> 30 m/s)\n', dopplerLabel);
    reg5Cell = cell(1, numel(speeds));
    for i = 1:numel(speeds)
        cmdCounter = cmdCounter + 1;
        ptCfg = struct('label', sprintf('v=%dm/s', speeds(i)), 'beta_ani', 0.15, ...
            'alpha_noma', [0.75, 0.25], 'mod_order', 4, 'txGain', 50, 'cfo_inject_hz', 0, ...
            'uav_speed', speeds(i), 'nodec_mode', 'eve', 'jammer_type', 'barrage', 'jsr_db', 0);
        reg5Cell{i} = eval_campaign_point(ptCfg, cyclesPerPt, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
    end
    campaign.reg5_doppler = struct('x', speeds, 'points', [reg5Cell{:}]);

    %% Regime 6: Active Jammer Type x JSR Stress Matrix (Eve invalid -> SecGap/EST = NaN, Goodput tracked)
    jamTypes = {'barrage', 'chirp', 'cw_pilot'};
    jsrs     = [-10, -5, 0, 5, 10];
    fprintf('\n[Regime 6/7] Active Jammer Matrix (barrage/chirp/cw_pilot x JSR=-10..10 dB)\n');
    for jt = 1:numel(jamTypes)
        for jv = 1:numel(jsrs)
            cmdCounter = cmdCounter + 1;
            ptCfg = struct('label', sprintf('%s_%ddB', jamTypes{jt}, jsrs(jv)), 'beta_ani', 0.15, ...
                'alpha_noma', [0.75, 0.25], 'mod_order', 4, 'txGain', 50, 'cfo_inject_hz', 0, ...
                'uav_speed', staticSpd, 'nodec_mode', 'jammer', 'jammer_type', jamTypes{jt}, 'jsr_db', jsrs(jv));
            pt = eval_campaign_point(ptCfg, cyclesPerPt, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
            if jt == 1 && jv == 1
                reg6 = repmat(pt, numel(jamTypes), numel(jsrs));
            else
                reg6(jt, jv) = pt;
            end
        end
    end
    campaign.reg6_jammer = struct('jamTypes', {jamTypes}, 'jsr_db', jsrs, 'points', reg6);

    %% Regime 7: Extended Stability Soak & Eve Threat Breakdown
    fprintf('\n[Regime 7/7] Continuous Soak Stability (%d cycles = %d frames)\n', ...
        soakCycles, soakCycles * initBdl.nFrames);
    cmdCounter = cmdCounter + 1;
    ptSoak = struct('label', 'SoakBaseline', 'beta_ani', 0.15, 'alpha_noma', [0.75, 0.25], ...
        'mod_order', 4, 'txGain', 50, 'cfo_inject_hz', 0, 'uav_speed', staticSpd, ...
        'nodec_mode', 'eve', 'jammer_type', 'barrage', 'jsr_db', 0);
    reg7 = eval_campaign_point(ptSoak, soakCycles, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdCounter);
    campaign.reg7_stability = reg7;

    ts = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    matStamped = fullfile(resDir, sprintf('campaign_results_%s.mat', ts));
    matLatest  = fullfile(resDir, 'latest_campaign_results.mat');
    save(matStamped, 'campaign');
    save(matLatest, 'campaign');

    rxDev.release();
    ctrlBus.close();
    ackBus.close();
    fprintf('\n[CAMPAIGN] Complete. Saved -> %s\n', matLatest);
end

function ptOut = eval_campaign_point(ptCfg, nCycles, backendMode, rxDev, eveDev, ctrlBus, ackBus, lpRx, hwHosts, nets, zcThresh, cmdId)
    hilSpeed = ifelse_cm(strcmp(backendMode, 'hw'), ptCfg.uav_speed, 0);
    txBundle = build_tx_cycle(ptCfg.beta_ani, ptCfg.alpha_noma, ptCfg.mod_order, struct(), hilSpeed, 0);

    latestEvePre = [];
    if strcmp(backendMode, 'hw')
        txMsg = struct('cmd', 'set_params', 'cmd_id', cmdId, ...
            'reply_host', hwHosts.rx_host, 'reply_port', ackBus.port, ...
            'txGain', ptCfg.txGain, 'beta_ani', ptCfg.beta_ani, ...
            'alpha_noma', ptCfg.alpha_noma, 'mod_order', ptCfg.mod_order, ...
            'cfo_inject_hz', ptCfg.cfo_inject_hz, 'uav_speed_mps', hilSpeed, 'paused', false);
        eveMsg = struct('cmd', 'set_params', 'cmd_id', cmdId, ...
            'reply_host', hwHosts.rx_host, 'reply_port', ackBus.port, ...
            'mode', ptCfg.nodec_mode, 'jammer_type', ptCfg.jammer_type, ...
            'jsr_db', ptCfg.jsr_db, 'beta_ani', ptCfg.beta_ani, ...
            'alpha_noma', ptCfg.alpha_noma, 'mod_order', ptCfg.mod_order, ...
            'max_frames_per_cycle', txBundle.nFrames);

        ackBus.poll(); % drain prior ACKs
        ackTxOk = false; ackEveOk = false;
        tAckStart = tic;
        lastRetry = -1;
        while toc(tAckStart) < 5.0 && ~(ackTxOk && ackEveOk)
            elapsed = toc(tAckStart);
            if lastRetry < 0 || (elapsed - lastRetry) >= 0.5
                if ~ackTxOk,  ctrlBus.send(txMsg,  hwHosts.tx_host,  lpRx.tx_ctrl_port); end
                if ~ackEveOk, ctrlBus.send(eveMsg, hwHosts.eve_host, lpRx.eve_ctrl_port); end
                lastRetry = elapsed;
            end
            acks = ackBus.poll();
            for a = 1:numel(acks)
                ak = acks{a};
                if isstruct(ak) && isfield(ak, 'ack') && ak.ack && isfield(ak, 'cmd_id') && ak.cmd_id == cmdId
                    if isfield(ak, 'role') && strcmpi(char(string(ak.role)), 'tx'),  ackTxOk  = true; end
                    if isfield(ak, 'role') && strcmpi(char(string(ak.role)), 'eve'), ackEveOk = true; end
                end
            end
            if ~(ackTxOk && ackEveOk), pause(0.02); end
        end
        if ~(ackTxOk && ackEveOk)
            warning('run_campaign_master:AckTimeout', ...
                'Handshake timeout on %s (cmd_id=%d, txAck=%d, eveAck=%d). Proceeding cautiously.', ...
                ptCfg.label, cmdId, ackTxOk, ackEveOk);
        end
        ctrlBus.poll(); % flush stale Eve telemetry generated before new config ACK

        % Wait up to 1.5 s for first fresh Eve telemetry packet stamped with matching cmd_id
        if ~strcmpi(ptCfg.nodec_mode, 'jammer')
            tWaitEve = tic;
            gotMatchedEve = false;
            while toc(tWaitEve) < 1.5 && ~gotMatchedEve
                preMsgs = ctrlBus.poll();
                for pm = 1:numel(preMsgs)
                    pmMsg = preMsgs{pm};
                    if isstruct(pmMsg) && isfield(pmMsg, 'cmd_id') && isequal(pmMsg.cmd_id, cmdId) && isfield(pmMsg, 'mode')
                        latestEvePre = pmMsg;
                        gotMatchedEve = true;
                        break;
                    end
                end
                if ~gotMatchedEve, pause(0.02); end
            end
        end
    end

    dns = {'zf', 'lmmse', 'jml', 'deep'};
    cycVec = struct();
    for i = 1:numel(dns)
        d = dns{i};
        cycVec.(['ber_u1_' d])  = zeros(1, nCycles);
        cycVec.(['ber_u2_' d])  = zeros(1, nCycles);
        cycVec.(['gmi_sum_' d]) = zeros(1, nCycles);
        cycVec.(['goodput_' d]) = zeros(1, nCycles);
        cycVec.(['sec_gap_' d]) = NaN(1, nCycles);
        cycVec.(['est_' d])     = NaN(1, nCycles);
        cycVec.(['sop_' d])     = NaN(1, nCycles);
    end
    cycVec.r_eve_u1  = NaN(1, nCycles);
    cycVec.r_eve_u2  = NaN(1, nCycles);
    cycVec.r_eve_sum = NaN(1, nCycles);
    cycVec.eve_gmi_u1_dec = NaN(1, 4);
    cycVec.eve_gmi_u2_dec = NaN(1, 4);
    cycVec.syncRate  = zeros(1, nCycles);
    cycVec.evm_u1_dB = zeros(1, nCycles);
    cycVec.evm_u2_dB = zeros(1, nCycles);
    cycVec.overruns  = 0;

    eveAcc = zeros(2, 4);
    evePerDecCnt = 0;
    jamActive = strcmpi(ptCfg.nodec_mode, 'jammer');
    if jamActive
        latestEve = struct('mode', 'jammer', 'jammer_type', ptCfg.jammer_type, ...
            'jsr_db', ptCfg.jsr_db, 'gmi_eve_u1', NaN, 'gmi_eve_u2', NaN, 'gmi_eve_sum', NaN, 'stale', false);
    elseif ~isempty(latestEvePre)
        latestEve = latestEvePre;
        latestEve.stale = false;
    else
        latestEve = struct('mode', 'offline', 'gmi_eve_u1', NaN, 'gmi_eve_u2', NaN, 'gmi_eve_sum', NaN, 'stale', true);
    end

    for c = 1:nCycles
        if strcmp(backendMode, 'sim')
            simOpts = struct('txGain', ptCfg.txGain, 'rxGain', lpRx.rxGain, ...
                'uav_speed', ptCfg.uav_speed, 'cfo_inject_hz', ptCfg.cfo_inject_hz, ...
                'mod_order', ptCfg.mod_order, 'jam_active', jamActive, ...
                'jammer_type', ptCfg.jammer_type, 'jsr_db', ptCfg.jsr_db);

            if ~jamActive
                rxEve = eveDev.step(txBundle.txFullCycle, simOpts);
                eveCyc = process_rx_cycle(rxEve, [], txBundle, nets, struct( ...
                    'zc_thresh', zcThresh, 'blind_eve', true, 'max_frames_per_cycle', txBundle.nFrames));
                em = eveCyc.metrics;
                latestEve = struct('mode', 'eve', 'stale', false, ...
                    'gmi_eve_u1', max([em.gmi_u1_zf, em.gmi_u1_lmmse, em.gmi_u1_jml, em.gmi_u1_deep]), ...
                    'gmi_eve_u2', max([em.gmi_u2_zf, em.gmi_u2_lmmse, em.gmi_u2_jml, em.gmi_u2_deep]));
                latestEve.gmi_eve_sum = latestEve.gmi_eve_u1 + latestEve.gmi_eve_u2;
                eveAcc = eveAcc + [em.gmi_u1_zf, em.gmi_u1_lmmse, em.gmi_u1_jml, em.gmi_u1_deep; ...
                                   em.gmi_u2_zf, em.gmi_u2_lmmse, em.gmi_u2_jml, em.gmi_u2_deep];
                evePerDecCnt = evePerDecCnt + 1;
            end
            [ch1_u2, ch2_u1, ov] = rxDev.step(txBundle.txFullCycle, simOpts);
        else
            msgs = ctrlBus.poll();
            for m = 1:numel(msgs)
                msg = msgs{m};
                if isstruct(msg) && isfield(msg, 'mode') && ...
                        (~isfield(msg, 'cmd_id') || isequal(msg.cmd_id, cmdId))
                    latestEve = msg;
                    latestEve.stale = false;
                    if strcmpi(char(string(msg.mode)), 'eve') && isfield(msg, 'gmi_u1_deep') && isfield(msg, 'gmi_u1_lmmse')
                        eveAcc = eveAcc + [msg.gmi_u1_zf, msg.gmi_u1_lmmse, msg.gmi_u1_jml, msg.gmi_u1_deep; ...
                                           msg.gmi_u2_zf, msg.gmi_u2_lmmse, msg.gmi_u2_jml, msg.gmi_u2_deep];
                        evePerDecCnt = evePerDecCnt + 1;
                    end
                end
            end
            [ch1_u2, ch2_u1, ov] = rxDev.step();
        end

        bobCyc = process_rx_cycle(ch1_u2, ch2_u1, txBundle, nets, struct( ...
            'zc_thresh', zcThresh, 'blind_eve', false, 'eveStats', latestEve, ...
            'max_frames_per_cycle', txBundle.nFrames));
        bm = bobCyc.metrics;

        for i = 1:numel(dns)
            d = dns{i};
            cycVec.(['ber_u1_' d])(c)  = bm.(['ber_u1_' d]);
            cycVec.(['ber_u2_' d])(c)  = bm.(['ber_u2_' d]);
            cycVec.(['gmi_sum_' d])(c) = bm.(['gmi_sum_' d]);
            cycVec.(['goodput_' d])(c) = bm.(['goodput_' d]);
            cycVec.(['sec_gap_' d])(c) = bm.(['sec_gap_' d]);
            cycVec.(['est_' d])(c)     = bm.(['est_' d]);
            cycVec.(['sop_' d])(c)     = bm.(['sop_' d]);
        end
        cycVec.r_eve_u1(c)  = bm.r_eve_u1;
        cycVec.r_eve_u2(c)  = bm.r_eve_u2;
        cycVec.r_eve_sum(c) = bm.r_eve_sum;
        cycVec.syncRate(c)  = bobCyc.syncRate;
        cycVec.evm_u1_dB(c) = bm.evm_u1_dB;
        cycVec.evm_u2_dB(c) = bm.evm_u2_dB;
        cycVec.overruns     = cycVec.overruns + ov;
    end

    if ~jamActive && evePerDecCnt > 0
        cycVec.eve_gmi_u1_dec = eveAcc(1, :) / evePerDecCnt;
        cycVec.eve_gmi_u2_dec = eveAcc(2, :) / evePerDecCnt;
    end

    ptOut = summarize_point(ptCfg.label, ptCfg, cycVec);
    if isnan(ptOut.sec_gap_deep_mean)
        secStr = sprintf('Goodput=%.3f | Gap=N/A (Jam)', ptOut.goodput_deep_mean);
    else
        secStr = sprintf('Gap=%.3f | SOP=%.2f', ptOut.sec_gap_deep_mean, ptOut.sop_deep_mean);
    end
    fprintf('  %-14s | Sync=%.0f%% | U2 BER(ZF/LM/JM/DP)=%.4f/%.4f/%.4f/%.4f | GMI_Deep=%.3f | %s\n', ...
        ptCfg.label, 100*ptOut.syncRate_mean, ...
        ptOut.ber_u2_zf_mean, ptOut.ber_u2_lmmse_mean, ptOut.ber_u2_jml_mean, ptOut.ber_u2_deep_mean, ...
        ptOut.gmi_sum_deep_mean, secStr);
end

function s = summarize_point(label, cfg, cycVec)
    s = struct('label', label, 'cfg', cfg, 'cycles', cycVec);
    flds = fieldnames(cycVec);
    nonNegPrefixes = {'ber_', 'bler_', 'gmi_', 'goodput_', 'sec_gap_', 'est_', 'sop_', 'r_eve_', 'syncRate'};
    for i = 1:numel(flds)
        fn = flds{i};
        v = cycVec.(fn);
        if isnumeric(v) && isvector(v) && numel(v) > 1 && ~ismember(fn, {'eve_gmi_u1_dec', 'eve_gmi_u2_dec'})
            vf = v(isfinite(v));
            n  = numel(vf);
            if n == 0
                s.([fn '_mean']) = NaN;
                s.([fn '_ci95']) = NaN;
                s.([fn '_lo95']) = NaN;
                s.([fn '_hi95']) = NaN;
            else
                mu = mean(vf);
                tCrit = get_tcrit_95(n);
                ci95 = tCrit * std(vf, 0) / sqrt(n);
                isNonNeg = any(cellfun(@(p) startsWith(fn, p), nonNegPrefixes));
                lo = ifelse_cm(isNonNeg, max(0, mu - ci95), mu - ci95);
                s.([fn '_mean']) = mu;
                s.([fn '_ci95']) = ci95;
                s.([fn '_lo95']) = lo;
                s.([fn '_hi95']) = mu + ci95;
            end
        else
            s.(fn) = v;
        end
    end
end

function tc = get_tcrit_95(n)
    dof = max(n - 1, 1);
    if ~isempty(which('tinv'))
        tc = tinv(0.975, dof);
    else
        % Exact fallback table for small dof if Statistics Toolbox missing
        tbl = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, ...
               2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086];
        if dof <= numel(tbl)
            tc = tbl(dof);
        else
            tc = 1.96 + 2.372 / dof;
        end
    end
end

function h = get_host_cm(lp, key, defVal)
    h = defVal;
    if isfield(lp, 'hw_hosts') && isstruct(lp.hw_hosts) && isfield(lp.hw_hosts, key)
        h = char(string(lp.hw_hosts.(key)));
    end
end

function out = ifelse_cm(cond, a, b)
    if cond, out = a; else, out = b; end
end

function val = get_opt_cm(s, name, defaultVal)
    if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end
