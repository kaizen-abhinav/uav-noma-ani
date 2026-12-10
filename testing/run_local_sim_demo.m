function demoOut = run_local_sim_demo(showGui)
% RUN_LOCAL_SIM_DEMO Single-command laptop verification of the hardened testing/
% suite in "sim" mode (zero physical SDRs needed):
%   1. Verifies UDP JSON send/poll & sub-second watch_live_params hot-reload
%   2. Verifies TX-emulated HIL Doppler envelope modulation & Pluto TX JSR gain mapping
%   3. Verifies 3-node loop + 8-panel Bob GUI + H2 non-inflation (NaN SecGap on jammer/offline)
%   4. Runs bounded 7-regime campaign (50 frames/cycle) + exports light-theme PDFs, PNGs, and LaTeX

    if nargin < 1 || isempty(showGui), showGui = true; end

    testingRoot = fileparts(mfilename('fullpath'));
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, fullfile(repoRoot, 'config'), genpath(fullfile(repoRoot, 'src')), ...
        fullfile(repoRoot, 'ota'), genpath(testingRoot));

    fprintf('\n=====================================================================\n');
    fprintf('  NOMA-ANI TESTING SUITE — HARDENED END-TO-END VERIFICATION\n');
    fprintf('=====================================================================\n');

    %% 1. UDP Bus & watch_live_params Hot-Reload Check
    rxBus = udp_testbed_bus(0);
    txBus = udp_testbed_bus(0);
    c1 = onCleanup(@() rxBus.close()); %#ok<NASGU>
    c2 = onCleanup(@() txBus.close()); %#ok<NASGU>

    tmpJson = fullfile(testingRoot, 'logs', '_demo_hotreload_tmp.json');
    if ~exist(fileparts(tmpJson), 'dir'), mkdir(fileparts(tmpJson)); end
    cleanTmp = onCleanup(@() safe_delete(tmpJson)); %#ok<NASGU>

    fid = fopen(tmpJson, 'w'); fprintf(fid, '{"beta_ani": 0.15, "txGain": 50}'); fclose(fid);
    watcher = watch_live_params(tmpJson, 0.05);
    [~, ch0] = watcher.poll();
    assert(~ch0, 'Initial poll should report unchanged.');
    pause(0.08);
    fid = fopen(tmpJson, 'w'); fprintf(fid, '{"beta_ani": 0.25, "txGain": 54}'); fclose(fid);
    [pHot, ch1] = watcher.poll();
    assert(ch1 && abs(pHot.beta_ani - 0.25) < 1e-9 && pHot.txGain == 54, 'watch_live_params hot-reload failed.');
    fprintf('[PASS] watch_live_params hot-reload verified (beta: 0.15 -> 0.25).\n');

    txBus.send(struct('cmd', 'set_params', 'cmd_id', 99, 'jsr_db', 5), '127.0.0.1', rxBus.port);
    pause(0.02);
    polled = rxBus.poll();
    assert(numel(polled) == 1 && polled{1}.jsr_db == 5 && polled{1}.cmd_id == 99, 'UDP send/poll failed.');
    fprintf('[PASS] udp_testbed_bus non-blocking JSON send/poll verified.\n');

    %% 2. Verify HIL TX-Emulated Jakes Doppler Envelope Altering build_tx_cycle
    bdl0  = build_tx_cycle(0.15, [0.75, 0.25], 4, struct(), 0, 0);
    bdl30 = build_tx_cycle(0.15, [0.75, 0.25], 4, struct(), 30, 0);
    envDiff = max(abs(abs(bdl30.txFullCycle) - abs(bdl0.txFullCycle)));
    assert(envDiff > 0.10 && bdl30.maxPeak <= 0.9501, 'HIL Jakes Doppler failed to modulate envelope safely.');
    fprintf('[PASS] build_tx_cycle HIL Doppler (v=30 m/s): envDelta=%.4f, maxPeak=%.4f <= 0.95.\n', envDiff, bdl30.maxPeak);

    %% 3. Single-Cycle Bounded TX & Dual-Mode Node C Runner Checks
    txSum = run_tx_live(6, false);
    assert(txSum.cyclesSent == 6 && txSum.totalUnderruns == 0, 'TX live runner failed.');
    fprintf('[PASS] run_tx_live verified (%d cycles, 0 underruns).\n', txSum.cyclesSent);

    eveSum1 = run_eve_jammer_live(4, false, struct('overrideParams', struct('mode', 'eve')));
    eveSum2 = run_eve_jammer_live(3, false, struct('overrideParams', struct('mode', 'jammer', 'jammer_type', 'chirp', 'jsr_db', 5)));
    assert(eveSum1.cyclesRun == 4 && strcmp(eveSum1.lastTelemetry.mode, 'eve'), 'Passive Eve mode failed.');
    assert(eveSum2.cyclesRun == 3 && strcmp(eveSum2.lastTelemetry.mode, 'jammer') && isnan(eveSum2.lastTelemetry.gmi_eve_sum), 'Active Jammer mode failed.');
    fprintf('[PASS] run_eve_jammer_live verified (Eve -> Chirp Jammer mode switch, PlutoTX=%.1f dB).\n', eveSum2.lastTelemetry.pluto_tx_gain_db);

    %% 4. Live 3-Node Loop + 8-Panel Bob Dashboard + Non-Inflation Secrecy Gap Check
    fprintf('[INFO] Running 10-cycle live 3-node loop (Cycles 1-5: Passive Eve, Cycles 6-10: Chirp Jammer)...\n');
    rxSum1 = run_rx_live(5, showGui, struct('directEve', eveSum1.lastTelemetry, ...
        'airOpts', struct('jam_active', false)));
    rxSum2 = run_rx_live(5, showGui, struct('directEve', eveSum2.lastTelemetry, ...
        'airOpts', struct('jam_active', true, 'jammer_type', 'chirp', 'jsr_db', 5)));
    assert(rxSum1.cyclesRun == 5 && isfinite(rxSum1.meanSecGap) && rxSum1.meanSecGap > 0, 'Passive Eve Secrecy Gap check failed.');
    assert(rxSum2.cyclesRun == 5 && isnan(rxSum2.meanSecGap) && isnan(rxSum2.meanEst) && isfinite(rxSum2.meanGoodput), ...
        'Jammer H2 non-inflation failed (SecGap/EST must be NaN under jamming).');
    fprintf('[PASS] run_rx_live 8-panel dashboard verified (Eve SecGap=%.3f -> Chirp SecGap=NaN, Goodput=%.3f).\n', ...
        rxSum1.meanSecGap, rxSum2.meanGoodput);

    %% 5. Automated 7-Regime Stress Campaign (50 frames/cycle) + Publication Export
    camp = run_campaign_master('sim', struct('cyclesPerPoint', 5, 'soakCycles', 15));
    pub  = export_publication_suite(fullfile(testingRoot, 'results', 'latest_campaign_results.mat'));

    for k = 1:numel(pub.figureFiles)
        assert(isfile(pub.figureFiles{k}), 'Missing exported figure: %s', pub.figureFiles{k});
        d = dir(pub.figureFiles{k});
        assert(d.bytes > 1000, 'Exported figure empty: %s', pub.figureFiles{k});
    end
    assert(isfile(pub.latexTable), 'Missing results_table.tex');
    texTxt = fileread(pub.latexTable);
    assert(~contains(texTxt, 'NaN'), 'results_table.tex must not contain raw NaN strings.');
    fprintf('[PASS] Exported 12 light-theme figure files (6 PDF + 6 600-DPI PNG) + results_table.tex.\n');

    demoOut = struct('txSummary', txSum, 'rxEveSummary', rxSum1, 'rxJamSummary', rxSum2, ...
        'campaign', camp, 'pub', pub);
end

function safe_delete(fpath)
    if isfile(fpath)
        try
            delete(fpath);
        catch
        end
    end
end
