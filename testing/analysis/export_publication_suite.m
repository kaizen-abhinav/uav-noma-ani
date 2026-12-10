function pubStats = export_publication_suite(campaignMatPath)
% EXPORT_PUBLICATION_SUITE Generates 6 IEEE-style light-theme vector PDFs
% + 600-DPI PNGs and results_table.tex with Student-t 95% CIs (lower bounds
% clamped >= 0 for non-negative metrics, NaN secrecy values formatted as '--').

    anDir       = fileparts(mfilename('fullpath'));
    testingRoot = fileparts(anDir);
    repoRoot    = fileparts(testingRoot);
    addpath(repoRoot, genpath(testingRoot));

    if nargin < 1 || isempty(campaignMatPath)
        campaignMatPath = fullfile(testingRoot, 'results', 'latest_campaign_results.mat');
    end
    if ~isfile(campaignMatPath)
        error('export_publication_suite:MissingMat', 'Campaign file not found: %s', campaignMatPath);
    end
    ld = load(campaignMatPath, 'campaign');
    camp = ld.campaign;

    figDir = fullfile(testingRoot, 'results', 'figures');
    if ~exist(figDir, 'dir'), mkdir(figDir); end

    set(0, 'DefaultAxesFontName', 'Times New Roman', 'DefaultAxesFontSize', 10);

    cZf   = [0.45 0.45 0.45];
    cLm   = [0.88 0.60 0.08];
    cJml  = [0.00 0.447 0.741];
    cDeep = [0.13 0.55 0.13];
    cEve  = [0.82 0.16 0.16];
    cSec  = [0.494 0.184 0.556];

    exportedFiles = {};

    %% PubFig 1: Secrecy Gap, Bob/Eve GMI, EST & SOP vs beta_ani (Student-t 95% CI)
    f1 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1050 430], 'Visible', 'off');
    tl1 = tiledlayout(f1, 1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
    x1 = camp.reg1_beta.x;
    pts1 = camp.reg1_beta.points;

    ax = nexttile(tl1, 1); hold(ax, 'on');
    plot_ci_band_asym(ax, x1, extract_vec(pts1, 'gmi_sum_deep_mean'), extract_vec(pts1, 'gmi_sum_deep_lo95'), extract_vec(pts1, 'gmi_sum_deep_hi95'), cDeep, '-', 'o', 'Bob Deep-SIC GMI');
    plot_ci_band_asym(ax, x1, extract_vec(pts1, 'gmi_sum_jml_mean'),  extract_vec(pts1, 'gmi_sum_jml_lo95'),  extract_vec(pts1, 'gmi_sum_jml_hi95'),  cJml,  '--', 's', 'Bob Joint-ML GMI');
    plot_ci_band_asym(ax, x1, extract_vec(pts1, 'r_eve_sum_mean'),    extract_vec(pts1, 'r_eve_sum_lo95'),    extract_vec(pts1, 'r_eve_sum_hi95'),    cEve,  ':', '^', 'Blind Eve Best GMI');
    plot_ci_band_asym(ax, x1, extract_vec(pts1, 'sec_gap_deep_mean'), extract_vec(pts1, 'sec_gap_deep_lo95'), extract_vec(pts1, 'sec_gap_deep_hi95'), cSec,  '-.', 'd', 'Secrecy Gap');
    grid(ax, 'on'); xlabel(ax, 'Keyed AN Power Fraction \beta_{ANI}'); ylabel(ax, 'Rate (bps/Hz)');
    title(ax, '(a) Sum GMI & Secrecy Gap (95% t-CI)'); legend(ax, 'Location', 'best', 'FontSize', 8);

    ax = nexttile(tl1, 2); hold(ax, 'on');
    yyaxis(ax, 'left');
    estD = extract_vec(pts1, 'est_deep_mean'); estDLo = extract_vec(pts1, 'est_deep_lo95'); estDHi = extract_vec(pts1, 'est_deep_hi95');
    estJ = extract_vec(pts1, 'est_jml_mean');  estJLo = extract_vec(pts1, 'est_jml_lo95');  estJHi = extract_vec(pts1, 'est_jml_hi95');
    errorbar(ax, x1, estD, estD - estDLo, estDHi - estD, '-o', 'Color', cDeep, 'LineWidth', 1.6, 'MarkerFaceColor', cDeep, 'DisplayName', 'EST (Deep-SIC)');
    errorbar(ax, x1, estJ, estJ - estJLo, estJHi - estJ, '--s', 'Color', cJml, 'LineWidth', 1.3, 'DisplayName', 'EST (Joint-ML)');
    ylabel(ax, 'Effective Secrecy Throughput (bps/Hz)');
    yyaxis(ax, 'right');
    plot(ax, x1, extract_vec(pts1, 'sop_deep_mean'), ':^', 'Color', cEve, 'LineWidth', 1.5, 'DisplayName', 'SOP (Deep-SIC)');
    ylabel(ax, 'Secrecy Outage Probability (SOP)'); ylim(ax, [0 1.05]);
    grid(ax, 'on'); xlabel(ax, 'Keyed AN Power Fraction \beta_{ANI}');
    title(ax, '(b) Effective Secrecy Throughput & SOP'); legend(ax, 'Location', 'best', 'FontSize', 8);
    exportedFiles = [exportedFiles, export_pair(f1, figDir, 'PubFig1_SecrecyGap_and_SOP_vs_Beta')];
    close(f1);

    %% PubFig 2: Receiver Hierarchy vs TX Gain (BER U1/U2 + Sum GMI)
    f2 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1120 430], 'Visible', 'off');
    tl2 = tiledlayout(f2, 1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
    x2 = camp.reg2_txgain.x;
    pts2 = camp.reg2_txgain.points;

    ax = nexttile(tl2, 1); hold(ax, 'on');
    semilogy(ax, x2, max(extract_vec(pts2, 'ber_u2_zf_mean'), 1e-4),    '--o', 'Color', cZf,   'LineWidth', 1.2, 'DisplayName', '1-Tap ZF (U_2)');
    semilogy(ax, x2, max(extract_vec(pts2, 'ber_u2_lmmse_mean'), 1e-4), '-.s', 'Color', cLm,   'LineWidth', 1.3, 'DisplayName', 'LMMSE Hard-SIC (U_2)');
    semilogy(ax, x2, max(extract_vec(pts2, 'ber_u2_jml_mean'), 1e-4),   ':^',  'Color', cJml,  'LineWidth', 1.5, 'DisplayName', 'LMMSE+DD-CFO Joint-ML (U_2)');
    semilogy(ax, x2, max(extract_vec(pts2, 'ber_u2_deep_mean'), 1e-4),  '-d',  'Color', cDeep, 'LineWidth', 1.7, 'MarkerFaceColor', cDeep, 'DisplayName', 'Deep-SIC (U_2)');
    semilogy(ax, x2, max(extract_vec(pts2, 'ber_u1_deep_mean'), 1e-4),  '-.*', 'Color', cSec,  'LineWidth', 1.2, 'DisplayName', 'Deep-SIC (U_1 Weak)');
    set(ax, 'YScale', 'log'); ylim(ax, [1e-4 0.6]);
    grid(ax, 'on'); xlabel(ax, 'TX Gain (dB)'); ylabel(ax, 'Bit Error Rate (BER)');
    title(ax, '(a) QPSK Decoder Hierarchy vs. TX Gain'); legend(ax, 'Location', 'southwest', 'FontSize', 7.5);

    ax = nexttile(tl2, 2); hold(ax, 'on');
    plot_ci_band_asym(ax, x2, extract_vec(pts2, 'gmi_sum_zf_mean'),    extract_vec(pts2, 'gmi_sum_zf_lo95'),    extract_vec(pts2, 'gmi_sum_zf_hi95'),    cZf,   '--', 'o', '1-Tap ZF');
    plot_ci_band_asym(ax, x2, extract_vec(pts2, 'gmi_sum_lmmse_mean'), extract_vec(pts2, 'gmi_sum_lmmse_lo95'), extract_vec(pts2, 'gmi_sum_lmmse_hi95'), cLm,   '-.', 's', 'LMMSE Hard-SIC');
    plot_ci_band_asym(ax, x2, extract_vec(pts2, 'gmi_sum_jml_mean'),   extract_vec(pts2, 'gmi_sum_jml_lo95'),   extract_vec(pts2, 'gmi_sum_jml_hi95'),   cJml,  ':',  '^', 'DD-CFO Joint-ML');
    plot_ci_band_asym(ax, x2, extract_vec(pts2, 'gmi_sum_deep_mean'),  extract_vec(pts2, 'gmi_sum_deep_lo95'),  extract_vec(pts2, 'gmi_sum_deep_hi95'),  cDeep, '-',  'd', 'Deep-SIC');
    grid(ax, 'on'); xlabel(ax, 'TX Gain (dB)'); ylabel(ax, 'Sum GMI (bps/Hz)'); ylim(ax, [0 4.2]);
    title(ax, '(b) Sum Empirical GMI with 95% t-CI'); legend(ax, 'Location', 'southeast', 'FontSize', 8);
    exportedFiles = [exportedFiles, export_pair(f2, figDir, 'PubFig2_ReceiverHierarchy_QPSK_vs_TXGain')];
    close(f2);

    %% PubFig 3: Modulation & NOMA Alpha Split Comparison
    f3 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1050 430], 'Visible', 'off');
    tl3 = tiledlayout(f3, 1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
    lbl3 = camp.reg3_mod_alpha.labels;
    pts3 = camp.reg3_mod_alpha.points;
    n3 = numel(pts3);

    ax = nexttile(tl3, 1);
    gmiMat = [extract_vec(pts3, 'gmi_sum_zf_mean')', extract_vec(pts3, 'gmi_sum_lmmse_mean')', ...
              extract_vec(pts3, 'gmi_sum_jml_mean')', extract_vec(pts3, 'gmi_sum_deep_mean')'];
    b3 = bar(ax, 1:n3, gmiMat);
    b3(1).FaceColor = cZf; b3(2).FaceColor = cLm; b3(3).FaceColor = cJml; b3(4).FaceColor = cDeep;
    set(ax, 'XTick', 1:n3, 'XTickLabel', lbl3); xtickangle(ax, 12);
    grid(ax, 'on'); ylabel(ax, 'Empirical Sum GMI (bps/Hz)');
    title(ax, '(a) Sum GMI Across Splits & 16-QAM'); legend(ax, {'ZF', 'LMMSE', 'Joint-ML', 'Deep-SIC'}, 'Location', 'northwest', 'FontSize', 7.5);

    ax = nexttile(tl3, 2);
    berMat = max([extract_vec(pts3, 'ber_u2_zf_mean')', extract_vec(pts3, 'ber_u2_lmmse_mean')', ...
                  extract_vec(pts3, 'ber_u2_jml_mean')', extract_vec(pts3, 'ber_u2_deep_mean')'], 1e-4);
    b3b = bar(ax, 1:n3, berMat);
    b3b(1).FaceColor = cZf; b3b(2).FaceColor = cLm; b3b(3).FaceColor = cJml; b3b(4).FaceColor = cDeep;
    set(ax, 'XTick', 1:n3, 'XTickLabel', lbl3, 'YScale', 'log'); xtickangle(ax, 12); ylim(ax, [1e-4 0.6]);
    grid(ax, 'on'); ylabel(ax, 'Strong User U_2 BER');
    title(ax, '(b) U_2 SIC Error Comparison');
    exportedFiles = [exportedFiles, export_pair(f3, figDir, 'PubFig3_Modulation_and_AlphaSplit_Comparison')];
    close(f3);

    %% PubFig 4: Residual CFO & Doppler Mobility Resilience
    f4 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1080 430], 'Visible', 'off');
    tl4 = tiledlayout(f4, 1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
    x4a = camp.reg4_cfo.x; pts4a = camp.reg4_cfo.points;
    x4b = camp.reg5_doppler.x; pts4b = camp.reg5_doppler.points;

    ax = nexttile(tl4, 1); hold(ax, 'on');
    semilogy(ax, x4a, max(extract_vec(pts4a, 'ber_u2_zf_mean'), 1e-4),    '--o', 'Color', cZf,   'LineWidth', 1.2, 'DisplayName', '1-Tap ZF');
    semilogy(ax, x4a, max(extract_vec(pts4a, 'ber_u2_lmmse_mean'), 1e-4), '-.s', 'Color', cLm,   'LineWidth', 1.3, 'DisplayName', 'LMMSE Hard-SIC');
    semilogy(ax, x4a, max(extract_vec(pts4a, 'ber_u2_jml_mean'), 1e-4),   ':^',  'Color', cJml,  'LineWidth', 1.5, 'DisplayName', 'DD-CFO Joint-ML');
    semilogy(ax, x4a, max(extract_vec(pts4a, 'ber_u2_deep_mean'), 1e-4),  '-d',  'Color', cDeep, 'LineWidth', 1.7, 'DisplayName', 'Deep-SIC');
    set(ax, 'YScale', 'log'); ylim(ax, [1e-4 0.6]);
    grid(ax, 'on'); xlabel(ax, 'Injected Residual CFO (Hz)'); ylabel(ax, 'U_2 BER');
    title(ax, '(a) Residual CFO Stress Resilience'); legend(ax, 'Location', 'southeast', 'FontSize', 7.5);

    ax = nexttile(tl4, 2); hold(ax, 'on');
    plot_ci_band_asym(ax, x4b, extract_vec(pts4b, 'gmi_sum_zf_mean'),    extract_vec(pts4b, 'gmi_sum_zf_lo95'),    extract_vec(pts4b, 'gmi_sum_zf_hi95'),    cZf,   '--', 'o', '1-Tap ZF');
    plot_ci_band_asym(ax, x4b, extract_vec(pts4b, 'gmi_sum_lmmse_mean'), extract_vec(pts4b, 'gmi_sum_lmmse_lo95'), extract_vec(pts4b, 'gmi_sum_lmmse_hi95'), cLm,   '-.', 's', 'LMMSE Hard-SIC');
    plot_ci_band_asym(ax, x4b, extract_vec(pts4b, 'gmi_sum_jml_mean'),   extract_vec(pts4b, 'gmi_sum_jml_lo95'),   extract_vec(pts4b, 'gmi_sum_jml_hi95'),   cJml,  ':',  '^', 'DD-CFO Joint-ML');
    plot_ci_band_asym(ax, x4b, extract_vec(pts4b, 'gmi_sum_deep_mean'),  extract_vec(pts4b, 'gmi_sum_deep_lo95'),  extract_vec(pts4b, 'gmi_sum_deep_hi95'),  cDeep, '-',  'd', 'Deep-SIC');
    grid(ax, 'on'); xlabel(ax, 'UAV Mobility Velocity v (m/s)'); ylabel(ax, 'Sum Empirical GMI (bps/Hz)');
    dopTitle = '(b) Jakes LTV Doppler Resilience (95% t-CI)';
    if isfield(camp.meta, 'dopplerMode') && contains(camp.meta.dopplerMode, 'HIL')
        dopTitle = '(b) TX-Emulated Jakes Doppler (HIL, 95% t-CI)';
    end
    title(ax, dopTitle); legend(ax, 'Location', 'southwest', 'FontSize', 7.5);
    exportedFiles = [exportedFiles, export_pair(f4, figDir, 'PubFig4_CFO_and_Doppler_Resilience')];
    close(f4);

    %% PubFig 5: Active Jammer Vulnerability vs JSR Matrix (Plots Goodput + BER; no fake secrecy)
    f5 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1050 430], 'Visible', 'off');
    tl5 = tiledlayout(f5, 1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
    jsrs = camp.reg6_jammer.jsr_db;
    jTypes = camp.reg6_jammer.jamTypes;
    pts6 = camp.reg6_jammer.points;
    jCols = {cJml, cEve, cSec};

    ax = nexttile(tl5, 1); hold(ax, 'on');
    for jt = 1:numel(jTypes)
        yGp  = extract_vec(pts6(jt, :), 'goodput_deep_mean');
        yLo  = extract_vec(pts6(jt, :), 'goodput_deep_lo95');
        yHi  = extract_vec(pts6(jt, :), 'goodput_deep_hi95');
        plot_ci_band_asym(ax, jsrs, yGp, yLo, yHi, jCols{jt}, '-', 'o', ['Jammer: ' strrep(jTypes{jt}, '_', '\_')]);
    end
    grid(ax, 'on'); xlabel(ax, 'Jammer-to-Signal Ratio JSR (dB)'); ylabel(ax, 'Reliable Bob Goodput (bps/Hz)');
    title(ax, '(a) Reliable Goodput Under Active Jamming (SecGap=N/A)'); legend(ax, 'Location', 'northeast', 'FontSize', 8);

    ax = nexttile(tl5, 2); hold(ax, 'on');
    for jt = 1:numel(jTypes)
        yBer = max(extract_vec(pts6(jt, :), 'ber_u2_deep_mean'), 1e-4);
        semilogy(ax, jsrs, yBer, '-s', 'Color', jCols{jt}, 'LineWidth', 1.5, 'DisplayName', ['Deep-SIC: ' strrep(jTypes{jt}, '_', '\_')]);
    end
    semilogy(ax, jsrs, max(extract_vec(pts6(1, :), 'ber_u2_zf_mean'), 1e-4), '--o', 'Color', cZf, 'LineWidth', 1.2, 'DisplayName', '1-Tap ZF (Barrage)');
    set(ax, 'YScale', 'log'); ylim(ax, [1e-4 0.6]);
    grid(ax, 'on'); xlabel(ax, 'JSR (dB)'); ylabel(ax, 'U_2 BER');
    title(ax, '(b) U_2 Jamming BER Sensitivity'); legend(ax, 'Location', 'southeast', 'FontSize', 7.5);
    exportedFiles = [exportedFiles, export_pair(f5, figDir, 'PubFig5_Jammer_Vulnerability_JSR_Matrix')];
    close(f5);

    %% PubFig 6: Stability Soak & Blind Eve Decoder Threat Breakdown
    f6 = figure('Theme', 'light', 'Color', 'w', 'Position', [80 80 1050 430], 'Visible', 'off');
    tl6 = tiledlayout(f6, 1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
    pt7 = camp.reg7_stability;
    cAx = 1:numel(pt7.cycles.gmi_sum_deep);

    ax = nexttile(tl6, 1); hold(ax, 'on');
    plot(ax, cAx, pt7.cycles.gmi_sum_deep, '-',  'Color', cDeep, 'LineWidth', 1.4, 'DisplayName', 'Bob Deep-SIC');
    plot(ax, cAx, pt7.cycles.gmi_sum_jml,  '--', 'Color', cJml,  'LineWidth', 1.2, 'DisplayName', 'Bob Joint-ML');
    if any(isfinite(pt7.cycles.r_eve_sum))
        plot(ax, cAx, pt7.cycles.r_eve_sum,    ':',  'Color', cEve, 'LineWidth', 1.4, 'DisplayName', 'Blind Eve (Max Decoder)');
        plot(ax, cAx, pt7.cycles.sec_gap_deep, '-.', 'Color', cSec, 'LineWidth', 1.4, 'DisplayName', 'Secrecy Gap');
    end
    grid(ax, 'on'); xlabel(ax, 'Soak Cycle Index (50 frames/cycle)'); ylabel(ax, 'Rate (bps/Hz)');
    title(ax, '(a) Multi-Cycle Stability & Overrun-Free Hold'); legend(ax, 'Location', 'best', 'FontSize', 7.5);

    ax = nexttile(tl6, 2);
    decLabels = {'1-Tap ZF', 'LMMSE', 'Joint-ML', 'Deep-SIC'};
    bobSum = [pt7.gmi_sum_zf_mean, pt7.gmi_sum_lmmse_mean, pt7.gmi_sum_jml_mean, pt7.gmi_sum_deep_mean];
    eveSum = pt7.cycles.eve_gmi_u1_dec + pt7.cycles.eve_gmi_u2_dec;
    if all(isfinite(eveSum))
        b6 = bar(ax, 1:4, [bobSum(:), eveSum(:)]);
        b6(1).FaceColor = cDeep; b6(2).FaceColor = cEve;
        legend(ax, {'Legitimate Bob (Keyed AN)', 'Blind Eve (No Key)'}, 'Location', 'northwest', 'FontSize', 8);
    else
        b6 = bar(ax, 1:4, bobSum(:));
        b6.FaceColor = cDeep;
        text(ax, 0.5, 0.92, 'Per-decoder Eve telemetry offline during soak', ...
            'Units', 'normalized', 'HorizontalAlignment', 'center', 'FontSize', 8, 'Color', cEve);
        legend(ax, {'Legitimate Bob (Keyed AN)'}, 'Location', 'northwest', 'FontSize', 8);
    end
    set(ax, 'XTick', 1:4, 'XTickLabel', decLabels);
    grid(ax, 'on'); ylabel(ax, 'Empirical Sum GMI (bps/Hz)');
    title(ax, '(b) Keyed Bob vs. Unkeyed Blind Eve Threat');
    exportedFiles = [exportedFiles, export_pair(f6, figDir, 'PubFig6_Stability_and_EveThreat_Summary')];
    close(f6);

    %% Export IEEE Booktabs LaTeX Table (results_table.tex)
    texPath = fullfile(testingRoot, 'results', 'results_table.tex');
    write_latex_summary_table(texPath, camp);

    pubStats = struct('figureFiles', {exportedFiles}, 'latexTable', texPath, 'figDir', figDir);
    fprintf('[EXPORT] Exported 6 light-theme PDF+PNG pairs and %s cleanly.\n', texPath);
end

function plot_ci_band_asym(ax, x, y, lo, hi, col, ls, mk, dispName)
    x = x(:)'; y = y(:)'; lo = lo(:)'; hi = hi(:)';
    ok = isfinite(x) & isfinite(y) & isfinite(lo) & isfinite(hi);
    if ~any(ok), return; end
    xk = x(ok); yk = y(ok); lok = lo(ok); hik = hi(ok);
    fill(ax, [xk, fliplr(xk)], [hik, fliplr(lok)], col, ...
        'FaceAlpha', 0.14, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(ax, xk, yk, [ls mk], 'Color', col, 'LineWidth', 1.5, 'MarkerSize', 5, 'DisplayName', dispName);
end

function v = extract_vec(pts, fld)
    v = arrayfun(@(s) double(s.(fld)), pts);
end

function files = export_pair(figH, figDir, baseName)
    pdfPath = fullfile(figDir, [baseName '.pdf']);
    pngPath = fullfile(figDir, [baseName '.png']);
    exportgraphics(figH, pdfPath, 'ContentType', 'vector');
    exportgraphics(figH, pngPath, 'Resolution', 600);
    files = {pdfPath, pngPath};
end

function write_latex_summary_table(texPath, camp)
    fid = fopen(texPath, 'w');
    cleaner = onCleanup(@() safe_fclose(fid)); %#ok<NASGU>

    fprintf(fid, '%% Auto-generated IEEE Summary Table with Student-t 95%% Confidence Intervals\n');
    fprintf(fid, '\\begin{table}[t]\n\\centering\n');
    fprintf(fid, '\\caption{7-Regime Physical-Layer Security Testbed Summary (Mean $\\pm$ 95\\%% t-CI; ``--'''' marks unavailable Eve secrecy during active jamming)}\n');
    fprintf(fid, '\\label{tab:testbed_7regime}\n');
    fprintf(fid, '\\resizebox{\\linewidth}{!}{%%\n');
    fprintf(fid, '\\begin{tabular}{llccccc}\n\\toprule\n');
    fprintf(fid, 'Regime & Operating Point & $U_2$ BER (Deep) & Sum GMI (Deep) & Eve GMI & Secrecy Gap & EST / Goodput \\\\\n\\midrule\n');

    p1  = pick_pt(camp.reg1_beta.points, 4);
    p2  = pick_pt(camp.reg2_txgain.points, 5);
    p3q = pick_pt(camp.reg3_mod_alpha.points, 1);
    p3m = pick_pt(camp.reg3_mod_alpha.points, 4);
    p4  = pick_pt(camp.reg4_cfo.points, 4);
    p5  = pick_pt(camp.reg5_doppler.points, 3);
    p6  = camp.reg6_jammer.points(2, 3);
    p7  = camp.reg7_stability;

    rows = { ...
        'R1: AN Split',   p1.label,  p1; ...
        'R2: TX Gain',    p2.label,  p2; ...
        'R3: QPSK Split', p3q.label, p3q; ...
        'R3: 16-QAM',     p3m.label, p3m; ...
        'R4: CFO Stress', p4.label,  p4; ...
        'R5: Doppler',    p5.label,  p5; ...
        'R6: Chirp Jam',  p6.label,  p6; ...
        'R7: Soak Hold',  p7.label,  p7};

    for r = 1:size(rows, 1)
        pt  = rows{r, 3};
        lbl = strrep(rows{r, 2}, '_', '\_');
        eveCell = fmt_ci(pt.r_eve_sum_mean, pt.r_eve_sum_ci95, '%.3f');
        gapCell = fmt_ci(pt.sec_gap_deep_mean, pt.sec_gap_deep_ci95, '%.3f');
        if isnan(pt.est_deep_mean)
            estCell = [fmt_ci(pt.goodput_deep_mean, pt.goodput_deep_ci95, '%.3f') ' (GP)'];
        else
            estCell = fmt_ci(pt.est_deep_mean, pt.est_deep_ci95, '%.3f');
        end
        fprintf(fid, '%s & %s & %s & %s & %s & %s & %s \\\\\n', ...
            rows{r, 1}, lbl, ...
            fmt_ci(pt.ber_u2_deep_mean, pt.ber_u2_deep_ci95, '%.4f'), ...
            fmt_ci(pt.gmi_sum_deep_mean, pt.gmi_sum_deep_ci95, '%.3f'), ...
            eveCell, gapCell, estCell);
    end

    fprintf(fid, '\\bottomrule\n\\end{tabular}}\n\\end{table}\n');
end

function s = fmt_ci(mu, ci, fmtSpec)
    if ~isfinite(mu) || ~isfinite(ci)
        s = '--';
    else
        s = sprintf(['$' fmtSpec ' \\pm ' fmtSpec '$'], mu, ci);
    end
end

function pt = pick_pt(pts, idx)
    pt = pts(min(idx, numel(pts)));
end

function safe_fclose(fid)
    if fid > 0
        try
            fclose(fid);
        catch
        end
    end
end
