function [net, stats] = train_deepsic_rtx_streaming(p, totalFrames, batchSize)
% TRAIN_DEEPSIC_RTX_STREAMING Parallel CPU waveform synthesis + GPU streaming
% trainer for Dilated 1D-ResNet + SE Deep-SIC (QPSK and native 16-QAM).
% Uses unified params.cfo_hz_max, unified geometry, rx1+rx2 joint sampling,
% and extended 16-QAM SNR [6, 38] dB matching [10, 35] dB evaluation.

    if nargin < 1, p = get_sim_params(); end
    if nargin < 2, totalFrames = 512000; end
    if nargin < 3, batchSize = 512; end

    rng(p.seed + p.mod_order, 'twister');

    if isempty(gcp('nocreate')), parpool('local'); end
    g = gpuDevice;
    Np = p.n_pilot_syms; Nd = p.n_data_syms; nTot = Np + Nd;
    k_bps = log2(p.mod_order);

    net = build_deepsic_network(nTot, 7, k_bps);
    compInfo = compute_network_complexity(net);

    fprintf('=== RTX Streaming Training: Dilated 1D-ResNet + SE (%d-QAM) ===\n', p.mod_order);
    fprintf('  GPU: %s | Target Unique Frames: %d (Batch: %d)\n', g.Name, totalFrames, batchSize);
    fprintf('  Model Parameters: %d (%.1f KB FP16) | MACs: %.2fM | FLOPs: %.2fM\n', ...
        compInfo.nParams, compInfo.fp16_kb, compInfo.macs/1e6, compInfo.mflops);

    rng(p.seed + 500 + p.mod_order, 'twister');
    [XVal, YVal] = synth_deepsic_batch(p, 1024, p.seed + 500 + p.mod_order, 0);
    dlXVal = gpuArray(dlarray(XVal, 'SSCB'));

    nSteps = floor(totalFrames / batchSize);
    avgGrad = []; avgSqGrad = [];
    lrInit = 2e-3; lrMin = 5e-5;
    lossHist = zeros(1, nSteps);
    valBerU1Hist = [];
    valBerU2Hist = [];
    tStart = tic;

    for step = 1:nSteps
        [Xb, Yb] = synth_deepsic_batch(p, batchSize, p.seed + p.mod_order * 10000, step);
        dlX = gpuArray(dlarray(Xb, 'SSCB'));
        dlY = gpuArray(dlarray(Yb, 'SSCB'));
        lr = lrMin + 0.5 * (lrInit - lrMin) * (1 + cos(pi * (step - 1) / nSteps));
        [loss, grads] = dlfeval(@model_loss_fn, net, dlX, dlY, Np, k_bps);
        grads = dlupdate(@(gr) max(min(gr, 1.0), -1.0), grads);
        [net, avgGrad, avgSqGrad] = adamupdate(net, grads, avgGrad, avgSqGrad, step, lr);
        lossHist(step) = double(gather(extractdata(loss)));

        if mod(step, 50) == 0 || step == 1 || step == nSteps
            dlPredV = predict(net, dlXVal);
            yPV = gather(extractdata(dlPredV(:, Np+1:end, :, :)));
            yTV = YVal(:, Np+1:end, :, :);
            vBer1 = mean((yPV(:, :, 1:k_bps, :) > 0.5) ~= (yTV(:, :, 1:k_bps, :) > 0.5), 'all');
            vBer2 = mean((yPV(:, :, k_bps+1:end, :) > 0.5) ~= (yTV(:, :, k_bps+1:end, :) > 0.5), 'all');
            valBerU1Hist(end+1) = vBer1; %#ok<AGROW>
            valBerU2Hist(end+1) = vBer2; %#ok<AGROW>
            fprintf('  Step %4d/%4d (%6d frames) | LR: %.2e | Loss: %.4f | Val BER U1: %.4f U2: %.4f | %.1fs\n', ...
                step, nSteps, step * batchSize, lr, mean(lossHist(max(1,step-19):step)), vBer1, vBer2, toc(tStart));
        end
    end

    net = dlupdate(@gather, net);
    stats.mod_order    = p.mod_order;
    stats.lossHist     = lossHist;
    stats.valBerU1Hist = valBerU1Hist;
    stats.valBerU2Hist = valBerU2Hist;
    stats.totalFrames  = nSteps * batchSize;
    stats.nParams      = compInfo.nParams;
    stats.complexity   = compInfo;

    dataDir = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'results', 'data');
    if ~exist(dataDir, 'dir'), mkdir(dataDir); end
    if p.mod_order == 16
        matName = 'deepsic_net_16qam.mat';
    else
        matName = 'deepsic_net.mat';
    end
    save(fullfile(dataDir, matName), 'net', 'stats', 'p');
    fprintf('[OK] Saved Dilated 1D-ResNet+SE (%d-QAM) weights to %s\n', p.mod_order, fullfile(dataDir, matName));
end

function [loss, grads] = model_loss_fn(net, dlX, dlY, Np, k_bps)
    dlPred = forward(net, dlX);
    p1 = dlPred(:, Np+1:end, 1:k_bps, :);
    p2 = dlPred(:, Np+1:end, k_bps+1:end, :);
    y1 = dlY(:, Np+1:end, 1:k_bps, :);
    y2 = dlY(:, Np+1:end, k_bps+1:end, :);
    epsV = 1e-6;
    l1 = -mean(y1 .* log(p1 + epsV) + (1 - y1) .* log(1 - p1 + epsV), 'all');
    l2 = -mean(y2 .* log(p2 + epsV) + (1 - y2) .* log(1 - p2 + epsV), 'all');
    loss = 0.45 * l1 + 0.55 * l2;
    grads = dlgradient(loss, net.Learnables);
end
