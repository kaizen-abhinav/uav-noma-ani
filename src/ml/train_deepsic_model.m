function [net, trainStats] = train_deepsic_model(params, numFrames, numEpochs)
    if nargin < 2, numFrames = 20000; end
    if nargin < 3, numEpochs = 25; end
    rng(params.seed, 'twister');
    Np = params.n_pilot_syms;
    k_bps = log2(params.mod_order);

    fprintf('[ML] Generating %d regularized I/Q frames...\n', numFrames);
    [X_iq, Y_bits, metaInfo] = generate_iq_dataset(params, numFrames);

    nTrain = floor(0.85 * numFrames);
    XTrain = X_iq(:, :, :, 1:nTrain);
    YTrain = Y_bits(:, :, :, 1:nTrain);
    XVal   = X_iq(:, :, :, nTrain+1:end);
    YVal   = Y_bits(:, :, :, nTrain+1:end);

    lgraph = build_deepsic_network(params);
    net = dlnetwork(lgraph);

    miniBatch   = 128;
    baseLR      = 1.5e-3;
    numIterPerE = floor(nTrain / miniBatch);

    trailingAvg   = [];
    trailingAvgSq = [];
    valLossHist   = zeros(1, numEpochs);
    valBerU1Hist  = zeros(1, numEpochs);
    valBerU2Hist  = zeros(1, numEpochs);

    useGPU = canUseGPU();
    dlXVal = dlarray(XVal, 'SSCB');
    if useGPU, dlXVal = gpuArray(dlXVal); end

    iter = 0;
    for epoch = 1:numEpochs
        idxPerm = randperm(nTrain);
        learnRate = baseLR * 0.5 * (1 + cos(pi * (epoch - 1) / numEpochs));
        for b = 1:numIterPerE
            iter = iter + 1;
            bIdx = idxPerm((b-1)*miniBatch + 1 : b*miniBatch);
            dlX = dlarray(XTrain(:, :, :, bIdx), 'SSCB');
            dlY = dlarray(YTrain(:, :, :, bIdx), 'SSCB');
            if useGPU, dlX = gpuArray(dlX); dlY = gpuArray(dlY); end
            [loss, grads] = dlfeval(@modelLoss, net, dlX, dlY, Np, k_bps);
            grads = dlupdate(@(g) max(min(g, 1.0), -1.0), grads);
            [net, trailingAvg, trailingAvgSq] = adamupdate(net, grads, trailingAvg, trailingAvgSq, iter, learnRate);
        end

        dlYPredVal = predict(net, dlXVal);
        yPred = gather(extractdata(dlYPredVal(:, Np+1:end, :, :)));
        yTrue = YVal(:, Np+1:end, :, :);
        epsVal = 1e-6;
        bce = -mean(yTrue .* log(yPred + epsVal) + (1 - yTrue) .* log(1 - yPred + epsVal), 'all');
        berU1 = mean((yPred(:, :, 1:k_bps, :) > 0.5) ~= (yTrue(:, :, 1:k_bps, :) > 0.5), 'all');
        berU2 = mean((yPred(:, :, k_bps+1:end, :) > 0.5) ~= (yTrue(:, :, k_bps+1:end, :) > 0.5), 'all');
        valLossHist(epoch)  = bce;
        valBerU1Hist(epoch) = berU1;
        valBerU2Hist(epoch) = berU2;
        if mod(epoch, 5) == 0 || epoch == 1
            fprintf('  Epoch %02d/%02d | Val BCE: %.4f | Val BER U1: %.4f | Val BER U2 (Deep-SIC): %.4f\n', epoch, numEpochs, bce, berU1, berU2);
        end
    end

    trainStats.valLossHist  = valLossHist;
    trainStats.valBerHist   = valBerU2Hist;
    trainStats.valBerU1Hist = valBerU1Hist;
    trainStats.valBerU2Hist = valBerU2Hist;
    trainStats.metaInfo     = metaInfo;

    projRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    dataDir  = fullfile(projRoot, 'results', 'data');
    if ~exist(dataDir, 'dir'), mkdir(dataDir); end
    save(fullfile(dataDir, 'deepsic_net.mat'), 'net', 'trainStats', 'params');
    fprintf('[OK] Saved trained Deep-SIC model to %s\n', fullfile(dataDir, 'deepsic_net.mat'));
end

function [loss, grads] = modelLoss(net, dlX, dlY, Np, k_bps)
    dlYPred = forward(net, dlX);
    p1 = dlYPred(:, Np+1:end, 1:k_bps, :);
    p2 = dlYPred(:, Np+1:end, k_bps+1:end, :);
    t1 = dlY(:, Np+1:end, 1:k_bps, :);
    t2 = dlY(:, Np+1:end, k_bps+1:end, :);
    epsVal = 1e-6;
    loss1 = -mean(t1 .* log(p1 + epsVal) + (1 - t1) .* log(1 - p1 + epsVal), 'all');
    loss2 = -mean(t2 .* log(p2 + epsVal) + (1 - t2) .* log(1 - p2 + epsVal), 'all');
    loss  = loss1 + 2.0 * loss2;
    grads = dlgradient(loss, net.Learnables);
end
