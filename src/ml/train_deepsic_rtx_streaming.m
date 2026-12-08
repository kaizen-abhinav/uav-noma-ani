function [net, stats] = train_deepsic_rtx_streaming(p, totalFrames, batchSize)
    if nargin < 1, p = get_sim_params(); end
    if nargin < 2, totalFrames = 512000; end
    if nargin < 3, batchSize = 512; end

    if isempty(gcp('nocreate')), parpool('local'); end
    g = gpuDevice;
    fprintf('=== RTX Streaming Training: Dilated 1D-ResNet + SE ===\n');
    fprintf('  GPU: %s | Target Unique Frames: %d (Batch: %d)\n', g.Name, totalFrames, batchSize);

    Np = p.n_pilot_syms; Nd = p.n_data_syms; nTot = Np + Nd;
    k_bps = log2(p.mod_order);
    net = build_deepsic_network(nTot, 7, k_bps);
    nParams = sum(cellfun(@numel, net.Learnables.Value));
    fprintf('  Model Parameters: %d (%.1f KB FP16)\n', nParams, nParams * 2 / 1024);

    nSteps = floor(totalFrames / batchSize);
    avgGrad = []; avgSqGrad = [];
    lrInit = 2e-3; lrMin = 5e-5;
    lossHist = zeros(1, nSteps);
    tStart = tic;

    for step = 1:nSteps
        [Xb, Yb] = synth_batch_parfor(p, batchSize);
        dlX = gpuArray(dlarray(Xb, 'SSCB'));
        dlY = gpuArray(dlarray(Yb, 'SSCB'));
        lr = lrMin + 0.5 * (lrInit - lrMin) * (1 + cos(pi * (step - 1) / nSteps));
        [loss, grads] = dlfeval(@model_loss_fn, net, dlX, dlY, Np, k_bps);
        [net, avgGrad, avgSqGrad] = adamupdate(net, grads, avgGrad, avgSqGrad, step, lr);
        lossHist(step) = double(gather(extractdata(loss)));

        if mod(step, 50) == 0 || step == 1
            fprintf('  Step %4d/%4d (%6d frames) | LR: %.2e | Loss: %.4f | Elapsed: %.1fs\n', ...
                step, nSteps, step * batchSize, lr, mean(lossHist(max(1,step-19):step)), toc(tStart));
        end
    end

    net = dlupdate(@gather, net);
    stats.lossHist = lossHist;
    stats.totalFrames = nSteps * batchSize;
    stats.nParams = nParams;

    dataDir = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'results', 'data');
    save(fullfile(dataDir, 'deepsic_net.mat'), 'net', 'stats', 'p');
    if exist('exportONNXNetwork', 'file') == 2, exportONNXNetwork(net, fullfile(dataDir, 'deepsic_v3.onnx'), 'BatchSize', 1); else, fprintf('[INFO] Install "Deep Learning Toolbox Converter for ONNX Model Format" via Add-On Explorer for .onnx export.\n'); end
    fprintf('[OK] Saved Dilated 1D-ResNet+SE weights & TensorRT ONNX to %s\n', dataDir);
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
    loss = 0.35 * l1 + 0.65 * l2;
    grads = dlgradient(loss, net.Learnables);
end

function [Xb, Yb] = synth_batch_parfor(p, B)
    Np = p.n_pilot_syms; Nd = p.n_data_syms; nTot = Np + Nd;
    k_bps = log2(p.mod_order); nBits = Nd * k_bps; halfP = floor(Np / 2);
    Xb = zeros(1, nTot, 7, B, 'single');
    Yb = zeros(1, nTot, 2*k_bps, B, 'single');
    parfor f = 1:B
        snr = 5 + 22 * (rand^0.75);
        spd = 30 * rand;
        cfo = (2*rand - 1) * 450;
        a1  = 0.60 + 0.25 * rand;
        beta = 0.05 + 0.20 * rand;
        alpha_v = [a1, 1 - a1];
        b1 = randi([0 1], nBits, 1);
        b2 = randi([0 1], nBits, 1);
        txOv = struct('beta_ani', beta, 'alpha_noma', alpha_v);
        [txWav, txMeta] = noma_ani_tx(b1, b2, p, txOv);
        chOv = struct('snr_dB', snr, 'uav_speed', spd, 'cfo_hz', cfo, 'enable_rf', true, 'async_frame', true);
        [~, rx2_a, ~, ~] = apply_rf_impairments(txWav, p, chOv);
        [rx2_s, ~] = sync_and_extract_frame(rx2_a, txMeta, p);
        mf = upfirdn(double(rx2_s), double(txMeta.rrcFilt), 1, p.sps);
        syms = mf(p.rrc_span+1 : p.rrc_span+nTot) / double(txMeta.scaleFactor);
        pilots = double(txMeta.pilots);
        p_ls = syms(1:Np) ./ pilots;
        dphi_est = angle(sum(conj(p_ls(1:halfP)) .* p_ls(halfP+1:2*halfP))) / halfP;
        syms_cfo = syms .* exp(-1j * dphi_est * (0:nTot-1).');
        h_ls = mean(syms_cfo(1:Np) ./ pilots);
        syms_clean = syms_cfo - h_ls * [zeros(Np, 1); double(txMeta.z_ani)];
        syms_eq = (conj(h_ls) / (abs(h_ls)^2 + 0.01)) * syms_clean;
        syms_eq = complex(max(min(real(syms_eq), 4), -4), max(min(imag(syms_eq), 4), -4));
        b1_c = qamdemod(syms_eq / sqrt((1 - beta)*alpha_v(1)), p.mod_order, 'OutputType', 'bit', 'UnitAveragePower', true);
        s1_h = qammod(b1_c, p.mod_order, 'InputType', 'bit', 'UnitAveragePower', true); s1_h(1:Np) = pilots;
        y_sic = (syms_eq - sqrt((1 - beta)*alpha_v(1)) * s1_h) / sqrt((1 - beta)*alpha_v(2));
        y_sic = complex(max(min(real(y_sic), 4), -4), max(min(imag(y_sic), 4), -4));
        p_err = zeros(nTot, 1); p_err(1:Np) = syms_eq(1:Np) - pilots;
        x_f = zeros(1, nTot, 7, 'single');
        x_f(1, :, 1) = single(real(syms_eq)); x_f(1, :, 2) = single(imag(syms_eq));
        x_f(1, :, 3) = single(real(y_sic));   x_f(1, :, 4) = single(imag(y_sic));
        x_f(1, :, 5) = single(real(p_err));   x_f(1, :, 6) = single(imag(p_err));
        x_f(1, :, 7) = single(a1);
        Xb(1, :, :, f) = x_f;
        y_f = zeros(1, nTot, 2*k_bps, 'single');
        y_f(1, Np+1:end, 1:k_bps) = single(reshape(b1, k_bps, Nd).');
        y_f(1, Np+1:end, k_bps+1:end) = single(reshape(b2, k_bps, Nd).');
        Yb(1, :, :, f) = y_f;
    end
end
