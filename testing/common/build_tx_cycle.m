function txBundle = build_tx_cycle(beta_ani, alpha_noma, mod_order, cfgOverride, uavSpeedMps, tOffsetSec)
% BUILD_TX_CYCLE Deterministically builds the 50-frame (39,450-sample = 19.725 ms)
% NOMA-ANI baseband TX cycle matching ota/ota_tx_stream.m (rng(9001, 'twister'),
% peak-normalized within [-0.95, 0.95], guardLen = 128 zeros), plus optional
% TX-emulated Jakes Rayleigh Doppler fading for HIL mobility stress testing.

    if nargin < 4 || isempty(cfgOverride), cfgOverride = struct(); end
    if nargin < 5 || isempty(uavSpeedMps), uavSpeedMps = 0; end
    if nargin < 6 || isempty(tOffsetSec),  tOffsetSec  = 0; end

    ov = cfgOverride;
    ov.beta_ani  = double(beta_ani);
    ov.mod_order = double(mod_order);

    cfg = ota_config(ov);
    p   = get_sim_params();
    p.mod_order = cfg.mod_order;
    if nargin < 2 || isempty(alpha_noma)
        alpha_noma = cfg.txOv.alpha_noma;
    else
        alpha_noma = double(alpha_noma(:)');
    end
    txOv = struct('beta_ani', cfg.beta_ani, 'alpha_noma', alpha_noma, 'mod_order', cfg.mod_order);

    nFrames  = cfg.nFrames;
    guardLen = cfg.guardLen;
    kb       = log2(cfg.mod_order);
    nb       = kb * p.n_data_syms;

    rngState = rng;
    rng(9001, 'twister');

    B1_t = zeros(nb, nFrames);
    B2_t = zeros(nb, nFrames);
    gt = repmat(struct('txMeta', [], 'scaleFactor', single(1), 'peakBeforeScale', single(0)), nFrames, 1);

    txCell = cell(nFrames, 1);
    maxPeakAfter = 0;
    for f = 1:nFrames
        b1 = randi([0 1], nb, 1);
        b2 = randi([0 1], nb, 1);
        B1_t(:, f) = b1;
        B2_t(:, f) = b2;

        [txWav, txMeta] = noma_ani_tx(b1, b2, p, txOv);
        pk = max(max(abs(real(txWav))), max(abs(imag(txWav))));
        scaleFactor = single(0.95 / max(double(pk), 1e-12));
        txScaled = single(txWav * scaleFactor);
        maxPeakAfter = max(maxPeakAfter, double(max(max(abs(real(txScaled))), max(abs(imag(txScaled))))));

        txCell{f} = [txScaled; complex(zeros(guardLen, 1, 'single'))];
        gt(f).txMeta          = txMeta;
        gt(f).scaleFactor     = scaleFactor;
        gt(f).peakBeforeScale = single(pk);
    end

    rng(rngState);

    frameLen = numel(txCell{1});
    txFrameMat = complex(zeros(frameLen, nFrames, 'single'));
    for f = 1:nFrames
        txFrameMat(:, f) = txCell{f};
    end

    txBaseCycle = txFrameMat(:);
    txFullCycle = txBaseCycle;

    % Optional HIL Jakes Doppler fading envelope applied before DAC in TX-emulated mobility sweeps
    if uavSpeedMps > 1e-6
        [txFullCycle, maxPeakAfter] = apply_hil_doppler(txBaseCycle, uavSpeedMps, cfg.fs, cfg.fc, tOffsetSec);
    end

    txBundle = struct();
    txBundle.cfg           = cfg;
    txBundle.p             = p;
    txBundle.txOv          = txOv;
    txBundle.B1_t          = B1_t;
    txBundle.B2_t          = B2_t;
    txBundle.gt            = gt;
    txBundle.guardLen      = guardLen;
    txBundle.frameLen      = frameLen;
    txBundle.nFrames       = nFrames;
    txBundle.uav_speed_mps = double(uavSpeedMps);
    txBundle.txFrameMat    = txFrameMat;
    txBundle.txBaseCycle   = txBaseCycle;
    txBundle.txFullCycle   = txFullCycle;
    txBundle.maxPeak       = maxPeakAfter;
end
