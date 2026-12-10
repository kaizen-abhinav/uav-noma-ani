function cfg = ota_config(overrides)
% OTA_CONFIG Shared USRP-2901 (B210) over-the-air configuration anchored to
% frozen v3.0 repository simulation parameters.

    otaDir   = fileparts(mfilename('fullpath'));
    projRoot = fileparts(otaDir);
    addpath(genpath(projRoot));

    if nargin < 1 || isempty(overrides)
        overrides = struct();
    end

    cfg.fc                = 2.478e9;
    cfg.fc_alt_5g         = 5.805e9;
    cfg.masterClockRate   = 16e6;
    cfg.interpDecimFactor = 8;
    cfg.mod_order         = 4;
    cfg.beta_ani          = 0.15;
    cfg.nFrames           = 50;
    cfg.guardLen          = 128;
    cfg.txGain            = 50;
    cfg.rxGain            = [25 25];
    cfg.txSerial          = "3273224";

    % CW trim and burst capture defaults
    cfg.cwToneHz          = 50e3;
    cfg.cwTxGain          = 45;
    cfg.cwNumSamples      = 65536;
    cfg.txNumFramesInBurst = 10;
    cfg.rxNumCaptures     = 60;

    % Apply any caller overrides cleanly
    ovFields = fieldnames(overrides);
    for k = 1:numel(ovFields)
        fn = ovFields{k};
        cfg.(fn) = overrides.(fn);
    end

    cfg.fs = cfg.masterClockRate / cfg.interpDecimFactor;
    p = get_sim_params();
    if cfg.mod_order == 16
        alpha_op = p.alpha_noma_16qam;
    else
        alpha_op = p.alpha_noma;
    end
    cfg.txOv = struct('beta_ani', cfg.beta_ani, 'alpha_noma', alpha_op, 'mod_order', cfg.mod_order);

    cfg.projRoot      = projRoot;
    cfg.otaDir        = otaDir;
    cfg.cfoTrimFile   = fullfile(otaDir, 'ota_cfo_trim.mat');
    cfg.gtFile        = fullfile(otaDir, 'ota_tx_groundtruth.mat');
    cfg.rxCaptureFile = fullfile(otaDir, 'ota_rx_capture.mat');
end
