function [rxCh1_u2, rxCh2_u1, rxEve, chInfo] = sim_air_channel(txCycle, simOpts)
% SIM_AIR_CHANNEL Stateful real-time software air-interface simulator
% for dual-backend ("sim") parity across Alice (TX), Bob (Ch1=U2, Ch2=U1),
% and Node C (Passive Eve or Active Jammer).
%
% Models:
%   - AD9361 Rapp PA saturation + TX/RX I/Q imbalance (calibrated to TX gain)
%   - 3-tap Rayleigh multipath fading with continuous Zheng-Xiao Jakes Doppler evolution
%   - Near-far NOMA gain asymmetry (Ch1=U2 strong, Ch2=U1 weak) tied to txGain/rxGain
%   - Residual LO CFO + fractional timing offset + AWGN
%   - Uncorrelated wiretap channel to Eve + optional active Node C jamming
%     ("barrage" AWGN, "chirp" linear FMCW sweep, or "cw_pilot" narrowband tone)

    persistent jakesState fShiftAccum
    if nargin < 2 || isempty(simOpts), simOpts = struct(); end

    p = get_sim_params();
    fs = p.fs;
    txVec = double(txCycle(:));
    N = numel(txVec);

    txGain    = get_field_sim(simOpts, 'txGain', 50);
    rxGain    = get_field_sim(simOpts, 'rxGain', [62, 56]);
    uavSpeed  = get_field_sim(simOpts, 'uav_speed', p.uav_speed);
    cfoHz     = get_field_sim(simOpts, 'cfo_hz', 65);
    cfoInject = get_field_sim(simOpts, 'cfo_inject_hz', 0);
    snrOffset = get_field_sim(simOpts, 'snr_offset_db', 0);
    modOrd    = get_field_sim(simOpts, 'mod_order', 4);
    pausedTx  = get_field_sim(simOpts, 'paused', false);

    eveGain   = get_field_sim(simOpts, 'eve_gain', 50);
    jamActive = get_field_sim(simOpts, 'jam_active', false);
    jamType   = char(string(get_field_sim(simOpts, 'jammer_type', 'barrage')));
    jsrDb     = get_field_sim(simOpts, 'jsr_db', 0);

    if pausedTx
        txVec(:) = 0;
    end

    %% 1. Calibrate TX Power & AD9361 PA Drive Regime Tied to txGain
    % Nominal txGain <= 56 dB scales RF TX attenuator linearly without overdriving baseband PA;
    % only txGain > 56 dB pushes additional PA saturation into A_sat = 0.85.
    overdriveDb = max(0, txGain - 56);
    driveGainLin = 10^(overdriveDb / 20);
    if modOrd == 16
        rmsRef = p.tx_sample_rms_16qam;
    else
        rmsRef = p.tx_sample_rms_qpsk;
    end
    actTx = txVec(abs(txVec) > 1e-6);
    curRms = max(sqrt(mean(abs(actTx).^2)), 1e-6);
    txDrive = txVec * (rmsRef / curRms) * min(driveGainLin, 2.0);

    % Rapp PA + TX I/Q imbalance
    pRapp = p.pa_smoothness;
    aSat  = p.pa_sat_level;
    txPA  = txDrive ./ ((1 + (abs(txDrive) / aSat).^(2 * pRapp)).^(1 / (2 * pRapp)));
    txRF  = iqimbal(txPA, 0.25, 3.0);

    %% 2. Continuous Time-Varying 3-Tap Jakes Rayleigh Fading Across Cycles
    fD = (uavSpeed / p.c) * p.fc;
    if isempty(jakesState)
        jakesState.t0 = 0;
        jakesState.nSins = 16;
    end
    if isempty(fShiftAccum), fShiftAccum = 0; end

    tVec = jakesState.t0 + (0:N-1).' / fs;
    jakesState.t0 = jakesState.t0 + N / fs;

    pdp = sqrt([1.0, 0.063, 0.016]);
    pdp = (pdp / norm(pdp)).';

    rngSaved = rng;
    rng(7711, 'twister'); g_u2 = generate_jakes_sos(3, tVec, fD, jakesState.nSins);
    rng(7722, 'twister'); g_u1 = generate_jakes_sos(3, tVec, fD, jakesState.nSins);
    rng(7733, 'twister'); g_ev = generate_jakes_sos(3, tVec, fD, jakesState.nSins);
    rng(rngSaved);

    H_u2 = g_u2 .* (pdp.');
    H_u1 = g_u1 .* (pdp.');
    H_ev = g_ev .* (pdp.');

    %% 3. Fractional Sample Delay Offset (Sub-Sample Asynchronous Capture)
    persistent vfdSim
    if isempty(vfdSim)
        vfdSim = dsp.VariableFractionalDelay('InterpolationMethod', 'Farrow');
    else
        reset(vfdSim);
    end
    fracDelay = 0.27;
    txPad = [zeros(17, 1); txRF; zeros(8, 1)];
    txDly = vfdSim(txPad, fracDelay + 2.0);
    txArr = txDly(18 : 17 + N);

    % 3-tap time-varying convolution
    z0 = txArr;
    z1 = [0; txArr(1:end-1)];
    z2 = [0; 0; txArr(1:end-2)];

    sigU2 = H_u2(:,1).*z0 + H_u2(:,2).*z1 + H_u2(:,3).*z2;
    sigU1 = H_u1(:,1).*z0 + H_u1(:,2).*z1 + H_u1(:,3).*z2;
    sigEv = H_ev(:,1).*z0 + H_ev(:,2).*z1 + H_ev(:,3).*z2;

    %% 4. Residual CFO + RX I/Q Imbalance + Near-Far SNR Calibration
    % Calibrated so default txGain=50, rxGain=[62 56] yields ~24 dB on Ch1(U2) and ~18 dB on Ch2(U1)
    totalCfo = cfoHz + cfoInject;
    phaseVec = exp(1j * (2 * pi * totalCfo * (tVec - tVec(1)) + fShiftAccum));
    fShiftAccum = mod(fShiftAccum + 2 * pi * totalCfo * (N / fs), 2 * pi);

    rxPreU2 = iqimbal(sigU2 .* phaseVec, 0.20, -2.5);
    rxPreU1 = iqimbal(sigU1 .* phaseVec, 0.20, -2.5);
    rxPreEv = iqimbal(sigEv .* phaseVec, 0.20, -2.5);

    % Realistic near-far pathloss: Ch1 (U2 strong, +6 dB) vs Ch2 (U1 weak)
    % Target SNR moves 1:1 with txGain + snrOffset, scaled gently by rxGain ADC drive
    snrU2_dB = 24.0 + (txGain - 50) + snrOffset;
    snrU1_dB = 18.0 + (txGain - 50) + snrOffset;
    snrEv_dB = 19.0 + (txGain - 50) + 0.3 * (eveGain - 50) + snrOffset;

    % Compute active TX-derived symbol power scale & add calibrated AWGN (after upfirdn sps=4)
    powU2 = max(mean(abs(rxPreU2(abs(txArr) > 1e-6)).^2), 1e-8);
    powU1 = max(mean(abs(rxPreU1(abs(txArr) > 1e-6)).^2), 1e-8);
    powEv = max(mean(abs(rxPreEv(abs(txArr) > 1e-6)).^2), 1e-8);

    nvU2 = (powU2 * p.sps) / (10^(snrU2_dB / 10));
    nvU1 = (powU1 * p.sps) / (10^(snrU1_dB / 10));
    nvEv = (powEv * p.sps) / (10^(snrEv_dB / 10));

    % Add optional Active Jammer from Node C at specified JSR (dB)
    jamVec = zeros(N, 1);
    if jamActive
        jamRaw = double(synthesize_jam_waveform(N, fs, jamType, 1.0, Inf));
        jamVec = jamRaw / max(sqrt(mean(abs(jamRaw).^2)), 1e-12);
    end

    w2 = sqrt(nvU2 / 2) * (randn(N, 1) + 1j * randn(N, 1));
    w1 = sqrt(nvU1 / 2) * (randn(N, 1) + 1j * randn(N, 1));
    we = sqrt(nvEv / 2) * (randn(N, 1) + 1j * randn(N, 1));

    if jamActive
        jsrLin = 10^(jsrDb / 10);
        j2 = jamVec * sqrt(powU2 * jsrLin);
        j1 = jamVec * sqrt(powU1 * jsrLin);
    else
        j2 = 0; j1 = 0;
    end

    % Scale ADC envelope consistently into healthy B210 headroom [0.20, 0.70] modulated by rxGain
    adcScale2 = 0.42 * 10^((rxGain(1) - 62) / 40);
    adcScale1 = 0.36 * 10^((rxGain(2) - 56) / 40);
    adcScaleE = 0.40 * 10^((eveGain - 50) / 40);

    rxCh1_u2 = single(adcScale2 * (rxPreU2 + w2 + j2));
    rxCh2_u1 = single(adcScale1 * (rxPreU1 + w1 + j1));
    rxEve    = single(adcScaleE * (rxPreEv + we));

    chInfo = struct( ...
        'snr_u2_dB', snrU2_dB, ...
        'snr_u1_dB', snrU1_dB, ...
        'snr_eve_dB', snrEv_dB, ...
        'cfo_total_hz', totalCfo, ...
        'f_d_hz', fD, ...
        'jam_active', jamActive, ...
        'jam_type', jamType, ...
        'jsr_db', jsrDb);
end

function val = get_field_sim(s, name, defaultVal)
    if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end
