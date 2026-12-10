function dev = sdr_backend(role, backendMode, cfg, roleOpts)
% SDR_BACKEND Unified physical vs. software-air abstraction switching cleanly
% between "sim" (sim_air_channel) and "hw" (NI USRP-2901 B210 / ADALM-PLUTO).
%
% Roles:
%   'tx_usrp'  -> Laptop A NI USRP-2901 (Serial 3273224, ChannelMapping=1, EnableBurstMode=false)
%   'rx_usrp'  -> Laptop B NI USRP-2901 (Serial 327322E, ChannelMapping=[1 2], Ch1=U2 Strong [62 dB], Ch2=U1 Weak [56 dB], EnableBurstMode=true, NumFramesInBurst=1)
%   'rx_pluto' -> Laptop C ADALM-PLUTO passive Eve (2.478e9, 2 MSPS)
%   'tx_pluto' -> Laptop C ADALM-PLUTO active jammer (2.478e9, 2 MSPS, direct dB TX gain [-89.75, 0])

    if nargin < 4 || isempty(roleOpts), roleOpts = struct(); end
    role = lower(char(string(role)));
    mode = lower(char(string(backendMode)));

    dev = struct();
    dev.role        = role;
    dev.backendMode = mode;
    dev.cfg         = cfg;

    switch mode
        case 'sim'
            dev = init_sim_backend(dev, role, cfg, roleOpts);
        case 'hw'
            dev = init_hw_backend(dev, role, cfg, roleOpts);
        otherwise
            error('sdr_backend:InvalidMode', 'Unknown backend "%s". Expected "sim" or "hw".', mode);
    end
end

%% ========================================================================
%  SOFTWARE AIR-INTERFACE BACKEND ("sim")
%% ========================================================================
function dev = init_sim_backend(dev, role, cfg, roleOpts)
    simState = struct();
    simState.txGain        = get_opt(roleOpts, 'txGain', cfg.txGain);
    simState.rxGain        = get_opt(roleOpts, 'rxGain', [62, 56]);
    simState.eveGain       = get_opt(roleOpts, 'gain', 50);
    simState.uav_speed     = get_opt(roleOpts, 'uav_speed', 12.0);
    simState.cfo_hz        = get_opt(roleOpts, 'cfo_hz', 65.0);
    simState.cfo_inject_hz = get_opt(roleOpts, 'cfo_inject_hz', 0.0);
    simState.snr_offset_db = get_opt(roleOpts, 'snr_offset_db', 0.0);
    simState.mod_order     = get_opt(roleOpts, 'mod_order', cfg.mod_order);
    simState.paused        = get_opt(roleOpts, 'paused', false);
    simState.jam_active    = get_opt(roleOpts, 'jam_active', false);
    simState.jammer_type   = get_opt(roleOpts, 'jammer_type', 'barrage');
    simState.jsr_db        = get_opt(roleOpts, 'jsr_db', 0.0);
    simState.staticCfoTrimHz = 0.0;

    dev.staticCfoTrimHz = 0.0;
    dev.radioObj = [];

    switch role
        case 'tx_usrp'
            dev.step = @(txCycle) sim_tx_step(txCycle);
            dev.setGain = @(g) update_sim_field('txGain', g);
            dev.setPaused = @(fl) update_sim_field('paused', logical(fl));
        case 'rx_usrp'
            dev.step = @(txCycle, ovOpts) sim_rx_step(txCycle, ovOpts);
            dev.setGain = @(g) update_sim_field('rxGain', g);
        case 'rx_pluto'
            dev.step = @(txCycle, ovOpts) sim_eve_step(txCycle, ovOpts);
            dev.setGain = @(g) update_sim_field('eveGain', g);
        case 'tx_pluto'
            dev.step = @(jamVec) sim_jam_tx_step(jamVec);
            dev.setGain = @(g) update_sim_field('eveGain', g);
        otherwise
            error('sdr_backend:UnknownRole', 'Unsupported role: %s', role);
    end
    dev.release = @() [];
    dev.getState = @() simState;

    function und = sim_tx_step(txCycle) %#ok<INUSD>
        und = 0;
    end

    function und = sim_jam_tx_step(jamVec) %#ok<INUSD>
        und = 0;
    end

    function [ch1_u2, ch2_u1, overrun, chInfo] = sim_rx_step(txCycle, ovOpts)
        if nargin < 2 || isempty(ovOpts), ovOpts = simState; end
        merged = merge_structs(simState, ovOpts);
        [ch1_u2, ch2_u1, ~, chInfo] = sim_air_channel(txCycle, merged);
        overrun = 0;
    end

    function [rxEve, overrun, chInfo] = sim_eve_step(txCycle, ovOpts)
        if nargin < 2 || isempty(ovOpts), ovOpts = simState; end
        merged = merge_structs(simState, ovOpts);
        [~, ~, rxEve, chInfo] = sim_air_channel(txCycle, merged);
        overrun = 0;
    end

    function update_sim_field(fn, val)
        simState.(fn) = val;
    end
end

%% ========================================================================
%  PHYSICAL RADIO HARDWARE BACKEND ("hw")
%% ========================================================================
function dev = init_hw_backend(dev, role, cfg, roleOpts)
    cycleLen = get_opt(roleOpts, 'cycleLen', 39450);

    switch role
        case 'tx_usrp'
            txSerial = char(string(get_opt(roleOpts, 'serial', '3273224')));
            txGain   = get_opt(roleOpts, 'txGain', 50);
            radioObj = comm.SDRuTransmitter( ...
                'Platform',              'B210', ...
                'SerialNum',             txSerial, ...
                'ChannelMapping',        1, ...
                'CenterFrequency',       cfg.fc, ...
                'LocalOscillatorOffset', 0, ...
                'MasterClockRate',       cfg.masterClockRate, ...
                'InterpolationFactor',   cfg.interpDecimFactor, ...
                'Gain',                  txGain, ...
                'EnableBurstMode',       false);
            dev.staticCfoTrimHz = 0;
            dev.step     = @(txCycle) double(radioObj(txCycle));
            dev.setGain  = @(g) safe_tune_gain(radioObj, g, 'tx_usrp');
            dev.release  = @() safe_release(radioObj);
            dev.radioObj = radioObj;

        case 'rx_usrp'
            rxSerial = char(string(get_opt(roleOpts, 'serial', '327322E')));
            rxGain   = double(get_opt(roleOpts, 'rxGain', [62, 56]));
            useTrim  = logical(get_opt(roleOpts, 'use_cfo_trim', true));
            staticCfoTrimHz = 0;
            if useTrim
                if isfile(cfg.cfoTrimFile)
                    td = load(cfg.cfoTrimFile, 'staticCfoTrimHz');
                    staticCfoTrimHz = double(td.staticCfoTrimHz);
                else
                    warning('sdr_backend:MissingUsrpCfoTrim', ...
                        'USRP CFO trim file missing (%s); defaulting staticCfoTrimHz = 0 Hz.', cfg.cfoTrimFile);
                end
            end
            % Burst snapshot mode (NumFramesInBurst = 1) prevents USB buffer overrun during GUI/ML compute
            radioObj = comm.SDRuReceiver( ...
                'Platform',              'B210', ...
                'SerialNum',             rxSerial, ...
                'ChannelMapping',        [1 2], ...
                'ReceiveAntennaPort',    'RX2', ...
                'CenterFrequency',       cfg.fc + staticCfoTrimHz, ...
                'LocalOscillatorOffset', 0, ...
                'MasterClockRate',       cfg.masterClockRate, ...
                'DecimationFactor',      cfg.interpDecimFactor, ...
                'Gain',                  rxGain, ...
                'OutputDataType',        'single', ...
                'SamplesPerFrame',       cycleLen, ...
                'EnableBurstMode',       true, ...
                'NumFramesInBurst',      1);
            dev.staticCfoTrimHz = staticCfoTrimHz;
            dev.step     = @(varargin) hw_usrp_rx_step(radioObj, cycleLen);
            dev.setGain  = @(g) safe_tune_gain(radioObj, g, 'rx_usrp');
            dev.release  = @() safe_release(radioObj);
            dev.radioObj = radioObj;

        case 'rx_pluto'
            if isempty(which('comm.SDRRxPluto')) && exist('comm.SDRRxPluto', 'class') == 0
                error('sdr_backend:MissingPlutoSupport', ...
                    'Communications Toolbox Support Package for Analog Devices ADALM-Pluto Radio is not installed on this machine.');
            end
            plutoGain = double(get_opt(roleOpts, 'gain', 50));
            radioId   = char(string(get_opt(roleOpts, 'pluto_id', 'usb:0')));
            plutoTrimHz = resolve_pluto_cfo_trim(roleOpts);
            rxProps = { ...
                'RadioID',            radioId, ...
                'CenterFrequency',    cfg.fc + plutoTrimHz, ...
                'BasebandSampleRate', cfg.fs, ...
                'GainSource',         'Manual', ...
                'Gain',               min(max(plutoGain, 0), 73), ...
                'SamplesPerFrame',    cycleLen, ...
                'OutputDataType',     'single'};
            if isprop_static('comm.SDRRxPluto', 'EnableBurstMode')
                rxProps = [rxProps, {'EnableBurstMode', true, 'NumFramesInBurst', 1}];
            end
            radioObj = comm.SDRRxPluto(rxProps{:});
            dev.staticCfoTrimHz = plutoTrimHz;
            dev.plutoCfoTrimHz  = plutoTrimHz;
            dev.step     = @(varargin) hw_pluto_rx_step(radioObj);
            dev.setGain  = @(g) safe_tune_gain(radioObj, min(max(double(g), 0), 73), 'rx_pluto');
            dev.release  = @() safe_release(radioObj);
            dev.radioObj = radioObj;

        case 'tx_pluto'
            if isempty(which('comm.SDRTxPluto')) && exist('comm.SDRTxPluto', 'class') == 0
                error('sdr_backend:MissingPlutoSupport', ...
                    'Communications Toolbox Support Package for Analog Devices ADALM-Pluto Radio is not installed on this machine.');
            end
            reqGainDb   = double(get_opt(roleOpts, 'pluto_tx_gain_db', -15));
            plutoTxGain = min(0, max(-89.75, reqGainDb));
            radioId     = char(string(get_opt(roleOpts, 'pluto_id', 'usb:0')));
            plutoTrimHz = resolve_pluto_cfo_trim(roleOpts);
            radioObj    = comm.SDRTxPluto( ...
                'RadioID',            radioId, ...
                'CenterFrequency',    cfg.fc + plutoTrimHz, ...
                'BasebandSampleRate', cfg.fs, ...
                'Gain',               plutoTxGain);
            dev.staticCfoTrimHz = plutoTrimHz;
            dev.plutoCfoTrimHz  = plutoTrimHz;
            dev.step     = @(jamVec) hw_pluto_tx_step(radioObj, jamVec);
            dev.setGain  = @(gDb) safe_tune_gain(radioObj, min(0, max(-89.75, double(gDb))), 'tx_pluto');
            dev.release  = @() safe_release(radioObj);
            dev.radioObj = radioObj;

        otherwise
            error('sdr_backend:UnknownRole', 'Unsupported role: %s', role);
    end
end

function [ch1_u2, ch2_u1, overrun, chInfo] = hw_usrp_rx_step(rxObj, cycleLen)
    [buf, len, ov] = rxObj();
    if len < cycleLen
        buf = [buf; complex(zeros(cycleLen - len, 2, 'single'))];
    end
    ch1_u2 = buf(1:cycleLen, 1);
    ch2_u1 = buf(1:cycleLen, 2);
    overrun = double(ov);
    chInfo = struct('snr_u2_dB', NaN, 'snr_u1_dB', NaN, 'snr_eve_dB', NaN, ...
        'cfo_total_hz', NaN, 'f_d_hz', NaN, 'jam_active', false, 'jam_type', 'hw_air', 'jsr_db', NaN);
end

function [rxEve, overrun, chInfo] = hw_pluto_rx_step(rxObj)
    % Check datavalid and drain stale DMA frames when overflowed (if burst mode unsupported)
    hasBurst = isprop(rxObj, 'EnableBurstMode');
    rxEve = [];
    ov = 0;
    for attempt = 1:5
        [rxEve, datavalid, ov] = rxObj();
        if datavalid
            if ov > 0 && ~hasBurst
                for drain = 1:4
                    [dBuf, dVal, dOv] = rxObj();
                    if dVal
                        rxEve = dBuf;
                        ov = dOv;
                    end
                    if dOv == 0 && dVal
                        break;
                    end
                end
            end
            break;
        end
    end
    overrun = double(ov);
    chInfo = struct('snr_eve_dB', NaN, 'jam_active', false);
end

function trimHz = resolve_pluto_cfo_trim(roleOpts)
    useTrim   = logical(get_opt(roleOpts, 'use_cfo_trim', true));
    fallback  = double(get_opt(roleOpts, 'pluto_cfo_trim_hz', 0));
    trimHz    = fallback;
    if ~useTrim
        return;
    end
    trimPath = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'eavesdropper', 'ota_pluto_cfo_trim.mat');
    if isfile(trimPath)
        td = load(trimPath, 'plutoCfoTrimHz');
        trimHz = double(td.plutoCfoTrimHz);
    elseif abs(fallback) < 1e-9
        warning('sdr_backend:MissingPlutoCfoTrim', ...
            'Pluto CFO trim file missing (%s) and pluto_cfo_trim_hz == 0 Hz; proceeding with 0 Hz trim.', trimPath);
    end
end

function und = hw_pluto_tx_step(txObj, jamVec)
    und = double(txObj(jamVec));
end

function safe_tune_gain(obj, newGain, roleTag)
    try
        obj.Gain = newGain;
    catch ME1
        warning('sdr_backend:GainTuneLocked', ...
            'Live gain tune failed on %s (%s); attempting controlled release-and-reapply.', roleTag, ME1.message);
        try
            release(obj);
            obj.Gain = newGain;
        catch ME2
            error('sdr_backend:GainTuneFailed', ...
                'Failed to set Gain on %s after release (%s).', roleTag, ME2.message);
        end
    end
end

function safe_release(obj)
    if isempty(obj) || (isa(obj, 'handle') && ~isvalid(obj))
        return;
    end
    try
        release(obj);
    catch ME1
        warning('sdr_backend:ReleaseFailed', 'Radio release failed: %s', ME1.message);
    end
    if ~isa(obj, 'handle') || isvalid(obj)
        try
            delete(obj);
        catch ME2
            warning('sdr_backend:DeleteFailed', 'Radio delete failed: %s', ME2.message);
        end
    end
end

function tf = isprop_static(clsName, propName)
    tf = false;
    try
        mc = meta.class.fromName(clsName);
        if ~isempty(mc)
            tf = any(strcmp({mc.PropertyList.Name}, propName));
        end
    catch ME
        warning('sdr_backend:MetaQueryFailed', 'Metadata query failed for %s.%s: %s', clsName, propName, ME.message);
    end
end

function val = get_opt(s, name, defaultVal)
    if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = defaultVal;
    end
end

function out = merge_structs(a, b)
    out = a;
    if ~isstruct(b), return; end
    fns = fieldnames(b);
    for i = 1:numel(fns)
        out.(fns{i}) = b.(fns{i});
    end
end
