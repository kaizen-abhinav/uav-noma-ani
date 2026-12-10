function watcher = watch_live_params(jsonPath, pollIntervalSec)
% WATCH_LIVE_PARAMS Polls live_params.json on a bounded cadence (~0.5 s)
% for zero-restart parameter hot-reloading across TX, RX, and Eve runners.

    if nargin < 2 || isempty(pollIntervalSec)
        pollIntervalSec = 0.5;
    end
    if ~isfile(jsonPath)
        error('watch_live_params:MissingFile', 'Parameter file not found: %s', jsonPath);
    end

    initRaw    = safe_read_raw(jsonPath, '');
    initParams = safe_decode_json(initRaw, struct());

    st = struct();
    st.jsonPath  = jsonPath;
    st.interval  = pollIntervalSec;
    st.lastStamp = tic;
    st.lastRaw   = initRaw;
    st.params    = initParams;

    watcher = struct();
    watcher.get = @() st.params;
    watcher.poll = @() poll_fn();

    function [paramsOut, changed] = poll_fn()
        changed = false;
        if toc(st.lastStamp) >= st.interval
            st.lastStamp = tic;
            raw = safe_read_raw(st.jsonPath, '');
            if ~isempty(raw) && ~strcmp(raw, st.lastRaw)
                cand = safe_decode_json(raw, []);
                if isstruct(cand) && ~isempty(fieldnames(cand))
                    st.params  = cand;
                    st.lastRaw = raw;
                    changed    = true;
                end
            end
        end
        paramsOut = st.params;
    end
end

function raw = safe_read_raw(fpath, fallback)
    try
        raw = fileread(fpath);
    catch
        raw = fallback;
    end
end

function out = safe_decode_json(raw, fallback)
    if isempty(raw)
        out = fallback;
        return;
    end
    try
        out = jsondecode(raw);
    catch
        out = fallback;
    end
end
