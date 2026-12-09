function [rxAligned, syncStats] = sync_and_extract_frame(rxBuffer, txMeta, params)
% SYNC_AND_EXTRACT_FRAME Blind Zadoff-Chu cross-correlation timing sync on
% RRC-matched-filtered signal (double-RRC untrimmed preamble reference) with
% parabolic subsample refinement and Farrow fractional delay alignment.

    rxDbl  = double(rxBuffer(:));
    rrc    = double(txMeta.rrcFilt(:));
    pilots = double(txMeta.pilots(:));
    N_rx   = numel(rxDbl);
    frameLen = (params.n_pilot_syms + params.n_data_syms + params.rrc_span) * params.sps;

    persistent c_key c_ref_lp c_ref_e
    key = [params.rrc_rolloff, params.rrc_span, params.sps, numel(pilots)];
    if isempty(c_key) || ~isequal(c_key, key)
        rc2 = conv(rrc, rrc);
        zc2 = upfirdn(pilots, rc2, params.sps, 1);
        trim = params.rrc_span * params.sps;
        c_ref_lp = zc2(trim + 1 : end - trim);
        c_ref_e  = sum(abs(c_ref_lp).^2);
        c_key = key;
    end
    ref_lp = c_ref_lp;
    refEnergy = c_ref_e;
    L_ref = numel(ref_lp);

    rx_lp = conv(rxDbl, rrc, 'same');
    maxSearch = max(1, N_rx - frameLen);
    if maxSearch == 1
        seg = rx_lp(1 : L_ref);
        winEnergy = sum(abs(seg).^2) * refEnergy + 1e-12;
        metric = abs(ref_lp' * seg)^2 / winEnergy;
    else
        searchEnd = maxSearch + L_ref - 1;
        rxWin = rx_lp(1 : searchEnd);
        xc = conv(rxWin, flipud(conj(ref_lp)), 'valid');
        winPow = conv(abs(rxWin).^2, ones(L_ref, 1), 'valid');
        metric = (abs(xc).^2) ./ (winPow * refEnergy + 1e-12);
    end

    [peakMetric, peakIdx] = max(metric);
    estStartIdx = max(1, peakIdx - (params.rrc_span * params.sps / 2));

    if peakIdx > 1 && peakIdx < maxSearch
        y_m1 = metric(peakIdx - 1);
        y_0  = metric(peakIdx);
        y_p1 = metric(peakIdx + 1);
        denom = 2 * (y_m1 - 2*y_0 + y_p1);
        if abs(denom) > 1e-12
            delta_frac = max(min((y_m1 - y_p1) / denom, 0.5), -0.5);
        else
            delta_frac = 0;
        end
    else
        delta_frac = 0;
    end

    endIdx = min(N_rx, estStartIdx + frameLen + 8);
    rawSlice = rxDbl(estStartIdx : endIdx);
    persistent vfd_rx
    if isempty(vfd_rx)
        vfd_rx = dsp.VariableFractionalDelay('InterpolationMethod', 'Farrow');
    else
        reset(vfd_rx);
    end
    alignedSlice = vfd_rx(rawSlice, 2.0 - delta_frac);
    rxAligned = single(alignedSlice(3 : min(numel(alignedSlice), 2 + frameLen)));

    syncStats.estStartIdx = estStartIdx;
    syncStats.deltaFrac   = delta_frac;
    syncStats.peakMetric  = peakMetric;
    syncStats.detected    = peakMetric > 0.22;
end
