function [rxAligned, syncStats] = sync_and_extract_frame(rxBuffer, txMeta, params)
    rxDbl  = double(rxBuffer);
    refDbl = double(txMeta.zcSyncRef);
    L_ref  = numel(refDbl);
    N_rx   = numel(rxDbl);
    frameLen = (params.n_pilot_syms + params.n_data_syms + params.rrc_span) * params.sps;

    maxSearch = max(1, N_rx - frameLen);
    metric = zeros(maxSearch, 1);
    refEnergy = sum(abs(refDbl).^2);

    for idx = 1:maxSearch
        seg = rxDbl(idx : idx + L_ref - 1);
        winEnergy = sum(abs(seg).^2) * refEnergy + 1e-12;
        metric(idx) = abs(refDbl' * seg)^2 / winEnergy;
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
    vfd = dsp.VariableFractionalDelay('InterpolationMethod', 'Farrow');
    alignedSlice = vfd(rawSlice, 2.0 - delta_frac);
    rxAligned = single(alignedSlice(3 : min(numel(alignedSlice), 2 + frameLen)));

    syncStats.estStartIdx = estStartIdx;
    syncStats.deltaFrac   = delta_frac;
    syncStats.peakMetric  = peakMetric;
    syncStats.detected    = peakMetric > 0.25;
end
