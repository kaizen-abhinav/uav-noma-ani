function [txOut, maxCompPk] = apply_hil_doppler(txBaseCycle, uavSpeedMps, fs, fc, tOffsetSec)
% APPLY_HIL_DOPPLER Applies a lightweight, continuous-phase Jakes Rayleigh
% Doppler envelope (generate_jakes_sos on uniform coarse knots + exact
% vectorized linear interpolation, < 2 ms per 39,450-sample cycle) to a
% cached static baseband cycle, clamping peak Re/Im components <= 0.95.

    if uavSpeedMps <= 1e-6
        txOut = txBaseCycle;
        maxCompPk = double(max(max(abs(real(txOut))), max(abs(imag(txOut)))));
        return;
    end

    N_cyc = numel(txBaseCycle);
    c_mps = 3e8;
    fD = (double(uavSpeedMps) / c_mps) * double(fc);

    % Uniform 64-sample knots (31.25 kHz >> 248 Hz max Doppler -> < 2e-4 interp error)
    stride = 64;
    nKnots = floor((N_cyc - 1) / stride) + 2;
    kIdx = min((0:nKnots-1).' * stride, N_cyc - 1);
    tGrid = double(tOffsetSec) + kIdx / double(fs);

    rngSaved = rng;
    rng(8800, 'twister');
    gK = generate_jakes_sos(1, tGrid, fD, 16);
    rng(rngSaved);

    % Fast exact linear interpolation matching tFull = (0:N_cyc-1)'/fs + tOffsetSec
    gFull = interp_uniform_grid(kIdx, gK, N_cyc);
    gFull = gFull / max(sqrt(mean(abs(gFull).^2)), 1e-12);

    txDop = complex(single(double(txBaseCycle) .* gFull));
    pkDop = double(max(max(abs(real(txDop))), max(abs(imag(txDop)))));
    if pkDop > 0.95
        txDop = txDop * single(0.95 / pkDop);
        pkDop = double(max(max(abs(real(txDop))), max(abs(imag(txDop)))));
    end
    txOut = txDop;
    maxCompPk = pkDop;
end

function gOut = interp_uniform_grid(kIdx, gK, N)
    nFullKnots = numel(kIdx);
    stride = kIdx(2) - kIdx(1);
    % Vectorized segment weights for uniform segments 1..(nFullKnots-2), plus tail
    idx0 = (0:N-1).';
    seg  = min(floor(idx0 / stride) + 1, nFullKnots - 1);
    k0   = kIdx(seg);
    k1   = kIdx(seg + 1);
    den  = max(k1 - k0, 1);
    w    = (idx0 - k0) ./ den;
    gOut = (1 - w) .* gK(seg) + w .* gK(seg + 1);
end
