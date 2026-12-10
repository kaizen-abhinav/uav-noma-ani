function jamVec = synthesize_jam_waveform(N, fs, jamType, targetRms, clipPeak)
% SYNTHESIZE_JAM_WAVEFORM Synthesizes equal-RMS complex baseband jamming
% signals ("barrage", "chirp", "cw_pilot") normalized to identical target RMS
% power (default 0.35), clamping Gaussian barrage peaks component-wise inside
% [-clipPeak, +clipPeak] (default 0.95 for HW TX; Inf for unclipped sim).

    if nargin < 4 || isempty(targetRms)
        targetRms = 0.35;
    end
    if nargin < 5 || isempty(clipPeak)
        clipPeak = 0.95;
    end

    switch lower(char(string(jamType)))
        case 'barrage'
            w = (randn(N, 1) + 1j * randn(N, 1)) / sqrt(2);
            w = scale_and_clamp_rms(w, targetRms, clipPeak);
        case 'chirp'
            t = (0:N-1).' / fs;
            f0 = -0.42 * fs;
            f1 = +0.42 * fs;
            kSlope = (f1 - f0) / (N / fs);
            w = targetRms * exp(1j * 2 * pi * (f0 * t + 0.5 * kSlope * (t.^2)));
        case 'cw_pilot'
            t = (0:N-1).' / fs;
            w = targetRms * exp(1j * 2 * pi * 12.5e3 * t);
        otherwise
            w = (randn(N, 1) + 1j * randn(N, 1)) / sqrt(2);
            w = scale_and_clamp_rms(w, targetRms, clipPeak);
    end
    jamVec = complex(single(w));
end

function w = scale_and_clamp_rms(w, targetRms, clipPeak)
    w = w * (targetRms / max(sqrt(mean(abs(w).^2)), 1e-12));
    if ~isfinite(clipPeak)
        return;
    end
    for pass = 1:4
        re = max(min(real(w), clipPeak), -clipPeak);
        im = max(min(imag(w), clipPeak), -clipPeak);
        w = complex(re, im);
        w = w * (targetRms / max(sqrt(mean(abs(w).^2)), 1e-12));
        if max(max(abs(real(w))), max(abs(imag(w)))) <= clipPeak + 1e-6
            break;
        end
    end
    % Guarantee hard component-wise ceiling after final scaling
    w = complex(max(min(real(w), clipPeak), -clipPeak), max(min(imag(w), clipPeak), -clipPeak));
end
