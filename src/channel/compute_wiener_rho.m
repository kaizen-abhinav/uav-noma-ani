function [rho_pred, w] = compute_wiener_rho(fD, Tf, L, snr_pilot_dB, tau_steps)
% COMPUTE_WIENER_RHO Closed-form L-tap Wiener linear prediction correlation
% rho_pred = sqrt(r^H * R^(-1) * r) and filter weights w = R^(-1) * r under
% Jakes autocorrelation J0(2*pi*fD*dt) with embedded pilot SNR noise floor.

    if nargin < 4 || isempty(snr_pilot_dB), snr_pilot_dB = 20; end
    if nargin < 5 || isempty(tau_steps), tau_steps = 1; end

    snr_lin = 10^(snr_pilot_dB / 10);
    if L < 2
        rho_d = besselj(0, 2 * pi * fD * Tf * tau_steps);
        rho_pred = abs(rho_d) / sqrt(1 + 1 / snr_lin);
        w = rho_d / (1 + 1 / snr_lin);
        return;
    end
    idx = (0:L-1)';
    R = besselj(0, 2 * pi * fD * Tf * abs(idx - idx')) + (1 / snr_lin) * eye(L);
    r = besselj(0, 2 * pi * fD * Tf * (idx + tau_steps));
    w = R \ r;
    rho_pred = sqrt(max(0, min(1, real(r' * w))));
end