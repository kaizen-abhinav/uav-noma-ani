function [h_pred, rho_pred] = predict_jakes_csi(h_hist, fD, Tf, snr_pilot_dB, tau_steps)
%PREDICT_JAKES_CSI Exact L-tap Wiener linear predictor under Jakes Bessel autocorrelation.
%   Computes rho_pred^2 = r^H * R^(-1) * r where R(m,n) = J0(2*pi*fD*|m-n|*Tf) + (1/snr)*delta(m,n).
if nargin < 4 || isempty(snr_pilot_dB), snr_pilot_dB = 20; end
if nargin < 5 || isempty(tau_steps), tau_steps = 1; end
L = size(h_hist, 2);
if L < 2
    rho_d = besselj(0, 2*pi*fD*Tf*tau_steps);
    snr_lin = 10^(snr_pilot_dB/10);
    rho_pred = abs(rho_d) / sqrt(1 + 1/snr_lin);
    h_pred = (rho_d / (1 + 1/snr_lin)) * h_hist(:, end);
    return;
end
snr_lin = 10^(snr_pilot_dB/10);
idx = (0:L-1)';
R = besselj(0, 2*pi*fD*Tf*abs(idx - idx')) + (1/snr_lin)*eye(L);
r = besselj(0, 2*pi*fD*Tf*(idx + tau_steps));
w = R \ r;
rho_pred = sqrt(max(0, min(1, real(r' * w))));
h_pred = h_hist * flipud(w);
end