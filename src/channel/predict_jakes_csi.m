function [h_pred, rho_pred] = predict_jakes_csi(h_hist, fD, Tf, snr_pilot_dB, tau_steps)
% PREDICT_JAKES_CSI Exact L-tap Wiener linear predictor under Jakes Bessel
% autocorrelation, delegating Toeplitz solver to compute_wiener_rho.

    if nargin < 4 || isempty(snr_pilot_dB), snr_pilot_dB = 20; end
    if nargin < 5 || isempty(tau_steps), tau_steps = 1; end
    L = size(h_hist, 2);
    [rho_pred, w] = compute_wiener_rho(fD, Tf, L, snr_pilot_dB, tau_steps);
    h_pred = h_hist * flipud(w);
end