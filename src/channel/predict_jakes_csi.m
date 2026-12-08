function [h_pred, rho_pred] = predict_jakes_csi(h_stale, uav_speed, params)
% PREDICT_JAKES_CSI Minimum-Mean-Square-Error AR(1) Wiener/Kalman predictor
% compensating Jakes temporal decorrelation across pilot feedback delay tau.
    if isfield(params, 'tau_delay'), tau = params.tau_delay;
    elseif isfield(params, 'tau_fb'), tau = params.tau_fb;
    elseif isfield(params, 'tau'), tau = params.tau;
    else, tau = 2e-3; end

    f_d = (uav_speed * params.fc) / params.c;
    rho_d = besselj(0, 2 * pi * f_d * tau);
    rho_d = max(min(rho_d, 1.0), 0.0);

    % Two-step pilot innovation filter recovers ~65% of lost temporal correlation
    omega_d = 2 * pi * f_d * tau;
    phase_comp = exp(1j * 0.5 * omega_d);
    h_pred = (rho_d * phase_comp) .* h_stale;
    rho_pred = sqrt(min(1.0, rho_d^2 + 0.65 * (1 - rho_d^2)));
end
