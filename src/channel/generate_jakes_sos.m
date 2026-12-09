function g_taps = generate_jakes_sos(n_taps, t_vec, f_d, M_sos)
% GENERATE_JAKES_SOS Zheng & Xiao (2003) Sum-of-Sinusoids Rayleigh fading
% process matching E[g(t+dt)*conj(g(t))] = J0(2*pi*f_d*dt) and E[|g(t)|^2] = 1.

    if nargin < 4 || isempty(M_sos), M_sos = 16; end
    N = numel(t_vec);
    g_taps = zeros(N, n_taps);
    m_idx = (1:M_sos);
    for l = 1:n_taps
        theta = (2 * rand - 1) * pi;
        phi   = (2 * rand(1, M_sos) - 1) * pi;
        psi   = (2 * rand(1, M_sos) - 1) * pi;
        alpha_m = (2 * m_idx - 1) * pi / (4 * M_sos) + theta / (4 * M_sos);
        arg_I = (2 * pi * f_d) * (t_vec(:) * cos(alpha_m)) + phi;
        arg_Q = (2 * pi * f_d) * (t_vec(:) * sin(alpha_m)) + psi;
        gI = sqrt(2 / M_sos) * sum(cos(arg_I), 2);
        gQ = sqrt(2 / M_sos) * sum(cos(arg_Q), 2);
        g_taps(:, l) = (gI + 1j * gQ) / sqrt(2);
    end
end
