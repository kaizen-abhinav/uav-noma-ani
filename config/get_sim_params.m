function params = get_sim_params()
% GET_SIM_PARAMS Canonical configuration unified across analytical MISO and
% baseband SISO Keyed-AN waveform pipelines.

    params.seed             = 2026;
    params.eval_seed        = 12026; % Disjoint evaluation seed
    params.num_users        = 2;
    params.num_eves         = 2;
    params.num_tx_ant_miso  = 4;     % Nt = 4 > K = 2 gives (Nt - K) = 2 AN null-space dims
    params.P_total          = 10.0;
    params.beta_ani         = 0.15;
    params.alpha_noma       = [0.75, 0.25];
    params.alpha_noma_16qam = [0.92, 0.08]; % Non-overlapping SIC split: sqrt(0.92) > 3*sqrt(0.08)
    params.R_th             = 0.5;

    % Unified 3D UAV, User, and Eavesdropper Topology (shared across Fig1-Fig8)
    params.fc         = 2.4e9;
    params.c          = 3e8;
    params.H_uav      = 100.0;
    params.rho_0_dB   = -30;
    params.pos_uav    = [0, 0];
    params.pos_users  = [-120, 0; 45, 0];
    params.pos_eves   = [20, 15; -40, -35];

    % Physically derived 20 dB reference noise variance
    rho_0 = 10^(params.rho_0_dB / 10);
    d_u_ref = sqrt(params.H_uav^2 + sum((params.pos_users - params.pos_uav).^2, 2));
    omega_u_mean = mean(rho_0 ./ (d_u_ref.^2));
    params.sigma_n2 = (params.P_total * omega_u_mean) / 10^(20 / 10);

    % Channel Impairments & Sweeps
    params.sigma_e        = 0.08;
    params.uav_speed      = 12.0;
    params.csi_delay      = 2e-3;
    params.xi_sic         = 0.03;
    params.mc_trials      = 10000;
    params.sigma_e_grid   = [0, 0.05, 0.10, 0.20, 0.30];
    params.xi_grid        = [0, 0.01, 0.05, 0.10, 0.20];

    % Baseband Waveform & AD9361 RF Parameters
    params.mod_order      = 4;
    params.fs             = 2e6;
    params.sps            = 4;
    params.rrc_rolloff    = 0.35;
    params.rrc_span       = 6;
    params.n_pilot_syms   = 32;
    params.n_data_syms    = 128;
    params.cfo_hz_max     = 350; % Unified CFO range across training & evaluation

    % Pre-PA analog-equivalent sample RMS (accounts for 1/sqrt(sps) upfirdn scaling)
    params.tx_sample_rms_qpsk  = 0.54; % txGain = 1.08 -> PA EVM ~ -22.8 dB
    params.tx_sample_rms_16qam = 0.50; % txGain = 1.00 -> PA EVM ~ -24.0 dB
    params.dac_clip_level      = 1.0;  % 12-bit DAC full-scale hard clip
    params.pa_sat_level        = 0.85; % AD9361 Rapp PA saturation level
    params.pa_smoothness       = 2.0;  % Rapp PA smoothness factor p

    assert(abs(sum(params.alpha_noma) - 1.0) < 1e-9, 'NOMA power coefficients must sum to 1.');
    assert(abs(sum(params.alpha_noma_16qam) - 1.0) < 1e-9, '16-QAM NOMA power coefficients must sum to 1.');
    assert(params.alpha_noma_16qam(1) > 0.90, '16-QAM NOMA requires alpha_1 > 0.90 for non-overlapping SIC.');
    assert(params.beta_ani >= 0 && params.beta_ani < 1, 'beta_ani must be in [0, 1).');
end
