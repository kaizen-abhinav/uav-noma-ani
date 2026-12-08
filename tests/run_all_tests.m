function run_all_tests()
    fprintf('=== Running CREATE Lab NOMA-ANI Integrity Tests ===\n');
    params = get_sim_params();
    rng(params.seed, 'twister');
    ch_ref = generate_uav_channels(params, 10);
    sigma_n2_20dB = (params.P_total * mean(ch_ref.omega_users)) / 10^(20 / 10);

    ov1 = struct('sigma_e', 0, 'uav_speed', 0);
    ch1 = generate_uav_channels(params, 1000, ov1);
    assert(abs(ch1.rho_d - 1.0) < 1e-12, 'Test 1 Failed: rho_d must be 1 at v=0.');
    assert(max(ch1.sigma_err_sq) < 1e-15, 'Test 1 Failed: CSI error variance must be 0.');
    assert(max(abs(ch1.h_users(:) - ch1.h_users_hat(:))) < 1e-12, 'Test 1 Failed: h_hat != h_true.');
    fprintf('[PASS] Test 1: Perfect CSI & Hover Boundary Condition\n');

    rng(params.seed, 'twister');
    ch2 = generate_uav_channels(params, 5000, struct('sigma_e', 0.05, 'uav_speed', 5));
    m_perf_sic = compute_secrecy_metrics(ch2, params, struct('xi_sic', 0.0,  'sigma_n2', sigma_n2_20dB));
    m_imp_sic  = compute_secrecy_metrics(ch2, params, struct('xi_sic', 0.15, 'sigma_n2', sigma_n2_20dB));
    assert(m_perf_sic.mean_secrecy_rate > 0.5, 'Test 2 Failed: Baseline Rs must be positive.');
    assert(m_imp_sic.mean_secrecy_rate < m_perf_sic.mean_secrecy_rate, 'Test 2 Failed: Imperfect SIC must reduce secrecy rate.');
    assert(m_imp_sic.sop >= m_perf_sic.sop, 'Test 2 Failed: Imperfect SIC must increase or maintain SOP.');
    fprintf('[PASS] Test 2: Imperfect SIC Monotonicity (Rs: %.4f -> %.4f bps/Hz)\n', m_perf_sic.mean_secrecy_rate, m_imp_sic.mean_secrecy_rate);

    rng(params.seed, 'twister');
    ch3 = generate_uav_channels(params, 5000, struct('sigma_e', 0, 'uav_speed', 0));
    m_no_ani   = compute_secrecy_metrics(ch3, params, struct('beta_ani', 0.0,  'xi_sic', 0.0, 'sigma_n2', sigma_n2_20dB));
    m_with_ani = compute_secrecy_metrics(ch3, params, struct('beta_ani', 0.20, 'xi_sic', 0.0, 'sigma_n2', sigma_n2_20dB));
    assert(m_with_ani.mean_throughput < m_no_ani.mean_throughput, 'Test 3 Failed: ANI power split must trade off sum throughput.');
    assert(all(m_with_ani.rate_eves(:) < m_no_ani.rate_eves(:)), 'Test 3 Failed: ANI must strictly degrade Eve wiretap capacity.');
    fprintf('[PASS] Test 3: ANI Wiretap Suppression (Eve Rate: %.4f -> %.4f bps/Hz, Rs: %.4f bps/Hz)\n', mean(sum(m_no_ani.rate_eves,2)), mean(sum(m_with_ani.rate_eves,2)), m_with_ani.mean_secrecy_rate);

    rng(params.seed, 'twister');
    ch_hover = generate_uav_channels(params, 5000, struct('sigma_e', 0, 'uav_speed', 0));
    rng(params.seed, 'twister');
    ch_fast  = generate_uav_channels(params, 5000, struct('sigma_e', 0, 'uav_speed', 30));
    m_hover = compute_secrecy_metrics(ch_hover, params, struct('xi_sic', 0.05, 'sigma_n2', sigma_n2_20dB));
    m_fast  = compute_secrecy_metrics(ch_fast,  params, struct('xi_sic', 0.05, 'sigma_n2', sigma_n2_20dB));
    assert(m_fast.mean_secrecy_rate < m_hover.mean_secrecy_rate, 'Test 4 Failed: High UAV Doppler speed must degrade secrecy rate.');
    fprintf('[PASS] Test 4: Doppler Aging Impact (Hover: %.4f -> 30 m/s: %.4f bps/Hz)\n', m_hover.mean_secrecy_rate, m_fast.mean_secrecy_rate);
    fprintf('=== ALL INTEGRITY TESTS PASSED ===\n');
end
