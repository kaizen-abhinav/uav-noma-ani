function X = extract_deepsic_features(syms_eq, y_sic, p_err, alpha_1)
% EXTRACT_DEEPSIC_FEATURES Canonical 7-channel input tensor [1 x N x 7 x 1] for Deep-SIC.
% Channels:
%   1-2: Re/Im equalized superimposed symbols (syms_eq)
%   3-4: Re/Im coarse SIC residual (y_sic)
%   5-6: Re/Im pilot equalization residual (p_err)
%   7:   Broadcast NOMA power allocation header (alpha_1)

    syms_eq = single(syms_eq(:));
    y_sic   = single(y_sic(:));
    p_err   = single(p_err(:));
    N       = numel(syms_eq);
    a_vec   = single(alpha_1) * ones(N, 1, 'single');

    X = zeros(1, N, 7, 1, 'single');
    X(1, :, 1, 1) = real(syms_eq);
    X(1, :, 2, 1) = imag(syms_eq);
    X(1, :, 3, 1) = real(y_sic);
    X(1, :, 4, 1) = imag(y_sic);
    X(1, :, 5, 1) = real(p_err);
    X(1, :, 6, 1) = imag(p_err);
    X(1, :, 7, 1) = a_vec;
end
