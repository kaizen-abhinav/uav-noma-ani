# GitHub CI/CD Setup Notes

## Current Configuration (Public Repository)
Because `kaizen-abhinav/uav-noma-ani` is a **public repository**, MathWorks' hosted `matlab-actions/setup-matlab@v2` and `matlab-actions/run-command@v2` actions run natively on `ubuntu-latest` without requiring an `MLM_LICENSE_TOKEN` secret.

## Required MATLAB Products in CI
- `Deep_Learning_Toolbox`
- `Signal_Processing_Toolbox`
- `DSP_System_Toolbox`
- `Communications_Toolbox`
- `Statistics_and_Machine_Learning_Toolbox`
- `Parallel_Computing_Toolbox`

## Verified Live CI Status & GPU-vs-CPU Note (`v3.0`)
- **`CI Integrity Gate` (`Repo & Scientific Integrity Gate`):** Passing on `ubuntu-latest` and enforced as a required branch-protection status check on `main`.
- **`MATLAB Integrity Tests` (`MATLAB Integrity Test Suite`):** Passes **Tests 1–10** and all Test 11 mathematical/GMI/freshness checks on `ubuntu-latest` CPU, and fails only at `tests/run_all_tests.m:350` (`abs(v - stored) < 1e-6`) because NVIDIA CUDA cuDNN (RTX 4050) vs. CPU oneDNN float32 accumulation differs by `7.63e-6` (`2 / 262,144` bits, 4-QAM) and `1.91e-5` (`10 / 524,288` bits, 16-QAM). Issue #5 tracks relaxing CPU validation parity tolerance (`~canUseGPU() -> 1e-4`) for `v3.1`, after which `MATLAB Integrity Test Suite` can be added as a required merge check on CPU runners too (on GPU it passes with `0.00e+00`).

## Switching to Private Repository or Self-Hosted GPU Runner (Optional)
1. **If converted to private:** Add an encrypted repository secret `MLM_LICENSE_TOKEN` (`Settings -> Secrets and variables -> Actions`) obtained from a valid MATLAB Batch Licensing Token, and pass `token: ${{ secrets.MLM_LICENSE_TOKEN }}` to `matlab-actions/setup-matlab@v2`.
2. **For GPU validation / 512K-frame RTX 4050 retraining in CI:** Register a local self-hosted runner on the workstation (`runs-on: self-hosted`) with CUDA + MATLAB R2026b installed.
