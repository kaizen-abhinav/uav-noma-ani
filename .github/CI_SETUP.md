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

## Active CI Workflows (`v3.1`)
- **`CI Integrity Gate` (`Repo & Scientific Integrity Gate`):** Fast Python check verifying repo hygiene (no temp/legacy files), zero oracle TX leaks in `src/phy/` and `src/ml/`, canonical `.mat` + `Fig1`–`Fig8` PNG/PDF presence, and valid markdown links. Required on `main` (`strict: false`).
- **`MATLAB Integrity Tests` (`MATLAB Integrity Test Suite`):** Executes essential tests (`Tests 1–11`) in `tests/run_all_tests.m` natively on `ubuntu-latest` CPU (with `1e-4` CPU/GPU float32 parity tolerance).

## Switching to Private Repository or Self-Hosted GPU Runner (Optional)
1. **If converted to private:** Add an encrypted repository secret `MLM_LICENSE_TOKEN` (`Settings -> Secrets and variables -> Actions`) obtained from a valid MATLAB Batch Licensing Token, and pass `token: ${{ secrets.MLM_LICENSE_TOKEN }}` to `matlab-actions/setup-matlab@v2`.
2. **For GPU validation / 512K-frame RTX 4050 retraining in CI:** Register a local self-hosted runner on the workstation (`runs-on: self-hosted`) with CUDA + MATLAB R2026b installed.
