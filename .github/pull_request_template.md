## Summary
<!-- Briefly describe what issue this PR resolves (e.g., Fixes #1) and verify zero physical/oracle shortcuts. -->

## Mandatory Scientific & Reproducibility Checklist
- [ ] `tests/run_all_tests.m` passes headlessly with all 11 integrity checks green.
- [ ] No oracle TX leaks (`txMeta.s1`, `txMeta.s2`, `txMeta.txGain`, `txMeta.scaleFactor`, `chState.h1_true`, `chState.he_true`) in `src/phy/` or `src/ml/`.
- [ ] Checkpoint freshness verified: if `config/*.m`, `src/channel/*.m`, `src/phy/*.m`, or `src/ml/*.m` changed, BOTH `deepsic_net*.mat` and `unified_paper_results.mat` are updated (or `skip-retrain-check` applied with proven `0.00e+00` invariance).
- [ ] All 8 `.png` (300 DPI) + `.pdf` (vector) figure pairs generated cleanly from `unified_paper_results.mat`.
- [ ] `README.md` and `docs/*.md` numbers synced verbatim to `results/data/unified_paper_results.mat`.
