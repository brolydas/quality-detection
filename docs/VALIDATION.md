# Verification record

Completed locally:

- Original archive SHA-256 validation, all 723 processed-image hashes, split/group/exact-content leakage checks.
- Both model fits and held-out evaluations; complete predictions and masks retained.
- Frozen encoder export/reload parity: maximum absolute difference 0.0 on the recorded parity input.
- Refit of both models with the bundled encoder: bank differences 0.0; threshold differences 0.0. Evidence in `reports/reproducibility.json`.
- Ten contract tests passed; `reports/test_results.txt` retains output.
- Real-model API integration: wood/carpet image predictions and overlays; mismatched banana input rejected without explicit exploratory mode; exploratory mode returned unvalidated with no grade. Evidence in `reports/api_integration.json`.
- Frontend JavaScript parsed successfully with `node --check`.
- Full bootstrap verified encoder/shards and reconstructed the complete derived dataset.
- PDF report rendered and visually inspected for layout and legibility.

Limits:

- Browser launch attempts were blocked by the execution host's browser/socket restrictions. No successful browser interaction or visual web screenshot is claimed.
- Browser camera, physical camera hardware, machine integration, Docker build and embedded target board were not tested.
- No banana-fiber evaluation, grade model, strength/moisture validation, multi-seed study or external validation was performed.
- CPU inference latency in `reports/*/metrics.json` uses eager encoder evaluation. `reports/runtime_benchmark.json` separately measures the exported encoder in a fresh inference process. Neither is a board performance guarantee.

The repository workflow reruns the contract tests on GitHub Actions. Check the actual remote run before describing CI as passed.
