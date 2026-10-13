# V131 freeze — 2026-10-13

Private retrospective engineering freeze of `pair_radial_plus_single_invariants_w4`.

- Exactly 192 training fitness labels; frozen TEM-1 AF3 Pair + Single features and WT basis.
- Independent confirmation: random_mutation mean Spearman 0.6068255585605689; held_out_position 0.6027629007043727 (20 seeds each). **The two-split ≥0.70 target has not been met.**
- Python API and CLI for label-free featurization, training, checkpoint loading and prediction; detailed Chinese README with tensor/ID/reference contracts.
- Byte-identical historical numerical sources, original configuration/locks, confirmation metrics/scatter, complete SHA256 manifest.
- Packaging regression against the first already-completed confirmation seed for both splits: maximum prediction difference <3e-11. Not a new confirmation or a new outer-fitness evaluation.
- No cohort labels, raw AF3 tensors, per-mutation prediction tables, trained weights, credentials or sealed confirmation results included.

Download the source ZIP and `.sha256` sidecar; verify with `shasum -a 256 -c MatchGPR-v131-20261013.zip.sha256`, then run `python -m matchgpr verify` and the tests from the extracted source. See README for installation and integration. No new open-source license is granted by this private release.
