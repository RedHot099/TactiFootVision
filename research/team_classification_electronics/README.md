# Team classification: Electronics revision (November 2026)

Re-analysis behind the 2026-11-20 revision of the team-classification paper. One job, run on the lab machine (the frames, weights and January cache live there):

```bash
tf-lab run --notify <thread> uv run --script research/team_classification_electronics/run.py
```

- `legacy/`: the January 2026 experiment script and embedders, copied unchanged from commit `7c8e340`.
- `frozen_configurations.json`: configurations and comparisons for the test matches, committed before the test run.
- `january.py`: loads the legacy code. Its only change to the method is the SAM2 fix: the January code passed pixel boxes with `normalize_coords=False`, so the prompts fell outside the image.
- `extract.py`: features, the reproduction gate against the January cache (the test split is read only after it passes), sample flow, mask audit, timing.
- `analysis.py`: per-clip scores at crop and track level. Statistics and figures are built in the articles repository from `per_clip.csv`.
- `reporting/`: the per-clip scores of that job and the scripts that turn them into the statistics and tables of the paper (run `electronics_revision_analyses.py`, then `electronics_revision_tables.py`). The per-clip scores can be checked without the frames or the January cache.
- `diagnose.py`: follow-up check of track averaging for the standardized histogram.
- `koshkina/`: clean-room reimplementation of the unsupervised team embedding of Koshkina et al. (CVPRW 2021, arXiv:2104.10068) on the same clips, with the comparisons frozen before the test matches were scored (`koshkina_frozen.json`), tests, and the per-clip scores of job `1130-194845-cf60908` (`scores/`). No file of the upstream repository `mkoshkina/teamId` (CC BY-NC 3.0) is copied. Run from the repository root with `tf-lab run --notify <thread> uv run --script research/team_classification_electronics/koshkina/koshkina.py --stage all`.
