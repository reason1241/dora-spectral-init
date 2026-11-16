# Historical result inventory

The following eight studies exist in this checkout, each with `study.json` and
`analysis/statistics.json`. This inventory records artifact availability, not an
audit that every planned run completed or that every result is numerically valid.
All use Qwen2.5-1.5B and confirmation seeds 101/202/303. Their protocols differ;
do not combine them into one homogeneous rank comparison.

| Report path under `reports/` | Design | Recorded source revision |
| --- | --- | --- |
| `bshook9/rank-4-validation300/study` | Rank 4, LR × gamma search, eight conditions | `9839c41343c53913d7e9152c47e9b00d2c81a64c` |
| `mchoi345/rank-8/study` | Rank 8, LR × gamma search, eight conditions | `9839c41343c53913d7e9152c47e9b00d2c81a64c` |
| `mchoi345/study-main` | Rank 16, LR × gamma search, eight conditions | `f17bc5e1cf12ed1c375960efb185b7e637900915` |
| `mchoi345/reduced-rank-sweep/rank-4/study` | Fixed gamma 1, four conditions | `295d2d7063761d4d3898d32a61edf886c94b1bb7` |
| `mchoi345/reduced-rank-sweep/rank-8/study` | Fixed gamma 1, four conditions | `295d2d7063761d4d3898d32a61edf886c94b1bb7` |
| `mchoi345/reduced-rank-sweep/rank-16/study` | Fixed gamma 1, four conditions | `4482161c133fd4bfeee76711bb6e67b50ee82512` |
| `mchoi345/reduced-rank-sweep/rank-32/study` | Fixed gamma 1, four conditions | `4482161c133fd4bfeee76711bb6e67b50ee82512` |
| `mchoi345/reduced-rank-sweep/rank-64/study` | Fixed gamma 1, four conditions | `4482161c133fd4bfeee76711bb6e67b50ee82512` |

The search studies record gamma choices 0.1/0.3/1. The reduced studies use
A-S/A-R/D-S/D-R. Consult each saved manifest and selections for its complete settings.
No local `.pt` checkpoints exist within these eight report trees. Saved metadata
points to cluster data under:

- Bryan's rank 4: `/storage/ice1/9/6/bshook9/dora-spectral-init/runs/rank-4/data`.
- Myeongsun's studies: `/storage/ice1/1/3/mchoi345/cs6222-SMR/dora-spectral-init/runs/`,
  with `rank-8/data`, `data`, or `reduced-rank-sweep/rank-N/data` as appropriate.

These paths are metadata references; their current remote availability has not
been verified. Report-only archives can preserve local evidence but cannot recover
missing checkpoints or prepared data. Use the recorded source revision for historical
execution and inspect saved provenance for any tracked changes at execution time.

`reports/pilot.md` describes an older dense FP32 arithmetic path and a later BF16
investigation. Its cited `runs/legacy-pilot-source.tar.gz` is absent locally.
Those numbers are historical and do not establish behavior of the current code.

No historical reports or raw evidence were moved or deleted in this output migration.
Archive tooling is documented in [outputs](OUTPUTS.md). Before deleting any originals,
locate the raw evidence and checkpoints, inventory completion/failures/selections,
store an archive in durable team storage, and verify a restore.
