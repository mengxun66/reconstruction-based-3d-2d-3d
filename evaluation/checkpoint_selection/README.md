# Checkpoint selection

| File | Content |
|---|---|
| `loss_fit.json` | Continuous three-segment piecewise-linear fit of the mean training loss per epoch (change points searched on a 0.05-epoch grid); four fitting specifications per model; eligible checkpoints |
| `tableA4_sensitivity.csv` | Change points, eligible checkpoints and selected epoch under each specification (Table A.4) |
| `kid_results.csv` | Diagnostic KID (mean and SD over 50 subsets of 16 cases) for every saved checkpoint, epochs 2–20 |
| `kid_per_subset.csv` | KID of every checkpoint in every subset, with the case identifiers of the subset |
| `selection.json` | Selected epoch, subset wins among eligible and all checkpoints, comparison with the runner-up |

KID values are in raw units (multiply by 10³ for the values in the manuscript). The diagnostic subsets are 20 training cases per height domain; this is an in-sample diagnostic.
