# NYUv2 Experiment

Modification of the code in [Nash-MTL](https://github.com/AvivNavon/nash-mtl).

## Dataset

Use the preprocessed NYUv2 data with the `train`, `val`, and `test` splits from the experiment. Each split needs `image`, `label`, `depth`, and `normal` directories with matching `.npy` filenames. The trainer uses `val` to select the epoch and `test` to obtain its reported metrics. [Dataset download](https://www.dropbox.com/sh/86nssgwm6hm3vkb/AACrnUQ4GxpdrBbLjb6n-mWNa?dl=0)

## Rerun DB-MTL and 10-step DiBS-MTL

From the repository root, with the [MTL environment](../../README.md) active, run

```bash
python mtl/experiments/nyuv2/rerun_table2.py \
  --data-path /path/to/nyuv2 --output-dir nyuv2-table2 --gpu 0
```

The defaults follow Appendix B.2 with MTAN, augmentation, 200 epochs, batch size 2, and seeds 1, 7, and 42. Adam starts at `1e-4` and drops to `5e-5` after 100 epochs. The multi-step method uses 10 bargaining steps with the existing radius `1e-3` and inner step size `2e-4`.

The output directory contains a log and full-precision `result.json` for each run, `per_seed.csv` with the selected epoch and nine test metrics, and `summary.csv` with the means across seeds. The trainer uses the printed Table 2 STL row to compute validation Δm for epoch selection. Both test Δm columns in the CSV files now use that same reference. The calculation gives all nine metrics equal weight and uses negative values for improvement over STL.

Use `--dry-run` to preview the commands or `--epochs 1 --seeds 1` for a short training check. Use `--audit-table` to recalculate Δm from the printed rows without PyTorch or the dataset.

```bash
python mtl/experiments/nyuv2/rerun_table2.py --audit-table
```
