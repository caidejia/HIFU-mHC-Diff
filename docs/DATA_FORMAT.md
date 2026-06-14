# Data Format

`HIFUDataset` supports the standard split-based paired image layout:

```text
DATA_ROOT/
  train/
    input/
    label/
  val/
    input/
    label/
  test/
    input/
    label/
```

It also supports the direct paired layout used by the bundled sample data:

```text
sample_data/
  input/
  label/
```

`input/` contains HIFU-corrupted frames, and `label/` contains clean target frames with matching file names. Images are loaded as grayscale and normalized to `[-1, 1]`.

The modality label is inferred from the file-name suffix:

- `_DW` -> 0
- `_LS` -> 1
- `_WB` -> 2

`PairedNPYDataset` is used for one-step distillation. It expects:

```text
PAIRS_ROOT/
  train/*.npy
  val/*.npy
```

Each `.npy` file has first dimension 5:

```text
[latent_noise, teacher_prediction, hifu_condition, class_id, clean_ground_truth]
```
