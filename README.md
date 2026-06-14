# HIFU-mHC-Diff

Official implementation of **Real-Time Hardware-Free HIFU Interference Suppression via Teacher-Student Diffusion Framework**.

This repository contains the core training and inference code for our MICCAI 2026 paper. The method suppresses HIFU acoustic interference directly from standard B-mode ultrasound images without raw RF data or additional hardware synchronization.

<p align="center">
  <img src="assets/mhc_diff_framework.png" width="82%" alt="mHC-Diff framework">
</p>

## Method

HIFU-mHC-Diff uses a two-stage teacher-student diffusion framework:

- A diffusion teacher learns a high-fidelity clean-image prior.
- A one-step student distills the teacher for real-time inference.
- The mHC-UNet backbone uses manifold-constrained Hyper-Connections to separate HIFU artifacts from anatomical structures.

The one-step student is the recommended model for deployment.

## Results

<p align="center">
  <img src="assets/qualitative_results.png" width="86%" alt="Qualitative HIFU interference suppression results">
</p>

<p align="center">
  <img src="assets/inference_latency.png" width="72%" alt="Inference latency comparison">
</p>

## Installation

```bash
conda create -n hifu-mhc-diff python=3.10
conda activate hifu-mhc-diff
pip install -r requirements.txt
```

The default requirements use the PyTorch CUDA 12.4 wheels (`torch==2.6.0+cu124`). For a different CUDA version, replace the PyTorch installation lines in `requirements.txt` with the matching wheels from PyTorch.

## Data

This repository includes 10 paired training samples under:

```text
sample_data/input/
sample_data/label/
```

For your own data, use the same paired folder structure:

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

`input/` contains HIFU-corrupted frames and `label/` contains clean targets with matching file names. See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) for details.

## Inference

For one-step inference, download the release student checkpoint from [Baidu Netdisk](https://pan.baidu.com/s/1lrANrW8sAnYz3s4FYpnTEA). To obtain the extraction code, please email [dcaiac@connect.ust.hk](mailto:dcaiac@connect.ust.hk?subject=HIFU-mHC-Diff%20checkpoint%20request) with the subject `HIFU-mHC-Diff checkpoint request` and briefly describe your intended use. After downloading, place the checkpoint at `checkpoints/student_mhc/best_student.pt`.

One-step student inference:

```bash
python -m hifu_mhc_diff.infer \
  --use_onestep true \
  --data_root /path/to/DATA_ROOT \
  --ckpt checkpoints/student_mhc/best_student.pt \
  --config hifu_mhc_diff/config/student_mhc_release.yaml \
  --out_dir outputs/student_mhc \
  --split test \
  --batch 4 \
  --gpus 0
```

Teacher inference:

```bash
python -m hifu_mhc_diff.infer \
  --use_onestep false \
  --data_root /path/to/DATA_ROOT \
  --ckpt checkpoints/teacher_mhc/ckpt_latest.pt \
  --config hifu_mhc_diff/config/teacher_mhc_release.yaml \
  --out_dir outputs/teacher_mhc \
  --split test \
  --steps 10 \
  --batch 4 \
  --gpus 0
```

## Training

Update dataset paths and output directories in the config files first.

```bash
python -m hifu_mhc_diff.01_train_teacher_mhc --config hifu_mhc_diff/config/teacher_mhc_release.yaml --gpu 0
python -m hifu_mhc_diff.04_train_onestep_mhc --config hifu_mhc_diff/config/student_mhc_release.yaml --gpu 0
```

For multi-GPU student training:

```bash
torchrun --nproc_per_node=4 -m hifu_mhc_diff.04_train_onestep_mhc_ddp \
  --config hifu_mhc_diff/config/student_mhc_release.yaml
```

## Citation

```bibtex
@inproceedings{cai2026hifumhcdiff,
  title     = {Real-Time Hardware-Free HIFU Interference Suppression via Teacher-Student Diffusion Framework},
  author    = {Cai, Dejia and Abdollahi, Ali and Wang, Xi and Yang, Kun and Guo, Zhaohui and Zhou, Xiaowei and Chen, Hao},
  booktitle = {International Conference on Medical Image Computing and Computer Assisted Intervention},
  year      = {2026}
}
```

## License

The code is released for non-commercial use only under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use is not permitted without prior written permission. The bundled sample data are provided only for format demonstration and quick testing with this repository.
