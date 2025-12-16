# LMSA-Net
This is the official implementation of the paper titled "LMSA-Net: A Lightweight Multi-Scale Attention Network for EEG-Based Emotion Recognition".

## Overview
![image](./fig/model.png)
This repository provides the LMSA-Net implementation and training scripts for EEG-based emotion recognition.
It currently includes three example scripts for **subject-dependent** training/testing with **trial-level** splits:
- SEED: [main_subject_dependent_seed_trial_split.py](main_subject_dependent_seed_trial_split.py)
- SEED-IV: [main_subject_dependent_seed_iv_trial_split.py](main_subject_dependent_seed_iv_trial_split.py)
- DEAP: [main_subject_dependent_deap_trial_split.py](main_subject_dependent_deap_trial_split.py)


Training/testing is built on PyTorch Lightning, and logs are written with TensorBoard.

## Key Features

- **Lightweight Architecture**: LMSA-Net is designed to be computationally efficient while maintaining high accuracy for EEG-based emotion recognition.
- **Multi-Scale Attention**: The network incorporates multi-scale temporal convolutions (kernel sizes: 16, 32, 64) to capture features at different time scales.
- **SimAM Attention Module**: Utilizes parameter-free SimAM (Simple, Parameter-Free Attention Module) for spatial attention.
- **Multiple Dataset Support**: Ready-to-use implementations for three major EEG emotion recognition datasets (SEED, SEED-IV, DEAP).
- **Subject-Dependent Training**: Supports subject-dependent emotion recognition with trial-level stratified splits.
- **Easy Experiment Tracking**: Integrated with TensorBoard for comprehensive logging and visualization.

## Requirements

- Python 3.8.20
- PyTorch 2.4.1

```bash
# CUDA 11.8
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# CUDA 12.4
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
```


Dependencies are pinned in [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

## Data Preparation

Important: in all three scripts, `data_path` is currently a **hard-coded absolute path**. You must update it to match your local dataset location.

### [SEED](https://bcmi.sjtu.edu.cn/home/seed/seed.html)
Script: [main_subject_dependent_seed_trial_split.py](main_subject_dependent_seed_trial_split.py)

- You need the SEED `Preprocessed_EEG/` directory (including `label.mat` and per-subject/session `.mat` files).
- Update in the script:

```python
data_path = '/path/to/SEED/Preprocessed_EEG/'
```

Loading logic is implemented in [data/load/seed.py](data/load/seed.py):

- Splits into segments of `split_time` seconds (segment length `200 * split_time`).

### [SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html)

Script: [main_subject_dependent_seed_iv_trial_split.py](main_subject_dependent_seed_iv_trial_split.py)

- You need the SEED-IV raw EEG `eeg_raw_data/1/` directory (this repo defaults to `.../eeg_raw_data/1/`, i.e., session 1).
- Update in the script:

```python
data_path = '/path/to/SEED_IV/eeg_raw_data/1/'
```

Loading logic is implemented in [data/load/seed_iv.py](data/load/seed_iv.py).

- Splits into non-overlapping segments of `split_time` seconds (segment length `200 * split_time`).

### [DEAP](http://eecs.qmul.ac.uk/mmv/datasets/deap/)
Script: [main_subject_dependent_deap_trial_split.py](main_subject_dependent_deap_trial_split.py)

- You need the DEAP `data_preprocessed_matlab/` directory (containing `s01.mat` ~ `s32.mat`).
- Update in the script:

```python
data_path = '/path/to/DEAP/data_preprocessed_matlab/'
```

Loading logic is implemented in [data/load/deap.py](data/load/deap.py):

- Uses only the first 32 EEG channels (ignores the last 8 peripheral physiological channels).
- By default, it skips the 3-second baseline (`use_baseline=False`).
- Splits each trial into non-overlapping segments of `split_time` seconds (DEAP sampling rate is 128Hz, so segment length is `128 * split_time`).
- Converts continuous labels to binary classes with `threshold=5.0` (`valence` or `arousal`).



## Training & Testing (Quick Start)
### SEED (Stratified trial split with fixed #train trials)

```bash
python main_subject_dependent_seed_trial_split.py
```

Default settings:

- `split_time = 1` (input length `200`)
- Uses session 1 only (the code selects `seed.eeg_data[subject_id][0]`)
- Trial-level majority-label stratification: trains on `train_size=9` trials, remaining trials for test
- `epoch = 300`
- Model: `num_electrodes=62, num_classes=3, depth=9`

### SEED-IV (Stratified trial split with fixed #train trials)

```bash
python main_subject_dependent_seed_iv_trial_split.py
```

Default settings:

- `split_time = 1` (input length `200`)
- Trial-level majority-label stratification: trains on `train_size=20` trials, remaining trials for test
- `epoch = 300`
- Model: `num_electrodes=62, num_classes=4, depth=9`
### DEAP (Random trial hold-out)

```bash
python main_subject_dependent_deap_trial_split.py
```

Default settings (edit directly in the script if needed):

- `split_time = 5` (5-second segments, input length `128 * 5`)
- `label_type = 'arousal'` (or `'valence'`)
- Binary threshold: `threshold = 5.0`
- Random trial split: `train_ratio = 0.7`
- `epoch = 120`
- Model: `num_electrodes=32, num_classes=2, depth=9`



## Logging & Visualization

The scripts use `TensorBoardLogger(save_dir=<save_dir>, name=<name>, version=<version>)`.

Logs are written to `<save_dir>/<name>/<version>/`（e.g., `./LMSA-{split_time}s-seed-random_seed={base_seed}-epoch={epoch}/subject_train_0/` (contains `events.out.tfevents...`)）


To get the results:
```bash
tensorboard --logdir <save_dir>/<name>/
```

## Acknowledgements

We gratefully acknowledge the following datasets used in this work:

- **SEED**: [SJTU Emotion EEG Dataset (SEED)](https://bcmi.sjtu.edu.cn/home/seed/seed.html)
- **SEED-IV**: [SJTU Emotion EEG Dataset (SEED-IV)](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html)
- **DEAP**: [DEAP: A Database for Emotion Analysis using Physiological Signals](http://eecs.qmul.ac.uk/mmv/datasets/deap/)

This implementation is built on [PyTorch](https://pytorch.org/) and [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/).

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{lmsa-net,
  title={LMSA-Net: A Lightweight Multi-Scale Attention Network for EEG-Based Emotion Recognition},
  author={{Author Names}},
  journal={{Journal/Conference Name}},
  year={2024}
}
```

*Note: Please update the citation with actual publication details when available.*

## Contact

For any questions or issues, please open an issue on this repository or contact the authors.
