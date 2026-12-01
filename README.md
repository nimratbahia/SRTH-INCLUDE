# Signer-independent evaluation of the INCLUDE Indian Sign Language benchmark

Code and protocol files for the paper:

> N. K. Bahia and R. Rani. *Seen signers, inflated scores: a signer-independent protocol for the INCLUDE Indian Sign Language benchmark and a signer-robust two-hand keypoint network.* Submitted to Signal, Image and Video Processing (under review).

## What this repository contains

| Folder | Contents |
|---|---|
| `protocols/include_protocols.csv` | One row per available INCLUDE video (4,284): word, official split, recording-run ID, anonymous signer ID (0-10), mixed-run flag, and the P-RUN split |
| `protocols/p_loso_folds.csv` | Leave-one-signer-out folds: test signer and validation signer of each of the 11 folds, with video counts |
| `code/p3_train.py` | Data loading, the three protocols, the baselines (BiLSTM, Transformer, ST-GCN) and SRTH-Net with its ablations; training and evaluation |
| `code/extract_keypoints_colab.py` | Keypoint extraction from the INCLUDE videos with MediaPipe (as run in Google Colab) |
| `code/signer_grouping_colab.py`, `code/signer_index_final_colab.py` | Face-based grouping of recording runs into anonymous signers (as run in Colab; face data are not released) |
| `code/compile_results.py`, `code/statistics.py`, `code/figures_latency.py` | Compilation of results, validation-based model selection, Wilcoxon/Holm tests, bootstrap intervals, figures and timing |
| `data/kp_cache.npz` | MediaPipe keypoints for all 4,284 videos (64 frames x 55 points x (x, y, presence)) so that training can be reproduced without reprocessing videos |
| `results/` | Per-run result files (312 runs), summary tables and per-signer accuracy |
| `code/figures/` | Scripts that draw every figure in the paper (see "Reproducing the figures") |
| `code/colab_gradcam.py` | Grad-CAM run (Colab): retrains SRTH-Net on P-LOSO fold 2, seed 0, computes Grad-CAM and joint saliency, and extracts the INCLUDE frames used in the figures |
| `results/gradcam/gradcam.json` | Output of the Grad-CAM run (illustration only; this retrained model reached 72.4% on the held-out signer) |
| `figures/` | Figures used in the paper |

## Data

The videos are not redistributed. Download INCLUDE from Zenodo (record 4010759, CC BY 4.0). The official split lists are from the AI4Bharat/INCLUDE repository (commit df348f4). Eight split-list videos (class "Second (Number)") are not in the Zenodo release, so all experiments use 4,284 videos and 262 classes.

## Protocols

- **P-OFF**: official split (3,121 / 347 / 816 available videos).
- **P-RUN**: per word with at least 3 runs, whole recording runs are assigned to test (~19%); validation is 8% of the remaining training videos; protocol seed 0 (2,832 / 382 / 1,070). No test run shares videos with training.
- **P-LOSO**: each of the 11 anonymous signers is held out for test in turn (see `p_loso_folds.csv`).

Recording runs are back-to-back takes of the same word, identified from consecutive camera file counters (gap of at most 2). Signer IDs were inferred from face embeddings and checked visually; they are anonymous numbers and are not linked to any personal information.

## Reproducing the experiments

```python
import sys, pathlib; sys.path.insert(0, "code")
import p3_train as P
P.FULL = pathlib.Path('data')           # folder with kp_cache.npz and the signer index files
P.OUT = pathlib.Path('results/new_runs'); P.OUT.mkdir(parents=True, exist_ok=True)
tasks = P.task_list(['P-OFF', 'P-RUN']) + P.task_list(['P-LOSO'], n_signers=11)
P.run(tasks)                            # one JSON per protocol / fold / model / seed
```

Training used PyTorch on an NVIDIA T4 GPU (Google Colab). Hyperparameters are in `P.HP`.

## Reproducing the figures

```bash
cd code/figures
python make_figs.py      # dataset, leakage, protocols, processing, error figures
python fig_results.py    # accuracy by protocol and per-signer accuracy
python fig_arch.py; python fig_workflow.py
python fig7_sr.py; python figS1_sr.py
```

Figures are written to `figures/out/`. The scripts read only files in this repository. Figures that show real video frames (`fig_real.py`, `fig_sr.py`) also need the frames extracted by `code/colab_gradcam.py`, copied into `results/gradcam/`; the frames come from INCLUDE (CC BY 4.0) and are not redistributed here. Set `SRTH_ROOT` to the repository folder if the scripts are run from elsewhere.

## Privacy

Face crops and face embeddings were used only to group videos into anonymous signer IDs. They were kept in a private workspace and are not part of this repository.

## Licence

Code: MIT licence. Protocol files and keypoints are derived from INCLUDE and are shared under CC BY 4.0; please also cite the INCLUDE dataset:

> A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra. INCLUDE: A large scale dataset for Indian Sign Language recognition. ACM Multimedia 2020. https://doi.org/10.1145/3394171.3413528
