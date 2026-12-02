# Cross-Domain Hierarchical Federated Learning for IoT Streaming (HFL-DA)

Simulation code and per-seed results for a three-tier edge–fog–cloud federated learning study on four IoT security datasets (TON_IoT, N-BaIoT, CICIoT2023, Edge-IIoTset).

**Author:** Ramil Hasanov

## Contents

| Path | Description |
|---|---|
| `code/Ramil_FL_v4.ipynb` | Full experiment pipeline as a Colab notebook, with the outputs of the run reported in the article |
| `code/Ramil_FL_v4.py` | The same code as a single Python script |
| `results/main_results.csv` | Main experiments: 10 scenarios × 10 seeds (accuracy, balanced accuracy, macro-F1, MCC, per-domain and per-class metrics, communication volume, latency) |
| `results/ablation.csv` | Ablations, single-domain federations and leave-one-domain-out experiments (5 seeds) |
| `results/window.csv` | Window-size study, W ∈ {5, 10, 20, 30, 50} (5 seeds) |
| `results/drift.csv` | Concept-drift scenario (5 seeds) |
| `results/OZET_RAPOR.txt` | Summary report printed by the last cell (configuration, selected hyperparameters, statistics) |

## What the code does

- Eight edge clients (two per dataset), two fog nodes, one cloud.
- Compared methods: FedAvg (edge-to-cloud and hierarchical), FedProx, a streaming (Adam) variant, FedBN, HFL-DA (hierarchical FL with one input adapter per domain, aggregated only at the fog tier), local-only and centralized training.
- Deterministic round-based stream simulation (20 records/s per client, 2.0 s rounds, 30 rounds), 5% record-level packet loss and 10% client-level dropout.
- Communication volume counted as the bytes actually sent on every link and direction; latency from an explicit network model (link bandwidth, delay, jitter, shared ingress capacity, retransmission).
- Leakage control (label-related columns removed, train/test duplicates removed), 72/8/20 train/validation/test split, ANOVA-F feature selection fitted on training data only, learning rates selected on the validation set.
- 10 seeds for the main experiments; paired t-tests, 95% confidence intervals, TOST equivalence tests.

## Datasets

The raw datasets are several GB in size and are therefore not stored in this repository. The copies used in the experiments are available in Google Drive (all datasets: https://drive.google.com/drive/folders/1OHeAtFlxZapCE2s-jG57nPvO0iqGxTOB):

| Dataset | Google Drive folder |
|---|---|
| TON_IoT | https://drive.google.com/drive/folders/1-18TLKa-BT3sCOOfXFA2nl-Trk9B6UOE |
| N-BaIoT | https://drive.google.com/drive/folders/1Rk0nVaGqZnnq90ksNlJNy2okW2hJrcJN |
| CICIoT2023 | https://drive.google.com/drive/folders/1iAqavFibfC48Pfs_rh3EzmDTTl44uXAe |
| Edge-IIoTset | https://drive.google.com/drive/folders/1_664ydaR2PV17AHf-TEW9-o7EC4gCPjD |

The datasets were created by their original authors; please cite them and follow their terms of use. Original sources:

| Dataset | Source |
|---|---|
| TON_IoT | UNSW Canberra – https://research.unsw.edu.au/projects/toniot-datasets |
| N-BaIoT | UCI Machine Learning Repository – https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot |
| CICIoT2023 | Canadian Institute for Cybersecurity – https://www.unb.ca/cic/datasets/iotdataset-2023.html |
| Edge-IIoTset | IEEE DataPort / Kaggle (Ferrag et al., 2022) |

Expected layout (the paths can be changed in `PATHS`, cell 1; if a file is not found there, the code searches Google Drive automatically):

```
MyDrive/
├── TON_IOT/ton-iot.csv
├── N-BaIoT/            # the per-device CSV files (benign / mirai / gafgyt)
├── CIC_IoT/ciciot.csv
└── EdgeIIoT/edgeiiot.csv
```

## How to run

1. Open `code/Ramil_FL_v4.ipynb` in Google Colab and mount Google Drive.
2. Run all cells. A full run takes roughly 1–2 hours on the Colab CPU runtime.
3. Results are written to `MyDrive/fl_v4_results/` (the CSV files above and `OZET_RAPOR.txt`).

Set the environment variable `FL_QUICK=1` for a short smoke test (6 rounds, 2 seeds, smaller samples).

Requirements: Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `scipy`, `torch` (CPU).

## Citation

If you use this code, please cite the corresponding article (citation will be added after publication).
