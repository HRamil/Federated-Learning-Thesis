# Cross-Domain Hierarchical Federated Learning for IoT Streaming (HFL-DA)

Simulation code and per-seed results for a three-tier edge–fog–cloud federated learning study on four IoT security datasets (TON_IoT, N-BaIoT, CICIoT2023, Edge-IIoTset).

**Author:** Ramil Hasanov

## Contents

```
v4/   code and results reported in the original article
v5/   revised code and results (current version)
```

| File | Description |
|---|---|
| `v5/Ramil_FL_v5.ipynb` | v5 experiment pipeline as a Colab notebook, with the outputs of the run |
| `v5/Ramil_FL_v5.py` | The same v5 code as a single Python script |
| `v5/OZET_RAPOR_v5.txt` | Summary report printed by the v5 notebook |
| `v5/FL_v5_Sonuc_Raporu.docx` | v5 result tables with explanations and the comparison with v4 (Turkish) |
| `v4/Ramil_FL_v4.ipynb` | v4 experiment pipeline as a Colab notebook, with the outputs of the run reported in the original article |
| `v4/Ramil_FL_v4.py` | The same v4 code as a single Python script |
| `v4/main_results.csv` | v4 main experiments: 10 scenarios × 10 seeds |
| `v4/ablation.csv` | v4 ablations, single-domain federations and leave-one-domain-out experiments (5 seeds) |
| `v4/window.csv` | v4 window-size study, W ∈ {5, 10, 20, 30, 50} (5 seeds) |
| `v4/drift.csv` | v4 concept-drift scenario (5 seeds) |
| `v4/OZET_RAPOR.txt` | v4 summary report |

## v5 revision (changes relative to v4)

- **Common random numbers:** packet loss and client dropout are drawn from a fixed per-client generator, and latency and mini-batch sampling use separate generators. All methods and both topologies therefore see identical conditions for a given seed. Under identical conditions, edge-to-cloud and hierarchical FedAvg give identical accuracy, because a weighted average of weighted averages equals the flat weighted average; the two topologies differ only in communication volume and latency.
- **Learning rate selected on the validation set for every method**, including local-only and all centralized baselines. The grid now includes 0.1, and selection averages two seeds.
- **Leakage study:** every experiment runs with two feature sets: `base` (the v4 columns) and `strict`. `strict` additionally drops suspicious identifier and protocol-state columns: in Edge-IIoTset `udp.stream`, `tcp.ack_raw`, `tcp.ack`, checksums, `tcp.options`, `tcp.dstport`, `tcp.srcport` and payload/URI text fields; in TON_IoT `src_port`, `dns_query` and `http_uri`; in every dataset, high-cardinality free-text columns. Single-feature AUC is reported for every selected feature.
- **Centralized baselines:** in `Central_seq` (the v4 method) clients are processed in a fixed order, so every mini-batch comes from a single dataset. `Central_mixed` uses the same stream and step budget but shuffles each round's records across all datasets. `Central_offline` trains on the full training set with shuffled mini-batches.
- **Common test set:** a test row that duplicates a training row under either feature set is removed from both, so `base` and `strict` are evaluated on the same 8,463 test rows.
- **Dataset order and fog assignment:** the main experiments are repeated with the datasets in different orders (for example TON_IoT last), with different fog pairings, and with the two clients of each dataset placed in different fog nodes.
- **Feature-order (shuffle) experiment:** the 20 selected features of each dataset are placed in the input vector in seven different orders (CSV column order, ANOVA-F order and five random permutations), and the results of each order are reported separately.
- **Feature alignment report:** the summary reports the same-name columns shared by the datasets and how many input positions carry the same feature in all four domains. This motivates the per-domain input adapters in HFL-DA.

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

1. Open `v5/Ramil_FL_v5.ipynb` in Google Colab and mount Google Drive.
2. Run all cells. The learning rates are read from `MyDrive/fl_v5_results/` if a previous validation run exists there; otherwise they are selected again.
3. Results are written to `MyDrive/fl_v5_final_results/`, and the summary report to `OZET_RAPOR_v5_final.txt` in the same folder. If the Colab session disconnects, run the notebook again: finished seeds are read from the CSV files and skipped.

The v4 notebook (`v4/Ramil_FL_v4.ipynb`) runs the same way and writes to `MyDrive/fl_v4_results/`.

Set the environment variable `FL_QUICK=1` for a short smoke test (6 rounds, 2 seeds, smaller samples).

Requirements: Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `scipy`, `torch` (CPU).

## Citation

If you use this code, please cite the corresponding article (citation will be added after publication).
