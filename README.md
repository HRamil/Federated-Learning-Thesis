# Cross-Domain Hierarchical Federated Learning for IoT Streaming (HFL-DA)

Simulation code and per-seed results for a three-tier edge–fog–cloud federated learning study on four IoT security datasets (TON_IoT, N-BaIoT, CICIoT2023, Edge-IIoTset).

**Author:** Ramil Hasanov

## Contents

```
v4/   code and results reported in the original article
v5/   first revision of the code and results
v6/   intermediate revision after the supervisor's review notes of 19 December
v7/   revised code and results (current version)
```

| File | Description |
|---|---|
| `v7/Ramil_FL_v7.ipynb` | v7 experiment pipeline as a Colab notebook, with the outputs of the run |
| `v7/Ramil_FL_v7.py` | The same v7 code as a single Python script |
| `v7/OZET_RAPOR_v7.txt` | Summary report printed by the v7 notebook |
| `v7/FL_v7_Sonuc_Raporu.docx` | v7 result tables with explanations and the comparison with v5 and v6 (Turkish) |
| `v6/Ramil_FL_v6.ipynb` | v6 experiment pipeline as a Colab notebook, with the outputs of the run (intermediate version; the v7 report compares against it) |
| `v6/Ramil_FL_v6.py` | The same v6 code as a single Python script |
| `v6/OZET_RAPOR_v6.txt` | Summary report printed by the v6 notebook |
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

## v7 revision (changes relative to v5)

The intermediate version v6 (`v6/`) implemented the supervisor's review notes of 19 December; v7 adds further consistency checks. The results reported in the article come from v7. All results in v7 are new: the data, the duplicate handling and the strict feature set changed, so the learning rates were selected again.

Changes introduced in v6:

- **N-BaIoT sampling:** all 89 files of the nine devices are read, and the records are drawn at random from the whole dataset (7,062,606 records), so the class and device proportions of the sample are those of the dataset. v5 read only the first 12 files of the folder. The code stops if a device or a file is missing; the device number is not used as a feature.
- **Duplicates removed before the split:** records that are identical in all strict columns are kept once before sampling and splitting, so no test record duplicates a training record and no test record has to be removed afterwards. In Edge-IIoTset only 3,920 of 2,219,201 records are distinct.
- **Consistent strict feature set:** the same kinds of column are removed from every dataset (also `dst_port` in TON_IoT and `tcp.seq`, `icmp.seq_le`, `udp.port`, `http.tls_port`, `mbtcp.trans_id` in Edge-IIoTset). The code stops if a port, sequence-number, checksum or identifier column remains in the strict set.
- **Reporting:** attack shares per dataset for the training, validation and test partitions; the ANOVA uses only the five distinct federated methods; the Bonferroni threshold of the base-vs-strict comparison is printed; a data fingerprint prevents results of a different data version from being read from the results folder.

Changes introduced in v7:

- **Duplicates in the model input (M1):** the model sees only the 20 selected features, so records that differ only in other columns can still have the same input. The number of test records whose 20-feature input also occurs in training is reported per dataset (strict: 98.7% in TON_IoT, 58.6% in CICIoT2023, none in N-BaIoT and Edge-IIoTset), and all metrics are also computed on the test records whose input does not occur in training (`*_novel` columns, report section [A2]).
- **Evaluation of all clients (M2):** for local-only training and FedBN, whose two clients of a domain end with different models, the test data of each domain are classified with every client's model and the metrics are averaged.
- **Paired statistics (M3):** because all methods use the same seeds, a repeated-measures ANOVA (seeds as blocks) and the Friedman test replace the one-way ANOVA.
- **Strict feature set (M4):** `dns.retransmit_request_in` (a frame number) and `mbtcp.unit_id` (a Modbus device address) are also removed from Edge-IIoTset.
- **N-BaIoT attack types (M5):** the attack type keeps the sub-attack (for example `mirai.scan`), so the drift scenario withholds a single attack type, as in the other datasets. The binary label is unchanged.
- **Learning-rate grid (M6):** 0.2 was added to the grid.
- **Equivalence threshold (M7):** like a difference, equivalence (TOST) is accepted only below the Bonferroni-corrected threshold (before: 0.05). Only the reported decisions change; the notebook was re-run on the stored results without retraining.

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
- Leakage control (label-related and identifier columns removed, duplicates removed before the split), 72/8/20 train/validation/test split, ANOVA-F feature selection fitted on training data only, learning rates selected on the validation set.
- 10 seeds for the main experiments; paired t-tests with Bonferroni correction, 95% confidence intervals, TOST equivalence tests, repeated-measures ANOVA and Friedman test.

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

1. Open `v7/Ramil_FL_v7.ipynb` in Google Colab and mount Google Drive.
2. Run all cells. The learning rates are selected on the validation set and stored in `MyDrive/fl_v7_results/`.
3. Results are written to `MyDrive/fl_v7_results/`, and the summary report to `OZET_RAPOR_v7.txt` in the same folder. If the Colab session disconnects, run the notebook again: finished seeds are read from the CSV files and skipped. If the folder contains results produced with different data, the code stops instead of reading them.

The full v7 run takes about 1–1.5 hours on a Colab CPU. The v6, v5 and v4 notebooks run the same way and write to `MyDrive/fl_v6_results/`, `MyDrive/fl_v5_final_results/` and `MyDrive/fl_v4_results/`.

Set the environment variable `FL_QUICK=1` for a short smoke test (6 rounds, 2 seeds, smaller samples).

Requirements: Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `scipy`, `statsmodels`, `torch` (CPU).

## Citation

If you use this code, please cite the corresponding article (citation will be added after publication).
