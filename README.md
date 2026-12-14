# Federated LSTM forecasting of PM2.5 in Bangkok (BMA × OpenAQ)

Code for the MEng thesis *Federated Forecasting of PM2.5 with Two Organizational Clients: Case Study of Bangkok*
(Chulalongkorn University, 2026).

Two organizations, the Bangkok Metropolitan Administration (BMA) and OpenAQ, act as two federated clients.
Each keeps its raw PM2.5 data locally and only LSTM model parameters are exchanged (FedAvg / FedProx).
Forecasts are made 1, 6 and 24 hours ahead and compared with local training and a centralized baseline.

| Scenario | Federation | Folder |
|---|---|---|
| 1 | City-wide: 50 zones averaged into one series per client (FedAvg) | `scenario-1/` |
| 2 | 50 zone-level federations (FedProx, μ = 0.1) | `scenario-2/` |
| 3 | 6 zone groups + PM2.5 of the *m* most-correlated partner groups | `sc3_new/` |
| 4 | 6 zone groups + PM2.5 of the *m* nearest partner groups (centroid distance) | `sc4_new/` |
| – | SC3 vs SC4 comparison figures | `sc3_sc4_new_compare/` |
| – | Thesis tables and summary figures | `thesis/` |

## Data

**The data are not included.** The BMA data were provided privately and cannot be redistributed.
OpenAQ data can be downloaded with `scenario-1/download_openaq_v3.py`, which needs your own API key:

```bash
export OPENAQ_API_KEY=your_key_here
```

The training scripts expect prepared data per client in NumPy format:

- `{bma,openaq}_data.npz` with `data` (hours × stations × features), `mask` (1 = observed, 0 = missing) and `stations`
- `{bma,openaq}_timestamps.csv` (one hourly timestamp per row) and `{bma,openaq}_stations.csv`

Features per hour: PM2.5, temperature, barometric pressure, relative humidity, wind speed, and wind direction as sin/cos.
Missing PM2.5 values are masked, not imputed. Training period: Sep 2024 – Mar 2025; test period: Jan – Mar 2026.

## Results

Final test-set results (Jan – Mar 2026) from the thesis are in [`results/`](results/). They contain error metrics only, no raw data.

**Tables** (`results/tables/`, MSE in (µg/m³)², MAE in µg/m³, MAPE in %, mean over 4 seeds):

| File | Content |
|---|---|
| `sc1_sc2_results.csv` | Scenarios 1–2: Centralized, Local and federated (SC1 FedAvg, SC2 FedProx μ = 0.1) per client and horizon |
| `sc3_sc4_group_mean_results.csv` | Scenarios 3–4: Local and FedProx, mean over the 6 groups, for every number of partner groups *m* = 0–5 |
| `sc3_sc4_per_group_results.csv` | Scenarios 3–4: the same per group |
| `compare_sc1_models.csv` | Scenario 1 with LSTM, GRU and Transformer (same settings, `--cell lstm/gru/transformer`) |
| `stats_wilcoxon_sc1_sc2.csv` | Paired Wilcoxon signed-rank test, Local vs federated (SC1 over seeds, SC2 over zones) |
| `stats_dm_sc1.csv` | Diebold–Mariano test, Local vs FedAvg, Scenario 1 |

**Figures** (`results/figures/`): MSE/MAE bars and horizon grids (SC1, SC2), per-zone gain maps and win counts (SC2–SC4),
MSE versus number of partner groups (SC3, SC4), the group correlation heatmap and the group centroid map.

## Pipeline

Each script has a docstring at the top with the exact command it was run with. Typical order:

1. **Prepare data**: `prepare_data.py` (and `match_stations.py` in Scenario 2)
2. **Build input windows** (24 h input, H = 1, 6 or 24 h output): `build_windows*.py`, `sc3_new/build_sc3_new.py`, `sc4_new/build_sc4_new.py`
3. **Train**: Local (`train_local*.py`), FedAvg/FedProx (`train_fedavg_*.py`), Centralized (`train_centralized_cityavg.py`, `build_windows_centralized.py`); Scenarios 3–4 via `run_sc3_new.py` / `run_sc4_new.py`
4. **Evaluate**: `*_eval_fixed_test.py`, `results_sc3_new.py`, `results_sc4_new.py`
5. **Tables and figures**: `plot_*.py`, `thesis/make_table_*.py`

Settings used in the thesis: 50 communication rounds × 2 local epochs (100 local epochs for Local), Adam,
mini-batch 32, 4 random seeds (7, 42, 123, 2024). Scenario 1: 32 hidden units, dropout 0.1, lr 0.001, FedAvg.
Scenarios 2–4: 16 hidden units, dropout 0.3, lr 0.01, FedProx μ = 0.1.

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.10+; PyTorch is used for the LSTM. A GPU is not required.
