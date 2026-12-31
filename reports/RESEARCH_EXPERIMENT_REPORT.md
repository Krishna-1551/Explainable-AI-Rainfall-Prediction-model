# Explainable Rainfall Intelligence V3 — Scientific Improvement & Benchmark Report

## Executive Summary
This study systematically diagnosed and upgraded the **Explainable Rainfall Intelligence V3** multi-station forecasting system across 8 research dimensions: (1) root-cause diagnosis & incremental improvement of the baseline Transformer, (2) benchmarking modern Transformer variants (**TFT, PatchTST, iTransformer**), (3) benchmarking against **Random Forest, XGBoost, and LSTM**, (4) lookback sensitivity (**7–365 days**) and **Multi-Scale Temporal Learning**, (5) multi-method **Explainable AI** (**Integrated Gradients, TreeSHAP, KernelSHAP, LIME, Cross-Attention**), (6) **Spatial Rainfall Modelling** (**IDW, Ordinary Kriging, Spatial Correlation**), (7) **Extreme Rainfall (>=35.6 mm / >=64.5 mm)** detection, and (8) **Multi-Axis Chronological Validation** (by station, season, monsoon vs non-monsoon, dry vs rainy days, and horizon).

### Key Root-Cause Discovery in the Original Baseline
1. **77% Silent Data Drop Bug**: `precipitation_probability_max` in `data/v3_training_daily.csv` was `NaN` for 5,898 of 7,641 rows (missing from `2022-01-01` to `2024-04-24`). Because `src/train.py` rejected any window with `<90%` completeness (`6/7 = 85.7% < 90%`), all 2022–2023 data were discarded, leaving only 1,323 training windows (May–Nov 2024, 38.7% rain rate) and 329 validation windows (Nov 9–Dec 25 2024, 2.0% rain rate).
2. **Severe Seasonal Shift + Uncalibrated Regression**: Training exclusively on monsoon/post-monsoon and validating on 46 dry winter days yielded `Recall = 0.174`, `F1 = 0.296`, and `Conditional Amount R² = -1.326`.

---

## 1. Incremental Improvement of Existing Transformer (One-by-One Ablations)
All post-fix evaluations use a strict, leak-free chronological split across all 7 active stations (`2022–2024`):
- **Train**: `2022-01-01` to `2023-07-31` (`3,791` windows, rain rate `21.6%`)
- **Validation** (early stopping & threshold calibration): `2023-08-01` to `2023-12-31` (`1,071` windows, rain rate `19.7%`)
- **Independent Chronological Test**: Full year `2024-01-01` to `2024-12-31` (`2,520` windows = `17,640` station-day forecasts, rain rate `23.1%`)

| Experiment | Thr | Precision | Recall | F1 | PR-AUC | Brier | Exp MAE (mm) | Exp RMSE (mm) | Exp R² | Cond MAE (mm) | Cond RMSE (mm) | Cond R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Baseline_Reproduced` (Nov–Dec 24 val) | 0.50 | 1.0000 | 0.1739 | 0.2963 | 0.5074 | 0.0241 | 0.6532 | 3.6245 | 0.0736 | 18.1870 | 23.5552 | -1.3263 |
| `1.1_Fix_DataDrop_ChronoSplit` (Orig Arch, 10ep) | 0.50 | 0.5717 | 0.8550 | 0.6852 | 0.7022 | 0.1290 | 4.4903 | 12.5778 | 0.1827 | 13.6286 | 24.8791 | -0.0067 |
| `1.2a_BCE_Balanced + ThrTuning` (25ep) | 0.50 | 0.6001 | 0.8462 | 0.7022 | 0.7395 | 0.1196 | 4.3893 | 12.5423 | 0.1873 | 13.6349 | 24.7588 | 0.0031 |
| `1.2b_FocalLoss_SqrtPW + ThrTuning` (25ep) | 0.50 | 0.6431 | 0.7782 | 0.7043 | 0.7152 | 0.1271 | 4.7979 | 12.8746 | 0.1437 | 13.8398 | 24.6592 | 0.0111 |
| `1.3_HP_Thermo` (`d=64, L=2, lr=1e-3`) | 0.45 | 0.6260 | 0.8292 | **0.7135** | 0.7600 | 0.1144 | **4.1565** | 12.2075 | 0.2301 | **13.2351** | 23.5509 | 0.0980 |
| `1.3_HP_Thermo` (`d=96, L=3, lr=8e-4`) | 0.45 | 0.5871 | 0.8395 | 0.6910 | 0.7122 | 0.1267 | 4.6055 | 12.8279 | 0.1499 | 13.7796 | 24.7305 | 0.0053 |
| `1.4_Decoupled_TwoStage_Thermo` (`d=64, L=2`) | 0.50 | **0.6516** | 0.7799 | 0.7100 | **0.7833** | **0.1102** | 4.3060 | **11.5005** | **0.3167** | 13.6109 | **22.7753** | **0.1564** |

**Takeaway**: Fixing the data drop raised Recall from `0.174` to `0.855` (`F1: 0.296 -> 0.685`). Adding thermodynamic features (`T - Td`, `VPD`, `moisture_cloud_index`, `pressure_anomaly`), Focal/Huber loss, decoupled dual pathways, and Stage-2 conditional amount fine-tuning lifted `PR-AUC` to `0.783`, `Exp R²` to `0.317`, and `Cond R²` from `-1.326` to **`+0.156`**.

---

## 2. Transformer Architectures vs Traditional ML & LSTM (Identical 30d Split)

| Model | Params | Thr | Precision | Recall | F1 | CSI | PR-AUC | ROC-AUC | Brier | Exp MAE | Exp RMSE | Exp R² | Cond MAE | Cond RMSE | Cond R² | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Improved_EncDec_Transformer** | 140,994 | 0.50 | 0.6692 | 0.7772 | **0.7192** | **0.5615** | **0.7871** | 0.9112 | 0.1098 | 4.2454 | 11.6054 | 0.3042 | 13.3834 | 22.8385 | 0.1517 | 175.2 |
| **Temporal_Fusion_Transformer (TFT)** | 886,872 | 0.55 | 0.6721 | 0.7547 | 0.7110 | 0.5516 | 0.7549 | 0.8988 | 0.1128 | 4.4062 | 11.6971 | 0.2931 | 13.6381 | 22.9796 | 0.1412 | 348.7 |
| **PatchTST** | 207,938 | 0.50 | 0.6071 | 0.8175 | 0.6968 | 0.5347 | 0.7692 | 0.9044 | 0.1229 | 4.2125 | 12.2391 | 0.2261 | 13.2469 | 23.8261 | 0.0767 | 346.3 |
| **iTransformer** | 107,522 | 0.55 | 0.6687 | 0.7586 | 0.7108 | 0.5514 | 0.7705 | 0.9101 | 0.1155 | 4.1199 | **11.3062** | **0.3396** | **12.7164** | **21.9207** | **0.2185** | 56.5 |
| **Random_Forest** | 250×2 trees | 0.45 | 0.6559 | 0.7628 | 0.7053 | 0.5448 | 0.7540 | 0.9110 | 0.1004 | 4.0475 | 11.7770 | 0.2835 | 13.4803 | 23.5397 | 0.0988 | 38.2 |
| **XGBoost** | 450×2 boost | 0.55 | **0.6802** | 0.7534 | 0.7149 | 0.5563 | 0.7856 | **0.9170** | **0.0975** | **3.8352** | 11.7330 | 0.2888 | 13.0540 | 23.6007 | 0.0941 | **8.1** |
| **LSTM_Seq2Seq** | 148,162 | 0.45 | 0.6192 | **0.8425** | 0.7138 | 0.5549 | 0.7758 | 0.9136 | 0.1170 | 4.3281 | 11.3343 | 0.3363 | 13.4837 | 21.9339 | 0.2176 | 38.4 |

**Scientific Conclusion**:
- On **occurrence detection**, `Improved_EncDec_Transformer` achieves the best F1 (`0.7192`), CSI (`0.5615`), and PR-AUC (`0.7871`), narrowly ahead of `XGBoost` (`0.7149`), while `XGBoost` provides superior probability calibration (`Brier = 0.0975`) and `8.1s` runtime.
- On **rainfall amount prediction**, sequence models — especially **`iTransformer` (`Cond R² = 0.2185`, `Exp R² = 0.3396`)** and **`LSTM_Seq2Seq` (`Cond R² = 0.2176`, `Exp R² = 0.3363`)** — more than **double** the conditional $R^2$ of `XGBoost` (`0.0941`) and `Random Forest` (`0.0988`), demonstrating clear deep-learning advantage for continuous precipitation intensity.

---

## 3. Historical Lookback Window Sweep (`7–365d`) & Multi-Scale Temporal Learning
Controlled comparison (`Train_Win=1,267` starting `2023-02-01` across all lookbacks so sample size is held constant; `Val=1,071`; `Test=2,520`):

| Experiment | Lookback (d) | Train Win | Precision | Recall | F1 | PR-AUC | Exp R² | Cond R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iTransformer_L7d_Controlled` | 7 | 1,267 | 0.6287 | 0.7831 | 0.6975 | 0.6558 | 0.1080 | -0.0396 |
| `iTransformer_L15d_Controlled` | 15 | 1,267 | 0.6275 | 0.8270 | 0.7136 | 0.7146 | 0.1125 | -0.0521 |
| `iTransformer_L30d_Controlled` | 30 | 1,267 | 0.6281 | 0.7770 | 0.6947 | 0.6567 | 0.1224 | -0.0236 |
| `iTransformer_L60d_Controlled` | 60 | 1,267 | 0.5840 | 0.8332 | 0.6867 | 0.6853 | **0.1440** | **+0.0465** |
| `iTransformer_L90d_Controlled` | 90 | 1,267 | 0.6059 | 0.8160 | 0.6955 | 0.6997 | 0.1182 | 0.0004 |
| `iTransformer_L180d_Controlled` | 180 | 1,267 | 0.5754 | **0.8462** | 0.6850 | 0.6878 | 0.1388 | 0.0012 |
| `iTransformer_L365d_Controlled` | 365 | 1,267 | 0.5682 | 0.8184 | 0.6708 | 0.5957 | 0.1311 | -0.0070 |
| **MultiScale_Transformer_Controlled** | 30d + 7..365d + Clim | 1,267 | **0.6479** | 0.7981 | **0.7152** | **0.7391** | 0.1361 | -0.0181 |
| **MultiScale_Transformer_Full22_23** | 30d + 7..365d + Clim | 3,791 | **0.6775** | 0.7458 | 0.7100 | **0.7821** | **0.3081** | **0.1262** |

**Key Finding**: Feeding raw 180–365 day sequences degrades occurrence F1 (`0.6708` at 365d vs `0.7136` at 15d) due to noise dilution over synoptic scales, while `60d` aids conditional amount (`0.0465`). **Multi-Scale Temporal Learning** (fine `30d` daily sequence + `7/15/30/90/180/365d` summary tokens + pre-2022 `1991–2021` station climatology) outperforms all raw lookbacks on the controlled split (`F1=0.7152, PR-AUC=0.7391`).

---

## 4. Explainable AI Comparison (IG, SHAP, LIME, Attention)
- **Top Convergent Drivers**: Across Integrated Gradients (`fut_relative_humidity_2m_mean`, `fut_moisture_cloud_index`), TreeSHAP (`fut_moisture_cloud_index`, `fut_dew_point_2m_mean`, `fut_vapor_pressure_deficit`, `fut_relative_humidity_2m_mean`), and LIME (`moisture_cloud_index > 0.91`, `dew_point > 1.14`, `VPD <= -0.82` on the peak 254.0 mm event), thermodynamic moisture saturation is consistently the primary driver.
- **Seasonal Driver Shift (TreeSHAP)**: `vapor_pressure_deficit` surges during Monsoon (`JJAS`: `0.447`), `dew_point_2m_mean` dominates Pre-Monsoon (`MAM`: `1.214`), and `doy_cos` / `cloud_cover_mean` carry higher weight during Winter (`JF`) and Post-Monsoon (`OND`).

---

## 5. Spatial Rainfall Modelling (IDW vs Ordinary Kriging & Correlation)
Leave-One-Station-Out Cross-Validation (250 rainy/active days, 1,750 station evaluations, `2022–2024`):
- **Ordinary Kriging (Spherical Variogram: nugget=`0.061`, partial sill=`0.292`, range=`103.96 km`)**: **`MAE = 7.565 mm`**, **`RMSE = 14.544 mm`**, **`R² = 0.6162`**
- **IDW ($p=2$)**: `MAE = 7.938 mm`, `RMSE = 15.005 mm`, `R² = 0.5915`
- **IDW ($p=1$)**: `MAE = 7.969 mm`, `RMSE = 14.963 mm`, `R² = 0.5937`
- **Spatial Correlation Decay (1991–2024)**: Nearby stations (`BEGUMGANJ–GHAIRATGANJ`, 23.6 km: `r = 0.771`; `SALWANI–GHAIRATGANJ`, 27.1 km: `r = 0.744`) correlate strongly, decaying smoothly to `r = 0.451–0.504` at `102–125 km`.

---

## 6. Extreme Rainfall & Multi-Axis Validation (2024 Test Year)
- **Extreme Rainfall (`>=35.6 mm`, 542 events)**: Among unified models, **`iTransformer`** achieves the highest Heavy-Event F1 (**`0.3677`**, Precision `0.650`, Recall `0.257`) and lowest Heavy-Amount MAE (`42.16 mm`), while **`TFT`** leads Very-Heavy (`>=64.5 mm`) F1 (**`0.2358`**) and 4-Tier IMD Macro-F1 (**`0.4764`**). A dedicated Heavy-Event XGBoost detector raises Heavy Recall to **`0.6439`** (`PR-AUC = 0.3179`, >10× base rate `0.0307`).
- **Monsoon vs Non-Monsoon**: `Improved_EncDec` achieves `F1 = 0.7867` (`Recall = 0.900`, `PR-AUC = 0.858`) in Monsoon (`JJAS`), while `iTransformer` leads Non-Monsoon (`F1 = 0.3438`, `Exp R² = +0.0754` vs `-0.1493`).
- **Station-wise Consistency**: Positive `F1` (`0.648–0.753`) across all 7 stations (`Improved_EncDec`) and positive `Cond R²` (`+0.084` to `+0.287`) across all 7 stations (`iTransformer`).
