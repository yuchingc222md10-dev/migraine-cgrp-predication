# migraine-cgrp-predication
Methodological replication of Chiang et al. (2024) predicting CGRP mAbs response
# Precision Migraine Treatment: Predicting CGRP mAbs Response (Methodological Replication)

> **專案簡介**：本專案為 *Headache* (2024) 論文 *"Advancing toward precision migraine treatment: Predicting responses to preventive medications with machine learning models based on patient and migraine features"* (Chiang et al.) 之**方法學管線復刻（Methodological Replication）**。由於臨床病歷資料受隱私保護，本專案使用依據原論文 Table 1 與 Table 2 統計分布生成的**合成世代資料集（Synthetic Cohort Data, N=524）**，完整實作從資料前處理防洩漏、模型訓練、統計評估到可解釋性與偏差分析的端到端（End-to-End）研究流程。

---

## 1. 專案架構 (Repository Structure)

```text
migraine-cgrp-prediction/
├── data/
│   └── synthetic_migraine_cgrp.csv       # 依據論文 Table 1 & 2 生成之模擬資料 (N=524)
├── notebooks/
│   └── cgrp_response_pipeline.ipynb      # 完整實作程式碼 (Google Colab / Jupyter)
├── figures/
│   ├── roc_curve_cgrp.png                # Held-out Test Set ROC 曲線
│   └── shap_summary_cgrp.png             # SHAP Summary Plot (Beeswarm)
├── README.md                             # 專案說明與方法學反思
└── requirements.txt                      # 套件相依清單
```

## 2. 方法學摘要 (Methodology)

本專案嚴格遵循 **TRIPOD**（Transparent Reporting of a Multivariable Prediction Model for Individual Prognosis or Diagnosis）精神設計分析管線：

1. **合成資料建構 (Synthetic Data Generation)**
    - 模擬原論文 **CGRP mAbs 組（N = 524，女性 82.8%，30% Responder 率 = 32.4%）** 之特徵分布，包含 13 個臨床核心特徵（年齡、BMI、基準每月頭痛天數 Baseline MHD、病史年數、疼痛強度、先前用藥次數、預兆、自主神經症狀鼻塞等）。
    - 透過 Logistic log-odds 函數植入符合臨床與原論文 SHAP 結果之特徵權重，並加入隨機雜訊模擬真實世界不確定性。
    - 刻意製造約 5% 遺漏值（`bmi`, `aura`, `headache_duration_years`）以驗證資料清理流程。
2. **資料前處理與防洩漏 (Preprocessing & Leakage Prevention)**
    - **85% / 15% 分層切分（Stratified Train/Test Split）**：先切分訓練集與獨立測試集（Held-out Test Set），確保兩組 Responder 比例一致。
    - **Pipeline 封裝**：使用 `scikit-learn` `ColumnTransformer` 嚴格執行訓練集 `fit_transform`、測試集 `transform`（數值型欄位補平均值並 `StandardScaler` 標準化；類別型欄位補 `"unknown"` 並 One-Hot Encoding），徹底避免 **Data Leakage**。
3. **模型訓練與評估 (Modeling & Evaluation)**
    - **Baseline 模型**：採用 `XGBoost` 搭配 **5-Fold Stratified Cross-Validation** 與超參數網格搜尋（限制 `max_depth` 於 2–4 以控制過擬合）。
    - **評估指標**：
        - 使用 **Bootstrapping（1,000 次重抽樣）** 計算 Held-out Test Set 的 **AUC 與 95% 信賴區間（CI）**。
        - 嚴格於 **Train Set 尋找 Max F1 Threshold**，再套用至 Test Set 計算 Accuracy、Precision、Recall 與 F1 Score。
    - **偏差分析（Bias Analysis）**：於 Test Set 拆分男性與女性亞群，評估模型在不同性別間的 AUC 表現差異。
4. **模型可解釋性 (Explainability)**
    - 使用 **`SHAP` (`TreeExplainer`)** 量化各臨床特徵對預測結果的貢獻度與方向性，繪製 Beeswarm Summary Plot。

## 3. 實驗結果 (Results)

> *請將下方括號 `[...]` 替換為你實際在 Colab 執行的輸出數值*
> 

| **Metric** | **Value (Synthetic Held-out Test Set, N=79)** | **Original Paper (Chiang et al., 2024, N=84)** |
| --- | --- | --- |
| **Train Set AUC** | `[0.993]` | 0.986 |
| **Test Set AUC (95% CI)** | `[0.824]` (`[95% CI` 0.721– 0.920`]`) | 0.825 (0.726 – 0.920) |
| **Accuracy** | `[0.797]` | 0.80 (0.70 – 0.88) |
| **Precision (PPV)** | `[0.708]` | 0.65 (0.43 – 0.87) |
| **Recall (Sensitivity)** | `[0.654]` | 0.57 (0.36 – 0.78) |
| **F1 Score** | `[0.680]` | 0.60 (0.41 – 0.77) |

### 視覺化成果

- **SHAP Summary Plot**：`!SHAP Summary Plot`
    - *臨床解讀*：低 BMI、較少的基準每月頭痛天數（Baseline MHD）、較少先前預防性藥物失敗次數、合併顱顏自主神經症狀（鼻塞）與先前對 Topiramate 有效，皆傾向正向預測 CGRP mAbs 治療反應。

## 4. 方法學批判性反思 (Critical Reflection on the Original Study)

在復刻論文管線的過程中，發現原研究（Chiang et al., 2024）存在兩項在臨床 AI 轉譯時必須審慎看待的統計與方法學限制：

1. **顯著的過擬合現象 (Evidence of Overfitting)**
    - 原論文 Table 3 顯示，七類藥物模型在 **Train Set 的 AUC 高達 0.760–1.000**（例如 CGRP mAbs 為 `0.986`，Beta-blockers 與 OnabotulinumtoxinA 甚至達 `1.000`），但到了 **Held-out Test Set 卻大幅滑落至 0.581–0.825**（例如 OnabotulinumtoxinA 降至 `0.581`）。
    - **原因探討**：145 個特徵相對於數百至千餘筆樣本屬於高維度小樣本設定，且使用 `TabNet` 預訓練加上 `Stacked Ensemble` / `GBM` 等高複雜度模型，容易記憶訓練集雜訊。
    - **本專案改善方向**：在 XGBoost 網格搜尋中刻意限制樹深度（`max_depth <= 4`）並搭配子抽樣（`subsample=0.8`），以縮小 Train 與 Test AUC 的落差，提升泛化穩定性。
2. **小樣本亞群分析的指標失真 (Small-Sample Subgroup Bias)**
    - 在原論文的性別偏差分析中，CGRP mAbs 的 Test Set 僅有 **16 位男性**，其算出之 **Male AUC 為 `1.000`**。
    - **統計警示**：在極小樣本數（N=16）且陽性率約 30% 的情況下（實際陽性案例僅約 4–5 人），單一二元分類指標極易因偶然分群而產生 `AUC = 1.000` 的完美假象，並不代表模型對男性病患具有 100% 的預測能力，且論文未報告該亞群的 95% 信賴區間。未來研究應納入外部驗證世代（External Validation Cohort）或合併多中心資料以確保亞群評估的統計檢定力。

## 5. 參考文獻 (Reference)

- Chiang CC, et al. (2024). *Advancing toward precision migraine treatment: Predicting responses to preventive medications with machine learning models based on patient and migraine features.* **Headache: The Journal of Head and Face Pain**.
