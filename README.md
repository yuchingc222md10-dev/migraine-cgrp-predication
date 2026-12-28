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
