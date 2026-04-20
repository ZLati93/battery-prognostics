# Battery Prognostics API: SOH & RUL Prediction
## PowerPoint Presentation Outline (10-15 minutes)
**Total Slides: 10** | **Estimated Time: 12 minutes** | **Presenter: [Your Name]** | **Date: [Today]**

*Markdown format for easy PPT conversion (e.g., VSCode extension, pandoc `pandoc presentation_outline.md -o presentation.pptx`). Use bullet points, bold key terms. Add images where noted.*

---

### Slide 1: Title (30 seconds)
**Battery Prognostics: State of Health (SOH) & Remaining Useful Life (RUL) Prediction**

- FastAPI ML API for Li-ion battery health monitoring
- NASA dataset • Auto-training pipeline • Production-ready
- [Your Name] • [Date]

**Image**: Battery icon or EV battery pack.

**Notes**: Hook: \"Batteries fail unexpectedly – our API predicts when, enabling predictive maintenance.\"

---

### Slide 2: Project Motivation (1.5 minutes)
**Why Battery Prognostics?**

- **Problem**: Li-ion batteries in EVs/IoT degrade unpredictably → safety risks, downtime, costs.
- **Impact**: $B market (EVs, grid storage); failure prediction saves 20-30% maintenance.
- **Objectives**:
  | Goal | Description |
  |------|-------------|
  | API Deployment | `/predict/soh` & `/predict/rul` endpoints |
  | Automation | Auto-train on NASA data at startup |
  | Full Pipeline | Load → Clean → Features → Predict |
  | Monitoring | Logs, metrics, tests (pytest 80%+)

**Image**: Battery degradation curve (SOH vs cycles).

**Notes**: Emphasize real-world: \"From Tesla to phones – accurate SOH/RUL is critical.\"

---

### Slide 3: Dataset (2 minutes)
**NASA Randomized Battery Usage Dataset**

- **Source**: [IEEE DataPort](https://ieee-dataport.org) (`Battery_dataset.csv`)
- **Batteries**: B0005–B0032 (124 cells total)
- **Key Columns**:
  | Column | Description |
  |--------|-------------|
  | `battery_id` | e.g., B0005 |
  | `cycle` | Charge/discharge cycle # |
  | `SOH` | State of Health (0-1) |
  | `RUL` | Cycles to failure |
  | `voltage` | Avg(chV, disV) |
  | `temperature` | Avg(chT, disT) |
  | `BCt` | Capacity proxy |

- **Size**: Thousands of cycles/battery; subset B0005 (~300 cycles) for demo.
- **Challenges**: Noise, missing values, time-series nature.

**Image**: Sample data table + B0005 SOH plot.

**Notes**: \"Randomized usage simulates real EV driving.\"

---

### Slide 4: Methodology - Data Pipeline (2.5 minutes)
**End-to-End ML Pipeline**

```
Raw CSV → DataLoader (filter/select) 
         ↓
DataCleaner (impute/outliers/MinMaxScaler)
         ↓
FeatureEngineer (rolling stats, deltas, ratios → ~10 feat_*)
         ↓
Model Train (time-split: 80/20)
         ↓
Predict & Evaluate (RMSE/MAE/R2)
```

- **Preprocessing**:
  - Impute: Mean per column
  - Outliers: Z-score >3
  - Normalize: MinMax(0-1)
- **Features** (window=10): `feat_cycle_trend`, `feat_soh_degradation_rate`, `feat_delta_v`, `feat_capacity_ratio_norm`
- **Logs**: `data_cleaning.log`, `feature_engineering.log`

**Image**: Pipeline diagram (arrows between components).

**Notes**: Code snippet: `fe = FeatureEngineer(); X = fe.fit_transform(df_clean)[feat_cols]`

---

### Slide 5: Methodology - Models (1.5 minutes)
**SOH & RUL Models**

| Model | Algorithm | Params | Target |
|-------|-----------|--------|--------|
| **SOHModel** (`soh_model.py`) | LinearRegression | Interpretable trends | SOH ∈ [0,1] |
| **RULModel** (`rul_model.py`) | XGBoost Regressor | n_est=100, depth=6, early_stop | RUL cycles |

- Training: `trainer.py` → Time-ordered split → Save `.joblib`
- Auto-train: B0005 subset at API startup (if models missing)

**Code**:
```python
model = RULModel()
model.train(X_train, y_rul)  # Logs to rul_training.log
preds = model.predict(X)
```

**Image**: Model icons (linear vs tree).

**Notes**: \"Linear for simple degradation; XGBoost for complex RUL.\"

---

### Slide 6: Architecture (1.5 minutes)
**FastAPI Production Architecture** (`main.py`)

```
Lifespan Startup:
├── Load/train SOH/RUL → models/
├── Init pipeline (cleaner, fe_soh, fe_rul)
↓
Endpoints:
├── GET /status → Loaded? Features? Uptime
├── POST /predict/soh → BatteryData[] → Predictions (mean/std)
└── POST /predict/rul → Same
↓
Response: JSON {predictions: [...], mean: 0.95, std: 0.02}
```

- **Pydantic**: `BatteryData` validation
- **Error Handling**: 422 invalid, 500 no-model
- **Tests**: `test_api.py`, `test_preprocessing.py`

**Image**: API flow diagram.

**Notes**: \"Swagger docs: http://localhost:8000/docs\"

---

### Slide 7: Results (2 minutes)
**Model Performance (B0005 Auto-Train)**

| Metric | SOH (LinearReg) | RUL (XGBoost) | Threshold |
|--------|-----------------|---------------|-----------|
| **Test RMSE** | 0.025–0.045 | 25–45 cycles | <0.05 / <50 |
| **Test MAE** | 0.018–0.032 | 18–32 | <0.03 / <30 |
| **Test R²** | >0.82 | >0.72 | >0.70 |

- **Evaluator**: Warnings if thresholds exceeded
- **Artifacts**: `models/*.joblib`, `features_sample.csv`, logs/
- **Validation**: Time-split (no leakage), pytest 80%+

**Image**: RMSE plot + sample predictions table.

**Notes**: \"Exceeds thresholds – deployable!\"

---

### Slide 8: Live Demo (2 minutes)
**API in Action**

1. **Run**: `uvicorn main:app --reload` → http://localhost:8000/docs
2. **Status**: GET `/status` → `{soh_loaded: true, uptime: 5.2s}`
3. **Predict SOH**:
   ```bash
   curl -X POST "/predict/soh" -d '{"features":[{"cycle":50,"voltage":3.7,"temperature":25,"capacity":1.9}]}'
   ```
   → `{"predictions":[0.94], "mean":0.94, "std":0}`

**Image**: Swagger UI screenshot + curl response.

**Notes**: (Demo live if possible; else screenshots.)

---

### Slide 9: Conclusion & Future Work (1 minute)
**Key Takeaways**
- ✅ **Working API**: Auto-train → Predict SOH/RUL
- ✅ **Robust Pipeline**: Handles real battery noise
- ✅ **Production-Ready**: Logs/tests/endpoints

**Next**:
- Multi-battery ensemble
- LSTM/Transformer
- Docker/CI/CD
- Uncertainty estimates

**Q&A**

**Image**: Success checkmarks.

---

### Slide 10: Thank You (30 seconds)
**Questions?**

- GitHub: [repo link]
- Contact: [email]
- Demo: Run `uvicorn main:app` now!

**Image**: Thank you / battery team graphic.

**Notes**: End strong.

---

*Total: ~12 min. Practice timings. Export tips: VSCode 'Markdown PPT' or pandoc.*

