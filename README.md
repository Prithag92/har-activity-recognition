# Human Activity Recognition using Smartphone Sensor Data

A personal applied-ML project exploring binary classification of **standing vs. walking** from smartphone accelerometer and gyroscope signals.

## Project overview

- Six raw sensor channels: `accX`, `accY`, `accZ`, `gyroX`, `gyroY`, `gyroZ`.
- Data cleaning: timestamp correction, duplicate removal and recording-session identification.
- Feature engineering: acceleration and gyroscope magnitudes plus rolling mean/std features over a 10-sample window.
- Models explored: Logistic Regression, Random Forest and XGBoost.
- Imbalance handling: class weighting / `scale_pos_weight`.
- Additional experiments: noise sensitivity, training-data fraction and model-only prediction timing.

The project summary reports 31,991 observations and an approximate 55:1 walking-to-standing class ratio.

## Important: evaluation status

The notebook's initial experiment uses a stratified **random row-level** train/test split. Since rows from the same recording session are correlated and rolling features use neighbouring observations, this split can leak session-specific information across train and test. The original scaling step is also performed before cross-validation. Therefore, the metrics in the notebook and website are **preliminary exploratory results**, not reliable evidence of performance on unseen sessions.

Before claiming generalisation or deployment readiness, rerun the experiment with:
1. Group-aware train/validation/test splits based on `session_id`.
2. Preprocessing inside an sklearn `Pipeline`, fitted separately within each CV fold.
3. A final untouched session-separated test set.
4. Per-class precision, recall, F1, confusion matrix and PR-AUC, with threshold selection on validation data only.

The notebook's mapping is `0 = standing`, `1 = walking`, but it flags a mismatch with the dataset data dictionary. **Verify this mapping against the original dataset documentation** before relying on it.

## Repository structure

```text
.
├── index.html                 # GitHub Pages project site
├── assets/
│   ├── pipeline.svg
│   └── style.css
├── notebooks/
│   └── HAR_Project_Pritha.ipynb
├── docs/                      # optional future reports/figures
├── data/                      # create locally; do not commit restricted data
├── .gitignore
├── requirements.txt
└── README.md
```

## Run the notebook

1. Use Python 3.10 or 3.11 in a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Obtain the dataset from its original source and check its licence/redistribution terms.
4. Put the permitted CSV at `data/DS_DATA.csv`, or set `HAR_DATA_PATH` to its location.
5. Open `notebooks/HAR_Project_Pritha.ipynb` in Jupyter and run the cells.

Do not upload the dataset unless its licence explicitly permits redistribution. This repository intentionally does not include the dataset or trained model binaries.

## GitHub Pages

This repository is configured for a simple root-based GitHub Pages site:
- Push the repository to GitHub.
- Open **Settings → Pages**.
- Under **Build and deployment**, choose **Deploy from a branch**.
- Select branch `main` and folder `/ (root)`, then Save.
- GitHub will provide the published URL after deployment.

The website source already points to `https://github.com/Prithag92/har-activity-recognition`.

## Results reported in the original exploratory notebook

| Model / measure | Reported result |
|---|---:|
| XGBoost standing-class F1 | ~0.798 |
| XGBoost accuracy | ~99.39% |
| XGBoost ROC-AUC | ~0.999 |
| Instantaneous-only feature standing F1 | ~0.265 |
| Full temporal feature standing F1 | ~0.798 |

These figures use the original random row split and should be treated as preliminary until the group-aware evaluation is completed.

## Scope

This is a personal classical supervised-learning experiment. It is not a production deployment, mobile application, medical device or safety-critical activity monitor.