# Predictive Maintenance System

Predicting jet engine failure before it happens using NASA's CMAPSS turbofan engine degradation dataset and machine learning.

## The Problem

Unplanned equipment failure costs the aerospace and manufacturing industries billions annually. This system analyses real-time sensor data to predict Remaining Useful Life (RUL), telling maintenance teams when an engine is approaching failure before it happens.

## Results

Initial XGBoost model results on the NASA CMAPSS FD001 training set using a group-based engine split:

- RMSE: 15.16 cycles
- MAE: 10.35 cycles
- R-squared: 0.868
- Average early warning: 30.1 cycles before failure

The model explains 86.8% of the variation in capped Remaining Useful Life and gives roughly 30 operating cycles of warning before the failure threshold. The most important signals came from rolling degradation trends in sensors 4, 11, and 15.

## Visual Results

### Engine Health Dashboard

![Engine health dashboard](outputs/health_dashboard.png)

### Predicted vs Actual Remaining Useful Life

![Predicted vs actual RUL](outputs/predicted_vs_actual.png)

### Single Engine Lifecycle

![Single engine lifecycle](outputs/engine_lifecycle.png)

### Feature Importance

![Feature importance](outputs/feature_importance.png)

## How It Works

1. Sensor data from 21 sensors is collected each operating cycle.
2. Feature engineering extracts degradation signals using rolling averages and variability in key sensors.
3. An XGBoost model trained on historical run-to-failure data predicts remaining useful life.
4. Visual dashboards show engine health, sensor degradation, and model performance.

## Dataset

NASA CMAPSS Turbofan Engine Degradation Simulation, FD001 subset.

Expected files in `data/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

If you downloaded a Kaggle mirror as a zip file, extract it so those files are directly inside `data/`.

## Tech Stack

- Python
- XGBoost
- scikit-learn
- pandas, NumPy
- Matplotlib, Seaborn

## Outputs

- `outputs/predicted_vs_actual.png`
- `outputs/health_dashboard.png`
- `outputs/engine_lifecycle.png`
- `outputs/feature_importance.png`
- `outputs/metrics.txt`

## Setup

```bash
pip install -r requirements.txt
python src/predictive_maintenance.py
```

## Author

Derrick Muli Mulu - BEng Aeronautical Engineering | MSc Robotics, AI & Autonomous Systems
