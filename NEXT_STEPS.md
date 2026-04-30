# Next Steps

1. Download the NASA CMAPSS dataset mirror from Kaggle:
   `https://www.kaggle.com/datasets/behrad3d/nasa-cmaps`

   Status: complete.

2. Extract these files into `data/`:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

   Status: complete.

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   Status: complete in `.venv/`.

4. Run the pipeline:
   ```bash
   python src/predictive_maintenance.py
   ```

   Status: complete.

5. Copy the actual metrics from `outputs/metrics.txt` into the README results section.

   Status: complete.

6. Best LinkedIn visual candidates:
   - `outputs/health_dashboard.png`
   - `outputs/engine_lifecycle.png`

7. After the final run, commit:
   ```bash
   git add .
   git commit -m "Add predictive maintenance pipeline with XGBoost and visualisations"
   ```

   Status: pending.
