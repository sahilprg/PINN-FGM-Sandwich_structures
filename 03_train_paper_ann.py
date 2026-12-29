import os
import config as _cfg
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

RESULTS_DIR = str(_cfg.RESULTS_DIR)
CSV_PATH = os.path.join(RESULTS_DIR, "02_paper_300_dataset.csv")
PLOT_PATH = os.path.join(RESULTS_DIR, "03_paper_ann_parity.png")

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} real ANSYS samples.")

# Exact 6 physical inputs matching Singh, Rai & Gupta (2024)
X = np.column_stack([
    df["Clamped_Edges"].values,     # 1. Boundary condition (0=SSSS, 2=SCSC/CSCS, 4=CCCC)
    df["Core_Frac"].values,         # 2. SFGM config core thickness ratio
    np.log1p(df["VFI_n"].values),   # 3. Volume fraction index n (log-scaled for smooth cliff)
    df["PVF_e"].values,             # 4. Porosity volume fraction e
    df["PDF_beta"].values,          # 5. Porosity distribution factor beta
    df["Cutout_r_over_a"].values,   # 6. Circular cut-out ratio r/a
])
y = df["NDFP"].values

# Exact 70% Train / 20% Validation / 10% Test split (paper Section 4.4)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.10, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=2/9, random_state=42)

# StandardScaler preprocessing (paper Section 4.2)
scaler_X = StandardScaler()
X_train_s = scaler_X.fit_transform(X_train)
X_val_s   = scaler_X.transform(X_val)
X_test_s  = scaler_X.transform(X_test)

# Paper's exact architecture: 6 -> 5 -> 10 -> 5 -> 1 (pick best validation MAPE over 8 seeds)
best_model, best_val_mape = None, 1e9
t0 = time.time()
for seed in range(8):
    model = MLPRegressor(
        hidden_layer_sizes=(5, 10, 5),
        activation="tanh",
        solver="lbfgs",
        alpha=1e-4,
        max_iter=5000,
        random_state=seed,
    )
    model.fit(X_train_s, y_train)
    val_pred = model.predict(X_val_s)
    val_mape = mean_absolute_percentage_error(y_val, val_pred) * 100.0
    if val_mape < best_val_mape:
        best_val_mape = val_mape
        best_model = model
train_time = time.time() - t0

# Evaluate on unseen 10% test set
t_pred0 = time.time()
y_pred = best_model.predict(X_test_s)
pred_ms = (time.time() - t_pred0) * 1000.0

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred) * 100.0
max_err = np.max(np.abs((y_test - y_pred) / y_test)) * 100.0

print("\n=== PAPER ANN REPLICATION (6-5-10-5-1, 70/20/10 Split) ===")
print(f"Train/Val/Test rows : {len(X_train)} / {len(X_val)} / {len(X_test)}")
print(f"Test R^2            : {r2:.4f}   (Paper target: 0.9770)")
print(f"Test MSE            : {mse:.6f} (Paper target: 0.030000)")
print(f"Test MAPE           : {mape:.2f}%")
print(f"Max Relative Error  : {max_err:.2f}%   (Paper target: ~1.5%)")
print(f"Training time       : {train_time:.2f} s | Predict {len(X_test)} cases: {pred_ms:.2f} ms")

# Save Fig. 7 style parity plot
plt.figure(figsize=(6, 5))
lims = [min(y_test.min(), y_pred.min()) * 0.95, max(y_test.max(), y_pred.max()) * 1.05]
plt.scatter(y_pred, y_test, c="purple", marker="*", s=70, label="Unseen Test Points")
plt.plot(lims, lims, "k--", lw=1, label="Exact Match")
plt.plot(lims, [v * 1.02 for v in lims], "r:", lw=1, label="±2% band")
plt.plot(lims, [v * 0.98 for v in lims], "r:", lw=1)
plt.xlabel("ANN Predicted NDFP")
plt.ylabel("Actual ANSYS NDFP")
plt.title(f"Paper Replication ANN (6-5-10-5-1) | $R^2$ = {r2:.4f}, MAPE = {mape:.2f}%")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=200)
print(f"Parity plot saved to: {PLOT_PATH}")