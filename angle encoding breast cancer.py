"""
Angle Encoding with the Breast Cancer Dataset
=============================================
Each feature is mapped to a rotation angle on a qubit (one rotation per feature).

Why Breast Cancer? Real continuous medical features demonstrate angle encoding on
meaningful data. PCA keeps qubit count tractable.

Setup: 30 features -> 4 principal components -> 4 qubits
Task : binary classification (Malignant vs Benign)
"""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ------------------------------------------------------------------
# 1. Load + preprocess
# ------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
df = pd.read_csv(DATA_DIR / "data.csv")
# drop non-feature columns if present (e.g., 'id', unnamed trailing col)
feature_cols = [c for c in df.columns
                if c not in ("id", "diagnosis") and not c.startswith("Unnamed")]
X = df[feature_cols].values
y = (df["diagnosis"] == "M").astype(int).values

N_QUBITS = 4
X = StandardScaler().fit_transform(X)                  # PCA expects standardized data
X = PCA(n_components=N_QUBITS).fit_transform(X)
X = MinMaxScaler((0, np.pi)).fit_transform(X)          # angle range

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 2. Quantum circuit
# ------------------------------------------------------------------
dev = qml.device("default.qubit", wires=N_QUBITS)
N_LAYERS = 3

@qml.qnode(dev, interface="autograd")
def circuit(x, weights):
    qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
    return qml.expval(qml.PauliZ(0))                   # in [-1, +1]

def predict(x, weights):
    return int(circuit(x, weights) < 0)                # map to {0, 1}

def cost(weights, X_batch, y_batch):
    loss = 0.0
    for xi, yi in zip(X_batch, y_batch):
        target = 1 - 2 * yi                            # y=0 -> +1, y=1 -> -1
        loss += (circuit(xi, weights) - target) ** 2
    return loss / len(X_batch)

# ------------------------------------------------------------------
# 3. Train
# ------------------------------------------------------------------
shape = qml.BasicEntanglerLayers.shape(n_layers=N_LAYERS, n_wires=N_QUBITS)
weights = pnp.array(np.random.uniform(0, 2 * np.pi, shape), requires_grad=True)

opt = qml.AdamOptimizer(stepsize=0.1)
BATCH, EPOCHS = 32, 25

print(f"Angle Encoding on Breast Cancer | {N_QUBITS} qubits | {N_LAYERS} layers")
print("-" * 60)
for epoch in range(EPOCHS):
    idx = np.random.choice(len(X_train), BATCH, replace=False)
    weights, c = opt.step_and_cost(lambda w: cost(w, X_train[idx], y_train[idx]), weights)
    if (epoch + 1) % 5 == 0:
        print(f"epoch {epoch+1:02d}  loss = {c:.4f}")

# ------------------------------------------------------------------
# 4. Evaluate
# ------------------------------------------------------------------
preds = [predict(x, weights) for x in X_test]
acc = np.mean(np.array(preds) == y_test)
print(f"\nTest accuracy: {acc:.3f}")