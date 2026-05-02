"""
Data Re-uploading with the Wine Quality Dataset
===============================================
Features are repeatedly re-uploaded between layers of trainable rotations.
Following Perez-Salinas et al. (2020), this boosts expressivity substantially.

Why Wine? 11 features fit neatly into a layered re-uploading structure.

Setup: 11 features -> padded to 12 -> 4 qubits, 3 re-uploading layers
Task : binary classification (good >=6 vs not-good <6)
"""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ------------------------------------------------------------------
# 1. Load + preprocess
# ------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
df = pd.read_csv(DATA_DIR / "WineQT.csv")
drop = [c for c in ("quality", "Id") if c in df.columns]
X = df.drop(columns=drop).values
y = (df["quality"] >= 6).astype(int).values

# Pad 11 -> 12 so features divide evenly across 4 qubits x 3 layers
pad_width = 12 - X.shape[1]
if pad_width > 0:
    X = np.pad(X, ((0, 0), (0, pad_width)))

X = MinMaxScaler((0, np.pi)).fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 2. Quantum circuit (re-uploading)
# ------------------------------------------------------------------
N_QUBITS = 4
N_LAYERS = 3                                           # also # of re-uploads
FEATURES_PER_LAYER = 4                                 # 12 / 3 = 4
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="autograd")
def circuit(x, weights):
    for layer in range(N_LAYERS):
        chunk = x[layer * FEATURES_PER_LAYER:(layer + 1) * FEATURES_PER_LAYER]
        qml.AngleEmbedding(chunk, wires=range(N_QUBITS), rotation="Y")   # re-upload
        qml.StronglyEntanglingLayers(weights[layer:layer + 1], wires=range(N_QUBITS))
    return qml.expval(qml.PauliZ(0))

def predict(x, weights):
    return int(circuit(x, weights) < 0)

def cost(weights, X_batch, y_batch):
    loss = 0.0
    for xi, yi in zip(X_batch, y_batch):
        target = 1 - 2 * yi
        loss += (circuit(xi, weights) - target) ** 2
    return loss / len(X_batch)

# ------------------------------------------------------------------
# 3. Train
# ------------------------------------------------------------------
shape = qml.StronglyEntanglingLayers.shape(n_layers=N_LAYERS, n_wires=N_QUBITS)
weights = pnp.array(np.random.uniform(0, 2 * np.pi, shape), requires_grad=True)

opt = qml.AdamOptimizer(stepsize=0.1)
BATCH, EPOCHS = 32, 30

print(f"Data Re-uploading on Wine | {N_QUBITS} qubits | {N_LAYERS} layers/re-uploads")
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