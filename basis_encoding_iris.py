"""
Basis Encoding with the Iris Dataset
=====================================
Each classical feature is binarized and mapped to a computational basis state |0> / |1>.

Why Iris? With only 4 features, binarization loss is contained and qubit count stays
simulator-friendly.

Setup: 4 features x 4 bits each = 16 qubits
Task : 3-class classification (setosa, versicolor, virginica)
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
df = pd.read_csv(DATA_DIR / "iris.csv")
X = df.iloc[:, :-1].values
y = pd.factorize(df["species"])[0]            # 0, 1, 2

BITS = 4                                      # bits per feature
N_QUBITS = X.shape[1] * BITS                  # 4 * 4 = 16

def binarize(X, bits=BITS):
    """Scale each feature to [0, 2^bits - 1], then expand to binary digits."""
    X_int = MinMaxScaler((0, 2**bits - 1)).fit_transform(X).astype(int)
    out = np.zeros((X.shape[0], X.shape[1] * bits), dtype=int)
    for i, row in enumerate(X_int):
        out[i] = [int(b) for v in row for b in f"{v:0{bits}b}"]
    return out

X_bin = binarize(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_bin, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 2. Quantum circuit
# ------------------------------------------------------------------
dev = qml.device("default.qubit", wires=N_QUBITS)
N_LAYERS = 2

@qml.qnode(dev, interface="autograd")
def circuit(x, weights):
    qml.BasisEmbedding(x, wires=range(N_QUBITS))
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    # 3 expectation values -> one per class (Iris has 3 classes)
    return [qml.expval(qml.PauliZ(i)) for i in range(3)]

def predict(x, weights):
    probs = np.array(circuit(x, weights))
    return np.argmax(probs)

def cost(weights, X_batch, y_batch):
    loss = 0.0
    for xi, yi in zip(X_batch, y_batch):
        probs = pnp.array(circuit(xi, weights))
        # encourage the "correct" qubit expectation to be high (close to +1)
        loss += (1 - probs[yi]) ** 2
    return loss / len(X_batch)

# ------------------------------------------------------------------
# 3. Train
# ------------------------------------------------------------------
shape = qml.StronglyEntanglingLayers.shape(n_layers=N_LAYERS, n_wires=N_QUBITS)
weights = pnp.array(np.random.uniform(0, 2 * np.pi, shape), requires_grad=True)

opt = qml.AdamOptimizer(stepsize=0.1)
BATCH, EPOCHS = 16, 12

print(f"Basis Encoding on Iris | {N_QUBITS} qubits | {N_LAYERS} layers")
print("-" * 55)
for epoch in range(EPOCHS):
    idx = np.random.choice(len(X_train), BATCH, replace=False)
    weights, c = opt.step_and_cost(lambda w: cost(w, X_train[idx], y_train[idx]), weights)
    print(f"epoch {epoch+1:02d}  loss = {c:.4f}")

# ------------------------------------------------------------------
# 4. Evaluate
# ------------------------------------------------------------------
preds = [predict(x, weights) for x in X_test]
acc = np.mean(np.array(preds) == y_test)
print(f"\nTest accuracy: {acc:.3f}")