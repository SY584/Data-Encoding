"""
Amplitude Encoding with the MNIST Dataset
=========================================
An entire 28x28 = 784-pixel image is encoded as amplitudes of a quantum state
on only log2(1024) = 10 qubits. Textbook demo of exponential compression.

Setup: 784 pixels -> pad to 1024 -> 10 qubits
Task : binary classification (digit 0 vs digit 1 for speed; change easily)
"""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

try:
    import certifi
except ModuleNotFoundError:
    certifi = None
else:
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split
try:
    from tensorflow.keras.datasets import mnist
except ModuleNotFoundError as exc:
    if exc.name != "tensorflow":
        raise
    raise SystemExit(
        "TensorFlow is required to download MNIST for this script.\n"
        "Install it with: python3 -m pip install tensorflow\n"
        "Then rerun: python3 'amplitude encoding mnist.py'"
    ) from None

# ------------------------------------------------------------------
# 1. Load + preprocess
# ------------------------------------------------------------------
try:
    (X_full, y_full), _ = mnist.load_data()
except Exception as exc:
    raise SystemExit(
        f"Could not download/load MNIST: {exc}\n"
        "If this is an SSL certificate error, install certifi with: "
        "python3 -m pip install certifi"
    ) from None

# Binary classification: 0 vs 1 (keeps things fast; switch digits as you like)
mask = (y_full == 0) | (y_full == 1)
X = X_full[mask]
y = y_full[mask].astype(int)

# Keep a subsample for speed
N_SAMPLES = 800
rng = np.random.default_rng(42)
idx = rng.choice(len(X), N_SAMPLES, replace=False)
X, y = X[idx], y[idx]

# Flatten 28x28 -> 784, normalize pixel intensity, pad to 1024
X = X.reshape(-1, 784).astype(float) / 255.0
X = np.pad(X, ((0, 0), (0, 1024 - 784)))

# Amplitude encoding needs unit-norm vectors
norms = np.linalg.norm(X, axis=1, keepdims=True)
norms[norms == 0] = 1.0
X = X / norms

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 2. Quantum circuit
# ------------------------------------------------------------------
N_QUBITS = 10
N_LAYERS = 2
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="autograd")
def circuit(x, weights):
    qml.AmplitudeEmbedding(x, wires=range(N_QUBITS), normalize=True)
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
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
BATCH, EPOCHS = 16, 15

print(f"Amplitude Encoding on MNIST (0 vs 1) | {N_QUBITS} qubits | {N_LAYERS} layers")
print(f"Samples: {len(X_train)} train / {len(X_test)} test")
print("-" * 70)
for epoch in range(EPOCHS):
    idx = np.random.choice(len(X_train), BATCH, replace=False)
    weights, c = opt.step_and_cost(lambda w: cost(w, X_train[idx], y_train[idx]), weights)
    if (epoch + 1) % 3 == 0:
        print(f"epoch {epoch+1:02d}  loss = {c:.4f}")

# ------------------------------------------------------------------
# 4. Evaluate
# ------------------------------------------------------------------
preds = [predict(x, weights) for x in X_test]
acc = np.mean(np.array(preds) == y_test)
print(f"\nTest accuracy: {acc:.3f}")