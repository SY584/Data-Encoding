# Quantum Encoding Methods — 4 Datasets, 4 Techniques

Each script is **fully self-contained** and demonstrates one encoding method paired with the dataset that best showcases its strength.

| # | Script                               | Encoding          | Dataset       | Qubits |
|---|--------------------------------------|-------------------|---------------|--------|
| 1 | `basis_encoding_iris.py`             | Basis             | Iris          | 16     |
| 2 | `angle encoding breast cancer.py`    | Angle             | Breast Cancer | 4      |
| 3 | `amplitude encoding mnist.py`        | Amplitude         | MNIST         | 10     |
| 4 | `data reuploading wine.py`           | Data Re-uploading | Wine Quality  | 4      |

## Setup

```bash
python3 -m pip install -r Requirements.txt
```

## Run

Place the CSVs (`iris.csv`, `data.csv`, `WineQT.csv`) in the **same folder** as the scripts. The scripts now resolve those files relative to their own folder, so they can be launched from any working directory:

```bash
python3 "basis_encoding_iris.py"
python3 "angle encoding breast cancer.py"
python3 "amplitude encoding mnist.py"        # downloads MNIST automatically
python3 "data reuploading wine.py"
```

Each script prints training loss per epoch and final test accuracy.

## Notes

- **Speed:** All scripts use PennyLane's `default.qubit` simulator — laptop-friendly.
- **Amplitude / MNIST** downloads ~11 MB via Keras on first run; change digits or sample count inside the script to experiment.
- **Basis / Iris** uses 16 qubits; reduce `BITS = 3` inside the script to drop to 12 qubits if it feels slow.
- Hyperparameters (`EPOCHS`, `BATCH`, `N_LAYERS`) are set for quick demos — bump them up for better accuracy.