"""Fixtures: datos sintéticos con el esquema de Telco-Customer-Churn y ejecutor del notebook."""
import os

os.environ.setdefault("MPLBACKEND", "Agg")  # sin ventanas: debe fijarse antes de importar matplotlib

import warnings
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "SVM_vs_LR_Optimizacion.ipynb"

CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
INTERNET_ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def make_telco_frame(n: int = 700, seed: int = 0) -> pd.DataFrame:
    """Genera un DataFrame con las mismas 21 columnas y categorías que el dataset real de Telco churn.

    Replica sus particularidades: TotalCharges como texto con espacios en blanco cuando tenure == 0,
    y las categorías 'No phone service' / 'No internet service'.
    """
    rng = np.random.default_rng(seed)
    yes_no = lambda p=0.5: np.where(rng.random(n) < p, "Yes", "No")

    tenure = rng.integers(0, 73, n)
    tenure[:5] = 0  # clientes nuevos -> TotalCharges en blanco, como en el dataset original
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    phone = yes_no(0.9)
    contract = rng.choice(CONTRACTS, n, p=[0.55, 0.25, 0.20])
    monthly = np.round(
        20 + 30 * (internet == "DSL") + 55 * (internet == "Fiber optic") + rng.normal(0, 6, n), 2
    ).clip(18.25)

    data = {
        "customerID": [f"{i:04d}-{''.join(rng.choice(list('ABCDEFGH'), 5))}" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "SeniorCitizen": (rng.random(n) < 0.16).astype(int),
        "Partner": yes_no(),
        "Dependents": yes_no(0.3),
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", yes_no()),
        "InternetService": internet,
    }
    for col in INTERNET_ADDONS:
        data[col] = np.where(internet == "No", "No internet service", yes_no(0.4))
    data["Contract"] = contract
    data["PaperlessBilling"] = yes_no(0.6)
    data["PaymentMethod"] = rng.choice(PAYMENTS, n)
    data["MonthlyCharges"] = monthly
    total = np.round(tenure * monthly * rng.uniform(0.95, 1.05, n), 2).astype(str).astype(object)
    total[tenure == 0] = " "
    data["TotalCharges"] = total

    # Churn: más probable con contrato mensual, poca antigüedad, fibra y cargos altos (+ ruido)
    z = (
        -1.0
        + 1.6 * (contract == "Month-to-month")
        - 0.04 * tenure
        + 0.02 * (monthly - 65)
        + 0.5 * (internet == "Fiber optic")
        + 0.4 * (data["PaymentMethod"] == "Electronic check")
        + rng.normal(0, 0.8, n)
    )
    data["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def telco_csv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "telco_sintetico.csv"
    make_telco_frame().to_csv(path, index=False)
    return path


def run_notebook(path: Path, env: dict[str, str]) -> dict:
    """Ejecuta todas las celdas de código del notebook en un único namespace (en proceso) y lo devuelve."""
    nb = nbformat.read(path, as_version=4)
    ns: dict = {"__name__": "__notebook__"}
    old_env = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        with warnings.catch_warnings():
            # el backend Agg avisa en cada plt.show(): es esperado en los tests
            warnings.filterwarnings("ignore", message=".*non-interactive.*")
            for i, cell in enumerate(nb.cells):
                if cell.cell_type != "code" or not cell.source.strip():
                    continue
                exec(compile(cell.source, f"<celda {i}>", "exec"), ns)
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        import matplotlib.pyplot as plt

        plt.close("all")
    return ns


@pytest.fixture(scope="session")
def ns(telco_csv) -> dict:
    """Namespace resultante de ejecutar el notebook completo sobre datos sintéticos (una sola vez)."""
    return run_notebook(NOTEBOOK, {"CHURN_DATA_PATH": str(telco_csv)})
