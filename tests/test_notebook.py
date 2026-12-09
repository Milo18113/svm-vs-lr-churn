"""Tests del notebook SVM vs. LR (churn).

Dos grupos:
  * estructura/ejecución guardada del .ipynb  -> no ejecutan nada (rápidos)
  * comportamiento del código                 -> ejecutan el notebook completo sobre datos sintéticos (fixture `ns`)
"""
import re

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC

from conftest import NOTEBOOK, make_telco_frame

N = 700  # filas del dataset sintético
N_TRAIN, N_TEST = 560, 140  # 80/20


# --------------------------------------------------------------------------------------
# Estructura del notebook entregado (no ejecuta código)
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def nb():
    return nbformat.read(NOTEBOOK, as_version=4)


def test_notebook_es_valido(nb):
    nbformat.validate(nb)


def test_no_quedan_placeholders(nb):
    texto = "\n".join(c.source for c in nb.cells)
    assert "INSERTE AQUÍ" not in texto


def test_cada_actividad_tiene_codigo(nb):
    """Entre el encabezado de cada actividad y el siguiente debe haber al menos una celda de código."""
    idx = {}
    for i, c in enumerate(nb.cells):
        m = re.search(r"Actividad (\d)", c.source) if c.cell_type == "markdown" and c.source.startswith("###") else None
        if m:
            idx[int(m.group(1))] = i
    assert sorted(idx) == [1, 2, 3, 4]
    limites = [idx[1], idx[2], idx[3], idx[4], len(nb.cells)]
    for a, (ini, fin) in enumerate(zip(limites, limites[1:]), start=1):
        assert any(c.cell_type == "code" and c.source.strip() for c in nb.cells[ini:fin]), f"Actividad {a} sin código"


def test_notebook_guardado_con_salidas_y_sin_errores(nb):
    """El .ipynb versionado debe estar ejecutado de punta a punta, sin celdas con error."""
    codigo = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
    assert codigo
    sin_ejecutar = [c.source[:40] for c in codigo if c.execution_count is None]
    assert not sin_ejecutar, f"celdas sin ejecutar: {sin_ejecutar}"
    errores = [o for c in codigo for o in c.outputs if o.output_type == "error"]
    assert not errores
    n_figuras = sum(1 for c in codigo for o in c.outputs if "image/png" in o.get("data", {}))
    assert n_figuras >= 7  # t-SNE, 2 figuras de CV + 3 matrices de confusión + convergencia bayesiana


def test_notebook_guardado_uso_el_dataset_real(nb):
    """Las salidas guardadas corresponden al dataset real de IBM (7043 clientes, 5174 / 1869)."""
    salida = "\n".join(
        o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "stream"
    )
    assert "# Entries:  7043" in salida
    assert "Churn No Instances:  5174" in salida
    assert "Churn Yes Instances:  1869" in salida
    assert "# Attributes:  41" in salida


# --------------------------------------------------------------------------------------
# Datos sintéticos
# --------------------------------------------------------------------------------------
def test_generador_sintetico_replica_el_esquema():
    df = make_telco_frame(N)
    assert df.shape == (N, 21)
    assert (df["TotalCharges"].str.strip() == "").sum() >= 1  # blancos como en el dataset original
    assert set(df["Churn"]) == {"Yes", "No"}


# --------------------------------------------------------------------------------------
# Limpieza y preparación
# --------------------------------------------------------------------------------------
def test_limpieza(ns, telco_csv):
    df_clean = ns["df_clean"]
    assert df_clean.isna().sum().sum() == 0
    assert "customerID" not in df_clean.columns
    assert pd.api.types.is_float_dtype(df_clean["TotalCharges"])

    raw = pd.read_csv(telco_csv)
    total = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    blancos = total.isna()
    assert blancos.sum() >= 1
    assert np.allclose(df_clean.loc[blancos.to_numpy(), "TotalCharges"], total.median())
    # los valores no faltantes no se tocan
    assert np.allclose(df_clean.loc[~blancos.to_numpy(), "TotalCharges"], total[~blancos])


def test_procesamiento(ns):
    df_proc = ns["df_proc"]
    assert df_proc.shape == (N, 41)  # 20 columnas originales (sin customerID) + dummies, igual que el dataset real
    assert all(pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) for t in df_proc.dtypes)
    assert set(df_proc["Churn"].unique()) == {0, 1}
    assert not any(df_proc.dtypes.map(lambda t: t == object))


def test_split_estratificado(ns):
    X_train, X_test, y_train, y_test = (ns[k] for k in ("X_train", "X_test", "y_train", "y_test"))
    assert (len(X_train), len(X_test)) == (N_TRAIN, N_TEST)
    assert "Churn" not in X_train.columns
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert set(X_train.index).isdisjoint(X_test.index)


def test_normalizacion_zscore_usa_solo_estadisticos_de_train(ns):
    X_train, X_test = ns["X_train"], ns["X_test"]
    X_train_s, X_test_s = ns["X_train_s"], ns["X_test_s"]
    var = X_train.to_numpy(dtype=float).std(axis=0) > 0
    assert np.allclose(X_train_s.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(X_train_s[:, var].std(axis=0), 1, atol=1e-9)
    esperado = (X_test.to_numpy(dtype=float) - X_train.to_numpy(dtype=float).mean(axis=0))[:, var] / X_train.to_numpy(
        dtype=float
    ).std(axis=0)[var]
    assert np.allclose(X_test_s[:, var], esperado)


# --------------------------------------------------------------------------------------
# Actividad 1: t-SNE
# --------------------------------------------------------------------------------------
def test_tsne(ns):
    emb = ns["X_tsne"]
    assert emb.shape == (N_TRAIN, 2)
    assert np.isfinite(emb).all()
    assert emb.std(axis=0).min() > 0


def _contornos(ax, pivot):
    """Celdas (x, y) rodeadas por el rectángulo naranja del heatmap."""
    naranja = (0xF4 / 255, 0x72 / 255, 0x30 / 255)
    rects = [p for p in ax.patches if p.get_edgecolor()[:3] == pytest.approx(naranja, abs=1e-3)]
    return [(pivot.columns[int(r.get_xy()[0])], pivot.index[int(r.get_xy()[1])]) for r in rects]


def _assert_contorno_en(ax, pivot, x_val, y_val):
    (x, y), = _contornos(ax, pivot)
    assert x == pytest.approx(x_val) and y == pytest.approx(y_val)


# --------------------------------------------------------------------------------------
# Actividad 2: SVM RBF + GridSearchCV
# --------------------------------------------------------------------------------------
def test_svm_configuracion_de_la_busqueda(ns):
    g = ns["grid_svm"]
    assert g.scoring == "recall"
    assert isinstance(g.cv, StratifiedKFold) and g.cv.n_splits == 5
    assert isinstance(g.estimator, SVC) and g.estimator.kernel == "rbf"
    assert set(g.param_grid) == {"C", "gamma"}
    assert ns["n_eval_grid_svm"] == len(g.param_grid["C"]) * len(g.param_grid["gamma"]) == 99


def test_svm_mejor_combinacion_es_el_maximo_de_la_rejilla(ns):
    g = ns["grid_svm"]
    assert g.best_score_ == pytest.approx(g.cv_results_["mean_test_score"].max())
    assert g.best_params_["C"] in g.param_grid["C"]
    assert g.best_params_["gamma"] in g.param_grid["gamma"]
    assert 0 < g.best_score_ <= 1


def test_svm_reentrenado_con_los_mejores_hiperparametros(ns):
    m, g = ns["svm_best"], ns["grid_svm"]
    assert m.kernel == "rbf"
    assert m.C == g.best_params_["C"] and m.gamma == g.best_params_["gamma"]
    assert hasattr(m, "support_")  # está entrenado


def test_svm_metricas_de_test_son_coherentes(ns):
    m, X_te, y_te, met = ns["svm_best"], ns["X_test_s"], ns["y_test"], ns["metrics_svm"]
    assert met["Recall"] == pytest.approx(recall_score(y_te, m.predict(X_te)))
    assert met["Accuracy"] == pytest.approx(accuracy_score(y_te, m.predict(X_te)))
    assert met["ROC AUC"] == pytest.approx(roc_auc_score(y_te, m.decision_function(X_te)))
    assert met["ROC AUC"] > 0.6  # claramente mejor que el azar


def test_mapa_de_calor_svm(ns):
    """El heatmap tiene Gamma en x, C en y y marca el mejor score de la rejilla."""
    fig, ax = plt.subplots()
    pivot = ns["cv_heatmap"](ns["res_svm"], "gamma", "C", "t", "Gamma", "C", ax)
    assert pivot.shape == (11, 9)  # 11 valores de C (filas) x 9 de gamma (columnas)
    assert ax.get_xlabel() == "Gamma" and ax.get_ylabel() == "C"
    assert np.nanmax(pivot.to_numpy()) == pytest.approx(ns["grid_svm"].best_score_)
    assert list(pivot.index) == sorted(pivot.index, reverse=True)  # C crece hacia arriba
    _assert_contorno_en(ax, pivot, ns["grid_svm"].best_params_["gamma"], ns["grid_svm"].best_params_["C"])
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Actividad 3: Regresión logística polinomial
# --------------------------------------------------------------------------------------
def test_lr_usa_transformacion_polinomial_y_regularizacion_l2(ns):
    g = ns["grid_lr"]
    assert g.scoring == "recall"
    assert isinstance(g.cv, StratifiedKFold) and g.cv.n_splits == 5
    assert isinstance(g.estimator.named_steps["poly"], PolynomialFeatures)
    lr = g.estimator.named_steps["lr"]
    assert lr.solver == "lbfgs" and lr.max_iter == 20000
    assert g.param_grid["poly__degree"] == [1, 2]
    assert ns["n_eval_grid_lr"] == 2 * 13


def test_lr_lambda_y_su_conversion_al_parametro_de_sklearn(ns):
    to_p, to_lam = ns["lam_to_param"], ns["param_to_lam"]
    for lam in (0.01, 1.0, 250.0):
        assert to_lam(to_p(lam)) == pytest.approx(lam)
        # en sklearn viejo C = 1/lambda; en el nuevo alpha = lambda
        assert to_p(lam) == pytest.approx(lam if ns["LR_USES_ALPHA"] else 1 / lam)
    assert any(np.isclose(ns["best_lambda"], l) for l in ns["lambda_grid"])


def test_lr_modelo_de_la_actividad_es_polinomial_de_grado_2(ns):
    """El enunciado pide fronteras no lineales: el modelo evaluado es el de grado 2; el grado 1 es solo referencia."""
    g, m, lin = ns["grid_lr"], ns["lr_best"], ns["lr_linear"]
    res = ns["res_lr"]
    assert ns["POLY_DEGREE"] == 2
    assert m.named_steps["poly"].degree == 2 and lin.named_steps["poly"].degree == 1
    n_feat = 40
    assert m.named_steps["poly"].n_output_features_ == n_feat + n_feat * (n_feat + 1) // 2  # x_i y x_i*x_j (= 860)
    assert lin.named_steps["poly"].n_output_features_ == n_feat
    for deg in (1, 2):
        mejor = ns["best_by_degree"][deg]
        assert mejor["mean_test_score"] == pytest.approx(res.loc[res["degree"] == deg, "mean_test_score"].max())
        assert mejor["params"] in list(g.cv_results_["params"])
    assert np.isclose(ns["best_lambda"], ns["best_by_degree"][2]["lambda"])
    assert any(np.isclose(ns["best_lambda"], l) for l in ns["lambda_grid"])
    # el ajuste usa el lambda elegido (alpha en sklearn >= 1.10, C = 1/lambda en versiones anteriores)
    lr = m.named_steps["lr"]
    param = getattr(lr, ns["LR_PARAM"])
    assert ns["param_to_lam"](param) == pytest.approx(ns["best_lambda"])
    assert np.isfinite(lr.coef_).all()  # lbfgs convergió a algo utilizable


def test_lr_metricas_de_test_son_coherentes(ns):
    m, X_te, y_te, met = ns["lr_best"], ns["X_test_s"], ns["y_test"], ns["metrics_lr"]
    assert met["Recall"] == pytest.approx(recall_score(y_te, m.predict(X_te)))
    assert met["ROC AUC"] == pytest.approx(roc_auc_score(y_te, m.decision_function(X_te)))
    assert met["ROC AUC"] > 0.55
    ref = ns["metrics_lr_linear"]
    assert ref["Recall"] == pytest.approx(recall_score(y_te, ns["lr_linear"].predict(X_te)))


def test_mapa_de_calor_lr_tiene_grado_en_x_y_lambda_en_y(ns):
    fig, ax = plt.subplots()
    pivot = ns["cv_heatmap"](ns["res_lr"], "degree", "lambda", "t", "grado", "lambda", ax, x_fmt="{:.0f}")
    assert pivot.shape == (13, 2)
    assert np.nanmax(pivot.to_numpy()) == pytest.approx(ns["grid_lr"].best_score_)
    plt.close(fig)


def test_mapa_de_calor_lr_marca_el_mejor_lambda_de_cada_grado(ns):
    fig, ax = plt.subplots()
    pivot = ns["cv_heatmap"](ns["res_lr"], "degree", "lambda", "t", "grado", "lambda", ax, x_fmt="{:.0f}", per_column=True)
    esperado = {(d, ns["best_by_degree"][d]["lambda"]) for d in (1, 2)}
    marcados = _contornos(ax, pivot)
    assert len(marcados) == 2
    assert all(any(np.isclose(m[0], e[0]) and np.isclose(m[1], e[1]) for e in esperado) for m in marcados)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Actividad 4: Optimización bayesiana
# --------------------------------------------------------------------------------------
def test_bayes_respeta_espacio_y_presupuesto(ns):
    b = ns["bayes_svm"]
    assert b.scoring == "recall" and b.cv.n_splits == 5
    assert ns["n_eval_bayes_svm"] == ns["N_ITER_BAYES"] == 40
    res = ns["res_bayes"]
    assert res["C"].between(1e-2, 1e3).all()
    assert res["gamma"].between(1e-4, 1e0).all()
    assert res["C"].nunique() > 20  # exploró, no repitió el mismo punto


def test_bayes_mejor_score_y_reentrenamiento(ns):
    b, m = ns["bayes_svm"], ns["svm_bayes_best"]
    assert b.best_score_ == pytest.approx(ns["res_bayes"]["mean_test_score"].max())
    assert m.C == pytest.approx(b.best_params_["C"]) and m.gamma == pytest.approx(b.best_params_["gamma"])
    # con 40 evaluaciones debe quedar al nivel de la rejilla de 99 (margen holgado)
    assert b.best_score_ >= ns["grid_svm"].best_score_ - 0.05


def test_bayes_metricas_de_test(ns):
    m, X_te, y_te, met = ns["svm_bayes_best"], ns["X_test_s"], ns["y_test"], ns["metrics_bayes"]
    assert met["Recall"] == pytest.approx(recall_score(y_te, m.predict(X_te)))
    assert met["ROC AUC"] > 0.6


# --------------------------------------------------------------------------------------
# Comparación final
# --------------------------------------------------------------------------------------
def test_tablas_comparativas(ns):
    res, resumen = ns["results"], ns["search_summary"]
    assert list(res.index) == [
        "SVM RBF (GridSearch)", "LR polinomial (grado 2)", "LR lineal (referencia)", "SVM RBF (Bayesiana)",
    ]
    assert list(res.columns) == ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    assert ((res >= 0) & (res <= 1)).all().all()
    assert list(resumen["Evaluaciones"]) == [99, 26, 40]
    assert resumen.loc["GridSearchCV (LR polinomial)", "Recall CV"] == pytest.approx(ns["best_by_degree"][2]["mean_test_score"])
    assert (resumen["Tiempo (s)"] > 0).all()


def test_f1_es_la_media_armonica_de_precision_y_recall(ns):
    r = ns["results"]
    esperado = 2 * r["Precision"] * r["Recall"] / (r["Precision"] + r["Recall"])
    assert np.allclose(r["F1"], esperado)


def test_reentrenar_con_los_mismos_hiperparametros_es_determinista(ns):
    otra = SVC(kernel="rbf", **ns["grid_svm"].best_params_).fit(ns["X_train_s"], ns["y_train"])
    assert (otra.predict(ns["X_test_s"]) == ns["svm_best"].predict(ns["X_test_s"])).all()
