# SVM vs. Regresión Logística: predicción de churn

Laboratorio resuelto: predicción de pérdida de clientes (*churn*) en una telco con el dataset
[Telco Customer Churn](https://raw.githubusercontent.com/carlosfab/dsnp2/master/datasets/WA_Fn-UseC_-Telco-Customer-Churn.csv)
(7043 clientes, 21 variables; 26,5 % de churn).

Notebook: [`notebooks/SVM_vs_LR_Optimizacion.ipynb`](notebooks/SVM_vs_LR_Optimizacion.ipynb) (con todas las salidas ya ejecutadas).

| Actividad | Qué hace |
|---|---|
| 1 | z-score (estadísticos solo de train) y visualización t-SNE del conjunto de entrenamiento |
| 2 | SVM con kernel RBF; `GridSearchCV` + `StratifiedKFold(5)` sobre `C` y `Gamma` con **recall**; mapa de calor; reentrenamiento y evaluación en test |
| 3 | Regresión logística (L2, lbfgs) con `PolynomialFeatures`; búsqueda de `lambda` (y del grado 1 vs. 2) con el mismo esquema; comparación con la actividad 2 |
| 4 | Lo mismo que la actividad 2 con `BayesSearchCV` (40 evaluaciones vs. 99 de la rejilla) |

## Resultados (split 80/20 estratificado, `random_state=42`)

Evaluación en el conjunto de test (1409 clientes):

| Modelo | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| SVM RBF (GridSearch) | 0.769 | 0.571 | 0.524 | 0.547 | 0.780 |
| LR polinomial (grado 2) | 0.784 | 0.607 | 0.532 | 0.567 | 0.830 |
| LR lineal (referencia) | 0.801 | 0.647 | 0.548 | 0.593 | 0.841 |
| SVM RBF (Bayesiana) | 0.767 | 0.565 | 0.524 | 0.544 | 0.778 |

Búsqueda de hiperparámetros (recall medio de CV en train):

| Búsqueda | Recall CV | Evaluaciones | Mejores hiperparámetros |
|---|---|---|---|
| GridSearchCV (SVM) | 0.544 | 99 | `C=100`, `gamma=0.01` |
| GridSearchCV (LR polinomial) | 0.549 | 26 | grado 2, `lambda=3.16` |
| BayesSearchCV (SVM) | 0.546 | 40 | `C=1000`, `gamma≈0.0042` |

Conclusiones principales (detalle en el notebook):

- El recall de CV tiene un techo ≈ 0.55 con los tres enfoques; las diferencias están dentro de la desviación estándar entre folds (≈ 0.02).
- En test gana la regresión logística; la no linealidad (RBF o grado 2) no aporta con estos datos.
- Optimizar solo recall deja entre 35 % y 44 % de falsos positivos entre las alertas de churn.
- La búsqueda bayesiana iguala a la rejilla con menos evaluaciones, pero no fue más rápida en tiempo de pared (los tiempos varían entre ejecuciones).

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook notebooks/SVM_vs_LR_Optimizacion.ipynb
```

El notebook descarga el CSV de la URL de arriba. Para usar una copia local, define `CHURN_DATA_PATH` con la ruta del archivo antes de abrirlo.
En Colab basta con `!pip install scikit-optimize` en una celda.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Los tests ejecutan el notebook completo (en proceso) sobre un dataset **sintético** con el mismo esquema que el real, así que no necesitan red,
y verifican: limpieza (imputación de `TotalCharges`), preprocesamiento (41 columnas), split estratificado, z-score solo con estadísticos de train,
configuración de las búsquedas (métrica recall, 5-fold estratificado, tamaños de rejilla), que el mejor score sea el máximo de la rejilla,
reentrenamiento con los mejores hiperparámetros, coherencia de las métricas de test y de los mapas de calor.
Otros tests revisan el `.ipynb` versionado: sin placeholders, sin celdas con error y con las salidas del dataset real.

## Notas técnicas

- **pandas ≥ 3:** `df[col].fillna(..., inplace=True)` ya no modifica el DataFrame (copy-on-write); el notebook usa asignación directa. Las columnas de texto
  son `str` en pandas 3, así que se seleccionan con `select_dtypes(exclude='number')`.
- **scikit-learn ≥ 1.10:** `LogisticRegression` ya no tiene `penalty` (L2 por defecto) y `C` pasó a `alpha` (`alpha = lambda = 1/C`).
  El notebook detecta cuál existe y funciona con ambas versiones.
- **scikit-optimize 0.10.2 + scikit-learn ≥ 1.10:** `BayesSearchCV` falla al crear su proceso gaussiano (le pasa `n_jobs`). Se construye el modelo
  sustituto con `cook_estimator("GP", ...)` y se entrega por `optimizer_kwargs`; es el mismo GP que usa por defecto.
- Entorno con el que se ejecutó el notebook guardado: Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0, scikit-optimize 0.10.2,
  matplotlib 3.11.2, seaborn 0.13.2 (4 núcleos). Los tiempos de las búsquedas dependen de la máquina.
- El enunciado original apunta a una solución de referencia en Notion; esta es una resolución independiente.
