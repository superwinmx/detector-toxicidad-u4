import os
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
MODEL_DIR = "scripts/modelos"
RESULTS_DIR = "resultados"
TARGET_COL = "label"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df["clean_text"].astype(str)
y_train = train_df[TARGET_COL]
X_test = test_df["clean_text"].astype(str)
y_test = test_df[TARGET_COL]

print(f"Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}")

pipe_lr = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True)),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

param_grid_lr = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__max_features": [5000, 10000],
    "clf__C": [0.5, 1.0, 5.0]
}

print("\n[1/2] Ajustando hiperparámetros para Regresión Logística...")
t0 = time.time()
grid_lr = GridSearchCV(pipe_lr, param_grid=param_grid_lr, cv=5, scoring="f1_weighted", n_jobs=-1)
grid_lr.fit(X_train, y_train)
time_lr = time.time() - t0
print(f"Mejores parámetros (LR): {grid_lr.best_params_}")
print(f"Mejor F1 en CV (LR):     {grid_lr.best_score_:.4f} ({time_lr:.2f} s)")

pipe_nb = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True)),
    ("clf", MultinomialNB())
])

param_grid_nb = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__max_features": [5000, 10000],
    "clf__alpha": [0.1, 0.5, 1.0]
}

print("\n[2/2] Ajustando hiperparámetros para Naive Bayes...")
t0 = time.time()
grid_nb = GridSearchCV(pipe_nb, param_grid=param_grid_nb, cv=5, scoring="f1_weighted", n_jobs=-1)
grid_nb.fit(X_train, y_train)
time_nb = time.time() - t0
print(f"Mejores parámetros (NB): {grid_nb.best_params_}")
print(f"Mejor F1 en CV (NB):     {grid_nb.best_score_:.4f} ({time_nb:.2f} s)")

modelos = {
    "Regresion_Logistica": grid_lr.best_estimator_,
    "Naive_Bayes": grid_nb.best_estimator_
}

resumen_metricas = []

for nombre, modelo in modelos.items():
    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    resumen_metricas.append({
        "Modelo": nombre,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })

    print(f"\n=== Reporte de Clasificación: {nombre} ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Matriz de Confusión - {nombre}")
    plt.xlabel("Predicción")
    plt.ylabel("Valor Real")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"matriz_confusion_{nombre}.png"), dpi=200)
    plt.close()

df_resumen = pd.DataFrame(resumen_metricas).sort_values(by="F1-Score", ascending=False)
df_resumen.to_csv(os.path.join(RESULTS_DIR, "comparacion_modelos.csv"), index=False)

print("\n=== Comparativa Final ===")
print(df_resumen.to_string(index=False))

mejor_nombre = df_resumen.iloc[0]["Modelo"]
mejor_modelo = modelos[mejor_nombre]
model_path = os.path.join(MODEL_DIR, "modelo_ofensivo.joblib")
joblib.dump(mejor_modelo, model_path)

print(f"\n[OK] Modelo final seleccionado: {mejor_nombre}")
print(f"[OK] Pipeline serializado en:   {model_path}")