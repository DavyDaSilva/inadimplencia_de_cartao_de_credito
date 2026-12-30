"""Treina modelos e escolhe limiares com validação cruzada estratificada.

Execute na raiz do projeto com: python -m src.train
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_processing import PROJECT_ROOT, get_processed_splits  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_PATH = MODELS_DIR / "training_results.json"
RANDOM_STATE = 42
CUSTO_FALSO_NEGATIVO = 5000
CUSTO_FALSO_POSITIVO = 200


def _decimal_pt(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def build_models() -> dict[str, Pipeline]:
    """Cria os três modelos candidatos dentro de pipelines."""
    return {
        "Regressão Logística": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000)),
        ]),
        "Floresta Aleatória": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1)),
        ]),
    }


def find_optimal_threshold(y_true, y_proba, thresholds=None) -> tuple[float, float]:
    """Encontra o limiar com maior F1 entre 0,10 e 0,90."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(y_true, (y_proba >= t).astype(int), zero_division=0) for t in thresholds]
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def find_cost_threshold(y_true, y_proba, thresholds=None) -> tuple[float, int]:
    """Encontra o menor custo usando previsões fora da amostra do treino."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    costs = []
    for threshold in thresholds:
        _, fp, fn, _ = confusion_matrix(
            y_true, (y_proba >= threshold).astype(int), labels=[0, 1]
        ).ravel()
        costs.append(fn * CUSTO_FALSO_NEGATIVO + fp * CUSTO_FALSO_POSITIVO)
    best = int(np.argmin(costs))
    return float(thresholds[best]), int(costs[best])


def train_all(X_train, y_train) -> dict:
    """Compara modelos e escolhe limiares usando apenas o conjunto de treino."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    slugs = {
        "Regressão Logística": "regressao_logistica",
        "Floresta Aleatória": "floresta_aleatoria",
        "XGBoost": "xgboost",
    }
    results = {}
    for name, pipe in build_models().items():
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        # Cada probabilidade OOF vem de uma partição que não treinou aquele cliente.
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        threshold_f1, oof_f1 = find_optimal_threshold(y_train, oof)
        threshold_cost, oof_cost = find_cost_threshold(y_train, oof)
        pipe.fit(X_train, y_train)

        model_file = f"{slugs[name]}.pkl"
        joblib.dump(pipe, MODELS_DIR / model_file)
        results[name] = {
            "cv_auc_mean": float(auc.mean()),
            "cv_auc_std": float(auc.std()),
            "threshold_f1": threshold_f1,
            "threshold_cost": threshold_cost,
            "oof_f1": oof_f1,
            "oof_cost": oof_cost,
            "model_file": model_file,
        }
        print(
            f"{name:<24} AUC CV = {_decimal_pt(auc.mean())} ± {_decimal_pt(auc.std())} | "
            f"limiar F1 = {_decimal_pt(threshold_f1, 2)} | "
            f"limiar de custo = {_decimal_pt(threshold_cost, 2)}"
        )

    best_name = max(results, key=lambda name: results[name]["cv_auc_mean"])
    best_pipe = joblib.load(MODELS_DIR / results[best_name]["model_file"])
    joblib.dump({
        "name": best_name,
        "model": best_pipe,
        "threshold": results[best_name]["threshold_f1"],
        "threshold_cost": results[best_name]["threshold_cost"],
        "features": list(X_train.columns),
    }, MODELS_DIR / "best_model.pkl")
    summary = {"best_model": best_name, "models": results}
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMelhor modelo por AUC média na validação cruzada: {best_name}")
    print(f"Modelos e limiares salvos em: {MODELS_DIR}")
    return summary


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = get_processed_splits()
    print(f"Treino: {X_tr.shape} | teste: {X_te.shape} | "
          f"taxa de inadimplência: {_decimal_pt(y_tr.mean(), 3)}\n")
    train_all(X_tr, y_tr)

