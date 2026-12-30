"""Calcula métricas, analisa limiares e custos e gera os gráficos do relatório.

Execute na raiz do projeto, depois de python -m src.train:
python -m src.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve, average_precision_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_processing import PROJECT_ROOT, TARGET, engineer_features, load_data, split_data  # noqa: E402

IMAGES_DIR = PROJECT_ROOT / "images"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

FN_COST = 5000  # custo de uma inadimplência não identificada
FP_COST = 200   # custo de negar crédito a um cliente que pagaria
DPI = 120
PALETTE = {"Sem inadimplência": "#4C72B0", "Inadimplência": "#DD5555"}

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, filename: str) -> Path:
    IMAGES_DIR.mkdir(exist_ok=True)
    path = IMAGES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _decimal_pt(valor: float, casas: int = 2) -> str:
    """Formata decimais segundo a convenção usada em português."""
    return f"{valor:.{casas}f}".replace(".", ",")


def _inteiro_pt(valor: float) -> str:
    """Formata milhares com ponto."""
    return f"{valor:,.0f}".replace(",", ".")


def _formatar_eixo_pt(valor: float, _posicao: int) -> str:
    return _decimal_pt(valor, 1)


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def threshold_metrics(y_true, y_proba, thresholds=None) -> pd.DataFrame:
    """Calcula precisão, sensibilidade, F1 e custo para cada limiar."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "fp": fp, "fn": fn, "tp": tp, "tn": tn,
            "cost": fn * FN_COST + fp * FP_COST,
        })
    return pd.DataFrame(rows)


def evaluate_model(y_true, y_proba, threshold: float) -> dict:
    """Calcula métricas do conjunto de teste para um limiar de decisão."""
    pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "threshold": threshold,
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "cost": int(fn * FN_COST + fp * FP_COST),
    }


# --------------------------------------------------------------------------- #
# Gráficos da análise exploratória
# --------------------------------------------------------------------------- #
def plot_target_distribution(df: pd.DataFrame) -> Path:
    counts = df[TARGET].map({0: "Sem inadimplência", 1: "Inadimplência"}).value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[k] for k in counts.index])
    for bar, v in zip(bars, counts.values):
        ax.annotate(f"{_inteiro_pt(v)}\n({_decimal_pt(v / counts.sum() * 100, 1)}%)",
                    (bar.get_x() + bar.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Distribuição da inadimplência no mês seguinte", fontsize=14, fontweight="bold")
    ax.set_ylabel("Número de clientes")
    ax.set_ylim(0, counts.max() * 1.15)
    return _save(fig, "01_target_distribution.png")


def plot_age_distribution(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, val in [("Sem inadimplência", 0), ("Inadimplência", 1)]:
        ax.hist(df.loc[df[TARGET] == val, "AGE"], bins=range(20, 80, 2), alpha=0.6,
                density=True, label=label, color=PALETTE[label], edgecolor="white")
    ax.set_title("Distribuição etária por situação de inadimplência (normalizada)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Idade (anos)")
    ax.set_ylabel("Densidade")
    ax.legend()
    return _save(fig, "02_age_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 15) -> Path:
    corr = df.select_dtypes("number").corr()
    top = corr[TARGET].abs().sort_values(ascending=False).head(top_n).index
    values = corr.loc[top, top]
    labels = values.map(lambda value: _decimal_pt(value, 2))
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones((len(top), len(top)), dtype=bool), k=1)
    sns.heatmap(values, mask=mask, annot=labels, fmt="", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.75}, annot_kws={"size": 8}, ax=ax)
    ax.set_title(f"Mapa de correlação — {top_n} variáveis mais associadas ao alvo",
                 fontsize=14, fontweight="bold")
    return _save(fig, "03_correlation_heatmap.png")


# --------------------------------------------------------------------------- #
# Gráficos de avaliação dos modelos
# --------------------------------------------------------------------------- #
def plot_roc_curves(y_true, probas: dict[str, np.ndarray]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, lw=2,
                label=f"{name} (AUC = {_decimal_pt(roc_auc_score(y_true, p), 3)})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório (AUC = 0,500)")
    ax.set_title("Curvas ROC — conjunto de teste", fontsize=14, fontweight="bold")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos (sensibilidade)")
    ax.xaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.yaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.legend(loc="lower right")
    return _save(fig, "04_roc_curves.png")


def plot_confusion_matrix(y_true, y_proba, threshold: float, model_name: str) -> Path:
    cm = confusion_matrix(y_true, (y_proba >= threshold).astype(int))
    pct = cm / cm.sum()
    labels = np.array([
        [f"{_inteiro_pt(c)}\n({_decimal_pt(p * 100, 1)}%)" for c, p in zip(r1, r2)]
        for r1, r2 in zip(cm, pct)
    ])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, annot_kws={"size": 13},
                xticklabels=["Sem inadimplência", "Inadimplência"], yticklabels=["Sem inadimplência", "Inadimplência"], ax=ax)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusão — {model_name} (limiar = {_decimal_pt(threshold, 2)})",
                 fontsize=13, fontweight="bold")
    return _save(fig, "05_confusion_matrix.png")


def plot_precision_recall_curve(y_true, y_proba, threshold: float, model_name: str) -> Path:
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    idx = int(np.argmin(np.abs(thr - threshold)))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(rec, prec, lw=2, color="#4C72B0",
            label=f"{model_name} (AP = {_decimal_pt(average_precision_score(y_true, y_proba), 3)})")
    ax.axhline(y_true.mean(), ls="--", color="gray",
               label=f"Referência (prevalência = {_decimal_pt(y_true.mean(), 3)})")
    ax.scatter(rec[idx], prec[idx], s=140, color="#DD5555", zorder=5, edgecolor="black",
               label=(f"Limiar F1 = {_decimal_pt(threshold, 2)}\n"
                      f"Precisão = {_decimal_pt(prec[idx], 3)}, "
                      f"sensibilidade = {_decimal_pt(rec[idx], 3)}"))
    ax.set_title("Curva de precisão e sensibilidade — conjunto de teste", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sensibilidade")
    ax.set_ylabel("Precisão")
    ax.xaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.yaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.legend(loc="upper right")
    return _save(fig, "06_precision_recall_curve.png")


def _transformed(pipe, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(pipe.named_steps["scaler"].transform(X), columns=X.columns, index=X.index)


def plot_feature_importance(pipe, feature_names, model_name: str, top_n: int = 15) -> Path:
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=feature_names)
        xlabel = "Importância da variável"
    else:
        imp = pd.Series(np.abs(clf.coef_[0]), index=feature_names)
        xlabel = "|Coeficiente padronizado|"
    imp = imp.sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(imp.index, imp.values, color=sns.color_palette("viridis", len(imp)))
    ax.set_title(f"Principais {top_n} variáveis — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel)
    return _save(fig, "07_feature_importance.png")


def plot_shap_summary(pipe, X: pd.DataFrame, sample_size: int = 2000) -> Path:
    """Gera um resumo SHAP para uma amostra aleatória do conjunto de teste."""
    Xs = _transformed(pipe, X.sample(min(sample_size, len(X)), random_state=42))
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        values = shap.TreeExplainer(clf).shap_values(Xs)
        if isinstance(values, list):
            values = values[1]
        elif values.ndim == 3:
            values = values[:, :, 1]
    else:
        values = shap.LinearExplainer(clf, Xs).shap_values(Xs)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(values, Xs, max_display=15, show=False)
    fig = plt.gcf()
    if fig.axes:
        fig.axes[0].set_xlabel("Valor SHAP (impacto na previsão do modelo)")
    if len(fig.axes) > 1:
        fig.axes[-1].set_ylabel("Valor da variável")
    for text in fig.findobj(Text):
        if text.get_text() == "Low":
            text.set_text("Baixo")
        elif text.get_text() == "High":
            text.set_text("Alto")
    fig.suptitle("Resumo SHAP — contribuição para a probabilidade de inadimplência", fontsize=14, fontweight="bold", y=1.0)
    return _save(fig, "08_shap_summary.png")


def plot_threshold_analysis(tm: pd.DataFrame, threshold_f1: float) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, color, label in [("precision", "#4C72B0", "Precisão"),
                              ("recall", "#DD5555", "Sensibilidade"),
                              ("f1", "#55A868", "F1")]:
        ax.plot(tm["threshold"], tm[col], marker="o", lw=2, color=color, label=label)
    ax.axvline(threshold_f1, ls="--", color="black",
               label=f"Limiar F1 escolhido no treino = {_decimal_pt(threshold_f1, 2)}")
    ax.axvline(0.5, ls=":", color="gray", label="Limiar padrão = 0,50")
    ax.set_title("Precisão / sensibilidade / F1 por limiar — conjunto de teste",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Limiar")
    ax.set_ylabel("Pontuação")
    ax.xaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.yaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.set_ylim(0, 1.02)
    ax.legend()
    return _save(fig, "09_threshold_analysis.png")


def plot_business_cost(tm: pd.DataFrame) -> Path:
    """Compara o custo observado no teste para uma grade de limiares."""
    idx = int(np.argmin(tm["cost"].to_numpy()))
    chosen = tm.iloc[idx]
    colors = ["#55A868" if i == idx else "#8DA0CB" for i in range(len(tm))]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(tm["threshold"].map(lambda t: _decimal_pt(t, 2)), tm["cost"] / 1e6,
           color=colors, edgecolor="white")
    ax.set_title(f"Custo esperado por limiar — conjunto de teste "
                 f"(FN = R$ {_inteiro_pt(FN_COST)}; FP = R$ {_inteiro_pt(FP_COST)})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Limiar de decisão")
    ax.set_ylabel("Custo total esperado (R$ milhões)")
    ax.yaxis.set_major_formatter(FuncFormatter(_formatar_eixo_pt))
    ax.annotate(f"Mínimo: R$ {_decimal_pt(chosen['cost'] / 1e6, 2)} mi\n"
                f"no limiar {_decimal_pt(chosen['threshold'], 2)}",
                xy=(idx, chosen["cost"] / 1e6), xytext=(-55, 40), textcoords="offset points",
                arrowprops={"arrowstyle": "->", "color": "#333333"},
                ha="center", fontweight="bold")
    return _save(fig, "10_business_cost.png")


def plot_policy_comparison(default_metrics: dict, f1_metrics: dict, cost_metrics: dict,
                           model_name: str) -> Path:
    """Resume os resultados das três políticas de limiar no conjunto de teste."""
    rows = [
        ["Corte padrão", _decimal_pt(default_metrics["threshold"], 2),
         _decimal_pt(default_metrics["recall"], 3), "—",
         f"R$ {_inteiro_pt(default_metrics['cost'])}"],
        ["Ótimo para F1", _decimal_pt(f1_metrics["threshold"], 2),
         _decimal_pt(f1_metrics["recall"], 3), _decimal_pt(f1_metrics["precision"], 3),
         f"R$ {_inteiro_pt(f1_metrics['cost'])}"],
        ["Ótimo em custo", _decimal_pt(cost_metrics["threshold"], 2),
         _decimal_pt(cost_metrics["recall"], 3), _decimal_pt(cost_metrics["precision"], 3),
         f"R$ {_inteiro_pt(cost_metrics['cost'])}"],
    ]
    headers = [f"Política ({model_name})", "Limiar", "Sensibilidade", "Precisão", "Custo esperado"]
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.axis("off")
    table = ax.table(
        cellText=rows, colLabels=headers, cellLoc="left", colLoc="left", loc="center",
        colWidths=[0.32, 0.13, 0.16, 0.13, 0.26],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.65)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#D6DEE8")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_text_props(weight="bold")
    return _save(fig, "11_policy_comparison.png")


def main() -> dict:
    """Avalia modelos e salva métricas e gráficos."""
    df = engineer_features(load_data())
    X_train, X_test, y_train, y_test = split_data(df)
    training = json.loads((MODELS_DIR / "training_results.json").read_text(encoding="utf-8"))
    best_name = training["best_model"]

    plot_target_distribution(df)
    plot_age_distribution(df)
    plot_correlation_heatmap(df)

    probas, test_metrics = {}, {}
    for name, info in training["models"].items():
        pipe = joblib.load(MODELS_DIR / info["model_file"])
        probas[name] = pipe.predict_proba(X_test)[:, 1]
        test_metrics[name] = {
            **evaluate_model(y_test, probas[name], info["threshold_f1"]),
            "threshold_cost": info["threshold_cost"],
            "metrics_at_cost_threshold": evaluate_model(y_test, probas[name], info["threshold_cost"]),
            "cv_auc_mean": info["cv_auc_mean"],
            "cv_auc_std": info["cv_auc_std"],
        }

    best = joblib.load(MODELS_DIR / "best_model.pkl")
    pipe = best["model"]
    threshold_f1 = best["threshold"]
    threshold_cost = best["threshold_cost"]
    p_best = probas[best_name]

    plot_roc_curves(y_test, probas)
    plot_confusion_matrix(y_test, p_best, threshold_f1, best_name)
    plot_precision_recall_curve(y_test, p_best, threshold_f1, best_name)
    plot_feature_importance(pipe, X_test.columns, best_name)
    plot_shap_summary(pipe, X_test)

    thresholds = np.unique(np.r_[
        np.round(np.arange(0.10, 0.91, 0.05), 2), threshold_f1, threshold_cost
    ])
    tm = threshold_metrics(y_test, p_best, thresholds=thresholds)
    plot_threshold_analysis(tm, threshold_f1)
    cost_grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
    cost_tm = threshold_metrics(y_test, p_best, thresholds=cost_grid)
    plot_business_cost(cost_tm)

    default_05 = evaluate_model(y_test, p_best, 0.5)
    policy_f1 = evaluate_model(y_test, p_best, threshold_f1)
    policy_cost = evaluate_model(y_test, p_best, threshold_cost)
    plot_policy_comparison(default_05, policy_f1, policy_cost, best_name)
    report = {
        "best_model": best_name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_default_rate": float(y_test.mean()),
        "models": test_metrics,
        "best_at_threshold_0.5": default_05,
        "policy_f1_threshold_chosen_on_train": policy_f1,
        "policy_cost_threshold_chosen_on_train": policy_cost,
        "threshold_f1_chosen_on_train": float(threshold_f1),
        "threshold_cost_chosen_on_train": float(threshold_cost),
        "threshold_table": tm.round(4).to_dict(orient="records"),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )

    print(f"{'Modelo':<24}{'AUC CV':>12}{'AUC teste':>12}{'Limiar':>8}{'F1':>8}{'Precisão':>10}{'Sensib.':>10}")
    for name, metrics in test_metrics.items():
        print(
            f"{name:<24}{_decimal_pt(metrics['cv_auc_mean'], 4):>9}±"
            f"{_decimal_pt(metrics['cv_auc_std'], 4):<6}"
            f"{_decimal_pt(metrics['roc_auc'], 4):>12}{_decimal_pt(metrics['threshold'], 2):>8}"
            f"{_decimal_pt(metrics['f1'], 4):>8}{_decimal_pt(metrics['precision'], 4):>10}"
            f"{_decimal_pt(metrics['recall'], 4):>10}"
        )
    print(
        f"\nMelhor modelo: {best_name} | F1 no corte 0,50 = {_decimal_pt(default_05['f1'], 4)} "
        f"(sensibilidade {_decimal_pt(default_05['recall'], 4)})"
    )
    print(f"Custo no corte 0,50 = R$ {_inteiro_pt(default_05['cost'])} | "
          f"política F1 = R$ {_inteiro_pt(policy_f1['cost'])}")
    print(f"Política de custo escolhida no treino (limiar {_decimal_pt(threshold_cost, 2)}) = "
          f"R$ {_inteiro_pt(policy_cost['cost'])}")
    print(f"Gráficos salvos em {IMAGES_DIR}")
    return report


if __name__ == "__main__":
    main()

