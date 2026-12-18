"""Предобработка Melbourne Housing и оценка бинарных моделей для ЛР7–ЛР8."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
PRICE_LIMIT = 1_000_000
NUMERIC = (
    "Rooms", "Distance", "Bathroom", "Car", "Landsize", "BuildingArea",
    "YearBuilt", "Lattitude", "Longtitude", "Propertycount",
)
CATEGORICAL = ("Type", "Regionname")


def load_sales(root):
    data = pd.read_csv(Path(root) / "Лаба3" / "melb_data.csv")
    if len(data) < 10_000 or data["Price"].isna().any():
        raise ValueError("Нужно не менее 10 000 сделок с известной ценой.")

    target = data["Price"].ge(PRICE_LIMIT).to_numpy(dtype=int)
    train, holdout = train_test_split(
        np.arange(len(data)), test_size=0.4, stratify=target, random_state=SEED,
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, stratify=target[holdout], random_state=SEED,
    )
    return data, (train, validation, test), target


def prepare_features(data, splits, exclude=()):
    numeric = [name for name in NUMERIC if name not in exclude]
    category = [name for name in CATEGORICAL if name not in exclude]
    values = data[numeric].astype(float)
    values["BuildingArea"] = values["BuildingArea"].where(values["BuildingArea"] > 0)
    values["YearBuilt"] = values["YearBuilt"].where(values["YearBuilt"] >= 1800)
    for name in ("Landsize", "BuildingArea"):
        values[name] = np.log1p(values[name])

    train = splits[0]
    values = values.fillna(values.iloc[train].median())
    lower = values.iloc[train].quantile(0.005)
    upper = values.iloc[train].quantile(0.995)
    values = values.clip(lower=lower, upper=upper, axis="columns")

    scaler = StandardScaler().fit(values.iloc[train])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(data.iloc[train][category])
    names = [*numeric, *encoder.get_feature_names_out(category)]
    matrices = tuple(
        np.column_stack((scaler.transform(values.iloc[idx]), encoder.transform(data.iloc[idx][category])))
        for idx in splits
    )
    assert all(np.isfinite(matrix).all() for matrix in matrices)
    assert np.allclose(matrices[0][:, :len(numeric)].mean(axis=0), 0.0, atol=1e-10)
    return names, matrices


def binary_distribution(target, splits):
    rows = (("Все сделки", target), *zip(("Train", "Validation", "Test"), (target[idx] for idx in splits)))
    return pd.DataFrame.from_dict(
        {
            name: {
                "Объектов": len(y),
                "Класс 0": int((y == 0).sum()),
                "Класс 1": int((y == 1).sum()),
                "Доля класса 1, %": 100 * y.mean(),
            }
            for name, y in rows
        },
        orient="index",
    )


def threshold_by_f1(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    values = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    ties = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
    index = ties[-1]
    return float(thresholds[index]), float(values[index])


def binary_metrics(y, scores, threshold, default=0.0):
    prediction = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "Порог": threshold,
        "F1 (стандарт)": f1_score(y, scores >= default, zero_division=0),
        "F1": f1_score(y, prediction, zero_division=0),
        "Precision": precision_score(y, prediction, zero_division=0),
        "Recall": recall_score(y, prediction, zero_division=0),
        "ROC-AUC": roc_auc_score(y, scores),
        "AP": average_precision_score(y, scores),
        "FP": fp,
        "FN": fn,
    }


def plot_binary(y, scored_models):
    """Каждый элемент scored_models содержит вещественные ответы и фиксированный порог."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), layout="constrained")
    roc, pr = axes
    colors = ("#225993", "#a94e22", "#098170", "#795198")
    for color, (name, (scores, _)) in zip(colors, scored_models.items()):
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        roc.plot(fpr, tpr, color=color, label=f"{name} · {roc_auc_score(y, scores):.3f}")
        pr.step(recall[::-1], precision[::-1], where="pre", color=color,
                label=f"{name} · {average_precision_score(y, scores):.3f}")
    roc.plot([0, 1], [0, 1], color="#667078", linestyle="--", label="Случайный порядок")
    pr.axhline(y.mean(), color="#667078", linestyle="--", label=f"Доля класса 1 · {y.mean():.3f}")
    roc.set(xlabel="FPR", ylabel="TPR", title="ROC · AUC")
    pr.set(xlabel="Recall", ylabel="Precision", title="PR · Average Precision")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="lower right", fontsize=8)
    plt.show()

    columns = 2 if len(scored_models) == 4 else len(scored_models)
    rows = (len(scored_models) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.55 * columns, 3.05 * rows),
                             squeeze=False, layout="constrained")
    for ax, (name, (scores, threshold)) in zip(axes.flat, scored_models.items()):
        matrix = confusion_matrix(y, scores >= threshold, labels=[0, 1])
        ConfusionMatrixDisplay(matrix, display_labels=[0, 1]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d",
        )
        ax.grid(False)
        ax.set(title=f"{name} · порог {threshold:.3f}", xlabel="Прогноз", ylabel="Истинный класс")
    plt.show()
