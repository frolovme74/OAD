"""Общие данные и градиентная линейная регрессия для ЛР5 и ЛР6."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "Rooms", "Distance", "Bathroom", "Car", "Landsize", "BuildingArea",
    "YearBuilt", "Lattitude", "Longtitude", "Propertycount",
]
CATEGORICAL_FEATURES = ["Type", "Regionname"]
EPS = 1e-6


def load_splits():
    """Воспроизводит выбранную предобработку ЛР3, обучая её только на train."""
    source = Path(__file__).resolve().parent.parent / "Лаба3" / "melb_data.csv"
    data = pd.read_csv(source)
    data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    data.loc[data["BuildingArea"] <= 0, "BuildingArea"] = np.nan
    data.loc[data["YearBuilt"] < 1800, "YearBuilt"] = np.nan

    train, holdout = train_test_split(data, test_size=0.4, random_state=42)
    validation, test = train_test_split(holdout, test_size=0.5, random_state=42)
    groups = {"BuildingArea": ["Type", "Rooms"], "YearBuilt": ["Suburb"]}
    medians = train[list(groups) + ["Car"]].median()
    grouped = {column: train.groupby(keys)[column].median() for column, keys in groups.items()}
    q1, q3 = train["Landsize"].quantile([0.25, 0.75])
    upper = q3 + 3 * (q3 - q1)

    splits = []
    for frame in (train, validation, test):
        frame = frame.copy()
        for column, keys in groups.items():
            group_index = pd.MultiIndex.from_frame(frame[keys]) if len(keys) > 1 else frame[keys[0]]
            values = grouped[column].reindex(group_index).to_numpy()
            frame[column] = frame[column].fillna(pd.Series(values, index=frame.index))
        frame = frame.fillna(medians)
        frame["Landsize"] = frame["Landsize"].clip(lower=0, upper=upper)
        splits.append(frame)
    return tuple(splits)


def design_matrices(splits, numeric_features):
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(splits[0][CATEGORICAL_FEATURES])
    names = [*numeric_features, *encoder.get_feature_names_out(CATEGORICAL_FEATURES)]
    raw = tuple(np.column_stack((frame[numeric_features], encoder.transform(frame[CATEGORICAL_FEATURES])))
                for frame in splits)
    scaler = StandardScaler().fit(raw[0])
    scaled = tuple(scaler.transform(matrix) for matrix in raw)
    target = tuple(np.log(frame["Price"].to_numpy()) for frame in splits)
    return names, raw, scaled, target


def add_bias(X):
    return np.column_stack((np.ones(len(X)), np.asarray(X, dtype=float)))


def rmse(y, prediction):
    return float(np.sqrt(np.mean((prediction - y) ** 2)))


class Loss(ABC):
    @abstractmethod
    def value(self, X, residual, w):
        """Значение функционала при r = Xw − y."""

    @abstractmethod
    def grad(self, X, residual, w):
        """Градиент или выбранный субградиент по w."""

    @abstractmethod
    def curvature(self, X, residual, w):
        """Множитель B из H = BᵀB, либо None в точке излома."""

    def hessian(self, X, residual, w):
        factor = self.curvature(X, residual, w)
        return None if factor is None else factor.T @ factor


class MSE(Loss):
    def value(self, X, residual, w):
        return np.mean(residual ** 2)

    def grad(self, X, residual, w):
        return (2 / len(X)) * (X.T @ residual)

    def curvature(self, X, residual, w):
        return np.sqrt(2 / len(X)) * X


class MAE(Loss):
    def value(self, X, residual, w):
        return np.mean(np.abs(residual))

    def grad(self, X, residual, w):
        return (X.T @ np.sign(residual)) / len(X)

    def curvature(self, X, residual, w):
        return None if np.any(residual == 0) else X[:0]


class Huber(Loss):
    def __init__(self, delta=0.3):
        self.delta = delta

    def value(self, X, residual, w):
        magnitude = np.abs(residual)
        quadratic = np.minimum(magnitude, self.delta)
        return np.mean(0.5 * quadratic ** 2 + self.delta * (magnitude - quadratic))

    def grad(self, X, residual, w):
        return (X.T @ np.clip(residual, -self.delta, self.delta)) / len(X)

    def curvature(self, X, residual, w):
        magnitude = np.abs(residual)
        if np.any(magnitude == self.delta):
            return None
        return X[magnitude < self.delta] / np.sqrt(len(X))


def base_losses():
    return {"MSE": MSE(), "MAE": MAE(), "Huber": Huber()}


def hessian_diagnostics(factor):
    if factor is None:
        return np.nan, "не существует"
    if factor.shape[0] < factor.shape[1]:
        return np.inf, "вырождена"
    # SVD множителя надёжнее вычисления малых собственных чисел XᵀX.
    s = np.linalg.svd(factor, compute_uv=False)
    tolerance = np.finfo(s.dtype).eps * max(factor.shape) * s[0]
    if s[-1] <= tolerance:
        return np.inf, "вырождена"
    return (s[0] / s[-1]) ** 2, "конечная"


class Optimizer(ABC):
    def __init__(self, lr):
        self.lr = lr

    def reset(self, dim):
        """Инициализация состояния для новой модели."""

    @abstractmethod
    def step(self, w, grad):
        """Следующее приближение вектора весов."""


class GD(Optimizer):
    def step(self, w, grad):
        return w - self.lr * grad


class Momentum(Optimizer):
    def __init__(self, lr, beta):
        super().__init__(lr)
        self.beta = beta

    def reset(self, dim):
        self.velocity = np.zeros(dim)

    def step(self, w, grad):
        self.velocity = self.beta * self.velocity + grad
        return w - self.lr * self.velocity


class Adam(Optimizer):
    def __init__(self, lr, beta1, beta2):
        super().__init__(lr)
        self.beta1, self.beta2 = beta1, beta2

    def reset(self, dim):
        self.first = np.zeros(dim)
        self.second = np.zeros(dim)
        self.iteration = 0

    def step(self, w, grad):
        self.iteration += 1
        self.first = self.beta1 * self.first + (1 - self.beta1) * grad
        self.second = self.beta2 * self.second + (1 - self.beta2) * grad ** 2
        mean = self.first / (1 - self.beta1 ** self.iteration)
        square = self.second / (1 - self.beta2 ** self.iteration)
        return w - self.lr * mean / (np.sqrt(square) + 1e-8)


class LinearRegressionGD:
    def __init__(self, loss, optimizer, max_iter, eps=EPS, track_every=None):
        self.loss = loss
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.eps = eps
        self.track_every = track_every

    def fit(self, X, y):
        X = add_bias(X)
        y = np.asarray(y, dtype=float)
        self.weights_ = np.r_[y.mean(), np.zeros(X.shape[1] - 1)]
        self.optimizer.reset(X.shape[1])
        self.history_ = []
        self.status_ = "лимит"

        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(self.max_iter + 1):
                residual = X @ self.weights_ - y
                grad = self.loss.grad(X, residual, self.weights_)
                norm = np.linalg.norm(grad)
                if not np.isfinite(norm) or not np.isfinite(residual).all():
                    self.status_ = "расходимость"
                    break
                stop = norm < self.eps
                terminal = stop or k == self.max_iter
                if self.track_every is not None and (k % self.track_every == 0 or terminal):
                    kappa, status = hessian_diagnostics(self.loss.curvature(X, residual, self.weights_))
                    value = self.loss.value(X, residual, self.weights_)
                    self.history_.append((k, norm, value, kappa, status))
                if terminal:
                    if stop:
                        self.status_ = "критерий выполнен"
                    break
                self.weights_ = self.optimizer.step(self.weights_, grad)

        self.n_iter_ = k
        self.intercept_ = self.weights_[0]
        self.coef_ = self.weights_[1:]
        return self

    def predict(self, X):
        return self.intercept_ + np.asarray(X) @ self.coef_


def validation_search(candidates, fit_model, validation, target):
    best_params = None
    best_score = np.inf
    records = []
    for params in candidates:
        model = fit_model(params)
        with np.errstate(over="ignore", invalid="ignore"):
            score = (np.inf if getattr(model, "status_", "") == "расходимость"
                     else rmse(target, model.predict(validation)))
        if not np.isfinite(score):
            score = np.inf
        records.append({**params, "RMSE val": score})
        if score < best_score:
            best_params, best_score = params, score
    if best_params is None:
        raise RuntimeError("Ни одна комбинация параметров не дала конечного RMSE на валидации.")
    return best_params, best_score, records


def history_frame(model):
    return pd.DataFrame(model.history_, columns=["k", "норма", "функционал", "κ", "гессиан"])


def plot_dynamics(models, title, objective="Q"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), layout="constrained")
    for label, model in models.items():
        history = history_frame(model)
        steps = history["k"]
        line, = axes[0].semilogy(steps, history["норма"].clip(lower=1e-17), label=label)
        color = line.get_color()
        kappa = history["κ"].where(np.isfinite(history["κ"]))
        line, = axes[1].semilogy(steps, kappa, label=label, color=color)
        for status, marker, level in (("вырождена", "^", 0.95), ("не существует", "x", 0.84)):
            marked = steps[history["гессиан"].eq(status)]
            if not marked.empty:
                axes[1].plot(marked, np.full(len(marked), level), linestyle="none", marker=marker,
                             markersize=3, color=color, transform=axes[1].get_xaxis_transform())
                if not np.isfinite(kappa).any():
                    line.set_label(f"{label} ({'∞' if marker == '^' else 'н/о'})")
        axes[2].plot(steps, history["функционал"], label=label, color=color)
    eps = next(iter(models.values())).eps
    axes[0].axhline(eps, linestyle="--", color="0.35", label=f"ε = {eps:g}")
    axes[0].set_title("Норма полного градиента / субградиента")
    axes[1].set_title("κ гессиана · ▲ ∞   × не существует")
    axes[2].set_title(f"Функционал {objective}($w_k$)")
    for ax in axes:
        ax.set_xlabel("Шаг k")
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(title)
    plt.show()
