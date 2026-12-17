from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class SplitLeakageError(ValueError):
    pass


def assert_no_test_leakage(train_indices: set[int], test_indices: set[int]) -> None:
    overlap = train_indices.intersection(test_indices)
    if overlap:
        raise SplitLeakageError(f"calibration indices overlap test split: {sorted(overlap)[:5]}")


@dataclass
class IsotonicCalibrator:
    model: Any | None = None

    def fit(self, confidence: list[float], correct: list[int]) -> "IsotonicCalibrator":
        self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.model.fit(np.asarray(confidence, dtype=float), np.asarray(correct, dtype=int))
        return self

    def predict(self, confidence: list[float]) -> list[float]:
        arr = np.asarray(confidence, dtype=float)
        if self.model is None:
            raise RuntimeError("isotonic calibrator must be fitted before prediction")
        return np.clip(self.model.predict(arr), 0.0, 1.0).tolist()


@dataclass
class TemperatureScaling:
    """Fit scalar-score temperature scaling: sigmoid(logit(s) / T).

    Minimize mean negative log-likelihood with golden-section search on log(T).
    This transforms scalar confidence scores, not the model's class logits."""

    temperature: float = 1.0

    @staticmethod
    def _logit(p: Any) -> Any:
        arr = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(arr / (1 - arr))

    def fit(self, confidence: list[float], correct: list[int]) -> "TemperatureScaling":
        z = self._logit(confidence)
        y = np.asarray(correct, dtype=float)

        def nll(log_t: float) -> float:
            t = np.exp(log_t)
            q = np.clip(1.0 / (1.0 + np.exp(-z / t)), 1e-9, 1 - 1e-9)
            return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

        gr = (np.sqrt(5.0) - 1) / 2
        a, b = np.log(0.05), np.log(20.0)
        c, d = b - gr * (b - a), a + gr * (b - a)
        for _ in range(60):
            if nll(c) < nll(d):
                b = d
            else:
                a = c
            c, d = b - gr * (b - a), a + gr * (b - a)
        self.temperature = float(np.exp((a + b) / 2))
        return self

    def predict(self, confidence: list[float]) -> list[float]:
        z = self._logit(confidence)
        return np.clip(1.0 / (1.0 + np.exp(-z / self.temperature)), 0.0, 1.0).tolist()


@dataclass
class PlattCalibrator:
    """2-parameter Platt scaling: p_cal = sigmoid(a*s + b) via logistic regression."""

    model: Any | None = None

    def fit(self, confidence: list[float], correct: list[int]) -> "PlattCalibrator":
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(np.asarray(confidence, dtype=float).reshape(-1, 1),
                       np.asarray(correct, dtype=int))
        return self

    def predict(self, confidence: list[float]) -> list[float]:
        arr = np.asarray(confidence, dtype=float).reshape(-1, 1)
        if self.model is None:
            raise RuntimeError("Platt calibrator must be fitted before prediction")
        return self.model.predict_proba(arr)[:, 1].clip(0.0, 1.0).tolist()


@dataclass
class LogisticCalibrator:
    model: Any | None = None

    def fit(self, features: list[list[float]], correct: list[int]) -> "LogisticCalibrator":
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(np.asarray(features, dtype=float), np.asarray(correct, dtype=int))
        return self

    def predict(self, features: list[list[float]]) -> list[float]:
        arr = np.asarray(features, dtype=float)
        if self.model is None:
            raise RuntimeError("logistic calibrator must be fitted before prediction")
        return self.model.predict_proba(arr)[:, 1].clip(0.0, 1.0).tolist()
