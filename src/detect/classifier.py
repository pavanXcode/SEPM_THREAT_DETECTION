"""XGBoost multi-class attack classifier with class weights and validation tuning."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class XGBAttackClassifier:
    """Classifies behavioral windows into campaign types or ``benign``."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.classes_: list[str] = []
        self.label_to_idx: dict[str, int] = {}
        self.model: XGBClassifier | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train_labels: list[str],
        x_val: np.ndarray,
        y_val_labels: list[str],
    ) -> dict[str, float]:
        self.classes_ = sorted(set(y_train_labels) | {"benign"})
        self.label_to_idx = {c: i for i, c in enumerate(self.classes_)}

        y_tr = np.array([self.label_to_idx[lbl] for lbl in y_train_labels], dtype=int)
        y_va = np.array(
            [self.label_to_idx.get(lbl, self.label_to_idx["benign"]) for lbl in y_val_labels],
            dtype=int,
        )
        weights = compute_sample_weight(class_weight="balanced", y=y_tr)

        best_f1 = -1.0
        best_model: XGBClassifier | None = None
        best_params: dict[str, float] = {}

        for max_depth in (3, 5):
            for n_estimators in (60, 120):
                clf = XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=0.1,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=self.random_state,
                    eval_metric="mlogloss",
                    n_jobs=1,
                )
                clf.fit(x_train, y_tr, sample_weight=weights)
                preds = clf.predict(x_val)
                score = float(f1_score(y_va, preds, average="macro", zero_division=0))
                if score > best_f1:
                    best_f1 = score
                    best_model = clf
                    best_params = {
                        "max_depth": float(max_depth),
                        "n_estimators": float(n_estimators),
                        "val_macro_f1": score,
                    }

        self.model = best_model
        return best_params

    def predict_proba_dict(self, x: np.ndarray) -> list[dict[str, float]]:
        if self.model is None:
            raise RuntimeError("Classifier is not fitted")
        probs = self.model.predict_proba(x)
        out: list[dict[str, float]] = []
        for row in probs:
            out.append(
                {cls: float(row[idx]) for idx, cls in enumerate(self.classes_)}
            )
        return out

    def predict_labels(self, x: np.ndarray) -> list[str]:
        if self.model is None:
            raise RuntimeError("Classifier is not fitted")
        idxs = self.model.predict(x)
        return [self.classes_[int(i)] for i in idxs]
