"""
3-Stage Feature Selector (Novel Contribution C4)

Progressive feature selection pipeline:
  Stage 1 — Filter:   Mutual Information scoring (keep top K)
  Stage 2 — Wrapper:  Recursive Feature Elimination (RFE) with RandomForest
  Stage 3 — Embedded: L1 / Lasso regularization (keep non-zero coefficients)

Reduces 512-dim raw feature vector to optimal 64-96 features,
reducing noise, compute cost, and overfitting risk.
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Optional, List, Tuple

from sklearn.feature_selection import mutual_info_regression, RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler


class ThreeStageFeatureSelector:
    """
    Implements the 3-stage feature selection pipeline from ATIS-XAI.

    Usage:
        selector = ThreeStageFeatureSelector()
        X_reduced = selector.fit_transform(X_train, y_train)
        X_test_reduced = selector.transform(X_test)
        selector.save("results/checkpoints/feature_selector.pkl")
    """

    def __init__(
        self,
        mi_top_k: int = 200,
        rfe_n_features: int = 128,
        lasso_cv: int = 5,
        target_features: int = 64,
        random_state: int = 42,
    ):
        self.mi_top_k = mi_top_k
        self.rfe_n_features = rfe_n_features
        self.lasso_cv = lasso_cv
        self.target_features = target_features
        self.random_state = random_state

        # State after fitting
        self.mi_indices_: Optional[np.ndarray] = None
        self.rfe_indices_: Optional[np.ndarray] = None
        self.lasso_indices_: Optional[np.ndarray] = None
        self.selected_indices_: Optional[np.ndarray] = None
        self.mi_scores_: Optional[np.ndarray] = None
        self.scaler_ = StandardScaler()
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ThreeStageFeatureSelector":
        """
        Fit all three stages on training data.

        Args:
            X: Feature matrix (N_samples, N_features)
            y: Target variable — traffic density (N_samples,)
        """
        print(f"[FeatureSelector] Starting 3-stage selection on {X.shape}")
        X_scaled = self.scaler_.fit_transform(X)

        # Stage 1: Mutual Information Filter
        print(f"  Stage 1: MI filter (512 → {self.mi_top_k})")
        mi_scores = mutual_info_regression(X_scaled, y, random_state=self.random_state)
        self.mi_scores_ = mi_scores
        self.mi_indices_ = np.argsort(mi_scores)[-self.mi_top_k:][::-1]
        X_mi = X_scaled[:, self.mi_indices_]

        # Stage 2: RFE with RandomForest
        print(f"  Stage 2: RFE (→ {self.rfe_n_features})")
        rfe = RFE(
            estimator=RandomForestRegressor(
                n_estimators=50, random_state=self.random_state, n_jobs=-1
            ),
            n_features_to_select=min(self.rfe_n_features, X_mi.shape[1]),
        )
        rfe.fit(X_mi, y)
        rfe_mask = rfe.support_
        rfe_local_indices = np.where(rfe_mask)[0]
        self.rfe_indices_ = self.mi_indices_[rfe_local_indices]
        X_rfe = X_scaled[:, self.rfe_indices_]

        # Stage 3: Lasso L1 Regularization
        print(f"  Stage 3: Lasso L1 (→ ~{self.target_features})")
        lasso = LassoCV(cv=self.lasso_cv, random_state=self.random_state, max_iter=5000)
        lasso.fit(X_rfe, y)
        lasso_mask = np.abs(lasso.coef_) > 1e-6
        lasso_local_indices = np.where(lasso_mask)[0]

        if len(lasso_local_indices) < 10:
            # Fallback: keep top-N by |coef| if Lasso removes too many
            print("  [Warning] Lasso too aggressive. Keeping top features by |coef|.")
            n_keep = min(self.target_features, len(lasso.coef_))
            lasso_local_indices = np.argsort(np.abs(lasso.coef_))[-n_keep:]

        self.lasso_indices_ = self.rfe_indices_[lasso_local_indices]
        self.selected_indices_ = self.lasso_indices_
        self._is_fitted = True

        print(f"  ✓ Final selected features: {len(self.selected_indices_)} / {X.shape[1]}")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted selection to new data."""
        if not self._is_fitted:
            raise RuntimeError("Selector not fitted. Call fit() first.")
        X_scaled = self.scaler_.transform(X)
        return X_scaled[:, self.selected_indices_]

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)

    def get_importance_ranking(self) -> List[Tuple[int, float]]:
        """Return list of (feature_index, mi_score) sorted by importance."""
        if self.mi_scores_ is None:
            return []
        return sorted(
            enumerate(self.mi_scores_),
            key=lambda x: x[1],
            reverse=True
        )

    def save(self, path: str):
        """Serialize fitted selector to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[FeatureSelector] Saved to {path}")

    @staticmethod
    def load(path: str) -> "ThreeStageFeatureSelector":
        with open(path, "rb") as f:
            return pickle.load(f)

    @property
    def n_selected(self) -> int:
        if self.selected_indices_ is None:
            return 0
        return len(self.selected_indices_)
