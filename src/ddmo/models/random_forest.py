from __future__ import annotations

import copy
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ..base import BaseSurrogateModel


@dataclass
class _Node:
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: _Node | None = None
    right: _Node | None = None


class RandomForest(BaseSurrogateModel):
    """Random forest regressor using bootstrap samples and squared-error splits.

    ``max_features`` selects the number of candidate features at each split:
    ``"sqrt"``, ``"log2"``, ``None`` (all), an integer count, or a fraction
    in ``(0, 1]``. The default is ``0.8``. Additional features are tried if the
    sampled features cannot be split. Predictions average the leaf means of all
    trees. Trees produce piecewise-constant predictions and do not provide gradients.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = 0.8,  # noqa: PYI041 - counts and fractions differ
        bootstrap: bool = True,
        random_state: int | None = 0,
        name: str = "random_forest",
    ):
        super().__init__(name=name, normalize=False)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees_: list[_Node] = []

    @staticmethod
    def _integer(value, name: str, minimum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        if int(value) != value or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        return int(value)

    def _feature_count(self, n_features: int) -> int:
        if n_features < 1:
            raise ValueError("RandomForest requires at least one feature.")
        value = self.max_features
        if value is None:
            return n_features
        if isinstance(value, str):
            if value == "sqrt":
                return max(1, int(np.sqrt(n_features)))
            if value == "log2":
                return max(1, int(np.log2(n_features)))
        elif isinstance(value, Integral) and not isinstance(value, bool):
            if 1 <= value <= n_features:
                return int(value)
        elif isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value) and 0 < value <= 1:
            return max(1, int(value * n_features))
        raise ValueError("max_features must be 'sqrt', 'log2', None, a valid feature count, or a fraction in (0, 1].")

    def _best_split(self, X, y, indices, features, min_leaf):
        best_gain = -1.0  # A zero-gain split can expose an interaction later.
        best_feature, best_threshold = -1, 0.0
        n = len(indices)
        centered = y[indices] - y[indices].mean()
        positions = np.arange(min_leaf, n - min_leaf + 1)
        for feature in features:
            order = np.argsort(X[indices, feature], kind="stable")
            values = X[indices[order], feature]
            candidates = positions[values[positions - 1] < values[positions]]
            if candidates.size == 0:
                continue
            sums = np.cumsum(centered[order])
            left = sums[candidates - 1]
            right = sums[-1] - left
            gains = left * left / candidates + right * right / (n - candidates)
            best = int(np.argmax(gains))
            if gains[best] > best_gain:
                best_gain = float(gains[best])
                pos = candidates[best]
                lower, upper = values[pos - 1], values[pos]
                threshold = lower / 2.0 + upper / 2.0
                best_threshold = float(lower if threshold >= upper else threshold)
                best_feature = int(feature)
        return best_feature, best_threshold

    def _fit_impl(self, X: np.ndarray, y: np.ndarray):
        n_estimators = self._integer(self.n_estimators, "n_estimators", 1)
        min_split = self._integer(self.min_samples_split, "min_samples_split", 2)
        min_leaf = self._integer(self.min_samples_leaf, "min_samples_leaf", 1)
        max_depth = None if self.max_depth is None else self._integer(self.max_depth, "max_depth", 1)
        n_features = self._feature_count(X.shape[1])
        if not isinstance(self.bootstrap, bool):
            raise ValueError("bootstrap must be a boolean.")  # noqa: TRY004 - consistent parameter validation

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(n_estimators):
            indices = rng.integers(0, len(y), size=len(y)) if self.bootstrap else np.arange(len(y))
            root = _Node(float(y[indices].mean()))
            stack = [(root, indices, 0)]
            while stack:
                node, indices, depth = stack.pop()
                if (max_depth is not None and depth >= max_depth) or len(indices) < max(min_split, 2 * min_leaf):
                    continue
                if np.all(y[indices] == y[indices[0]]):
                    continue
                features = rng.choice(X.shape[1], size=n_features, replace=False)
                feature, threshold = self._best_split(X, y, indices, features, min_leaf)
                if feature < 0 and n_features < X.shape[1]:
                    remaining = np.setdiff1d(np.arange(X.shape[1]), features, assume_unique=True)
                    for candidate in rng.permutation(remaining):
                        feature, threshold = self._best_split(X, y, indices, [candidate], min_leaf)
                        if feature >= 0:
                            break
                if feature < 0:
                    continue
                mask = X[indices, feature] <= threshold
                left, right = indices[mask], indices[~mask]
                node.feature, node.threshold = feature, threshold
                node.left = _Node(float(y[left].mean()))
                node.right = _Node(float(y[right].mean()))
                stack.extend(((node.right, right, depth + 1), (node.left, left, depth + 1)))
            self.trees_.append(root)
        return self

    def _predict_impl(self, X: np.ndarray) -> np.ndarray:
        predictions = np.zeros(len(X))
        for root in self.trees_:
            stack = [(root, np.arange(len(X)))]
            while stack:
                node, indices = stack.pop()
                if node.feature < 0:
                    predictions[indices] += node.value
                else:
                    if node.left is None or node.right is None:
                        raise RuntimeError("The fitted tree has an incomplete split.")
                    mask = X[indices, node.feature] <= node.threshold
                    if np.any(mask):
                        stack.append((node.left, indices[mask]))
                    if np.any(~mask):
                        stack.append((node.right, indices[~mask]))
        return predictions / len(self.trees_)

    def _cv_clone(self) -> RandomForest:
        clone = copy.copy(self)
        clone.trees_ = []
        clone.is_fitted_ = False
        return clone
