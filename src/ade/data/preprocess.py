"""Stream preprocessing: cleaning, encoding, scaling, sequential ordering.

Statistics used for imputation/scaling come from the first `warmup` instances only,
so nothing from the 'future' of the stream leaks into the transformation.
Categorical level sets / label ids are fixed up-front (needed for stable feature ids).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class StreamPreprocessor:
    def __init__(self, warmup: int = 1000, onehot_max_cardinality: int = 10, clip: float = 10.0):
        self.warmup = warmup
        self.card = onehot_max_cardinality
        self.clip = clip

    def fit_transform(self, df: pd.DataFrame, target: str = "target", drop=()):
        df = df.drop(columns=[c for c in drop if c in df.columns]).copy()
        df = df[df[target].notna()].reset_index(drop=True)

        y_raw = df.pop(target).astype(str)
        labels = sorted(y_raw.unique())
        label_map = {lab: i for i, lab in enumerate(labels)}
        y = y_raw.map(label_map).astype(int)

        parts = []
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                parts.append(pd.to_numeric(s.astype(float), errors="coerce").rename(col))
                continue
            s = s.astype(object).where(s.notna(), None)
            if s.nunique(dropna=True) <= self.card:
                parts.append(pd.get_dummies(s, prefix=col, dtype=float))
            else:  # high cardinality -> ordinal code
                codes, _ = pd.factorize(s)
                codes = codes.astype(float)
                codes[codes < 0] = np.nan
                parts.append(pd.Series(codes, name=col))
        X = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)

        warm = X.iloc[: self.warmup]
        median = warm.median().fillna(0.0)
        X = X.fillna(median)
        warm = X.iloc[: self.warmup]
        mean = warm.mean()
        std = warm.std(ddof=0).replace(0, 1.0).fillna(1.0)
        X = ((X - mean) / std).clip(-self.clip, self.clip)

        feature_names = list(X.columns)
        X.columns = [f"f{i}" for i in range(X.shape[1])]
        info = {"label_map": label_map, "feature_names": feature_names}
        return X.astype(float).reset_index(drop=True), y.reset_index(drop=True), info
