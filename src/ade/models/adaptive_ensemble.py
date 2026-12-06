"""Adaptive Ensemble Selection (AES) - the proposed method.

A pool of heterogeneous online learners is trained on every instance
(test-then-train).  At prediction time only the `top_k` members with the best
*fading prequential accuracy* vote, with softmax weights over their scores.

Drift handling
  * member level   : each member's error stream feeds its own detector (ADWIN by default);
                     a drifting member is replaced by a fresh learner that is warm-started
                     from a short replay buffer (background training).
  * ensemble level : the error stream of the combined prediction feeds a detector;
                     on drift the scores forget faster for `alert_length` instances
                     (fast re-selection) and the worst `replace_worst` members are replaced.

With adaptive=False the same class is a *static* equal-weight soft-voting ensemble
(baseline: same pool, no selection, no drift handling).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .detectors import make_detector, update_detector


@dataclass
class _Member:
    name: str
    model: object
    detector: object
    num: float = 0.0     # fading sum of correct predictions
    den: float = 0.0     # fading sum of predictions
    age: int = 0
    resets: int = 0


class AdaptiveEnsembleSelector:
    def __init__(
        self,
        pool: dict[str, Callable],
        *,
        top_k: int = 3,
        fading: float = 0.995,
        alert_fading: float = 0.95,
        alert_length: int = 300,
        weight_temp: float = 20.0,
        prior_count: float = 20.0,
        member_detector: str = "adwin",
        ensemble_detector: str = "adwin",
        member_delta: float = 0.002,
        ensemble_delta: float = 0.002,
        min_member_age: int = 150,
        replay_size: int = 200,
        replace_worst: int = 2,
        adaptive: bool = True,
        log_every: int = 50,
    ):
        self.factories = dict(pool)
        self.top_k, self.fading, self.alert_fading = top_k, fading, alert_fading
        self.alert_length, self.weight_temp, self.prior_count = alert_length, weight_temp, prior_count
        self.member_detector, self.member_delta = member_detector, member_delta
        self.min_member_age, self.replace_worst = min_member_age, replace_worst
        self.adaptive, self.log_every = adaptive, log_every

        self.members = [self._new_member(n) for n in self.factories]
        self.ens_detector = make_detector(ensemble_detector, ensemble_delta) if adaptive else None
        self.buffer: deque = deque(maxlen=replay_size)
        self.t = 0
        self.alert_left = 0
        if adaptive:                       # the static baseline has no detectors -> no events attribute
            self.drift_events: list[dict] = []
        self.weight_log: list[dict] = []
        self._cache = None

    def __getstate__(self):
        # factories are lambdas (not picklable); drop them so the model's size can be measured
        state = self.__dict__.copy()
        state["factories"] = list(self.factories)
        return state

    # ------------------------------------------------------------------ helpers
    def _new_member(self, name: str) -> _Member:
        det = make_detector(self.member_detector, self.member_delta) if self.adaptive else None
        return _Member(name, self.factories[name](), det)

    def _score(self, m: _Member) -> float:
        # Bayesian-style shrinkage towards 0.5 so brand-new members are not over-trusted
        return (m.num + 0.5 * self.prior_count) / (m.den + self.prior_count)

    def _weights(self) -> np.ndarray:
        n = len(self.members)
        if not self.adaptive:
            return np.full(n, 1.0 / n)
        scores = np.array([self._score(m) for m in self.members])
        top = np.argsort(-scores)[: min(self.top_k, n)]
        z = np.exp(self.weight_temp * (scores[top] - scores[top].max()))
        w = np.zeros(n)
        w[top] = z / z.sum()
        return w

    def _reset(self, i: int, reason: str) -> None:
        old = self.members[i]
        fresh = self._new_member(old.name)
        fresh.resets = old.resets + 1
        buf = list(self.buffer)
        half = len(buf) // 2
        for xb, yb in buf[:half]:                    # background training ...
            fresh.model.learn_one(xb, yb)
        for xb, yb in buf[half:]:                    # ... then prequential scoring on the rest
            try:
                p = fresh.model.predict_proba_one(xb)
            except Exception:
                p = {}
            pred = max(p, key=p.get) if p else None
            fresh.num += float(pred == yb)
            fresh.den += 1.0
            fresh.model.learn_one(xb, yb)
        self.members[i] = fresh
        self.drift_events.append({"t": self.t, "kind": reason, "member": old.name})

    # ---------------------------------------------------------------- river API
    def predict_proba_one(self, x) -> dict:
        probas = []
        for m in self.members:
            try:
                p = m.model.predict_proba_one(x)
            except Exception:
                p = {}
            probas.append(p or {})
        weights = self._weights()
        combined: dict = {}
        for w, p in zip(weights, probas):
            if w <= 0 or not p:
                continue
            for c, v in p.items():
                combined[c] = combined.get(c, 0.0) + w * v
        s = sum(combined.values())
        if s > 0:
            combined = {c: v / s for c, v in combined.items()}
        self._cache = (probas, weights, combined)
        return combined

    def predict_one(self, x):
        p = self.predict_proba_one(x)
        return max(p, key=p.get) if p else None

    def learn_one(self, x, y) -> None:
        if self._cache is None:
            self.predict_proba_one(x)
        probas, weights, combined = self._cache
        self._cache = None
        y_hat = max(combined, key=combined.get) if combined else None
        gamma = self.alert_fading if self.alert_left > 0 else self.fading

        to_reset: dict[int, str] = {}
        for i, (m, p) in enumerate(zip(self.members, probas)):
            pred = max(p, key=p.get) if p else None
            err = 0 if pred == y else 1
            m.num = gamma * m.num + (1 - err)
            m.den = gamma * m.den + 1.0
            m.age += 1
            if self.adaptive and update_detector(m.detector, err) and m.age >= self.min_member_age:
                to_reset[i] = "member_drift"
            m.model.learn_one(x, y)
        self.buffer.append((x, y))

        if self.adaptive:
            if update_detector(self.ens_detector, 0 if y_hat == y else 1):
                self.drift_events.append({"t": self.t, "kind": "ensemble"})
                self.alert_left = self.alert_length
                eligible = [i for i, m in enumerate(self.members) if m.age >= self.min_member_age]
                eligible.sort(key=lambda i: self._score(self.members[i]))
                for i in eligible[: self.replace_worst]:
                    to_reset.setdefault(i, "replaced_worst")
            for i, reason in to_reset.items():
                self._reset(i, reason)
            if self.alert_left > 0:
                self.alert_left -= 1

        if self.t % self.log_every == 0:
            self.weight_log.append({
                "t": self.t,
                "weights": {m.name: float(w) for m, w in zip(self.members, weights)},
                "scores": {m.name: float(self._score(m)) for m in self.members},
            })
        self.t += 1
