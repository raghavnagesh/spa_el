"""Model zoo: the proposed AES model + baseline online learners / ensembles (River)."""
from __future__ import annotations

from collections import OrderedDict

from .adaptive_ensemble import AdaptiveEnsembleSelector

DISPLAY = {
    "ht": "HoeffdingTree", "hat": "HoeffdingAdaptiveTree", "gnb": "GaussianNB",
    "oza_bag": "OnlineBagging", "adwin_bag": "ADWINBagging", "lev_bag": "LeveragingBagging",
    "arf": "AdaptiveRandomForest", "static_ens": "StaticEnsemble", "aes": "AES (proposed)",
}


def _pool(seed: int) -> dict:
    """Heterogeneous member pool shared by the static ensemble and AES."""
    from river import linear_model, multiclass, naive_bayes, optim, tree

    return {
        "HT-mc": lambda: tree.HoeffdingTreeClassifier(grace_period=100, delta=1e-5, leaf_prediction="mc"),
        "HT-nba": lambda: tree.HoeffdingTreeClassifier(grace_period=50, delta=1e-3, leaf_prediction="nba"),
        "HAT": lambda: tree.HoeffdingAdaptiveTreeClassifier(grace_period=100, delta=1e-5, seed=seed),
        "EFDT": lambda: tree.ExtremelyFastDecisionTreeClassifier(grace_period=100, min_samples_reevaluate=100),
        "GNB": lambda: naive_bayes.GaussianNB(),
        "LR": lambda: multiclass.OneVsRestClassifier(
            linear_model.LogisticRegression(optimizer=optim.SGD(0.05))),
    }


def build_models(cfg: dict) -> "OrderedDict[str, object]":
    from river import ensemble, naive_bayes, tree

    seed = cfg["seed"]
    n = cfg["models"]["n_members"]
    ht = lambda: tree.HoeffdingTreeClassifier(grace_period=100, delta=1e-5)  # noqa: E731

    try:                                   # River >= 0.19
        from river import forest
        ARF = forest.ARFClassifier
    except (ImportError, AttributeError):  # older River
        ARF = ensemble.AdaptiveRandomForestClassifier

    makers = {
        "ht": ht,
        "hat": lambda: tree.HoeffdingAdaptiveTreeClassifier(grace_period=100, delta=1e-5, seed=seed),
        "gnb": lambda: naive_bayes.GaussianNB(),
        "oza_bag": lambda: ensemble.BaggingClassifier(ht(), n_models=n, seed=seed),
        "adwin_bag": lambda: ensemble.ADWINBaggingClassifier(ht(), n_models=n, seed=seed),
        "lev_bag": lambda: ensemble.LeveragingBaggingClassifier(ht(), n_models=n, seed=seed),
        "arf": lambda: ARF(n_models=n, seed=seed),
        "static_ens": lambda: AdaptiveEnsembleSelector(_pool(seed), adaptive=False),
        "aes": lambda: AdaptiveEnsembleSelector(_pool(seed), adaptive=True, **cfg["aes"]),
    }
    models = OrderedDict()
    for key in cfg["models"]["run"]:
        if key not in makers:
            raise KeyError(f"Unknown model '{key}'. Options: {list(makers)}")
        models[DISPLAY[key]] = makers[key]()
    return models
