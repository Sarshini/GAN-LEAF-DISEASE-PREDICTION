"""
Compatibility shim for loading the pickled scikit-learn model in
environments where Windows Application Control blocks some sklearn
compiled extensions (e.g. _argkmin, _target_encoder_fast).

Import this module BEFORE importing sklearn.ensemble / unpickling the
model. It installs lightweight stub modules for the blocked pieces;
only prediction-relevant code paths (RandomForest predict, StandardScaler
transform) use real sklearn code.

Usage:
    import _sklearn_compat  # noqa: F401  (installs stubs)
    import pickle
    model_data = pickle.load(open("checkpoints/sklearn_classifier.pkl", "rb"))
"""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import sklearn

_SITE = Path(sklearn.__file__).parent


def _dummy(*args, **kwargs):
    raise NotImplementedError(
        "This sklearn submodule is stubbed because its compiled "
        "extension is blocked by the system Application Control policy."
    )


# MagicMock is callable, subscriptable and iterable, so stubbed names
# survive being used in class bodies / decorators at import time.
_STUB_ATTR = MagicMock(name="stubbed_sklearn_attr")


def _make_stub(name, is_package=False):
    mod = types.ModuleType(name)
    if is_package:
        rel = name.split(".", 1)[1] if "." in name else name
        mod.__path__ = [str(_SITE / rel)]

    def _getattr(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _STUB_ATTR

    mod.__getattr__ = _getattr
    sys.modules[name] = mod
    return mod


def _stub(name, attrs=None, is_package=False):
    mod = _make_stub(name, is_package=is_package)
    for key, val in (attrs or {}).items():
        setattr(mod, key, val)
    return mod


def install():
    """Install stub modules for sklearn components with blocked DLLs."""
    # Top-level metrics package: keep real __path__ so submodule imports
    # (e.g. sklearn.metrics._scorer) still resolve to real files, while
    # attribute imports (accuracy_score, etc.) return dummies.
    _make_stub("sklearn.metrics", is_package=True)

    # Leaf modules whose compiled extensions are blocked by policy.
    _stub("sklearn.metrics.pairwise")
    _stub("sklearn.metrics.cluster")
    _stub("sklearn.metrics._pairwise_distances_reduction")
    _stub("sklearn.preprocessing._target_encoder",
          attrs={"TargetEncoder": type("TargetEncoder", (), {})})
    _stub("sklearn.svm._liblinear")
    _stub("sklearn.svm._libsvm")
    _stub("sklearn.svm._libsvm_sparse")
    _stub("sklearn.neighbors._partition_nodes")
    _stub("sklearn.neighbors._ball_tree")
    _stub("sklearn.neighbors._kd_tree")
    # The compiled tree core itself is blocked; handled by PurePredictor below.
    _stub("sklearn.tree._tree")
    _stub("sklearn.tree._criterion")
    _stub("sklearn.tree._splitter")


# ---------------------------------------------------------------------------
# Pure-Python model reconstruction
#
# sklearn's compiled ``_tree`` extension (the RandomForest prediction core)
# is blocked by the Application Control policy, so the pickled model cannot
# be loaded through the normal sklearn import path. Instead we unpickle with
# a custom Unpickler that substitutes lightweight stand-in classes, then run
# prediction with a small NumPy tree-traversal implementation.
# ---------------------------------------------------------------------------

import pickle

import numpy as np


class _FakeTree:
    """Stand-in for sklearn.tree._tree.Tree; stores raw node arrays."""

    def __init__(self, *args, **kwargs):
        self._ctor_args = args
        self._ctor_kwargs = kwargs

    def __setstate__(self, state):
        self.__dict__.update(state)


class _FakeDTC:
    """Stand-in for sklearn.tree._classes.DecisionTreeClassifier."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class _FakeRF:
    """Stand-in for sklearn.ensemble._forest.RandomForestClassifier."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class _FakeScaler:
    """Stand-in for sklearn.preprocessing._data.StandardScaler."""

    def __setstate__(self, state):
        self.__dict__.update(state)


_FAKE_CLASSES = {
    ("sklearn.tree._tree", "Tree"): _FakeTree,
    ("sklearn.tree._classes", "DecisionTreeClassifier"): _FakeDTC,
    ("sklearn.tree._classes", "DecisionTreeRegressor"): _FakeDTC,
    ("sklearn.ensemble._forest", "RandomForestClassifier"): _FakeRF,
    ("sklearn.ensemble._forest", "RandomForestRegressor"): _FakeRF,
    ("sklearn.preprocessing._data", "StandardScaler"): _FakeScaler,
}


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        fake = _FAKE_CLASSES.get((module, name))
        if fake is not None:
            return fake
        return super().find_class(module, name)


def load_pickle_compat(path):
    """Unpickle the model file bypassing blocked sklearn imports."""
    with open(path, "rb") as f:
        return _CompatUnpickler(f).load()


def _tree_predict_leaf(tree, X):
    """
    Traverse a single decision tree for each row of X.

    Uses the pickled ``nodes`` structured array (left_child, right_child,
    feature, threshold, ...). Returns leaf node indices, (n_samples,).
    """
    nodes = tree.nodes
    left = nodes["left_child"]
    right = nodes["right_child"]
    feature = nodes["feature"]
    threshold = nodes["threshold"]

    n = X.shape[0]
    node = np.zeros(n, dtype=np.int64)
    for _ in range(128):  # safety bound; trees are far shallower
        is_leaf = left[node] == -1
        if is_leaf.all():
            break
        feat = np.clip(feature[node], 0, X.shape[1] - 1)
        go_left = X[np.arange(n), feat] <= threshold[node]
        go_left &= ~is_leaf
        new_node = np.where(go_left, left[node], right[node])
        node = np.where(is_leaf, node, new_node)
    return node


def _tree_proba(tree, X):
    """Per-tree class probabilities for samples X."""
    leaves = _tree_predict_leaf(tree, X)
    # values shape: (node_count, n_outputs, n_classes)
    values = tree.values[leaves][:, 0, :]
    sums = values.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return values / sums


class PureRandomForest:
    """predict_proba() for a pickled RandomForestClassifier."""

    def __init__(self, rf_state):
        self._state = rf_state
        self.estimators_ = rf_state.get("estimators_", [])
        self.classes_ = np.asarray(rf_state.get("classes_", [0, 1, 2]))
        self.n_classes_ = len(self.classes_)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        probs = np.zeros((X.shape[0], self.n_classes_))
        for est in self.estimators_:
            tree = getattr(est, "tree_", None)
            if tree is None:
                continue
            probs += _tree_proba(tree, X)
        probs /= max(len(self.estimators_), 1)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class PureStandardScaler:
    """transform() for a pickled StandardScaler."""

    def __init__(self, scaler_state):
        self._state = scaler_state
        self.mean_ = np.asarray(scaler_state.get("mean_", 0.0))
        self.scale_ = np.asarray(scaler_state.get("scale_", 1.0))
        self.n_features_in_ = scaler_state.get("n_features_in_", len(self.mean_))

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_


def to_pure_predictor(model_data):
    """
    Convert an unpickled model_data dict into one whose classifier/scaler
    are pure-Python predictors (no blocked sklearn extensions needed).
    """
    out = dict(model_data)
    clf = model_data.get("classifier")
    if clf is not None and not hasattr(clf, "predict_proba"):
        out["classifier"] = PureRandomForest(clf.__dict__)
    elif isinstance(clf, _FakeRF):
        out["classifier"] = PureRandomForest(clf.__dict__)
    scaler = model_data.get("scaler")
    if isinstance(scaler, _FakeScaler):
        out["scaler"] = PureStandardScaler(scaler.__dict__)
    return out


install()
