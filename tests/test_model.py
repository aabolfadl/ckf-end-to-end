import numpy as np
import pytest

from ckf_e2e import data, evaluate, model


@pytest.fixture(scope="module")
def splits():
    train, test = data.split(data.load())
    return data.xy(train), data.xy(test)


def test_hyperparameters_are_validated():
    with pytest.raises(ValueError, match="learning_rate"):
        model.Hyperparameters(learning_rate=0)
    with pytest.raises(ValueError, match="max_leaf_nodes"):
        model.Hyperparameters(max_leaf_nodes=1)


def test_defaults_are_scikit_learns():
    hp = model.Hyperparameters()
    est = model.build(hp)
    assert (est.learning_rate, est.max_leaf_nodes) == (0.1, 31)


def test_training_is_deterministic_and_useful(splits, tmp_path):
    (X, y), (Xt, yt) = splits
    a = model.fit(X, y, model.Hyperparameters())
    b = model.fit(X, y, model.Hyperparameters())
    pa, pb = evaluate.positive_scores(a, Xt), evaluate.positive_scores(b, Xt)
    np.testing.assert_array_equal(pa, pb)
    m = evaluate.metrics(yt, pa)
    assert 0.75 < m["roc_auc"] < 0.82  # the published range for this dataset
    model.save(a, tmp_path / "model.joblib")
    np.testing.assert_array_equal(
        evaluate.positive_scores(model.load(tmp_path / "model.joblib"), Xt), pa
    )
