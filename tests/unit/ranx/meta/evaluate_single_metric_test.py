"""Regression for a single parameterized metric without aggregation."""

import numpy as np
import pytest
from numba.typed import List

from ranx import Qrels, Run, evaluate


def make_inputs(kind):
    qrels = {"q1": {"d1": 2, "d2": 1}, "q2": {"d3": 2}}
    run = {"q1": {"d1": 2.0, "d9": 1.0}, "q2": {"d9": 2.0, "d3": 1.0}}
    if kind == "dict":
        return qrels, run
    if kind == "objects":
        return Qrels(qrels), Run(run)
    if kind == "arrays":
        return (
            np.array([[[1, 2], [2, 1]], [[3, 2], [4, 0]]]),
            np.array([[[1, 2.0], [9, 1.0]], [[9, 2.0], [3, 1.0]]]),
        )
    return (
        List([np.array([[1, 2], [2, 1]]), np.array([[3, 2]])]),
        List([np.array([[1, 2], [9, 1]]), np.array([[9, 2], [3, 1]])]),
    )


@pytest.mark.parametrize("kind", ["dict", "objects", "arrays", "typed"])
@pytest.mark.parametrize("metric", ["ndcg@2", "map@2-l2", "rbp.95", "mrr"])
@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("save", [False, True])
def test_single_per_query_matches_multi(kind, metric, as_list, save):
    qrels, run = make_inputs(kind)
    expected = evaluate(
        qrels, run, [metric, "hits"], return_mean=False, save_results_in_run=save
    )[metric]
    actual = evaluate(
        qrels,
        run,
        [metric] if as_list else metric,
        return_mean=False,
        return_std=True,
        save_results_in_run=save,
    )
    np.testing.assert_allclose(actual, expected)
    assert actual.shape == (2,)


def test_recall_at_two_independent_expected_scores():
    qrels, run = make_inputs("dict")
    result = evaluate(qrels, run, "recall@2", return_mean=False)
    np.testing.assert_allclose(result, [0.5, 1.0])
    assert evaluate(qrels, run, "recall@2") == pytest.approx(0.75)
    assert evaluate(qrels, run, "recall@2", return_std=True) == {
        "mean": pytest.approx(0.75),
        "std": pytest.approx(0.25),
    }


def test_run_score_side_effects_use_full_metric_key():
    qrels, run = make_inputs("objects")
    scores = evaluate(qrels, run, "recall@2", return_mean=False)
    np.testing.assert_allclose(scores, [0.5, 1.0])
    assert run.mean_scores == {"recall@2": pytest.approx(0.75)}
    assert run.scores["recall@2"] == {"q1": 0.5, "q2": 1.0}
    assert run.std_scores == {}


def test_randomized_ranking_oracle():
    rng = np.random.default_rng(20261226)
    qrels, run = {}, {}
    for i in range(180):
        key = f"q{i:03d}"
        rel = rng.integers(0, 4, size=16)
        selected = rng.choice(16, size=int(rng.integers(1, 16)), replace=False)
        qrels[key] = {f"d{j:02d}": int(r) for j, r in enumerate(rel)}
        run[key] = {
            f"d{j:02d}": float(len(selected) - rank) for rank, j in enumerate(selected)
        }
    for k in (1, 4, 25):
        for rel_lvl in (1, 2, 3):
            relevant = [
                {doc for doc, value in qrels[q].items() if value >= rel_lvl}
                for q in qrels
            ]
            retrieved = [set(list(run[q])[:k]) for q in qrels]
            hits = [len(r & p) for r, p in zip(relevant, retrieved)]
            recalls = [h / len(r) if r else 0 for h, r in zip(hits, relevant)]
            for name, expected in (
                ("hits", hits),
                ("precision", [h / k for h in hits]),
                ("recall", recalls),
            ):
                metric = f"{name}@{k}-l{rel_lvl}"
                result = evaluate(qrels, run, metric, return_mean=False, threads=1)
                np.testing.assert_allclose(result, expected)
