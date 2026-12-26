"""Supplemental regression tests for supported de facto sized metric iterables.
Append to the added evaluate_single_metric_test.py or run separately.
"""

import numpy as np
import pytest

from ranx import Qrels, Run, evaluate


class _SizedMetricIterable:
    def __init__(self, values):
        self.values = tuple(values)

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


@pytest.mark.parametrize(
    "factory",
    [tuple, set, frozenset, lambda xs: dict.fromkeys(xs).keys(), _SizedMetricIterable],
)
@pytest.mark.parametrize(
    "metric,expected",
    [("mrr", [1.0, 0.5]), ("recall@1", [0.5, 0.0]), ("recall@2", [1.0, 1.0])],
)
@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize(
    "mean,std", [(False, False), (False, True), (True, False), (True, True)]
)
def test_single_metric_sized_iterable(factory, metric, expected, save, mean, std):
    qrels = Qrels({"A": {"00": 2, "10": 1}, "B": {"20": 0, "30": 2}})
    run = Run({"A": {"10": 5.0, "00": 4.0}, "B": {"20": 7.0, "30": 6.0}})
    actual = evaluate(
        qrels,
        run,
        factory([metric]),
        return_mean=mean,
        return_std=std,
        save_results_in_run=save,
        threads=1,
    )
    if not mean:
        np.testing.assert_allclose(actual, expected)
    elif std:
        assert actual == {
            "mean": pytest.approx(np.mean(expected)),
            "std": pytest.approx(np.std(expected)),
        }
    else:
        assert actual == pytest.approx(np.mean(expected))
    if save:
        assert run.mean_scores == {metric: pytest.approx(np.mean(expected))}
        assert run.scores[metric] == {"A": expected[0], "B": expected[1]}
    else:
        assert not run.mean_scores


@pytest.mark.parametrize(
    "factory",
    [tuple, set, frozenset, lambda xs: dict.fromkeys(xs).keys(), _SizedMetricIterable],
)
def test_multiple_sized_iterable_preserves_keys(factory):
    qrels = {"A": {"00": 2, "10": 1}, "B": {"20": 0, "30": 2}}
    run = {"A": {"10": 5.0, "00": 4.0}, "B": {"20": 7.0, "30": 6.0}}
    expected = {"recall@1": [0.5, 0.0], "recall@2": [1.0, 1.0], "mrr": [1.0, 0.5]}
    results = evaluate(qrels, run, factory(expected), return_mean=False)
    assert results.keys() == expected.keys()
    for metric, scores in expected.items():
        np.testing.assert_allclose(results[metric], scores)
