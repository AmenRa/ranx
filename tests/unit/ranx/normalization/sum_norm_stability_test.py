"""Regression and independent floating-point oracle for Sum Norm."""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from ranx import Run, normalize
from ranx.normalization import sum_norm


def expected_scores(scores):
    # Use exact representations of input float64 scores, not arithmetic
    # on their inexact decimal spellings. Preserve the 1e-9 floor.
    exact = [Fraction(score) for score in scores]
    shifted = [score - min(exact) for score in exact]
    denominator = max(sum(shifted), Fraction(1e-9))
    return [float(score / denominator) for score in shifted]


@pytest.mark.parametrize(
    "scores",
    [
        [1e16, 1e16 + 2, 1e16 + 4],
        [-1e16, -1e16 + 2, -1e16 + 4],
        [1e16, 1e16 + 2, 1e16 + 2, 1e16 + 4],
        [1e308, 1e308, 1e308],
        [-1e308, 0.0, 1e308],
        [0.0, 1e308, 1e308, 1e308],
        [0.0, 3e-10, 5e-10],
        [-1.0, -1.0, -1.0],
        [-1.0, 0.0, 2.0, 3.0],
        [0.0],
        [1.0, 2.0, 3.0],
        [-0.0, 0.0],
        [0.0, np.nextafter(0.0, 1.0)],
    ],
)
def test_sum_norm_stability(scores):
    docs = {f"d{i}": v for i, v in enumerate(scores)}
    run = Run({"q": docs}, name="stability")
    before = run.to_dict()
    normalized = normalize(run, norm="sum")
    assert normalized.name == "stability"
    assert run.to_dict() == before
    result = normalized.to_dict()["q"]
    assert set(result) == set(docs)
    values = [result[f"d{i}"] for i in range(len(scores))]
    np.testing.assert_allclose(values, expected_scores(scores), rtol=2e-14, atol=0)
    assert all(math.isfinite(value) for value in values)


def test_randomized_offset_and_range_stability():
    rng = random.Random(20261226)
    inputs = {}
    for i in range(360):
        # Wide and narrow finite ranges, arbitrary sign and list length.
        magnitude = math.ldexp(1.0, rng.randint(-980, 1000))
        offset = magnitude * rng.choice([-1, 1])
        if i % 3 == 0:
            step = float(np.spacing(abs(offset)))
            scores = [
                offset + step * rng.randint(-32, 32) for _ in range(rng.randint(2, 20))
            ]
        elif i % 3 == 1:
            scores = [magnitude * rng.uniform(-1, 1) for _ in range(rng.randint(2, 20))]
        else:
            scores = [offset] * rng.randint(1, 10)
        inputs[f"q{i:03d}"] = {f"d{j}": score for j, score in enumerate(scores)}
    result = sum_norm(Run(inputs)).to_dict()
    for qid, docs in inputs.items():
        observed = [result[qid][doc] for doc in docs]
        np.testing.assert_allclose(
            observed,
            expected_scores(list(docs.values())),
            rtol=5e-14,
            atol=np.nextafter(0.0, 1.0),
        )


def test_empty_query_preserved_with_a_nonempty_query():
    from ranx import Qrels

    run = Run({"q1": {"d1": 1.0, "d2": 2.0}})
    run.make_comparable(Qrels({"q1": {"d1": 1}, "q2": {"d1": 1}}))
    observed = sum_norm(run).to_dict()
    assert observed == {"q1": {"d1": 0.0, "d2": 1.0}, "q2": {}}


def test_many_scores_with_common_offset():
    offset = float(2**500)
    step = float(np.spacing(offset))
    scores = [offset + step * (i % 7) for i in range(2048)]
    run = Run()
    for i, score in enumerate(scores):
        run.add_score("query", f"d{i:04d}", score)
    result = sum_norm(run).to_dict()["query"]
    normalized = [result[f"d{i:04d}"] for i in range(len(scores))]
    np.testing.assert_allclose(normalized, expected_scores(scores), rtol=5e-14, atol=0)
    assert sum(normalized) == pytest.approx(1.0)


def test_fusion_with_sum_norm_preserves_relative_run_weights():
    from ranx import fuse

    run1 = Run({"q": {"d1": 1e16, "d2": 1e16 + 2, "d3": 1e16 + 4}})
    run2 = Run({"q": {"d1": 1.0, "d2": 3.0, "d3": 2.0}})
    result = fuse([run1, run2], norm="sum", method="sum").to_dict()["q"]
    # Run 1 contributes 1/3 and 2/3 at d2,d3. Run 2 contributes
    # 2/3 and 1/3. Both runs retain total mass 1 after normalization.
    assert result == {"d1": 0.0, "d2": pytest.approx(1.0), "d3": pytest.approx(1.0)}
