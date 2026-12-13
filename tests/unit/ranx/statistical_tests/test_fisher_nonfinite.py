import numpy as np
import pytest

from ranx.statistical_tests.fisher_randomization_test import fisher_randomization_test


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", [0, 1])
def test_rejects_nonfinite_scores(value, side):
    scores = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]
    scores[side][1] = value
    with pytest.raises(ValueError, match="finite scores"):
        fisher_randomization_test(*scores, n_permutations=10)


def test_identical_finite_scores():
    scores = np.array([1.0, 0.0])
    assert fisher_randomization_test(scores, scores, n_permutations=10) == (1.0, False)
