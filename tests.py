import numpy as np
import pytest

from methods import *

FAST_FUNCTIONS = [
    match_timestamps_linear,
    match_timestamps_searchsorted,
    match_timestamps_linear_jit,
    match_timestamps_searchsorted_jit,
]
ALL_FUNCTIONS = [match_timestamps_brute_force] + FAST_FUNCTIONS


def distances(t1, t2, matching):
    return np.abs(t2[matching] - t1)


def assert_optimal(func, t1, t2):
    expected = match_timestamps_brute_force(t1, t2)
    actual = func(t1, t2)
    assert actual.shape == t1.shape
    assert np.issubdtype(actual.dtype, np.integer)
    assert actual.min() >= 0 and actual.max() < t2.shape[0]
    np.testing.assert_array_equal(
        distances(t1, t2, actual), distances(t1, t2, expected)
    )


HANDMADE_CASES = [
    ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0, 1, 2]),           
    ([1.1, 2.9], [1.0, 2.0, 3.0], [0, 2]),                   
    ([0.0, 0.5], [1.0, 2.0, 3.0], [0, 0]),                    
    ([3.5, 10.0], [1.0, 2.0, 3.0], [2, 2]),                  
    ([1.4, 1.6], [1.0, 2.0], [0, 1]),                         
    ([5.0, 6.0, 7.0], [4.0], [0, 0, 0]),                      
    ([2.0], [1.0, 2.0, 3.0], [1]),                           
    ([1.0, 1.1, 1.2, 9.0], [1.0, 9.0], [0, 0, 0, 1]),        
    ([0.0, 4.9, 5.1, 10.0], [0.0, 5.0, 10.0], [0, 1, 1, 2]), 
]


@pytest.mark.parametrize("func", ALL_FUNCTIONS)
@pytest.mark.parametrize("t1, t2, expected", HANDMADE_CASES)
def test_handmade(func, t1, t2, expected):
    t1, t2 = np.array(t1), np.array(t2)
    np.testing.assert_array_equal(func(t1, t2), expected)


@pytest.mark.parametrize("func", ALL_FUNCTIONS)
def test_identical_arrays(func):
    t = np.linspace(0, 100, 1000)
    np.testing.assert_array_equal(func(t, t), np.arange(1000))


@pytest.mark.parametrize("func", ALL_FUNCTIONS)
def test_empty_t1(func):
    t1 = np.array([], dtype=np.float64)
    t2 = np.array([1.0, 2.0])
    assert func(t1, t2).shape == (0,)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
def test_ties_integer(func):
    t1 = np.array([2, 4, 6, 8], dtype=np.int64)
    t2 = np.array([1, 3, 5, 7, 9], dtype=np.int64)
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
def test_ties_float_exact(func):
    t1 = np.array([0.5, 1.5, 2.5])
    t2 = np.array([0.0, 1.0, 2.0, 3.0])
    assert_optimal(func, t1, t2)



@pytest.mark.parametrize("func", FAST_FUNCTIONS)
def test_monotonic(func):
    np.random.seed(1)
    t1 = make_timestamps(30, 0.0, 200.0)
    t2 = make_timestamps(24, 0.0, 200.0)
    assert np.all(np.diff(func(t1, t2)) >= 0)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
def test_does_not_mutate_inputs(func):
    np.random.seed(2)
    t1 = make_timestamps(30, 0.0, 50.0)
    t2 = make_timestamps(24, 0.0, 50.0)
    t1_copy, t2_copy = t1.copy(), t2.copy()
    func(t1, t2)
    np.testing.assert_array_equal(t1, t1_copy)
    np.testing.assert_array_equal(t2, t2_copy)



@pytest.mark.parametrize("func", FAST_FUNCTIONS)
@pytest.mark.parametrize("seed", range(200))
def test_stress_random_float(func, seed):
    rng = np.random.default_rng(seed)
    n1 = rng.integers(1, 60)
    n2 = rng.integers(1, 60)
    t1 = np.sort(rng.uniform(-10, 10, n1))
    t2 = np.unique(np.sort(rng.uniform(-10, 10, n2)))
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
@pytest.mark.parametrize("seed", range(200))
def test_stress_random_int_many_ties(func, seed):
    rng = np.random.default_rng(seed)
    n1 = rng.integers(1, 80)
    n2 = rng.integers(1, 40)
    t1 = np.sort(rng.integers(0, 30, n1)).astype(np.int64)
    t2 = np.unique(rng.integers(0, 30, n2)).astype(np.int64)
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
@pytest.mark.parametrize("seed", range(50))
def test_stress_different_ranges(func, seed):
    rng = np.random.default_rng(seed)
    t1 = np.sort(rng.uniform(0, 100, rng.integers(1, 100)))
    shift = rng.uniform(-150, 150)
    t2 = np.unique(np.sort(rng.uniform(0, 100, rng.integers(1, 100)) + shift))
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
@pytest.mark.parametrize("seed", range(30))
def test_stress_clustered(func, seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0, 1000, rng.integers(1, 6))
    t1 = np.sort(np.concatenate(
        [c + rng.normal(0, 0.5, rng.integers(1, 40)) for c in centers]
    ))
    t2 = np.unique(np.sort(rng.uniform(0, 1000, rng.integers(1, 50))))
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
@pytest.mark.parametrize("fps1, fps2", [(30, 24), (24, 30), (60, 1), (1, 60)])
def test_stress_make_timestamps(func, fps1, fps2):
    np.random.seed(fps1 * 100 + fps2)
    t1 = make_timestamps(fps1, 0.0, 100.0)
    t2 = make_timestamps(fps2, 0.0, 100.0)
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("func", FAST_FUNCTIONS)
def test_stress_large(func):
    np.random.seed(123)
    t1 = make_timestamps(30, 0.0, 200.0)
    t2 = make_timestamps(24, 0.0, 200.0)
    assert_optimal(func, t1, t2)


@pytest.mark.parametrize("seed", range(50))
def test_fast_versions_agree_exactly(seed):
    rng = np.random.default_rng(seed)
    t1 = np.sort(rng.integers(0, 50, rng.integers(1, 100))).astype(np.int64)
    t2 = np.unique(rng.integers(0, 50, rng.integers(1, 50))).astype(np.int64)
    reference = match_timestamps_linear(t1, t2)
    for func in FAST_FUNCTIONS:
        np.testing.assert_array_equal(func(t1, t2), reference)