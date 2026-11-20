import numpy as np
from numba import njit

def make_timestamps(fps: int, st_ts: float, fn_ts: float) -> np.ndarray:
    """
    Create array of timestamps. This array is discretized with fps,
    but not evenly.
    Timestamps are assumed sorted and unique.
    """
    timestamps = np.linspace(st_ts, fn_ts, int((fn_ts - st_ts) * fps))
    timestamps += np.random.randn(len(timestamps))
    timestamps = np.unique(np.sort(timestamps))
    return timestamps


def match_timestamps_brute_force(
    timestamps1: np.ndarray, timestamps2: np.ndarray
) -> np.ndarray:
    """Brute-force timestamp matching solution. Runs in O(n_1 * n_2)."""
    result = np.empty(timestamps1.shape[0], dtype=np.int64)
    for i in range(timestamps1.shape[0]):
        min_delta = float("inf")
        for j in range(timestamps2.shape[0]):
            if min_delta > abs(timestamps1[i] - timestamps2[j]):
                min_delta = abs(timestamps1[i] - timestamps2[j])
                result[i] = j
    return result


def match_timestamps_linear(
    timestamps1: np.ndarray, timestamps2: np.ndarray
) -> np.ndarray:
    """Timestamp matching solution that uses O(n_1 + n_2) time."""
    result = np.empty(timestamps1.shape[0], dtype=np.int64)
    cur_result_index = 0
    for i in range(timestamps1.shape[0]):
        while (cur_result_index < timestamps2.shape[0]
               and timestamps2[cur_result_index] <= timestamps1[i]):
            cur_result_index += 1
        if (cur_result_index >= len(timestamps2)
                or abs(timestamps2[cur_result_index] - timestamps1[i])
                > abs(timestamps2[cur_result_index - 1] - timestamps1[i])):
            cur_result_index -= 1
        result[i] = cur_result_index
    return result


def match_timestamps_searchsorted(
    timestamps1: np.ndarray, timestamps2: np.ndarray
) -> np.ndarray:
    """Slower in theory, but faster in practice due to vectorized numpy."""
    indices = np.searchsorted(timestamps2, timestamps1, side="right")
    n = timestamps2.shape[0]
    right = np.minimum(indices, n - 1)
    left = np.maximum(indices - 1, 0)
    d_left = np.abs(timestamps1 - timestamps2[left])
    d_right = np.abs(timestamps2[right] - timestamps1)
    return np.where(d_left < d_right, left, right)


@njit(parallel=False, cache=True)
def match_timestamps_linear_jit(
    timestamps1: np.ndarray, timestamps2: np.ndarray
) -> np.ndarray:
    """JIT version of the linear solution."""
    result = np.empty(timestamps1.shape[0], dtype=np.int64)
    cur_result_index = 0
    for i in range(timestamps1.shape[0]):
        while (cur_result_index < timestamps2.shape[0]
               and timestamps2[cur_result_index] <= timestamps1[i]):
            cur_result_index += 1
        if (cur_result_index >= len(timestamps2)
                or abs(timestamps2[cur_result_index] - timestamps1[i])
                > abs(timestamps2[cur_result_index - 1] - timestamps1[i])):
            cur_result_index -= 1
        result[i] = cur_result_index
    return result


@njit(parallel=False, cache=True)
def match_timestamps_searchsorted_jit(
    timestamps1: np.ndarray, timestamps2: np.ndarray
) -> np.ndarray:
    """JIT version of the searchsorted solution."""
    indices = np.searchsorted(timestamps2, timestamps1, side="right")
    n = timestamps2.shape[0]
    right = np.minimum(indices, n - 1)
    left = np.maximum(indices - 1, 0)
    d_left = np.abs(timestamps1 - timestamps2[left])
    d_right = np.abs(timestamps2[right] - timestamps1)
    return np.where(d_left < d_right, left, right)

