"""
Utility functions for working memory experiments
Converted from TypeScript utils to Python/NumPy
"""

import numpy as np
from typing import List, TypeVar, Union

T = TypeVar('T')


def random_int(min_val: int, max_val: int) -> int:
    """Random integer between min and max, inclusive."""
    return np.random.randint(min_val, max_val + 1)


def euclidean(x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance between two points."""
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def shuffle_array(array: List[T]) -> List[T]:
    """Shuffle array randomly."""
    arr_copy = array.copy()
    np.random.shuffle(arr_copy)
    return arr_copy


def pick_random(arr: List[T]) -> T:
    """Pick random element from array."""
    return arr[np.random.randint(0, len(arr))]


def range_list(start: int = 0, end: int = None, step: int = 1) -> List[int]:
    """Range of numbers between start and end (exclusive of end)."""
    if end is None:
        end = start
        start = 0
    return list(range(start, end, step))


def linspace(start: float, end: float, nstep: int) -> np.ndarray:
    """Array with nstep equally spaced values between start and end, inclusive."""
    return np.linspace(start, end, nstep)


def mod(n: float, m: float) -> float:
    """Modulo operation that handles negatives correctly."""
    return ((n % m) + m) % m


def wrap_to_range(x: float, min_val: float, max_val: float) -> float:
    """Wrap value to range [min_val, max_val)."""
    return mod(x - min_val, max_val - min_val) + min_val


def sample(arr: List[T], n: int) -> List[T]:
    """Sample n items from array (with replacement if n > len(arr))."""
    if n <= len(arr):
        return shuffle_array(arr)[:n]
    else:
        result = []
        while len(result) < n:
            result.extend(shuffle_array(arr)[:min(n - len(result), len(arr))])
        return result


def fill(value: T, length: int) -> List[T]:
    """Create list of given length filled with value."""
    return [value] * length


def mean(arr: List[float]) -> float:
    """Calculate mean of array."""
    return np.mean(arr)


def repeat(arr: List[T], n: Union[int, List[int]]) -> List[T]:
    """Repeat each element of arr n times."""
    if isinstance(n, int):
        n = fill(n, len(arr))
    elif len(n) != len(arr):
        raise ValueError("Length of n must match length of arr")
    
    result = []
    for item, count in zip(arr, n):
        result.extend([item] * count)
    return result