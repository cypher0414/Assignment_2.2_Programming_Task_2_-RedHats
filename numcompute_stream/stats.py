"""
stats.py
========
Descriptive statistics built using NumPy: count, mean, var, std, min, max,
quantile, median, mode, histogram, a describe() summary, and RunningStats
for streaming (Welford) statistics.

Conventions
-----------
- Inputs are at least 1-D. `axis=None` reduces over all values; for 2-D data
  `axis=0` gives one result per column and `axis=1` one result per row.
  Higher-dimensional input works the same way, reducing along `axis`.
  mode and histogram take 1-D data, describe takes 1-D or 2-D data.
- min and max are not in __all__, so "from stats import *" does not hide
  Python's built-in min and max. Call them as stats.min and stats.max.
- NaN is treated as missing and ignored. Infinity is rejected with ValueError.
- A statistic with no valid values (or too few for `ddof`) is NaN.
- Time/space complexity is given in terms of N, the total number of elements
  of the input.

"""

from collections import deque

import numpy as np

from .utils import INTERPOLATIONS as _INTERPOLATIONS
from .utils import MISSING_TOKENS as _MISSING_TOKENS
from .utils import as_float_array, check_axis

__all__ = [
    "count", "mean", "var", "std", "quantile", "median",
    "mode", "histogram", "describe", "describe_categorical",
    "format_summary", "format_histogram", "RunningStats",
]

def _as_float_array(data, name="data"):
    """
    Convert the input to a float array and check it is at least 1-D without infinity.

    Parameters
    ----------
    data : array_like
        Numeric input. NaN is allowed and means "missing".
    name : str, default "data"
        Name used in error messages.

    Returns
    -------
    np.ndarray of float64, at least 1-D
        The data as a float array (no copy if already float64).

    Raises
    ------
    ValueError
        If the data is complex or cannot be converted to float, is 0-D, or
        contains infinity.

    Notes
    -----
    Time: O(N). Space: O(1) if already float, otherwise O(N).
    """
    arr = as_float_array(data, name, allow_inf=False).astype(float, copy=False)
    if arr.ndim == 0:
        raise ValueError(f"{name} must be at least 1-D, got a scalar")
    return arr

def _check_axis(arr, axis):
    """
    Validate `axis` (None or an int in range) and return it as a non-negative int or None.

    Parameters
    ----------
    arr : np.ndarray
        Array the axis refers to.
    axis : None or int
        Axis to validate; negative values count from the last axis.

    Returns
    -------
    int or None
        None if `axis` is None, otherwise the axis in the range [0, arr.ndim).

    Raises
    ------
    TypeError
        If `axis` is neither None nor an integer (booleans are rejected).
    ValueError
        If `axis` is out of range for `arr`.

    Notes
    -----
    Time: O(1). Space: O(1).
    """
    return check_axis(axis, arr.ndim, allow_none=True)


def _check_ddof(ddof):
    """
    Validate the delta degrees of freedom.

    Parameters
    ----------
    ddof : int
        Value subtracted from the number of observations in the variance
        divisor.

    Returns
    -------
    int
        `ddof` as a Python int.

    Raises
    ------
    TypeError
        If `ddof` is not an integer (booleans are rejected).
    ValueError
        If `ddof` is negative.

    Notes
    -----
    Time: O(1). Space: O(1).
    """
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)):
        raise TypeError(f"ddof must be an integer, got {type(ddof).__name__}")
    if ddof < 0:
        raise ValueError(f"ddof must be >= 0, got {ddof}")
    return int(ddof)


def _finish(x):
    """
    Turn a 0-d result into a NumPy scalar and leave larger arrays unchanged.

    Parameters
    ----------
    x : array_like
        Result of a reduction.

    Returns
    -------
    scalar or np.ndarray
        ``np.asarray(x)[()]``: a scalar for 0-d input, otherwise the array.

    Notes
    -----
    Time: O(1). Space: O(1).
    """
    return np.asarray(x)[()]


def _divide(num, den):
    """
    Element-wise division that gives NaN wherever the denominator is not positive.

    Parameters
    ----------
    num : array_like
        Numerator.
    den : array_like
        Denominator, broadcastable with `num`.

    Returns
    -------
    np.ndarray of float
        ``num / den`` where ``den > 0``, NaN elsewhere, with the broadcast
        shape of `num` and `den`.

    Notes
    -----
    Time: O(N). Space: O(N).
    """
    num = np.asarray(num, dtype=float)
    den = np.asarray(den)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _mean(arr, axis, keepdims=False):
    """
    Mean of the non-NaN values along `axis`.

    Parameters
    ----------
    arr : np.ndarray of float, at least 1-D
        Validated input.
    axis : int or None
        Validated axis.
    keepdims : bool, default False
        Keep the reduced axis with length 1 so the result broadcasts against
        `arr`.

    Returns
    -------
    np.ndarray of float
        The mean, NaN where a slice has no valid values. Shape is that of
        `arr` with `axis` removed (or kept with length 1).

    Notes
    -----
    The values are divided by a power of two near the largest |value| before
    summing, so the sum cannot overflow (mean([1e308, 1e308]) is 1e308, not
    inf). Dividing by a power of two is exact, so the result is unchanged.

    Time: O(N). Space: O(N).
    """
    valid = ~np.isnan(arr)
    n = valid.sum(axis=axis, keepdims=keepdims)
    biggest = np.where(valid, np.abs(arr), 0.0).max(axis=axis, keepdims=True, initial=0.0)
    # Dividing by 2**(exponent - 1) keeps every scaled value below 2, so the
    # sum stays finite.
    scale = np.ldexp(1.0, np.frexp(biggest)[1] - 1)
    total = np.where(valid, arr / scale, 0.0).sum(axis=axis, keepdims=keepdims)
    if not keepdims:
        scale = scale.reshape(()) if axis is None else np.squeeze(scale, axis=axis)
    return _divide(total, n) * scale

def count(data, axis=None):
    """
    Number of non-NaN values (integer result).

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to count along; None counts all values.

    Returns
    -------
    int or np.ndarray of int
        A scalar when `axis` is None or `data` is 1-D; otherwise shape (d,)
        for axis=0 or (n,) for axis=1.

    Raises
    ------
    TypeError
        If `axis` is not None or an integer.
    ValueError
        If `data` is not numeric, 0-D, or contains infinity, or if
        `axis` is out of range.

    Notes
    -----
    Time: O(N). Space: O(N).
    """
    arr = _as_float_array(data)
    ax = _check_axis(arr, axis)
    return _finish((~np.isnan(arr)).sum(axis=ax))


def mean(data, axis=None):
    """
    Mean of the non-NaN values.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to reduce; None uses all values.

    Returns
    -------
    float or np.ndarray of float
        Scalar when `axis` is None or `data` is 1-D, otherwise shape (d,) for
        axis=0 or (n,) for axis=1. NaN where there are no valid values.

    Raises
    ------
    TypeError
        If `axis` is not None or an integer.
    ValueError
        If `data` is not numeric, 0-D, or contains infinity, or if
        `axis` is out of range.

    Notes
    -----
    Time: O(N). Space: O(N).
    """
    arr = _as_float_array(data)
    ax = _check_axis(arr, axis)
    return _finish(_mean(arr, ax))


def var(data, axis=None, ddof=0):
    """
    Variance of the non-NaN values (two-pass formula, divides by n - ddof).

    NaN when n - ddof <= 0. The default ddof=0 matches StandardScaler.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to reduce; None uses all values.
    ddof : int, default 0
        Delta degrees of freedom: the divisor is n - ddof, where n is the
        number of non-NaN values.

    Returns
    -------
    float or np.ndarray of float
        Scalar when `axis` is None or `data` is 1-D, otherwise shape (d,) for
        axis=0 or (n,) for axis=1.

    Raises
    ------
    TypeError
        If `axis` or `ddof` is not an integer (axis may also be None).
    ValueError
        If `data` is not numeric, 0-D, or contains infinity;
        `axis` is out of range; or `ddof` is negative.

    Notes
    -----
    The two-pass formula (subtract the mean first, then average the squares)
    avoids the cancellation error of ``E[x^2] - E[x]^2``.

    Time: O(N). Space: O(N).
    """
    arr = _as_float_array(data)
    ax = _check_axis(arr, axis)
    ddof = _check_ddof(ddof)
    valid = ~np.isnan(arr)
    n = valid.sum(axis=ax)
    centre = _mean(arr, ax, keepdims=True)
    squares = np.where(valid, (arr - centre) ** 2, 0.0).sum(axis=ax)
    return _finish(_divide(squares, n - ddof))


def std(data, axis=None, ddof=0):
    """
    Standard deviation of the non-NaN values (square root of var).

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to reduce; None uses all values.
    ddof : int, default 0
        Delta degrees of freedom, as in `var`.

    Returns
    -------
    float or np.ndarray of float
        Same shape rules as `var`; NaN where the variance is NaN.

    Raises
    ------
    TypeError
        If `axis` or `ddof` is not an integer (axis may also be None).
    ValueError
        If `data` is not numeric, 0-D, or contains infinity;
        `axis` is out of range; or `ddof` is negative.

    Notes
    -----
    Time: O(N). Space: O(N).
    """
    return _finish(np.sqrt(var(data, axis=axis, ddof=ddof)))


def min(data, axis=None):
    """
    Smallest non-NaN value.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to reduce; None uses all values.

    Returns
    -------
    float or np.ndarray of float
        Scalar when `axis` is None or `data` is 1-D, otherwise shape (d,) for
        axis=0 or (n,) for axis=1. NaN where there are no valid values
        (including empty input).

    Raises
    ------
    TypeError
        If `axis` is not None or an integer.
    ValueError
        If `data` is not numeric, 0-D, or contains infinity, or if
        `axis` is out of range.

    Notes
    -----
    Time: O(N). Space: O(N).
    """
    arr = _as_float_array(data)
    ax = _check_axis(arr, axis)
    valid = ~np.isnan(arr)
    result = np.where(valid, arr, np.inf).min(axis=ax, initial=np.inf)
    return _finish(np.where(valid.any(axis=ax), result, np.nan))


def max(data, axis=None):
    """
    Largest non-NaN value.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to reduce; None uses all values.

    Returns
    -------
    float or np.ndarray of float
        Scalar when `axis` is None or `data` is 1-D, otherwise shape (d,) for
        axis=0 or (n,) for axis=1. NaN where there are no valid values
        (including empty input).

    Raises
    ------
    TypeError
        If `axis` is not None or an integer.
    ValueError
        If `data` is not numeric, 0-D, or contains infinity, or if
        `axis` is out of range.

    Notes
    -----
    Time: O(N). Space: O(N).
    """
    arr = _as_float_array(data)
    ax = _check_axis(arr, axis)
    valid = ~np.isnan(arr)
    result = np.where(valid, arr, -np.inf).max(axis=ax, initial=-np.inf)
    return _finish(np.where(valid.any(axis=ax), result, np.nan))


def _check_q(q):
    """
    Validate the quantile level(s).

    Parameters
    ----------
    q : float or sequence of float
        Quantile level(s), each in [0, 1].

    Returns
    -------
    qs : np.ndarray of float, shape (k,)
        The levels as a 1-D array (k = 1 for a scalar).
    is_scalar : bool
        True if `q` was a scalar.

    Raises
    ------
    ValueError
        If `q` is not numeric, has more than one dimension, is empty,
        contains NaN, or lies outside [0, 1].

    Notes
    -----
    Time: O(k). Space: O(k).
    """
    try:
        qs = np.asarray(q, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"q must be numeric ({exc})") from exc
    if qs.ndim > 1:
        raise ValueError(f"q must be a scalar or a 1-D sequence, got shape {qs.shape}")
    if qs.size == 0 or np.isnan(qs).any() or (qs < 0).any() or (qs > 1).any():
        raise ValueError("q must be non-empty and lie in [0, 1]")
    return np.atleast_1d(qs), qs.ndim == 0


def _take_last(sorted_arr, idx):
    """
    Pick one element along the last axis of `sorted_arr` for every slice.

    Parameters
    ----------
    sorted_arr : np.ndarray, shape (..., L)
        Array to index.
    idx : array_like of int, shape (...)
        Index along the last axis for each leading position.

    Returns
    -------
    np.ndarray, shape (...)
        ``sorted_arr[..., idx]`` taken slice by slice.

    Notes
    -----
    Time: O(S) for S slices. Space: O(S).
    """
    return np.take_along_axis(sorted_arr, np.asarray(idx)[..., None], axis=-1)[..., 0]


def _quantile_sorted(sorted_arr, n, q, interpolation):
    """
    Quantile q of each slice of an already sorted array.

    Parameters
    ----------
    sorted_arr : np.ndarray, shape (..., L)
        Values sorted along the last axis, with NaN at the end (as np.sort
        does), so the first n[...] entries of each slice are valid.
    n : np.ndarray of int, shape (...)
        Number of non-NaN values in each slice.
    q : float
        Quantile level in [0, 1].
    interpolation : {'linear', 'lower', 'higher', 'midpoint'}
        How to resolve a quantile that falls between two data points.

    Returns
    -------
    np.ndarray of float, shape (...)
        The quantile of each slice; NaN where n == 0.

    Notes
    -----
    Time: O(S) for S slices. Space: O(S).
    """
    pos = np.where(n > 0, q * (n - 1), 0.0)
    # Snap positions that are integers up to rounding error, so q*(n-1) such
    # as 2.9999999999 selects the intended element.
    rounded = np.round(pos)
    pos = np.where(np.isclose(pos, rounded, rtol=0.0, atol=1e-9), rounded, pos)
    low = np.floor(pos).astype(np.intp)
    high = np.ceil(pos).astype(np.intp)
    low_val = _take_last(sorted_arr, low)
    high_val = _take_last(sorted_arr, high)
    if interpolation == "lower":
        result = low_val
    elif interpolation == "higher":
        result = high_val
    elif interpolation == "midpoint":
        result = (low_val + high_val) / 2.0
    else:
        result = low_val + (high_val - low_val) * (pos - low)
    return np.where(n > 0, result, np.nan)


def quantile(data, q, axis=None, interpolation="linear"):
    """
    Quantile(s) q in [0, 1] of the non-NaN values.

    interpolation is 'linear', 'lower', 'higher' or 'midpoint'. A scalar q
    gives the same shape as the other statistics; a sequence of k values
    puts a leading axis of length k in front of that shape.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    q : float or sequence of float
        Quantile level(s), each in [0, 1].
    axis : None or int, default None
        Axis to reduce; None uses all values.
    interpolation : {'linear', 'lower', 'higher', 'midpoint'}, default 'linear'
        How to resolve a quantile that falls between two data points.

    Returns
    -------
    float or np.ndarray of float
        For scalar q: a scalar when `axis` is None or `data` is 1-D,
        otherwise shape (d,) for axis=0 or (n,) for axis=1. For a sequence
        of k levels: the same shape with a leading axis of length k, e.g.
        (k,) or (k, d). NaN where there are no valid values.

    Raises
    ------
    TypeError
        If `axis` is not None or an integer.
    ValueError
        If `data` is not numeric, 0-D, or contains infinity;
        `axis` is out of range; `interpolation` is unknown; or `q` is not
        numeric, empty, more than 1-D, or outside [0, 1].

    Notes
    -----
    Time: O(N log L) for L the length of the reduced axis (dominated by the
    sort), plus O(k S) for k levels and S slices. Space: O(N).
    """
    arr = _as_float_array(data)
    ax = _check_axis(arr, axis)
    if interpolation not in _INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {_INTERPOLATIONS}, got {interpolation!r}")
    qs, scalar_q = _check_q(q)

    a = arr.reshape(-1) if ax is None else np.moveaxis(arr, ax, -1)
    n = (~np.isnan(a)).sum(axis=-1)

    if a.shape[-1] == 0:
        results = [np.full(np.shape(n), np.nan) for _ in qs]
    else:
        sorted_arr = np.sort(a, axis=-1)
        results = [_quantile_sorted(sorted_arr, n, qi, interpolation) for qi in qs]

    out = results[0] if scalar_q else np.stack(results, axis=0)
    return _finish(out)


def median(data, axis=None):
    """
    Median of the non-NaN values (the 0.5 quantile).

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data.
    axis : None or int, default None
        Axis to reduce; None uses all values.

    Returns
    -------
    float or np.ndarray of float
        Same shape rules as `quantile` with a scalar q; NaN where there are
        no valid values.

    Raises
    ------
    TypeError
        If `axis` is not None or an integer.
    ValueError
        If `data` is not numeric, 0-D, or contains infinity, or if
        `axis` is out of range.

    Notes
    -----
    Time: O(N log L) for L the length of the reduced axis. Space: O(N).
    """
    return quantile(data, 0.5, axis=axis)


def mode(data):
    """
    Most frequent value of a 1-D array of numbers or strings, with its count.

    Returns (value, frequency); ties go to the smallest value. NaNs are ignored.
    Raises ValueError if there is no value.

    Parameters
    ----------
    data : array_like, shape (n,)
        Numbers or strings.

    Returns
    -------
    value : scalar
        The most frequent value, as a NumPy scalar of the dtype of `data`.
    frequency : int
        How many times `value` occurs.

    Raises
    ------
    ValueError
        If `data` is not 1-D, or has no non-NaN value (including empty
        input).

    Notes
    -----
    Time: O(n log n) (np.unique sorts). Space: O(n).
    """
    arr = np.asarray(data)
    if arr.ndim != 1:
        raise ValueError(f"data must be 1-D, got shape {arr.shape}")
    if arr.dtype.kind == "f":
        arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("mode needs at least one non-missing value")
    values, counts = np.unique(arr, return_counts=True)
    i = int(np.argmax(counts))
    return values[i], int(counts[i])


def histogram(data, bins=10, range=None, density=False):
    """
    Histogram of a 1-D array: returns (counts, bin_edges).

    bins is a positive integer (equal-width bins over `range`, default the
    data minimum to maximum) or a 1-D increasing array of edges. Bins are
    half-open [a, b) except the last, which also includes its right edge.
    NaNs and values outside the edges are not counted. With density=True the
    result integrates to 1 over the bins.

    Parameters
    ----------
    data : array_like, shape (n,)
        Numeric data.
    bins : int or array_like of float, default 10
        Number of equal-width bins (>= 1), or a 1-D strictly increasing array
        of B + 1 finite bin edges.
    range : (float, float), optional
        (low, high) with low < high, both finite; only allowed when `bins` is
        an integer. Named `range` to match np.histogram; the built-in range is
        not used inside this function, so nothing breaks. Defaults to the
        minimum and maximum of the non-NaN data
        ((0, 1) for empty data). If low equals high the interval is widened
        by 0.5 on each side.
    density : bool, default False
        If True, return counts divided by (total count * bin width), so the
        histogram integrates to 1 (all zeros if no value falls in the bins).

    Returns
    -------
    counts : np.ndarray, shape (B,)
        Integer counts, or floats if `density` is True.
    bin_edges : np.ndarray of float, shape (B + 1,)
        The bin edges.

    Raises
    ------
    TypeError
        If `density` is not a bool.
    ValueError
        If `data` is not numeric, not 1-D, or contains infinity; `bins` is an
        integer below 1 or an invalid edge array; `range` is invalid or is
        combined with explicit edges.

    Notes
    -----
    Time: O(n log B) for the bin lookup plus O(n + B) for the counting.
    Space: O(n + B).
    """
    arr = _as_float_array(data)
    if arr.ndim != 1:
        raise ValueError(f"data must be 1-D, got shape {arr.shape}")
    if not isinstance(density, (bool, np.bool_)):
        raise TypeError(f"density must be a bool, got {type(density).__name__}")
    x = arr[~np.isnan(arr)]

    if isinstance(bins, (int, np.integer)) and not isinstance(bins, (bool, np.bool_)):
        if bins < 1:
            raise ValueError(f"bins must be >= 1, got {bins}")
        if range is None:
            low, high = (float(x.min()), float(x.max())) if x.size else (0.0, 1.0)
        else:
            try:
                low, high = (float(v) for v in range)
            except (TypeError, ValueError) as exc:
                raise ValueError("range must be a (low, high) pair of numbers") from exc
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError(f"range must satisfy low < high with finite values, got {range!r}")
        if low == high:
            low, high = low - 0.5, high + 0.5
        edges = np.linspace(low, high, int(bins) + 1)
    else:
        if range is not None:
            raise ValueError("range cannot be combined with explicit bin edges")
        try:
            edges = np.asarray(bins, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("bins must be a positive integer or a 1-D array of edges") from exc
        if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("bins must be a positive integer or a 1-D increasing array of edges")

    n_bins = edges.size - 1
    inside = x[(x >= edges[0]) & (x <= edges[-1])]
    # side="right" makes bins half-open [a, b); min() moves a value equal to
    # the last edge back into the last bin, which includes its right edge.
    index = np.minimum(np.searchsorted(edges, inside, side="right") - 1, n_bins - 1)
    counts = np.bincount(index, minlength=n_bins)

    if density:
        total = counts.sum()
        widths = np.diff(edges)
        counts = counts / (total * widths) if total > 0 else np.zeros(n_bins)
    return counts, edges


def describe(data, names=None):
    """
    Per-column summary of numeric data (like pandas describe).

    Returns a dict with 'columns' (names) and one array per statistic, each of
    shape (n_columns,): count, missing, mean, std, min, 25%, 50%, 75%, max.
    A 1-D input is treated as a single column. Pass the dict to
    format_summary to print it as a table.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numeric data; NaN means missing.
    names : sequence of str, optional
        Column names, one per column. Defaults to 'col0', 'col1', ...

    Returns
    -------
    dict
        'columns' is a list of d column names. The other keys ('count',
        'missing', 'mean', 'std', 'min', '25%', '50%', '75%', 'max') each map
        to an array of shape (d,). 'count' and 'missing' are integer arrays;
        the others are floats, NaN for a column with no valid values. 'std'
        uses ddof=0.

    Raises
    ------
    ValueError
        If `data` is not numeric, not 1-D or 2-D, or contains infinity, or
        if the number of `names` differs from the number of columns.

    Notes
    -----
    Time: O(N log n) for n rows (the quartiles need a sort). Space: O(N).
    """
    arr = _as_float_array(data)
    if arr.ndim > 2:
        raise ValueError(f"data must be 1-D or 2-D, got shape {arr.shape}")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_cols = arr.shape[1]
    if names is None:
        names = [f"col{j}" for j in range(n_cols)]
    else:
        names = [str(nm) for nm in names]
        if len(names) != n_cols:
            raise ValueError(f"names must have {n_cols} entries, got {len(names)}")

    n_valid = count(arr, axis=0)
    quartiles = quantile(arr, [0.25, 0.5, 0.75], axis=0)
    return {
        "columns": names,
        "count": n_valid,
        "missing": arr.shape[0] - n_valid,
        "mean": mean(arr, axis=0),
        "std": std(arr, axis=0),
        "min": min(arr, axis=0),
        "25%": quartiles[0],
        "50%": quartiles[1],
        "75%": quartiles[2],
        "max": max(arr, axis=0),
    }


def describe_categorical(data):
    """
    Summary of one text column: count, missing, unique, top (mode) and freq.

    Empty strings and the tokens nan / na / none / null count as missing.

    Parameters
    ----------
    data : array_like, shape (n,)
        Values of one column; they are converted to strings, stripped of
        surrounding whitespace, and compared case-insensitively against the
        missing-value tokens.

    Returns
    -------
    dict
        'count' (number of present values), 'missing', 'unique' (number of
        distinct present values), 'top' (most frequent present value as a str,
        ties to the smallest, None if there is none) and 'freq' (its count).

    Raises
    ------
    ValueError
        If `data` is not 1-D.

    Notes
    -----
    Time: O(n log n) (sorting inside np.unique) for strings of bounded
    length. Space: O(n).
    """
    arr = np.asarray(data)
    if arr.ndim != 1:
        raise ValueError(f"data must be 1-D, got shape {arr.shape}")
    text = np.char.strip(arr.astype(str))
    missing = np.isin(np.char.lower(text), _MISSING_TOKENS)
    present = text[~missing]
    if present.size == 0:
        return {"count": 0, "missing": int(arr.shape[0]), "unique": 0, "top": None, "freq": 0}
    top, freq = mode(present)
    return {
        "count": int(present.size),
        "missing": int(missing.sum()),
        "unique": int(np.unique(present).size),
        "top": str(top),
        "freq": int(freq),
    }


def _format_value(v, precision):
    """
    Format one table cell.

    Parameters
    ----------
    v : int or float
        Value to format.
    precision : int
        Number of decimals for floats.

    Returns
    -------
    str
        The integer as text, "nan" for NaN, otherwise a fixed-point float.

    Notes
    -----
    Time: O(1). Space: O(1).
    """
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if np.isnan(v):
        return "nan"
    return f"{v:.{precision}f}"


def format_summary(summary, precision=3):
    """
    Format the dict returned by describe() as an aligned text table.

    Parameters
    ----------
    summary : dict
        Output of `describe`: a 'columns' list plus one array of shape (d,)
        per statistic.
    precision : int, default 3
        Number of decimals for floating-point cells.

    Returns
    -------
    str
        Multi-line table with a header row ("stat" followed by the column
        names) and one row per statistic. The statistic names are
        left-aligned and the values right-aligned.

    Raises
    ------
    KeyError
        If `summary` has no 'columns' key (it is not a `describe` result).

    Notes
    -----
    Time: O(S d) for S statistics and d columns. Space: O(S d).
    """
    header = ["stat"] + list(summary["columns"])
    rows = [
        [key] + [_format_value(v, precision) for v in summary[key]]
        for key in summary if key != "columns"
    ]
    table = [header] + rows
    widths = [int(np.max([len(r[i]) for r in table])) for i in range(len(header))]
    lines = []
    for r in table:
        cells = [r[0].ljust(widths[0])] + [r[i].rjust(widths[i]) for i in range(1, len(r))]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def format_histogram(counts, edges, width=40):
    """
    Format histogram() output as text bars, one line per bin.

    Parameters
    ----------
    counts : array_like, shape (B,)
        Bin counts (integers) or densities (floats) from `histogram`.
    edges : array_like, shape (B + 1,)
        Bin edges from `histogram`.
    width : int, default 40
        Length in characters of the longest bar (>= 1).

    Returns
    -------
    str
        One line per bin of the form ``[low, high) | ### value``; the last
        bin is closed with ``]``. Bar lengths are proportional to the counts.

    Raises
    ------
    ValueError
        If `counts` or `edges` is not 1-D, `edges` does not have exactly one
        more entry than `counts`, or `width` is not a positive integer.

    Notes
    -----
    Time: O(B + B * width). Space: O(B * width).
    """
    counts = np.asarray(counts)
    edges = np.asarray(edges, dtype=float)
    if counts.ndim != 1 or edges.ndim != 1 or edges.size != counts.size + 1:
        raise ValueError("edges must have exactly one more entry than counts")
    if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    peak = float(np.max(counts)) if counts.size else 0.0
    last = counts.size - 1
    lines = []
    for i, c in enumerate(counts):
        close = "]" if i == last else ")"
        bar = "#" * (int(round(width * c / peak)) if peak > 0 else 0)
        label = f"[{edges[i]:8.3f}, {edges[i + 1]:8.3f}{close}"
        value = str(int(c)) if np.issubdtype(counts.dtype, np.integer) else f"{c:.4f}"
        lines.append(f"{label} | {bar} {value}")
    return "\n".join(lines)

class RunningStats:
    """
    Streaming count, mean, variance, min and max, updated one chunk at a time.

    Each chunk is summarised (count, mean and M2, the sum of squared
    deviations from the mean) and merged into the running totals with
    Welford's update in the parallel form of Chan et al. Old chunks are never
    needed again, so data larger than memory can be summarised.

    Attributes
    ----------
    n_ : np.ndarray of float, shape () or (d,)
        Non-NaN values seen so far (per column for 2-D chunks).
    mean_ : np.ndarray of float, shape () or (d,)
        Running mean.
    M2_ : np.ndarray of float, shape () or (d,)
        Running sum of squared deviations from the mean.
    min_, max_ : np.ndarray of float, shape () or (d,)
        Running minimum and maximum (+inf / -inf until a value is seen).

    Notes
    -----
    Chunks are 1-D (one stream of numbers) or 2-D (n, d) with one result per
    column. Every chunk must have the same number of columns. NaN is ignored,
    and infinity is rejected, as in the rest of this module. Merging the
    chunk means instead of summing x and x**2 avoids the cancellation error
    of E[x^2] - E[x]^2, so the results match var() on all of the data.
    """

    def __init__(self):
        """
        Create an empty accumulator.

        Notes
        -----
        Time: O(1). Space: O(1).
        """
        self.reset()

    def reset(self):
        """
        Forget everything seen so far.

        Returns
        -------
        RunningStats
            The same object (`self`).

        Notes
        -----
        Time: O(1). Space: O(1).
        """
        self.n_ = self.mean_ = self.M2_ = self.min_ = self.max_ = None
        self._shape = None
        return self

    def partial_fit(self, data):
        """
        Merge one chunk into the running statistics.

        Parameters
        ----------
        data : array_like, shape (n,) or (n, d)
            Chunk of numbers; NaN is ignored. May have n = 0.

        Returns
        -------
        RunningStats
            The same object (`self`).

        Raises
        ------
        ValueError
            If `data` is not numeric, contains infinity, is not 1-D or 2-D,
            or has a different number of columns than the first chunk.

        Notes
        -----
        `update` is an alias.

        Time: O(n d). Space: O(n d) temporary, O(d) stored.
        """
        arr = _as_float_array(data)
        if arr.ndim > 2:
            raise ValueError(f"data must be 1-D or 2-D, got shape {arr.shape}")
        if self._shape is None:
            self._shape = arr.shape[1:]
            self.n_ = np.zeros(self._shape)
            self.mean_ = np.zeros(self._shape)
            self.M2_ = np.zeros(self._shape)
            self.min_ = np.full(self._shape, np.inf)
            self.max_ = np.full(self._shape, -np.inf)
        elif arr.shape[1:] != self._shape:
            raise ValueError(
                f"chunk has shape {arr.shape}, expected (n,) + {self._shape}"
            )

        valid = ~np.isnan(arr)
        n_b = valid.sum(axis=0).astype(float)
        mean_b = np.where(n_b > 0, _mean(arr, 0), 0.0)
        M2_b = np.where(valid, (arr - mean_b) ** 2, 0.0).sum(axis=0)

        # Chan et al.: combine the two (count, mean, M2) summaries in one step.
        n = self.n_ + n_b
        ratio = np.where(n > 0, _divide(n_b, n), 0.0)
        delta = mean_b - self.mean_
        self.mean_ = self.mean_ + delta * ratio
        self.M2_ = self.M2_ + M2_b + delta ** 2 * self.n_ * ratio
        self.n_ = n
        self.min_ = np.minimum(self.min_, np.where(valid, arr, np.inf).min(axis=0, initial=np.inf))
        self.max_ = np.maximum(self.max_, np.where(valid, arr, -np.inf).max(axis=0, initial=-np.inf))
        return self

    update = partial_fit

    def _check_fitted(self):
        """
        Raise an error if no chunk has been seen yet.

        Raises
        ------
        RuntimeError
            If neither `partial_fit` nor `update` has been called.

        Notes
        -----
        Time: O(1). Space: O(1).
        """
        if self._shape is None:
            raise RuntimeError("RunningStats has seen no data; call partial_fit first")

    def count(self):
        """
        Number of non-NaN values seen.

        Returns
        -------
        int or np.ndarray of int, shape (d,)

        Raises
        ------
        RuntimeError
            If no chunk has been seen yet.

        Notes
        -----
        Time: O(d). Space: O(d).
        """
        self._check_fitted()
        return _finish(self.n_.astype(np.int64))

    def mean(self):
        """
        Mean of the values seen; NaN where nothing has been seen.

        Returns
        -------
        float or np.ndarray of float, shape (d,)

        Raises
        ------
        RuntimeError
            If no chunk has been seen yet.

        Notes
        -----
        Time: O(d). Space: O(d).
        """
        self._check_fitted()
        return _finish(np.where(self.n_ > 0, self.mean_, np.nan))

    def var(self, ddof=0):
        """
        Variance of the values seen, M2 / (n - ddof).

        Parameters
        ----------
        ddof : int, default 0
            Delta degrees of freedom, as in `var`.

        Returns
        -------
        float or np.ndarray of float, shape (d,)
            NaN where n - ddof <= 0.

        Raises
        ------
        RuntimeError
            If no chunk has been seen yet.
        TypeError, ValueError
            If `ddof` is not a non-negative integer.

        Notes
        -----
        Time: O(d). Space: O(d).
        """
        self._check_fitted()
        ddof = _check_ddof(ddof)
        return _finish(_divide(self.M2_, self.n_ - ddof))

    def std(self, ddof=0):
        """
        Standard deviation of the values seen (square root of `var`).

        Parameters
        ----------
        ddof : int, default 0
            Delta degrees of freedom.

        Returns
        -------
        float or np.ndarray of float, shape (d,)

        Raises
        ------
        RuntimeError
            If no chunk has been seen yet.
        TypeError, ValueError
            If `ddof` is not a non-negative integer.

        Notes
        -----
        Time: O(d). Space: O(d).
        """
        return _finish(np.sqrt(self.var(ddof)))

    def min(self):
        """
        Smallest value seen; NaN where nothing has been seen.

        Returns
        -------
        float or np.ndarray of float, shape (d,)

        Raises
        ------
        RuntimeError
            If no chunk has been seen yet.

        Notes
        -----
        Time: O(d). Space: O(d).
        """
        self._check_fitted()
        return _finish(np.where(self.n_ > 0, self.min_, np.nan))

    def max(self):
        """
        Largest value seen; NaN where nothing has been seen.

        Returns
        -------
        float or np.ndarray of float, shape (d,)

        Raises
        ------
        RuntimeError
            If no chunk has been seen yet.

        Notes
        -----
        Time: O(d). Space: O(d).
        """
        self._check_fitted()
        return _finish(np.where(self.n_ > 0, self.max_, np.nan))

__all__ += ["StreamingHistogram", "StreamStats"]


def _as_chunk(data, name="data"):
    """
    Validate a chunk as a 2-D float array and remember whether it was 1-D.

    Parameters
    ----------
    data : array_like, shape (n,) or (n, d)
        Numbers; NaN is allowed and ignored, infinity is rejected.

    Returns
    -------
    (np.ndarray of float, shape (n, d), int)
        The data as 2-D, and the original number of dimensions (1 or 2).

    Raises
    ------
    ValueError
        If `data` is not numeric, contains infinity, or is not 1-D or 2-D.
    """
    arr = _as_float_array(data, name)
    if arr.ndim > 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {arr.shape}")
    return (arr[:, None], 1) if arr.ndim == 1 else (arr, 2)


class StreamingHistogram:
    """
    Histogram and approximate quantiles of a stream, per column, in fixed
    memory.

    Parameters
    ----------
    bins : int, default 20
        Number of equal-width bins per column (must be even when `range` is
        None, see Notes).
    range : (float, float), optional
        Fixed (low, high) range shared by all columns. Values outside it are
        counted in `underflow_` / `overflow_` instead of a bin. If None the
        range adapts to the data (see Notes).
    window : int or None, default None
        None accumulates over the whole stream; an int keeps only the last
        `window` updates (a sliding window over chunks). Needs a fixed
        `range`, because bins must not move while old chunks are kept.

    Attributes
    ----------
    lo_ : np.ndarray, shape (d,)
        Left edge of the first bin of every column.
    width_ : np.ndarray, shape (d,)
        Bin width of every column.
    underflow_, overflow_ : np.ndarray of int64, shape (d,)
        Values below / above a fixed range.

    Notes
    -----
    Adaptive range: the first values of a column set its range (a constant
    column gets a range of width 1 around its value). When a later value
    falls outside, the bin width doubles and neighbouring pairs of bins are
    merged, which keeps every count exact and the number of bins fixed;
    this repeats until the value fits. Only the resolution changes.

    Every update is vectorised over all columns: bin indices come from one
    floor division and the counts from one np.bincount on (column, bin)
    pairs. Quantiles interpolate linearly inside the bin that holds the
    requested rank, so their error is at most one bin width.

    Time per update: O(n d + d bins). Space: O(d bins) (times `window`).
    """

    def __init__(self, bins=20, range=None, window=None):
        """
        Create an empty histogram.

        Raises
        ------
        TypeError
            If `bins` or `window` is not an integer.
        ValueError
            If `bins` < 2, `bins` is odd with an adaptive range, `range` is
            not finite with low < high, or a window is used without a range.
        """
        if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, (int, np.integer)):
            raise TypeError(f"bins must be an integer, got {type(bins).__name__}")
        if bins < 2:
            raise ValueError(f"bins must be >= 2, got {bins}")
        if range is not None:
            lo, hi = (float(v) for v in range)
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(f"range must be finite with low < high, got {range!r}")
            range = (lo, hi)
        elif bins % 2:
            raise ValueError("bins must be even when range is None (bins are merged in pairs)")
        if window is not None:
            if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)):
                raise TypeError(f"window must be an integer or None, got {type(window).__name__}")
            if window < 1:
                raise ValueError(f"window must be >= 1, got {window}")
            if range is None:
                raise ValueError("a sliding window needs a fixed range")
        self.bins = int(bins)
        self.range = range
        self.window = window
        self.reset()

    def reset(self):
        """
        Forget all counts.

        Returns
        -------
        StreamingHistogram
            The same object (`self`).
        """
        self._ndim = None
        self._counts = None
        self._chunks = None if self.window is None else deque(maxlen=self.window)
        self.lo_ = self.width_ = None
        self.underflow_ = self.overflow_ = None
        return self

    def _init_columns(self, d):
        """Allocate the per-column state for d columns."""
        self._counts = np.zeros((d, self.bins), dtype=np.int64)
        self.underflow_ = np.zeros(d, dtype=np.int64)
        self.overflow_ = np.zeros(d, dtype=np.int64)
        if self.range is None:
            self.lo_ = np.zeros(d)
            self.width_ = np.zeros(d)
        else:
            lo, hi = self.range
            self.lo_ = np.full(d, lo)
            self.width_ = np.full(d, (hi - lo) / self.bins)

    def _expand(self, col_min, col_max, has):
        """
        Set the range of new columns and widen columns that cannot hold the
        chunk (adaptive mode only).

        Parameters
        ----------
        col_min, col_max : np.ndarray, shape (d,)
            Chunk minimum and maximum per column (ignoring NaN).
        has : np.ndarray of bool, shape (d,)
            Columns with at least one valid value in the chunk.
        """
        B = self.bins
        fresh = has & (self.width_ == 0)
        if fresh.any():
            span = col_max[fresh] - col_min[fresh]
            flat = span == 0
            self.lo_[fresh] = np.where(flat, col_min[fresh] - 0.5, col_min[fresh])
            # a hair wider than the data, so rounding never puts the maximum past the last edge
            self.width_[fresh] = np.where(flat, 1.0, span * (1.0 + 1e-9)) / B
        while True:
            hi = self.lo_ + self.width_ * B
            right = has & (col_max > hi)
            left = has & ~right & (col_min < self.lo_)
            grow = right | left
            if not grow.any():
                return
            merged = self._counts[grow].reshape(-1, B // 2, 2).sum(axis=2)
            new = np.zeros((merged.shape[0], B), dtype=np.int64)
            to_right = right[grow]
            new[to_right, :B // 2] = merged[to_right]
            new[~to_right, B // 2:] = merged[~to_right]
            self._counts[grow] = new
            self.lo_[left] = self.lo_[left] - self.width_[left] * B
            self.width_[grow] *= 2.0

    def update(self, data):
        """
        Add one chunk.

        Parameters
        ----------
        data : array_like, shape (n,) or (n, d)
            Numbers; NaN is ignored. May have n = 0.

        Returns
        -------
        StreamingHistogram
            The same object (`self`).

        Raises
        ------
        ValueError
            If `data` is invalid (see `_as_chunk`) or its number of columns
            or dimensions differs from the first chunk.
        """
        X, ndim = _as_chunk(data)
        n, d = X.shape
        if self._counts is None:
            self._ndim = ndim
            self._init_columns(d)
        elif ndim != self._ndim or d != self._counts.shape[0]:
            raise ValueError(
                f"chunk has shape {np.shape(data)}, expected the same layout as the first chunk"
            )
        valid = ~np.isnan(X)
        has = valid.any(axis=0)
        if n == 0 or not has.any():
            if self._chunks is not None:
                self._chunks.append(np.zeros_like(self._counts))
            return self
        B = self.bins
        if self.range is None:
            col_min = np.where(valid, X, np.inf).min(axis=0)
            col_max = np.where(valid, X, -np.inf).max(axis=0)
            self._expand(col_min, col_max, has)
        hi = self.lo_ + self.width_ * B
        safe_width = np.where(self.width_ > 0, self.width_, 1.0)
        with np.errstate(invalid="ignore"):
            below = valid & (X < self.lo_)
            above = valid & (X > hi)
            inside = valid & ~below & ~above
            idx = np.floor((np.where(inside, X, self.lo_) - self.lo_) / safe_width)
        # the right edge of the last bin is closed, so x == high lands in bin B - 1
        idx = np.clip(idx.astype(np.int64), 0, B - 1)
        cols = np.broadcast_to(np.arange(d), X.shape)
        flat = cols[inside] * B + idx[inside]
        chunk_counts = np.bincount(flat, minlength=d * B).reshape(d, B).astype(np.int64)
        self._counts += chunk_counts
        self.underflow_ += below.sum(axis=0)
        self.overflow_ += above.sum(axis=0)
        if self._chunks is not None:
            self._chunks.append(chunk_counts)
        return self

    partial_fit = update

    def _check_fitted(self):
        """Raise RuntimeError if no chunk has been seen yet."""
        if self._counts is None:
            raise RuntimeError("StreamingHistogram has seen no data; call update first")

    @property
    def counts_(self):
        """
        Current bin counts (in the window, if one is set).

        Returns
        -------
        np.ndarray of int64, shape (bins,) for 1-D data or (d, bins)
        """
        self._check_fitted()
        if self._chunks is None:
            counts = self._counts
        else:
            counts = np.zeros_like(self._counts)
            for c in self._chunks:
                counts += c
        return counts[0].copy() if self._ndim == 1 else counts.copy()

    @property
    def edges_(self):
        """
        Current bin edges.

        Returns
        -------
        np.ndarray of float, shape (bins + 1,) for 1-D data or (d, bins + 1)
        """
        self._check_fitted()
        edges = self.lo_[:, None] + self.width_[:, None] * np.arange(self.bins + 1)
        return edges[0] if self._ndim == 1 else edges

    def histogram(self, density=False):
        """
        Counts (or densities) and edges, like `stats.histogram`.

        Parameters
        ----------
        density : bool, default False
            Return densities that integrate to 1 instead of counts.

        Returns
        -------
        (np.ndarray, np.ndarray)
            Counts or densities, and edges.
        """
        counts, edges = self.counts_, self.edges_
        if not density:
            return counts, edges
        widths = np.diff(edges, axis=-1)
        total = counts.sum(axis=-1, keepdims=True)
        return _divide(counts, total * widths), edges

    def quantile(self, q):
        """
        Approximate quantiles from the histogram.

        Parameters
        ----------
        q : float or array_like of float
            Levels in [0, 1].

        Returns
        -------
        float or np.ndarray
            Shape q.shape for 1-D data, q.shape + (d,) for 2-D data. NaN
            for a column with no values. The error is at most one bin width.

        Raises
        ------
        ValueError
            If a level is outside [0, 1].
        RuntimeError
            If no chunk has been seen yet.
        """
        q_arr = np.asarray(q, dtype=np.float64)
        if np.isnan(q_arr).any() or (q_arr < 0).any() or (q_arr > 1).any():
            raise ValueError(f"q must be in [0, 1], got {q!r}")
        counts = self.counts_
        counts = counts[None, :] if self._ndim == 1 else counts
        c = counts.astype(np.float64)
        total = c.sum(axis=1)
        cum = np.cumsum(c, axis=1)
        flat_q = q_arr.reshape(-1)
        # a tiny floor makes q = 0 land in the first non-empty bin
        target = np.maximum(flat_q[:, None] * total[None, :], 1e-12)
        b = np.minimum((cum[None, :, :] < target[:, :, None]).sum(axis=2), self.bins - 1)
        cols = np.arange(c.shape[0])[None, :]
        prev = np.where(b > 0, cum[cols, np.maximum(b - 1, 0)], 0.0)
        inbin = c[cols, b]
        frac = np.clip(np.divide(target - prev, inbin, out=np.zeros_like(target),
                                 where=inbin > 0), 0.0, 1.0)
        values = self.lo_[None, :] + self.width_[None, :] * (b + frac)
        values = np.where(total[None, :] > 0, values, np.nan)
        if self._ndim == 1:
            return _finish(values[:, 0].reshape(q_arr.shape))
        return values.reshape(q_arr.shape + (c.shape[0],))


class StreamStats:
    """
    Streaming summary statistics of chunked data: count, mean, variance,
    standard deviation, min, max, quantiles and a histogram, updated with
    `update_stats(X_chunk)`.

    Parameters
    ----------
    bins : int, default 64
        Histogram bins per column, used for quantiles (see
        `StreamingHistogram`).
    range : (float, float), optional
        Fixed histogram range; None adapts the range to the data.
    quantiles : sequence of float, default (0.25, 0.5, 0.75)
        Levels reported by `summary`.
    window : int or None, default None
        None summarises the whole stream. An int summarises only the last
        `window` chunks (sliding window); it needs a fixed `range`.

    Notes
    -----
    Cumulative moments reuse `RunningStats` (Chan et al. parallel merge of
    count, mean and M2). In window mode, the per-chunk (count, mean, M2)
    summaries are kept and merged on demand with the same formula in
    vectorised form:
    n = sum n_i, mean = sum n_i m_i / n, M2 = sum M2_i + sum n_i (m_i - mean)^2.
    NaN is ignored, infinity is rejected, and an all-NaN or empty chunk
    changes nothing.
    """

    def __init__(self, bins=64, range=None, quantiles=(0.25, 0.5, 0.75), window=None):
        """
        Create an empty summary.

        Raises
        ------
        ValueError, TypeError
            As for `StreamingHistogram`, or a quantile level outside [0, 1].
        """
        q = np.asarray(quantiles, dtype=np.float64).reshape(-1)
        if np.isnan(q).any() or (q < 0).any() or (q > 1).any():
            raise ValueError(f"quantiles must be in [0, 1], got {quantiles!r}")
        self.quantiles = tuple(float(v) for v in q)
        self.window = window
        self._hist = StreamingHistogram(bins=bins, range=range, window=window)
        self.reset()

    def reset(self):
        """
        Forget everything seen so far.

        Returns
        -------
        StreamStats
            The same object (`self`).
        """
        self._hist.reset()
        self._running = RunningStats()
        self._chunks = None if self.window is None else deque(maxlen=self.window)
        self._ndim = None
        self.n_chunks_ = 0
        return self

    def update_stats(self, X_chunk):
        """
        Update every statistic with one chunk.

        Parameters
        ----------
        X_chunk : array_like, shape (n,) or (n, d)
            Chunk of numbers; NaN is ignored. May have n = 0.

        Returns
        -------
        StreamStats
            The same object (`self`).

        Raises
        ------
        ValueError
            If the chunk is invalid or its layout differs from the first
            chunk.
        """
        X, ndim = _as_chunk(X_chunk, "X_chunk")
        self._hist.update(X[:, 0] if ndim == 1 else X)
        self._ndim = ndim
        if self._chunks is None:
            self._running.partial_fit(X)
        else:
            valid = ~np.isnan(X)
            n = valid.sum(axis=0).astype(np.float64)
            mean = np.divide(np.where(valid, X, 0.0).sum(axis=0), n,
                             out=np.zeros(X.shape[1]), where=n > 0)
            M2 = np.where(valid, X - mean, 0.0)
            M2 = (M2 * M2).sum(axis=0)
            lo = np.where(valid, X, np.inf).min(axis=0, initial=np.inf)
            hi = np.where(valid, X, -np.inf).max(axis=0, initial=-np.inf)
            self._chunks.append((n, mean, M2, lo, hi))
        self.n_chunks_ += 1
        return self

    update = update_stats
    partial_fit = update_stats

    def _check_fitted(self):
        """Raise RuntimeError if no chunk has been seen yet."""
        if self._ndim is None:
            raise RuntimeError("StreamStats has seen no data; call update_stats first")

    def _moments(self):
        """
        Merged (n, mean, M2, min, max) per column.

        Returns
        -------
        tuple of five np.ndarray, shape (d,)
        """
        self._check_fitted()
        if self._chunks is None:
            r = self._running
            return r.n_, r.mean_, r.M2_, r.min_, r.max_
        ns, means, M2s, los, his = (np.stack(v) for v in zip(*self._chunks))
        n = ns.sum(axis=0)
        mean = np.divide((ns * means).sum(axis=0), n, out=np.zeros_like(n), where=n > 0)
        M2 = M2s.sum(axis=0) + (ns * (means - mean) ** 2).sum(axis=0)
        return n, mean, M2, los.min(axis=0), his.max(axis=0)

    def _shape(self, values):
        """Return a scalar for 1-D streams and the per-column array otherwise."""
        values = np.asarray(values)
        return _finish(values[0]) if self._ndim == 1 else values.copy()

    def count(self):
        """Number of non-NaN values per column."""
        return self._shape(self._moments()[0].astype(np.int64))

    def mean(self):
        """Mean per column (NaN for a column with no values)."""
        n, mean = self._moments()[:2]
        return self._shape(np.where(n > 0, mean, np.nan))

    def var(self, ddof=0):
        """
        Variance per column.

        Parameters
        ----------
        ddof : int, default 0
            Delta degrees of freedom; NaN where n - ddof <= 0.
        """
        ddof = _check_ddof(ddof)
        n, _, M2 = self._moments()[:3]
        return self._shape(_divide(M2, n - ddof))

    def std(self, ddof=0):
        """Standard deviation per column; see `var`."""
        return self._shape(np.sqrt(np.atleast_1d(self.var(ddof))))

    def min(self):
        """Minimum per column (NaN for a column with no values)."""
        lo = self._moments()[3]
        return self._shape(np.where(np.isfinite(lo), lo, np.nan))

    def max(self):
        """Maximum per column (NaN for a column with no values)."""
        hi = self._moments()[4]
        return self._shape(np.where(np.isfinite(hi), hi, np.nan))

    def quantile(self, q):
        """Approximate quantiles; see `StreamingHistogram.quantile`."""
        self._check_fitted()
        return self._hist.quantile(q)

    def median(self):
        """Approximate median, quantile(0.5)."""
        return self.quantile(0.5)

    def histogram(self, density=False):
        """Counts (or densities) and edges; see `StreamingHistogram.histogram`."""
        self._check_fitted()
        return self._hist.histogram(density)

    def summary(self):
        """
        All statistics in one dictionary.

        Returns
        -------
        dict
            Keys 'count', 'mean', 'std', 'min', 'max' and one key per
            quantile level such as 'q0.25'.
        """
        out = {"count": self.count(), "mean": self.mean(), "std": self.std(),
               "min": self.min(), "max": self.max()}
        values = self.quantile(np.asarray(self.quantiles))
        for level, value in zip(self.quantiles, values):
            out[f"q{level:g}"] = value
        return out