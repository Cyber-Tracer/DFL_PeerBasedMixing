"""Statistics of C2 (estimators and reports side): the interval, multiplicity and resampling rules every reported number uses
(C2 design v4 section 5.2 l.1038-1048, section 3.5 l.370-382 for the interval part, T-C v2 section 3.7 l.416-429, section 4.5.2
l.1117-1125; "T-C l." below is a line of T-C v2; Inc 1a of PLAN-C2).

The unit is an independent run (l.1040). Everything here takes **run-level** numbers (one numerator and one denominator, or one
value, per run) and returns plain values; it knows nothing of targets, attacks, views or the oracle. What it does not do: it does
not refit anything. The calibration jackknife (SE_cal) needs the attack's refits, so the caller (Inc 1b) builds the leave-one-out
replicates and hands them to :func:`jackknife_se`; the bootstrap likewise takes the statistic as a function of the resampled
indices. The "conditional on the fitted attack" label (l.376-378, l.380) is the caller's, not this module's. The jackknife bias,
the near-tie sensitivity, the MDE and the contrasts of a T-E family are not here (pending T-E, l.381; Inc 1b).

- **Student t over runs** (l.1041): :func:`mean_of_runs` and :func:`combined_interval`. The output rule is the n/a table's (l.282):
  no t-interval below ``MIN_TEST_RUNS`` = 2 test runs. The 5 of l.1041 is the planned count (plan v3 section 8.1); an interval over
  fewer carries ``below_planned_runs`` for the report to label, so a cell that lost a run, or a number "without censored runs"
  (l.1046), still gets its interval.
- **Ratio metrics by run-level linearization** (l.373-374, T-C l.418-422): :func:`ratio_of_sums`. The estimate is the ratio of
  totals; the residuals are ``a_r - estimate * n_r``; ``SE = sqrt(R/(R-1) * sum(residual^2)) / sum(n_r)``; Student t with R - 1
  degrees of freedom. This is the delta method for a ratio of means, with the ``R/(R-1)`` factor of T-C l.1117.
- **Interval with the prior's error** (l.379, T-C l.423-425): :func:`combined_interval` with one ``(SE_cal, R_cal)`` part:
  ``estimate +- t_{0.975, min(R, R_cal) - 1} * (SE_test^2 + SE_cal^2)^(1/2)``. SE_cal is :func:`jackknife_se` of the
  leave-one-out replicates over calibration runs, with the test targets fixed. Without ``R_cal >= 2`` no interval is reported.
- **Paired differences** (l.1043): :func:`paired_ratio_difference` (the per-pair differences of linearized residuals give
  SE_test,pair). :func:`combined_interval` with one part per calibration source gives ``SE^2 = SE_test,pair^2 + SE_cal,A^2 +
  SE_cal,B^2`` and ``df = min(pairs, R_cal,A, R_cal,B) - 1`` for disjoint calibration runs. For shared calibration seeds, one
  joint jackknife (the replicates of the difference, built by the caller) gives one part ``(SE_joint, R_cal)``.
- **Multiplicity** (l.1044): :func:`holm` over a family declared at E; :func:`bonferroni_alpha` for simultaneous bounds.
- **Secondary intervals** (l.1042, l.380, T-C l.426): :func:`bootstrap` (run-level; two-stage when two populations are given:
  calibration and test runs resampled independently) and :func:`hierarchical_bootstrap` (runs, then targets within runs, as an
  approximation).
- **Seeded resampling** (l.1048): every draw comes from ``numpy.random.default_rng(seed)`` and the result carries the seed and the
  number of replicates (E declares both, l.1020). The same seed, library lock and code give the same output.

All intervals are approximate (l.382): none has a finite-sample coverage guarantee, and Holm controls the family-wise error only
as far as the p-values are accurate. The report says so once per figure family; this module does not.

Imports numpy and scipy only (the table of l.62-70): ``scipy.special`` carries the Student t distribution without the import cost
of ``scipy.stats``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import stdtr, stdtrit

MIN_TEST_RUNS = 2  #: no t-interval below 2 test runs (n/a table, l.282)
PLANNED_TEST_RUNS = 5  #: the planned count: Student t over 5 test runs (l.1041; plan v3 section 8.1); fewer is labelled, not refused
MIN_CAL_RUNS = 2  #: SE_cal needs at least 2 calibration runs; without them no interval is reported (T-C l.425)


class StatsError(ValueError):
    """A call that the design does not allow: too few runs, an undefined ratio, a malformed family or seed."""


@dataclass(frozen=True)
class RunEstimate:
    """A point estimate with its run-level standard error (``runs`` independent runs; ``df = runs - 1``)."""

    estimate: float
    se: float
    runs: int

    @property
    def df(self) -> int:
        return self.runs - 1


@dataclass(frozen=True)
class Interval:
    """A t interval. ``sides`` is 2 (``lo`` and ``hi``) or 1 (a lower bound: ``hi`` is infinite)."""

    estimate: float
    se: float
    df: int
    lo: float
    hi: float
    alpha: float
    sides: int
    test_runs: int

    @property
    def below_planned_runs(self) -> bool:
        """True when fewer than the planned 5 test runs stand behind it (l.1041): the report labels it."""
        return self.test_runs < PLANNED_TEST_RUNS


@dataclass(frozen=True)
class Decision:
    """One hypothesis of a Holm family: its p-value, the Holm-adjusted p-value and whether it is rejected."""

    name: str
    p: float
    adjusted: float
    reject: bool


@dataclass(frozen=True, eq=False)
class Bootstrap:
    """A percentile interval of a bootstrap, with the seed and the size that produced it (l.1048)."""

    estimates: np.ndarray
    seed: int
    replicates: int
    alpha: float
    lo: float
    hi: float
    se: float


def _alpha(alpha: float) -> float:
    if not (isinstance(alpha, float | int) and 0.0 < alpha < 1.0):
        raise StatsError(f"alpha must lie in (0, 1), got {alpha!r}")
    return float(alpha)


# --- Student t ---------------------------------------------------------------------------------------------------------------


def t_quantile(df: int, p: float) -> float:
    """The quantile of Student t with ``df`` degrees of freedom at cumulative probability ``p``."""
    if not (isinstance(df, int | np.integer) and df >= 1):
        raise StatsError(f"degrees of freedom must be an integer >= 1, got {df!r}")
    if not 0.0 < p < 1.0:
        raise StatsError(f"p must lie in (0, 1), got {p!r}")
    return float(stdtrit(int(df), p))


def t_pvalue(iv: Interval, sides: int = 1) -> float:
    """The p-value of ``iv.estimate / iv.se`` for H0: theta <= 0 (``sides=1``, upper tail) or theta = 0 (``sides=2``).

    It takes the :class:`Interval` of :func:`combined_interval`, so the p-value that enters :func:`holm` has the standard error
    (with SE_cal), the degrees of freedom and the refusals of the bounds that are reported next to it (T-C l.424, l.1120-1123):
    a one-sided bound is above 0 exactly when this p-value is below the level. A zero standard error (a deterministic synthetic
    case) gives p = 0 for a nonzero effect in the rejecting direction and 1 otherwise.
    """
    if sides not in (1, 2):
        raise StatsError(f"sides must be 1 or 2, got {sides!r}")
    estimate, se, df = iv.estimate, iv.se, iv.df
    if not (isinstance(df, int | np.integer) and df >= 1):
        raise StatsError(f"degrees of freedom must be an integer >= 1, got {df!r}")
    if not (se >= 0.0 and math.isfinite(se) and math.isfinite(estimate)):
        raise StatsError(f"the standard error must be finite and >= 0, got {se!r} (estimate {estimate!r})")
    if se == 0.0:
        rejects = estimate > 0.0 if sides == 1 else estimate != 0.0
        return 0.0 if rejects else 1.0
    t = estimate / se
    if sides == 1:
        return float(stdtr(df, -t))
    return float(min(1.0, 2.0 * stdtr(df, -abs(t))))


# --- run-level estimates -----------------------------------------------------------------------------------------------------


def _linearize(num: Sequence[float], den: Sequence[float]) -> tuple[float, np.ndarray]:
    """The ratio of totals and its linearized residuals ``(a_r - estimate * n_r) / sum(n)`` (they sum to 0)."""
    a = np.asarray(num, dtype=np.float64)
    n = np.asarray(den, dtype=np.float64)
    if a.ndim != 1 or a.shape != n.shape:
        raise StatsError("one numerator and one denominator per run")
    if len(a) < 2:
        raise StatsError("a run-level standard error needs at least 2 runs")
    if not (np.isfinite(a).all() and np.isfinite(n).all()) or (n < 0).any():
        raise StatsError("run-level numbers must be finite and the denominators >= 0")
    if ((n == 0) & (a != 0)).any():
        raise StatsError("a run without scorable targets has a zero numerator (T-C l.420)")
    total = float(n.sum())
    if total <= 0.0:
        raise StatsError("no scorable target in any run: the ratio is undefined (n/a)")
    estimate = float(a.sum()) / total
    return estimate, (a - estimate * n) / total


def _se(residuals: np.ndarray) -> float:
    r = len(residuals)
    return math.sqrt(r / (r - 1) * float(np.sum(residuals**2)))


def ratio_of_sums(num: Sequence[float], den: Sequence[float]) -> RunEstimate:
    """The ratio of totals ``sum(num) / sum(den)`` with the SE of its run-level linearization (l.373-374, T-C l.418-422).

    ``num[r]`` and ``den[r]`` are run r's numerator and denominator (for Adv: ``a_r`` and ``n_r``; for Succ: ``k_r`` and ``n_r``).
    A run with ``n_r = 0`` is a run: its numerator must be 0 (a sum over no scorable target, T-C l.420; anything else is a caller
    bug and is refused), it adds a zero residual and it counts in R (sampling is run-level throughout, T-C l.428).
    """
    estimate, residuals = _linearize(num, den)
    return RunEstimate(estimate, _se(residuals), len(residuals))


def mean_of_runs(values: Sequence[float]) -> RunEstimate:
    """The mean of one value per run with SE = s / sqrt(R) (Student t over runs, l.1041)."""
    return ratio_of_sums(values, np.ones(len(values)))


def paired_ratio_difference(
    arm_a: Mapping[Hashable, tuple[float, float]], arm_b: Mapping[Hashable, tuple[float, float]]
) -> RunEstimate:
    """``ratio(A) - ratio(B)`` over pairs, with SE_test,pair from the per-pair differences of linearized residuals (l.1043).

    Each arm maps the **master-seed index** that the pair shares to that run's ``(numerator, denominator)``; the two arms must
    hold the same indices (the registry has already checked the pairs, l.1043; a missing one is refused here). A paired mean
    difference of plain values is the same call with denominator 1.
    """
    if set(arm_a) != set(arm_b):
        raise StatsError("the arms of a paired difference must hold the same master-seed indices")
    keys = sorted(arm_a)
    est_a, res_a = _linearize([arm_a[k][0] for k in keys], [arm_a[k][1] for k in keys])
    est_b, res_b = _linearize([arm_b[k][0] for k in keys], [arm_b[k][1] for k in keys])
    return RunEstimate(est_a - est_b, _se(res_a - res_b), len(keys))


def jackknife_se(replicates: Sequence[float]) -> float:
    """SE_cal: ``sqrt((m-1)/m * sum((theta_i - mean)^2))`` over the m leave-one-calibration-run-out replicates (l.375, T-C l.423).

    The caller recomputes the estimate m times with one calibration run left out and the test targets fixed, refitting every
    quantity its attack scope requires (l.376-378). For a contrast under one joint jackknife, pass the replicates of the
    difference.
    """
    t = np.asarray(replicates, dtype=np.float64)
    m = len(t)
    if t.ndim != 1 or m < MIN_CAL_RUNS:
        raise StatsError(f"the jackknife needs at least {MIN_CAL_RUNS} calibration runs, got {m}")
    if not np.isfinite(t).all():
        raise StatsError("a jackknife replicate is undefined")
    return math.sqrt((m - 1) / m * float(np.sum((t - t.mean()) ** 2)))


def combined_interval(
    est: RunEstimate,
    cal: Sequence[tuple[float, int]] = (),
    *,
    alpha: float = 0.05,
    sides: int = 2,
) -> Interval:
    """``estimate +- t_{1-alpha/sides, df} * SE`` with ``SE^2 = SE_test^2 + sum(SE_cal^2)`` and ``df = min(runs, R_cal...) - 1``.

    ``cal`` holds one ``(SE_cal, R_cal)`` per independent calibration source: none for a metric without a prior (Succ), one for
    Adv (l.379), two for a paired contrast with disjoint calibration runs, one (the joint jackknife) for shared calibration seeds
    (l.1043). ``sides=1`` returns the one-sided lower bound ``estimate - t_{1-alpha, df} * SE`` (``hi`` infinite). For
    simultaneous bounds pass ``alpha=bonferroni_alpha(alpha, m)``. Fewer than 2 test runs (l.282) or fewer than 2 calibration runs
    (l.280, T-C l.425) are refused; fewer than the planned 5 test runs give an interval with ``below_planned_runs`` set.
    """
    alpha = _alpha(alpha)
    if sides not in (1, 2):
        raise StatsError(f"sides must be 1 or 2, got {sides!r}")
    if est.runs < MIN_TEST_RUNS:
        raise StatsError(f"no t-interval below {MIN_TEST_RUNS} test runs, got {est.runs}")
    variance = est.se**2
    sizes = [est.runs]
    for se_cal, r_cal in cal:
        if r_cal < MIN_CAL_RUNS:
            raise StatsError(f"no interval without at least {MIN_CAL_RUNS} calibration runs, got {r_cal}")
        if not (se_cal >= 0.0 and math.isfinite(se_cal)):
            raise StatsError(f"SE_cal must be finite and >= 0, got {se_cal!r}")
        variance += se_cal**2
        sizes.append(r_cal)
    se = math.sqrt(variance)
    df = min(sizes) - 1
    q = t_quantile(df, 1.0 - alpha / sides)
    lo = est.estimate - q * se
    hi = est.estimate + q * se if sides == 2 else math.inf
    return Interval(est.estimate, se, df, lo, hi, alpha, sides, est.runs)


# --- multiplicity ------------------------------------------------------------------------------------------------------------


def holm(pvalues: Mapping[str, float], alpha: float = 0.05) -> list[Decision]:
    """Holm's step-down procedure over a family declared at E (l.1044), in the order of ``pvalues``.

    The i-th smallest p-value (i = 1..m) is rejected while ``p_(i) <= alpha / (m - i + 1)`` held for it and every smaller one;
    equivalently ``adjusted_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))`` is at most alpha. Ties keep the input order.
    """
    alpha = _alpha(alpha)
    if not pvalues:
        raise StatsError("a Holm family needs at least one hypothesis")
    if any(not (isinstance(p, float | int) and 0.0 <= p <= 1.0) for p in pvalues.values()):
        raise StatsError("every p-value must lie in [0, 1]")
    names = list(pvalues)
    m = len(names)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(sorted(names, key=lambda k: pvalues[k])):  # stable: ties keep the input order
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        adjusted[name] = running
    return [Decision(k, float(pvalues[k]), adjusted[k], adjusted[k] <= alpha) for k in names]


def bonferroni_alpha(alpha: float, m: int) -> float:
    """The level of each of ``m`` simultaneous bounds, ``alpha / m`` (l.1044; T-C l.1124)."""
    if not (isinstance(m, int) and m >= 1):
        raise StatsError(f"the number of simultaneous bounds must be an integer >= 1, got {m!r}")
    return _alpha(alpha) / m


# --- seeded resampling -------------------------------------------------------------------------------------------------------


def _rng(seed: int, replicates: int) -> np.random.Generator:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise StatsError(f"the bootstrap seed must be a non-negative integer, got {seed!r}")
    if not (isinstance(replicates, int | np.integer) and replicates >= 2):
        raise StatsError(f"the bootstrap needs at least 2 replicates, got {replicates!r}")
    return np.random.default_rng(int(seed))


def _percentile(estimates: np.ndarray, seed: int, alpha: float) -> Bootstrap:
    alpha = _alpha(alpha)
    if not np.isfinite(estimates).all():
        raise StatsError(f"the statistic is undefined on replicate {int(np.argmin(np.isfinite(estimates)))}")
    lo, hi = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return Bootstrap(estimates, int(seed), len(estimates), alpha, float(lo), float(hi), float(np.std(estimates, ddof=1)))


def bootstrap(
    sizes: Sequence[int],
    statistic: Callable[..., float],
    replicates: int,
    seed: int,
    alpha: float = 0.05,
) -> Bootstrap:
    """The run-level bootstrap, one population per entry of ``sizes`` (l.380, T-C l.426).

    Each replicate draws, **independently** for each population k, ``sizes[k]`` run indices with replacement and calls
    ``statistic(idx_0, idx_1, ...)``. One population resamples the runs of one set (the bootstrap CI of the baseline over
    calibration runs); ``sizes=(R_cal, R_test)`` is the two-stage bootstrap: calibration and test runs are resampled independently
    and each run keeps all its targets, so the statistic refits the prior and the baseline from ``idx_0`` and recomputes the ratio
    on ``idx_1`` with the guesses fixed. The interval is the percentile interval; the result carries the seed and the size.
    """
    rng = _rng(seed, replicates)
    if not sizes or any(not (isinstance(s, int | np.integer) and s >= 1) for s in sizes):
        raise StatsError(f"every population needs at least 1 run, got sizes {tuple(sizes)!r}")
    draws = [rng.integers(0, s, size=(replicates, s)) for s in sizes]
    estimates = np.array([float(statistic(*(d[b] for d in draws))) for b in range(replicates)])
    return _percentile(estimates, seed, alpha)


def hierarchical_bootstrap(
    runs: Sequence[Sequence[float]],
    statistic: Callable[[list[np.ndarray]], float],
    replicates: int,
    seed: int,
    alpha: float = 0.05,
) -> Bootstrap:
    """The hierarchical bootstrap of plan v3 section 8.1 for per-target metrics outside the game (l.1042): runs, then targets.

    ``runs[r]`` holds the per-target values of run r. Each replicate draws R runs with replacement, then, inside each drawn run,
    as many of its targets with replacement; ``statistic`` receives the list of resampled per-run arrays. It is an approximation
    (l.1042): the targets of one run are not independent replicates.
    """
    rng = _rng(seed, replicates)
    groups = [np.asarray(g, dtype=np.float64) for g in runs]
    if len(groups) < 2 or any(g.ndim != 1 for g in groups):
        raise StatsError("the hierarchical bootstrap needs at least 2 runs of per-target values")
    r = len(groups)
    estimates = np.empty(replicates)
    for b in range(replicates):
        sample = []
        for i in rng.integers(0, r, size=r):
            g = groups[i]
            sample.append(g[rng.integers(0, len(g), size=len(g))] if len(g) else g)
        estimates[b] = float(statistic(sample))
    return _percentile(estimates, seed, alpha)
