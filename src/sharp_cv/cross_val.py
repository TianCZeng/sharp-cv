"""sklearn-style entry point that runs the split-half procedure end to end.

:func:`sharp_cross_val_test` takes two sklearn estimators and ``(X, y)``,
runs the split-half procedure and hands the resulting paired differences
to :func:`~sharp_cv.sharp_test`. To test paired differences that you
computed yourself, call :func:`~sharp_cv.sharp_test` directly.

One *repetition* of the procedure is:

1. divide the data at random into two disjoint halves A and B (stratified
   by class for classifiers);
2. inside each half, run the inner cross-validation, fitting both
   estimators on the same training folds and scoring them on the same
   test folds;
3. reduce each half to one mean score per estimator and one mean
   difference, the mean over ``score_1 - score_2``.

``cv`` is required, and sets both the inner cross-validation and the
number of repetitions:

* ``RepeatedKFold(n_splits=K, n_repeats=J)`` or
  ``RepeatedStratifiedKFold(...)``: J repetitions, K-fold inside each half
  with the folds averaged. ``diff_AB`` is ``[J, 2]``. Around ``J = 30`` is
  a reasonable starting point.
* ``ShuffleSplit(n_splits=J, test_size=t)`` or
  ``StratifiedShuffleSplit(...)``: J repetitions, one train/test split
  inside each half. ``diff_AB`` is ``[J, 2]``. ``n_splits`` counts
  repetitions here, not inner folds; around ``J = 150`` is a reasonable
  starting point.
* ``KFold(K)``, ``StratifiedKFold(K)`` or an int ``K``: a single
  repetition. Rejected, because the single-split SHA test is not
  available in this release.

Only ``n_splits``, ``n_repeats``, ``test_size``, ``train_size`` and
``random_state`` are read from the splitter; its ``split`` method is never
called. Every split is drawn from one random stream, seeded by the
``random_state`` given to :func:`sharp_cross_val_test` or, when that is
``None``, by the splitter's own ``random_state``. Seeding either one gives
a reproducible result.

With ``groups``, every split is drawn over groups instead of samples: the
groups are divided into two halves, and the inner splitter then divides the
groups of each half. No group is ever in both halves, nor in the training
and test set of one fold. The splitters above are used as they are, so
``GroupKFold`` and the other group-aware splitters are not needed and are
rejected.

Repetitions run in parallel with ``n_jobs``, as in
:func:`sklearn.model_selection.cross_val_score`. The result does not
depend on ``n_jobs``, apart from floating-point rounding.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, NamedTuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    LeavePGroupsOut,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    check_cv,
    train_test_split,
)
from sklearn.utils import _safe_indexing, check_random_state, indexable

from sharp_cv._engine import (
    _SHA_AVAILABLE,
    SHA,
    SHARP,
    VALID_MODES,
    _check_fall_back_rho,
    _check_level,
    _split_half_confint,
    sha_test,
    sharp_test,
)

_MAX_SEED = 2**31 - 1
# Smallest inner test set allowed. Scores such as R^2 or a correlation are
# undefined on a single sample and come out as NaN.
_MIN_TEST_SAMPLES = 2
# Rejected by _resolve_scheme: with groups=, the ordinary splitters divide the
# groups.
_GROUP_SPLITTERS = (
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    LeavePGroupsOut,
    StratifiedGroupKFold,
)


class SharpTestResult(NamedTuple):
    """Result of :func:`sharp_cross_val_test`.

    Attributes:
        statistic: z statistic. Positive when ``estimator_1`` scored higher
            on average, negative when ``estimator_2`` did.
        pvalue: two-sided p-value.
        mean_diff: mean of ``diff_AB``, the estimated performance
            difference (``estimator_1`` minus ``estimator_2``) in the units
            of the score.
        test: the test that produced the result, always ``'sharp'`` in
            this release.
        mode: estimator mode that was used.
        fall_back_rho: fallback correlation that was in effect. Read by
            ``'mm'`` and ``'mmc'`` only; the other modes ignore it.
        diff_AB: ``[J, 2]`` paired differences that were tested, one row
            per repetition, column 0 from half A and column 1 from half B.
        score_1_AB: ``[J, 2]`` mean score of ``estimator_1`` in half A and
            in half B of each repetition.
        score_2_AB: the same for ``estimator_2``. ``diff_AB`` equals
            ``score_1_AB - score_2_AB`` up to floating-point rounding.
        confidence_level: coverage of ``(ci_low, ci_high)``, or NaN when no
            interval was requested.
        ci_low, ci_high: confidence interval for ``mean_diff``, in the units
            of the score. It is the set of differences the test does not
            reject, so it excludes 0 exactly when
            ``pvalue < 1 - confidence_level``. Either end is infinite when
            the requested level is beyond the reach of the data; see
            :func:`~sharp_cv.sharp_confint`.
    """

    statistic: float
    pvalue: float
    mean_diff: float
    test: str
    mode: str
    fall_back_rho: float
    diff_AB: np.ndarray
    score_1_AB: np.ndarray
    score_2_AB: np.ndarray
    confidence_level: float
    ci_low: float
    ci_high: float

    def __repr__(self) -> str:
        # Show arrays by shape only, so that printing the result stays short.
        parts = []
        for name, value in zip(self._fields, self):
            if isinstance(value, np.ndarray):
                shown = f"<array of shape {value.shape}>"
            else:
                shown = repr(value)
            parts.append(f"{name}={shown}")
        return f"{type(self).__name__}({', '.join(parts)})"


def sharp_cross_val_test(
    estimator_1,
    estimator_2,
    X,
    y,
    *,
    cv,
    groups=None,
    scoring=None,
    stratify: bool | None = None,
    mode: str = "st",
    fall_back_rho: float | None = None,
    confidence_level: float | None = 0.95,
    n_jobs: int | None = None,
    verbose: int = 0,
    random_state=None,
) -> SharpTestResult:
    """Compare two estimators with the SHARP split-half test.

    Args:
        estimator_1, estimator_2: sklearn-compatible estimators. Both are
            scored with the same scorer, so with ``scoring=None`` their
            ``score`` methods must measure the same thing; a classifier
            and a regressor are rejected in that case. The tested
            difference is ``estimator_1`` minus ``estimator_2``. A
            ``GridSearchCV``, or a pipeline containing one, is refit inside
            every training fold, which gives nested cross-validation.
        X, y: feature matrix and target. NumPy arrays, pandas objects and
            SciPy sparse matrices are accepted. Rows are selected as
            ``train_test_split`` selects them, keeping the container, so
            pandas column names reach the estimators. Each half must be
            large enough that every inner test set holds at least 2
            samples: with K-fold inside each half, at least ``4 * K``
            samples in all.
        cv: sklearn splitter that sets the inner cross-validation and the
            number of split-half repetitions; see :mod:`sharp_cv.cross_val`.
            Required. Around 30 repetitions is a reasonable starting point
            for ``RepeatedKFold`` / ``RepeatedStratifiedKFold``, around 150
            for ``ShuffleSplit`` / ``StratifiedShuffleSplit``. Single-run
            splitters (an int, ``KFold``, ``StratifiedKFold``) and
            group-aware splitters are rejected.
        groups: group label of each sample, such as a subject or site.
            Groups are kept whole in the half-split and in the inner
            splits, so ``n_splits``, ``test_size`` and ``train_size`` of
            ``cv`` then refer to groups rather than samples. ``None``
            splits samples. ``groups`` is not passed to the estimators: the
            folds inside a ``GridSearchCV`` do not take it into account.
        scoring: sklearn scoring string or callable. ``None`` uses the
            estimators' ``score`` method.
        stratify: ``None`` stratifies the half-split when ``estimator_1``
            is a classifier; ``True`` / ``False`` force the choice. With
            ``groups``, whole groups are stratified by their class. That
            needs a single class per group; where classes differ within a
            group, ``None`` leaves the half-split unstratified, and
            ``True`` or a stratified ``cv`` is an error.
        mode: estimator mode, ``'st'`` by default (recommended). See
            :func:`~sharp_cv.sharp_test` for the options.
        fall_back_rho: only for ``'mm'`` / ``'mmc'``; ignored by the other
            modes. The correlation used when the estimated variance falls
            below the value for independent samples. Defaults to
            ``1 / (2 * K)`` for K-fold inside each half and
            ``test_size / 2`` for a single train/test split inside each
            half. A value, if given, must lie in ``[0, 0.5)``.
        confidence_level: coverage of the reported interval, e.g. 0.95.
            Must lie in (0, 1). ``None`` skips it and leaves ``ci_low`` /
            ``ci_high`` as NaN. The interval comes from the same test, so
            it agrees with ``pvalue``. Its cost is small next to fitting
            the estimators.
        n_jobs: number of repetitions to run in parallel, passed to
            :class:`joblib.Parallel` as in ``cross_val_score``. ``None``
            means one, ``-1`` all processors. The result does not depend on
            it, apart from floating-point rounding.
        verbose: verbosity of the progress output, passed to
            :class:`joblib.Parallel`. ``0`` is silent.
        random_state: seed for all the random splits (the half-splits and
            the inner splits). When ``None``, the ``random_state`` of the
            splitter passed as ``cv`` is used instead, so seeding the
            splitter alone is enough. When both are given, this one wins
            and a warning is raised.

    Returns:
        :class:`SharpTestResult`.
    """
    # The settings of the test are checked here and, for fall_back_rho, in
    # _build_diff_AB, all before any fitting.
    if mode not in VALID_MODES:
        hint = " mode='all' was removed; call once per mode." if mode == "all" else ""
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}.{hint}")
    if confidence_level is not None:
        confidence_level = _check_level(confidence_level)

    proc = _build_diff_AB(
        estimator_1,
        estimator_2,
        X,
        y,
        cv=cv,
        groups=groups,
        scoring=scoring,
        stratify=stratify,
        fall_back_rho=fall_back_rho,
        n_jobs=n_jobs,
        verbose=verbose,
        random_state=random_state,
    )
    fall_back_rho = proc.fall_back_rho

    run = sha_test if proc.test == "sha" else sharp_test
    z, p = run(proc.diff_AB, fall_back_rho=fall_back_rho, mode=mode)
    if confidence_level is None:
        level, ci_low, ci_high = float("nan"), float("nan"), float("nan")
    else:
        level = confidence_level
        structure = SHA if proc.test == "sha" else SHARP
        ci_low, ci_high = _split_half_confint(
            proc.diff_AB, level, fall_back_rho, mode, structure
        )
    return SharpTestResult(
        statistic=float(z),
        pvalue=float(p),
        mean_diff=float(np.mean(proc.diff_AB)),
        test=proc.test,
        mode=mode,
        fall_back_rho=float(fall_back_rho),
        diff_AB=proc.diff_AB,
        score_1_AB=proc.score_1_AB,
        score_2_AB=proc.score_2_AB,
        confidence_level=level,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
    )


# ---------------------------------------------------------------------------
# Procedure
# ---------------------------------------------------------------------------


class _Scheme(NamedTuple):
    """How ``cv`` maps onto the split-half procedure.

    ``kind`` is ``'repeated_kfold'``, ``'monte_carlo'`` or ``'kfold'``.
    ``n_repeats`` is the number of independent half-splits.
    ``make_inner(rng)`` returns the splitter run inside each half of one
    repetition. ``random_state`` seeds the stream that ``rng`` is drawn
    from; see :func:`_effective_random_state`.
    """

    kind: str
    n_repeats: int
    make_inner: Callable[[np.random.RandomState], Any]
    random_state: Any


class _Procedure(NamedTuple):
    """Output of :func:`_build_diff_AB`.

    ``test`` is ``'sharp'`` or ``'sha'``; ``fall_back_rho`` is the one
    given, or the default for that scheme when none was. The three arrays
    have the same shape.
    """

    diff_AB: np.ndarray
    score_1_AB: np.ndarray
    score_2_AB: np.ndarray
    test: str
    fall_back_rho: float


def _effective_random_state(splitter, random_state):
    """Seed of the single random stream that drives every split.

    ``random_state`` given to :func:`sharp_cross_val_test` wins. When it is
    ``None`` the splitter's own ``random_state`` is used instead, so the
    usual sklearn habit of seeding the splitter gives a reproducible
    result. When both are given the splitter's is ignored, with a warning.
    """
    own = getattr(splitter, "random_state", None)
    if own is None:
        return random_state
    if random_state is None:
        return own
    warnings.warn(
        f"Both the {type(splitter).__name__} passed as cv and "
        "sharp_cross_val_test were given a random_state. The splitter's is "
        "ignored: every split is drawn from the random_state given to "
        "sharp_cross_val_test. Pass only one of the two.",
        UserWarning,
        stacklevel=5,
    )
    return random_state


def _resolve_scheme(cv, y, is_clf: bool, random_state=None) -> _Scheme:
    splitter = check_cv(cv, y, classifier=is_clf)

    if isinstance(splitter, _GROUP_SPLITTERS):
        raise ValueError(
            f"{type(splitter).__name__} is not supported as cv. To keep groups "
            "together, pass groups= and use RepeatedKFold, "
            "RepeatedStratifiedKFold, ShuffleSplit or StratifiedShuffleSplit, "
            "which then divide groups instead of samples."
        )

    # RepeatedKFold / RepeatedStratifiedKFold and user subclasses of
    # sklearn's _RepeatedSplits: one fresh shuffled K-fold per repetition.
    if all(hasattr(splitter, a) for a in ("n_repeats", "cv", "cvargs")):
        seed = _effective_random_state(splitter, random_state)
        base, kwargs = splitter.cv, dict(splitter.cvargs)
        n_repeats = int(splitter.n_repeats)

        def make_inner(rng):
            return base(shuffle=True, random_state=rng.randint(_MAX_SEED), **kwargs)

        return _Scheme("repeated_kfold", n_repeats, make_inner, seed)

    # ShuffleSplit / StratifiedShuffleSplit: one train/test split per half
    # per repetition, with the user's test_size / train_size.
    if isinstance(splitter, (ShuffleSplit, StratifiedShuffleSplit)):
        seed = _effective_random_state(splitter, random_state)
        cls, n_repeats = type(splitter), int(splitter.n_splits)
        test_size, train_size = splitter.test_size, splitter.train_size

        def make_inner(rng):
            return cls(
                n_splits=1,
                test_size=test_size,
                train_size=train_size,
                random_state=rng.randint(_MAX_SEED),
            )

        return _Scheme("monte_carlo", n_repeats, make_inner, seed)

    # Anything else would be run once inside each half of a single
    # half-split, which only the SHA test can analyse.
    if not _SHA_AVAILABLE:
        raise NotImplementedError(
            f"cv={type(splitter).__name__} runs a single cross-validation "
            "inside one pair of halves, with no repetition, which this release "
            "cannot test. Pass a repeated splitter such as "
            "RepeatedKFold(n_splits=5, n_repeats=30), "
            "RepeatedStratifiedKFold(n_splits=5, n_repeats=30) for classifiers, "
            "or ShuffleSplit(n_splits=150, test_size=0.2)."
        )

    # Unreachable while SHA is switched off. A shuffling splitter without
    # its own seed defeats the caller's random_state.
    if (
        random_state is not None
        and getattr(splitter, "shuffle", False)
        and getattr(splitter, "random_state", None) is None
    ):
        warnings.warn(
            f"cv={type(splitter).__name__} has shuffle=True but no random_state, "
            "so its folds differ on every call and the result is not "
            "reproducible even though random_state was given to "
            "sharp_cross_val_test. Set random_state on the splitter as well.",
            UserWarning,
            stacklevel=4,
        )
    return _Scheme("kfold", 1, lambda rng: splitter, random_state)


def _n_rows(a) -> int:
    return a.shape[0] if hasattr(a, "shape") else len(a)


class _Groups(NamedTuple):
    """``codes`` numbers the group of each sample from 0. ``y`` holds one
    target value per group, or is ``None`` when it differs within a group."""

    codes: np.ndarray
    y: np.ndarray | None


def _encode_groups(groups, y) -> _Groups | None:
    if groups is None:
        return None
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != _n_rows(y):
        raise ValueError(
            "groups must be one-dimensional with one label per sample; got shape "
            f"{groups.shape} for {_n_rows(y)} samples"
        )
    _, first, codes = np.unique(groups, return_index=True, return_inverse=True)
    y = np.asarray(y)
    group_y = y[first]
    return _Groups(codes, group_y if np.array_equal(group_y[codes], y) else None)


def _split_rows(y, groups, half_seed, inner, stratify):
    """Splits of one repetition: for each half, its number of samples and a
    list with the ``(train, test)`` sample indices of every inner split.

    The units that are divided are samples or, with ``groups``, groups.
    """
    if groups is None:
        unit_y = y
        n_units = _n_rows(y)
    else:
        n_units = int(groups.codes.max()) + 1
        # Only stratified splits read the target; they need groups.y.
        unit_y = np.zeros(n_units) if groups.y is None else groups.y

    def rows(units):
        if groups is None:
            return units
        return np.flatnonzero(np.isin(groups.codes, units))

    halves = train_test_split(
        np.arange(n_units),
        test_size=0.5,
        stratify=unit_y if stratify else None,
        random_state=half_seed,
    )
    out = []
    for units in halves:
        splits = [
            (rows(units[train_idx]), rows(units[test_idx]))
            for train_idx, test_idx in inner.split(units, _safe_indexing(unit_y, units))
        ]
        out.append((len(rows(units)), splits))
    return out


def _check_split_sizes(y, groups, tasks, stratify) -> None:
    """Make the splits without fitting anything, so that data too small for
    ``cv`` fail before any estimator is fitted.

    Without groups, the halves and the inner test sets have the same sizes in
    every repetition, so one repetition is enough to check them. With groups
    the sizes vary, so all repetitions are checked.
    """
    if groups is None:
        n, unit = _n_rows(y), "samples"
        tasks = tasks[:1]
    else:
        n, unit = int(groups.codes.max()) + 1, "groups"
    where = (
        f"each repetition splits the {n} {unit} into halves of {n // 2} "
        f"and {n - n // 2}"
    )
    try:
        smallest = min(
            len(test_rows)
            for half_seed, inner in tasks
            for _, splits in _split_rows(y, groups, half_seed, inner, stratify)
            for _, test_rows in splits
        )
    except ValueError as e:
        raise ValueError(
            f"cv cannot split these data: {where}, and splitting failed: {e}"
        ) from e
    if smallest < _MIN_TEST_SAMPLES:
        raise ValueError(
            f"The data are too small for this cv: {where}, which leaves inner "
            f"test sets of {smallest} sample. Each needs at least "
            f"{_MIN_TEST_SAMPLES}, as scores such as R^2 are undefined on fewer. "
            "Use more samples, fewer inner folds or a larger test_size."
        )


def _one_repetition(
    estimator_1, estimator_2, X, y, groups, scorer, half_seed, inner, stratify
):
    """One repetition: split into halves, cross-validate inside each.

    Returns ``(score_1, score_2, diff, test_fractions)``. The first three
    are ``[values_half_A, values_half_B]`` with one value per inner split;
    ``test_fractions`` is the fraction of a half held out by each inner
    test set, in the order the splits were run.
    """
    score_1, score_2, diff, test_fractions = [], [], [], []
    for n_half, splits in _split_rows(y, groups, half_seed, inner, stratify):
        s1, s2, d = [], [], []
        for train_rows, test_rows in splits:
            X_tr, y_tr = _safe_indexing(X, train_rows), _safe_indexing(y, train_rows)
            X_te, y_te = _safe_indexing(X, test_rows), _safe_indexing(y, test_rows)
            a = clone(estimator_1).fit(X_tr, y_tr)
            b = clone(estimator_2).fit(X_tr, y_tr)
            score_a, score_b = scorer(a, X_te, y_te), scorer(b, X_te, y_te)
            s1.append(score_a)
            s2.append(score_b)
            d.append(score_a - score_b)
            test_fractions.append(len(test_rows) / n_half)
        score_1.append(s1)
        score_2.append(s2)
        diff.append(d)
    if len(diff[0]) != len(diff[1]):
        raise RuntimeError(
            "The two halves produced different numbers of inner splits "
            f"({len(diff[0])} vs {len(diff[1])}); use a splitter with "
            "a fixed n_splits."
        )
    return score_1, score_2, diff, test_fractions


def _build_diff_AB(
    estimator_1,
    estimator_2,
    X,
    y,
    *,
    cv,
    groups=None,
    scoring=None,
    stratify: bool | None = None,
    fall_back_rho: float | None = None,
    n_jobs: int | None = None,
    verbose: int = 0,
    random_state=None,
) -> _Procedure:
    """Run the split-half procedure; see :class:`_Procedure`.

    Every check on the arguments, and on whether the data are large enough
    for ``cv``, runs before the first fit.
    """
    if _n_rows(X) != _n_rows(y):
        raise ValueError(
            "X and y must have the same number of rows; got "
            f"{_n_rows(X)} and {_n_rows(y)}"
        )
    if scoring is None and is_classifier(estimator_1) != is_classifier(estimator_2):
        kind_1 = "classifier" if is_classifier(estimator_1) else "regressor"
        kind_2 = "classifier" if is_classifier(estimator_2) else "regressor"
        raise ValueError(
            f"estimator_1 is a {kind_1} and estimator_2 is a {kind_2}. With "
            "scoring=None each is scored by its own score method, which would "
            "compare two different metrics. Pass scoring= explicitly."
        )
    # Lists become arrays; pandas objects and sparse matrices are kept.
    X, y = indexable(X, y)
    groups = _encode_groups(groups, y)

    is_clf = stratify if isinstance(stratify, bool) else is_classifier(estimator_1)
    scheme = _resolve_scheme(cv, y, is_clf, random_state=random_state)
    if scheme.kind != "kfold" and scheme.n_repeats < 2:
        raise ValueError(
            "SHARP needs at least 2 repetitions; got "
            f"{scheme.n_repeats} (n_repeats / n_splits of the splitter)."
        )
    test = "sha" if scheme.kind == "kfold" else "sharp"
    # mode=None: a missing value is not an error here; the default for the
    # scheme fills it in below.
    fall_back_rho = _check_fall_back_rho(
        fall_back_rho, None, SHA if test == "sha" else SHARP
    )
    scorer = check_scoring(estimator_1, scoring=scoring)

    # Every seed is drawn here, in repetition order, before any fitting, so
    # the result is the same whatever n_jobs is.
    rng = check_random_state(scheme.random_state)
    tasks = []
    for _ in range(scheme.n_repeats):
        half_seed = rng.randint(_MAX_SEED)
        tasks.append((half_seed, scheme.make_inner(rng)))
    if groups is not None and groups.y is None:
        if stratify or isinstance(
            tasks[0][1], (StratifiedKFold, StratifiedShuffleSplit)
        ):
            raise ValueError(
                "Stratified splits with groups need a single class per group, but "
                "y differs within at least one group. Use RepeatedKFold or "
                "ShuffleSplit, and leave stratify unset or False."
            )
        is_clf = False
    _check_split_sizes(y, groups, tasks, is_clf)

    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_one_repetition)(
            estimator_1, estimator_2, X, y, groups, scorer, half_seed, inner, is_clf
        )
        for half_seed, inner in tasks
    )

    n_inner = len(results[0][2][0])

    if scheme.kind == "kfold":
        # Single repetition: keep the per-fold rows. Unreachable while SHA
        # is switched off; _resolve_scheme raises first.
        score_1, score_2, diff = (np.column_stack(v) for v in results[0][:3])
        default_rho = 1.0 / (2 * n_inner)
    else:
        # Repeated schemes: one row per repetition, folds averaged within a
        # half.
        def half_means(values):
            return np.array(
                [[np.mean(half_A), np.mean(half_B)] for half_A, half_B in values]
            )

        diff = half_means(r[2] for r in results)
        score_1 = half_means(r[0] for r in results)
        score_2 = half_means(r[1] for r in results)
        if scheme.kind == "monte_carlo":
            test_fractions = [f for r in results for f in r[3]]
            default_rho = float(np.mean(test_fractions)) / 2.0
        else:
            default_rho = 1.0 / (2 * n_inner)

    # A NaN score makes the whole test NaN. Inside joblib workers sklearn's
    # own warning about it is lost, so say so here.
    bad = ~np.all(np.isfinite(np.hstack([score_1, score_2])), axis=1)
    if bad.any():
        warnings.warn(
            f"{int(bad.sum())} of {bad.size} rows of score_1_AB / score_2_AB "
            "hold a score that is not finite, so the statistic, p-value and "
            "interval are NaN. The scorer may be undefined on some inner test "
            "sets (for example ROC AUC on a test set with one class), or an "
            "estimator may have failed.",
            UserWarning,
            stacklevel=3,
        )
    if fall_back_rho is None:
        fall_back_rho = default_rho
    return _Procedure(diff, score_1, score_2, test, fall_back_rho)
