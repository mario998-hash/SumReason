"""Confidence intervals and paired tests used for the SumReason tables."""
import warnings

import numpy as np
from scipy import stats


def t_interval(values, confidence=0.95):
    """Mean and Student-t interval over a small set of values (here: the five split means).

    mean +/- t_{(1+c)/2, n-1} * s / sqrt(n),  s = sample standard deviation (ddof = 1).
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean, sd = v.mean(), v.std(ddof=1)
    half = stats.t.ppf((1 + confidence) / 2, n - 1) * sd / np.sqrt(n)
    return dict(mean=float(mean), sd=float(sd), lo=float(mean - half), hi=float(mean + half), n=n)


def paired_wilcoxon(model, reference):
    """Two-sided paired Wilcoxon signed-rank test of per-query scores (ties are dropped by the test).

    Returns p, win/loss/tie counts and the mean of both vectors.  Direction is NOT encoded in p:
    check ``mean_model`` against ``mean_reference``.
    """
    m, r = np.asarray(model, float), np.asarray(reference, float)
    if len(m) == 0 or np.all(m - r == 0):
        p = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(stats.wilcoxon(m, r)[1])
    return dict(p=p, wins=int((m > r).sum()), losses=int((m < r).sum()), ties=int((m == r).sum()),
                mean_model=float(m.mean()), mean_reference=float(r.mean()), n=len(m))
