"""Most formulas of the thesis as short functions.

The notebook of the thesis (thesis_analysis.ipynb) uses them for the results. No function here reads any data.
"""
import zlib

import numpy as np
import scipy.stats as st
from scipy.integrate import quad
from scipy.optimize import brentq, lsq_linear, minimize
from scipy.special import comb, expit, log_expit, logit, logsumexp

SEED_CH3 = 20261120   # random seed of Manuscript 2 (Chapter 3)
SEED_CH4 = 20261126   # random seed of the machine learning analyses (Chapter 4)
Z_95 = 1.959964       # 97.5th percentile of the normal distribution, for the 95% intervals of Manuscript 1


# ----------------------------------------------------------------------------------------------------
# Random seeds
# ----------------------------------------------------------------------------------------------------

def thesis_seed(name, *numbers):
    """The random seed of an analysis, made from SEED_CH4, a name and some numbers.

    The names and numbers come from the original scripts of the thesis. They only keep the random
    numbers of most analyses apart and have no other meaning.
    """
    key = []
    for part in (name, *numbers):
        if isinstance(part, str):
            part = zlib.crc32(part.encode())      # turns a text into a number
        key.append(int(part))
    return np.random.SeedSequence(SEED_CH4, spawn_key=key)


def sklearn_seed(name, *numbers):
    """The same seed as one whole number, the form that scikit-learn needs."""
    return int(thesis_seed(name, *numbers).generate_state(1)[0])


# ----------------------------------------------------------------------------------------------------
# Household bootstrap (Sections 3.2 and 4.4)
# ----------------------------------------------------------------------------------------------------

def redraw_households(sites, n_redraws, seed):
    """How often each household is drawn (one row per redraw, one column per household).

    sites holds the study site of every household. In a site with h households we draw h times with
    replacement, so some households appear several times and others not at all.
    """
    rng = np.random.default_rng(seed)
    sites = np.asarray(sites)
    times_drawn = np.zeros((n_redraws, len(sites)))
    for site in np.unique(sites):
        members = np.flatnonzero(sites == site)
        drawn = rng.integers(0, len(members), size=(n_redraws, len(members)))
        for r in range(n_redraws):
            times_drawn[r, members] = np.bincount(drawn[r], minlength=len(members))
    return times_drawn


def redraw_households_ch3(sites, n_redraws, seed):
    """The same redraw as in Manuscript 2, where the counts come from a multinomial distribution."""
    rng = np.random.default_rng(seed)
    sites = np.asarray(sites)
    times_drawn = np.zeros((n_redraws, len(sites)))
    for site in np.unique(sites):
        members = np.flatnonzero(sites == site)
        h = len(members)
        times_drawn[:, members] = rng.multinomial(h, np.full(h, 1 / h), size=n_redraws)
    return times_drawn


def percentile_interval(values):
    """95% interval: the 2.5th and 97.5th percentile. Redraws without a finite result are left out."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    lower, upper = np.quantile(values, [0.025, 0.975])
    return lower, upper


# ----------------------------------------------------------------------------------------------------
# Proportions and weights (Manuscript 1)
# ----------------------------------------------------------------------------------------------------

def wilson_interval(k, n):
    """95% Wilson interval of the proportion k/n. n may be an effective sample size."""
    if n == 0:
        return np.nan, np.nan                     # nobody in the group
    z = Z_95
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(centre - half, 0), min(centre + half, 1)


def effective_sample_size(weights):
    """Kish's effective sample size (sum of w)^2 / (sum of w^2)."""
    weights = np.asarray(weights, dtype=float)
    return weights.sum()**2 / (weights**2).sum()


def weighted_median(values, weights):
    """Smallest value at which the cumulative weight reaches half of the total weight."""
    values, weights = np.asarray(values), np.asarray(weights, dtype=float)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, cumulative[-1] / 2)]


def standardising_factors(group_weight, reference):
    """Factors that give every round (column) the group shares of the reference round (one row per group)."""
    share = group_weight / group_weight.sum()
    return (1 / share).mul(share[reference], axis=0)


def change_interval(earlier, later):
    """Mean change of paired 0/1 answers in percentage points with its normal 95% interval."""
    change = 100 * (np.asarray(later, dtype=float) - np.asarray(earlier, dtype=float))
    half = Z_95 * change.std(ddof=1) / np.sqrt(len(change))
    return change.mean(), change.mean() - half, change.mean() + half


# ----------------------------------------------------------------------------------------------------
# Agreement of two records (Sections 3.3 and 4.4)
# ----------------------------------------------------------------------------------------------------

def expected_agreement(a, b):
    """Agreement expected by chance: sum over the categories of share in a times share in b."""
    a, b = np.asarray(a), np.asarray(b)
    total = 0
    for category in np.union1d(a, b):
        total += (a == category).mean() * (b == category).mean()
    return total


def kappa_from_shares(observed, expected):
    """Cohen's kappa: agreement beyond chance, 0 = chance, 1 = perfect."""
    return (observed - expected) / (1 - expected)


def shuffle_care(months, n_care, weight, rng):
    """Put the n_care months with care of one person at random places among the months.

    The months are drawn one after the other, each one at most once. weight: how likely a month is drawn, compared
    with the other months.
    """
    return rng.choice(months, size=n_care, replace=False, p=weight / weight.sum())


def pair_months(documented, reported, window):
    """Pair the months of two records one to one if they lie at most `window` months apart.

    Months that coincide are paired first. Then we go through the remaining months from the earliest on. This always
    gives the largest possible number of further pairs.
    """
    pairs = [(month, month) for month in sorted(set(documented) & set(reported))]
    left = sorted(set(documented) - set(reported))
    right = sorted(set(reported) - set(documented))
    while left and right:
        if abs(left[0] - right[0]) <= window:
            pairs.append((left.pop(0), right.pop(0)))
        elif left[0] < right[0]:
            left.pop(0)                           # too early for every remaining month of the other list
        else:
            right.pop(0)
    return pairs


# ----------------------------------------------------------------------------------------------------
# Information and discrimination (Section 4.2)
# ----------------------------------------------------------------------------------------------------

def entropy_bits(p):
    """Entropy H = -sum p log2 p of a probability distribution, in bits."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def mutual_information_bits(joint):
    """Mutual information H(T) + H(A) - H(T, A) = H(T) - H(T|A) of a joint probability table (Eq. 4.6)."""
    joint = np.asarray(joint, dtype=float)
    return entropy_bits(joint.sum(axis=1)) + entropy_bits(joint.sum(axis=0)) - entropy_bits(joint.ravel())


def count_pairs(values_1, values_0, weight_1=None, weight_0=None):
    """Compare every value of group 1 with every value of group 0.

    A pair scores 1 point if the value of group 1 is higher and 1/2 point for a tie. It counts with the
    product of its two weights. Returns the points and the number of pairs. With one row of weights per
    household redraw there is one result per redraw.
    """
    values_1, values_0 = np.asarray(values_1), np.asarray(values_0)
    if weight_1 is None:
        weight_1 = np.ones(len(values_1))
    if weight_0 is None:
        weight_0 = np.ones(len(values_0))
    rows = values_1[:, None]                      # one row per value of group 1, one column per value of group 0
    won = (rows > values_0) + 0.5 * (rows == values_0)
    points = ((weight_1 @ won) * weight_0).sum(axis=-1)
    pairs = weight_1.sum(axis=-1) * weight_0.sum(axis=-1)
    return points, pairs


def auc_from_pairs(score_yes, score_no, weight_yes=None, weight_no=None):
    """AUC: probability that a yes has a higher score than a no, ties count one half (Section 4.2.4)."""
    points, pairs = count_pairs(score_yes, score_no, weight_yes, weight_no)
    return points / pairs


def discrimination(auc):
    """G = 2 AUC - 1: 0 for guessing, 1 for a perfect ranking (Eq. 4.8)."""
    return 2 * np.asarray(auc) - 1


# ----------------------------------------------------------------------------------------------------
# Recall of illness (Section 4.4.1)
# ----------------------------------------------------------------------------------------------------

def recall_curve(t, p1, plateau, tau):
    """Share with a reported illness t months back: p1 [plateau + (1 - plateau) exp(-(t - 1) / tau)]."""
    return p1 * (plateau + (1 - plateau) * np.exp(-(t - 1) / tau))


def fit_recall_curve(ill, n, start=None):
    """Maximum-likelihood fit of p1, plateau and tau to the number of ill persons in months 1, 2, ...

    ill[0] belongs to month 1 and n is the number of persons. We fit logit(p1), logit(plateau) and
    log(tau), so that the shares stay between 0 and 1 and tau stays positive. start is an additional
    starting point on this scale.
    """
    t = np.arange(1, len(ill) + 1)

    def negative_log_likelihood(z):
        p = recall_curve(t, expit(z[0]), expit(z[1]), np.exp(z[2]))
        p = np.clip(p, 1e-12, 1 - 1e-12)          # keeps the logarithms finite
        return -(ill * np.log(p) + (n - ill) * np.log(1 - p)).sum()

    first = np.clip(ill[0] / n, 1e-4, 0.99)
    later = np.clip(ill[12:].mean() / n / first, 0.01, 0.99)
    starts = [[logit(first), logit(later), np.log(tau)] for tau in (2, 5, 0.7)]
    if start is not None:
        starts.insert(0, start)
    best = None
    for z in starts:
        rough = minimize(negative_log_likelihood, z, method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 40000})
        fine = minimize(negative_log_likelihood, rough.x, method="BFGS", options={"gtol": 1e-9})
        for fit in (rough, fine):
            if best is None or fit.fun < best.fun:
                best = fit
    return best.x


def pearson_chi2(observed, n, p):
    """Pearson's chi-squared of binomial counts against the fitted probabilities p."""
    return ((observed - n * p)**2 / (n * p * (1 - p))).sum()


# ----------------------------------------------------------------------------------------------------
# Task 1: predicting reported care (Section 4.4.2)
# ----------------------------------------------------------------------------------------------------

def nadeau_bengio_interval(differences):
    """Mean difference of two models over the test folds with its corrected 95% interval.

    1/4 is the ratio of test to training households in fivefold cross-validation.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    J = len(d)                                    # for example 5 folds x 10 repeats = 50
    half_width = st.t.ppf(0.975, J - 1) * d.std(ddof=1) * np.sqrt(1 / J + 1 / 4)
    return d.mean(), d.mean() - half_width, d.mean() + half_width


def shuffle_within_sites(reports, sites, seed):
    """Null model: the reports (a Series) in random order among the illness-months of each study site."""
    rng = np.random.default_rng(seed)
    return reports.groupby(sites).transform(rng.permutation)


# 40 points u_k and weights w_k for averages over a standard normal variable (Gauss-Hermite quadrature)
POINTS, POINT_WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
POINT_WEIGHTS = POINT_WEIGHTS / np.sqrt(2 * np.pi)


def averaged_probability(log_odds, sigma):
    """Probability of a report, averaged over the normal household shift sigma * u."""
    return expit(np.asarray(log_odds)[:, None] + sigma * POINTS) @ POINT_WEIGHTS


def household_log_likelihood(beta, sigma, X, y, household):
    """Log-likelihood of a logistic regression with a random shift sigma * u for every household.

    X has an intercept column, household numbers the households 0, 1, 2, ...
    """
    without_shift = X @ beta
    per_household = []                                                # one line for each point u_k
    for u in POINTS:
        log_odds = without_shift + sigma * u
        log_p = np.where(y == 1, log_expit(log_odds), log_expit(-log_odds))
        per_household.append(np.bincount(household, weights=log_p))   # sum over the months of each household
    # average over the shifts for every household (logsumexp avoids numbers too small for the computer)
    return logsumexp(per_household, b=POINT_WEIGHTS[:, None], axis=0).sum()


def detection_limit(gains, rates):
    """Gain at which the detection rate first reaches 80%, with straight lines between the points.

    There is no limit (nan) if the rate stays below 80%, or if more than 5% of the data sets without an
    interaction (the first point) give a detection.
    """
    gains, rates = np.asarray(gains), np.asarray(rates)
    if rates.max() < 0.80 or rates[0] > 0.05:
        return np.nan
    j = np.argmax(rates >= 0.80)                  # the first point with at least 80%
    return np.interp(0.80, rates[j - 1:j + 1], gains[j - 1:j + 1])


def learning_curve(n, limit, c, b=0.5):
    """AUC with n training households: limit - c / n^b."""
    return limit - c / np.asarray(n, dtype=float)**b


def fit_learning_curve(n, auc, weights, b=0.5):
    """Weighted least-squares fit of limit (0.5 to 1) and c (not negative); also the weighted squares left."""
    n, auc, root = np.asarray(n, dtype=float), np.asarray(auc), np.sqrt(weights)
    columns = np.column_stack([np.ones(len(n)), -1 / n**b])
    fit = lsq_linear(root[:, None] * columns, root * auc, bounds=([0.5, 0], [1, np.inf]),
                     method="bvls", tol=1e-14)
    limit, c = fit.x
    return limit, c, 2 * fit.cost


# ----------------------------------------------------------------------------------------------------
# Task 2: types of care seekers (Section 4.4.3)
# ----------------------------------------------------------------------------------------------------

def share_like_others(before, after, weight):
    """How often the earlier choice of a person equals the later choice of another person in the same group."""
    same_choice = before[:, None] == after        # row i: earlier choice of person i, column j: later choice of j
    pair_weight = np.outer(weight, weight)
    np.fill_diagonal(pair_weight, 0)              # nobody is paired with themselves
    return (pair_weight * same_choice).sum() / pair_weight.sum()


def own_and_other_kappa(before, after, groups, weight):
    """κ with a person's own later choice and κ with the later choices of the others in the same group.

    before, after: choice (0 or 1) of every person in the earlier and the later illness. groups: the row
    numbers of the people in each group. weight: how often every person is drawn.
    """
    compared, like_others = [], 0                 # the people who have somebody to compare with
    for members in groups:
        w = weight[members]
        if (w > 0).sum() >= 2:
            compared.extend(members)
            like_others += w.sum() * share_like_others(before[members], after[members], w)
    if len(compared) == 0:
        return np.nan, np.nan                     # no group with two people

    x, y, w = before[compared], after[compared], weight[compared]
    p1, p2 = np.average(x, weights=w), np.average(y, weights=w)
    p_e = p1 * p2 + (1 - p1) * (1 - p2)           # agreement by chance
    own = np.average(x == y, weights=w)
    return kappa_from_shares(own, p_e), kappa_from_shares(like_others / w.sum(), p_e)


def beta_from_kappa(mean, kappa):
    """Parameters a and b of the Beta distribution with this mean and the variance kappa mean (1 - mean)."""
    return mean * (1 / kappa - 1), (1 - mean) * (1 / kappa - 1)


def two_types_like_beta(a, b):
    """Two propensities low and high, and the share of the high type, with the first three moments of Beta(a, b)."""
    m1, m2, m3 = [st.beta(a, b).moment(order) for order in (1, 2, 3)]
    # Both propensities p solve p² = total p - product. The means of p² and p³ over all persons are therefore
    # m2 = total m1 - product and m3 = total m2 - product m1. These two equations give total and product.
    total = (m3 - m1 * m2) / (m2 - m1**2)         # low + high
    product = total * m1 - m2                     # low * high
    root = np.sqrt(total**2 / 4 - product)
    low, high = total / 2 - root, total / 2 + root
    return low, high, (m1 - low) / (high - low)


def uses_in_continuum(m, a, b):
    """Share of persons with 0, 1, ..., m uses in m spells if the propensities follow Beta(a, b)."""
    return st.betabinom.pmf(np.arange(m + 1), m, a, b)


def uses_with_two_types(m, low, high, share_high):
    """Share of persons with 0, 1, ..., m uses in m spells if there are two types."""
    uses = np.arange(m + 1)
    return (1 - share_high) * st.binom.pmf(uses, m, low) + share_high * st.binom.pmf(uses, m, high)


def persons_needed(p_continuum, p_types):
    """Persons the likelihood-ratio test needs to tell two different distributions apart.

    The continuum is the null hypothesis: at most 5% false positives (types found in a continuum) and 80% power.
    """
    log_ratio = np.log(p_types / p_continuum)
    mean_0, mean_1 = (p_continuum * log_ratio).sum(), (p_types * log_ratio).sum()
    sd_0 = np.sqrt((p_continuum * (log_ratio - mean_0)**2).sum())
    sd_1 = np.sqrt((p_types * (log_ratio - mean_1)**2).sum())
    z_error, z_power = st.norm.ppf(0.95), st.norm.ppf(0.80)
    return ((z_error * sd_0 + z_power * sd_1) / (mean_1 - mean_0))**2


def jaccard(a, b):
    """Persons in both groups divided by the persons in at least one of them (a, b: True or False per person)."""
    return (a & b).sum() / (a | b).sum()


def squared_distances(X, centres):
    """Squared distance of every row of X to every centre."""
    distance = np.zeros((len(X), len(centres)))
    for j, centre in enumerate(centres):
        distance[:, j] = ((X - centre)**2).sum(axis=1)
    return distance.round(9)                      # so that equal distances stay equal


def starting_centres(X, weight, k, rng):
    """k-means++: a random first centre, then rows far away from the centres chosen so far."""
    centres = [X[rng.choice(len(X), p=weight / weight.sum())]]
    while len(centres) < k:
        p = weight * squared_distances(X, np.array(centres)).min(axis=1)
        centres.append(X[rng.choice(len(X), p=p / p.sum())])
    return np.array(centres, dtype=float)


def move_centres(X, weight, centres):
    """One run of k-means from these centres: the cluster of every row and the sum of its squared distances."""
    cluster = np.full(len(X), -1)
    while True:
        distance = squared_distances(X, centres)
        nearest = distance.argmin(axis=1)
        if (nearest == cluster).all():            # nobody changes the cluster any more
            return cluster, (weight * distance.min(axis=1)).sum()
        cluster = nearest
        for j in range(len(centres)):
            if (cluster == j).any():
                centres[j] = np.average(X[cluster == j], axis=0, weights=weight[cluster == j])


def k_means(X, weight, k, rng, n_starts=50):
    """Cluster 0, ..., k - 1 of every row of X: the best of n_starts random starts."""
    smallest = np.inf
    for start in range(n_starts):
        cluster, inertia = move_centres(X, weight, starting_centres(X, weight, k, rng))
        if inertia < smallest - 1e-9:
            smallest, best = inertia, cluster
    return best


def share_with_both(a, b, rho):
    """P(Z1 <= a and Z2 <= b) for two standard normal variables with correlation rho."""
    def density(z):
        return st.norm.pdf(z) * st.norm.cdf((b - rho * z) / np.sqrt(1 - rho**2))
    return quad(density, -np.inf, a, epsabs=1e-12)[0]


def tetrachoric_correlation(p1, p2, p_both):
    """Correlation of two hidden normal variables behind two yes/no answers.

    p1 and p2 are the shares of yes, p_both is the share with yes in both answers.
    """
    if p_both >= min(p1, p2):
        return 1.0                                # one answer never occurs without the other
    if p_both <= max(0, p1 + p2 - 1):
        return -1.0
    a, b = st.norm.ppf(p1), st.norm.ppf(p2)

    def difference(rho):
        return share_with_both(a, b, rho) - p_both
    return brentq(difference, -0.99999, 0.99999, xtol=1e-12)


# ----------------------------------------------------------------------------------------------------
# Task 3: order of care (Section 4.4.4)
# ----------------------------------------------------------------------------------------------------

def order_limits(n_first, b_first, same_month):
    """Smallest and largest possible share of illnesses with the non-biomedical source first (Eq. 4.4).

    Numbers of illnesses with both kinds of care. n_first: non-biomedical source in an earlier month, b_first:
    biomedical care in an earlier month, same_month: both in the same month.
    """
    n = n_first + b_first + same_month
    return n_first / n, (n_first + same_month) / n


def crossing_probability(days, width):
    """Probability that a wait of `days` crosses a boundary of a calendar with cells of `width` days."""
    return np.minimum(1, np.asarray(days, dtype=float) / width)


def odds_ratio(a, b, c, d):
    """Odds ratio (a / b) / (c / d) of a two by two table."""
    return a * d / (b * c)


def odds_ratio_with_missing_months(a, b, c, d, r):
    """Odds ratio if months without biomedical care (b and d) are recorded only r times as often as the others.

    We count all missing months as months with neither source (d). This raises the odds ratio the most.
    """
    missing = (b + d) * (1 / r - 1)
    return odds_ratio(a, b, c, d + missing)


def expected_overlap(beta, exposed, unexposed, uses):
    """Expected number of months with both sources of one person at the log odds ratio beta.

    The person has `exposed` months with a non-biomedical source and `unexposed` months without one, and
    used biomedical care in `uses` of them. j of these uses fall into exposed months with a probability
    proportional to C(exposed, j) C(unexposed, uses - j) exp(beta j).
    """
    j = np.arange(max(0, uses - unexposed), min(exposed, uses) + 1)
    p = comb(exposed, j) * comb(unexposed, uses - j) * np.exp(beta * j)
    return (j * p).sum() / p.sum()


def odds_ratio_within_persons(both, exposed, unexposed, uses, weight=None):
    """Odds ratio that only compares months of the same person (conditional maximum likelihood).

    For each person: months with both sources, months with and without a non-biomedical source, and months
    with biomedical care. At the best estimate the expected number of months with both sources is the
    observed one. weight: how often each person is drawn.
    """
    if weight is None:
        weight = np.ones(len(both))

    def difference(beta):
        expected = [expected_overlap(beta, e, u, m) for e, u, m in zip(exposed, unexposed, uses)]
        return (weight * (both - np.array(expected))).sum()
    return np.exp(brentq(difference, -20, 20))


def longer_wait_probability(days, exposed, sites, weight=None):
    """Probability that somebody with a non-biomedical source (exposed = 1) waited longer than somebody without one.

    We compare only people of the same site. Equal waits count one half. weight: how often each person is
    drawn, one row per redraw.
    """
    if weight is None:
        weight = np.ones(len(days))
    points = pairs = 0
    for site in np.unique(sites):
        yes, no = (sites == site) & (exposed == 1), (sites == site) & (exposed == 0)
        won, compared = count_pairs(days[yes], days[no], weight[..., yes], weight[..., no])
        points, pairs = points + won, pairs + compared
    return points / pairs
