"""Verify-then-explain filter for knowledge-graph explanations of ALS models.

A knowledge-graph explanation of a recommendation t for user u cites a fact f
("you liked other films with f") and, through it, the set S_f of u's liked items
that share f with t. The filter (Algorithm 2 of the paper) checks every
candidate fact against the fitted model before one is shown:

  1. for each candidate f, delete S_f from u's profile, re-solve u exactly with
     the item factors fixed (ridge fold-in), and record the relative loss of
     ranking margin d_f = (m0 - m_f) / m0, where the margin is the score of t
     minus the score of the N-th best other unseen item;
  2. keep f* = argmax_f d_f;
  3. build a selection-matched null: in each of B draws, take for every
     candidate a random set of liked items of size |S_f| and record the largest
     relative drop over the candidates;
  4. show f* only if d_{f*} exceeds the (1 - a) quantile of the B null maxima.

If no fact passes, the caller shows no property explanation (or an item-based
explanation whose effect has been checked). The recommender itself is not
changed. Cost: |C| * (1 + B) small linear solves per user.
"""
import numpy as np


def solve(model, items, ratings):
    """Exact fold-in of a profile: the user parameters (bias first if any)."""
    A, rhs, _, _, _ = model.foldin_system(items, ratings)
    return np.linalg.solve(A, rhs)


def margin(model, theta, t, seen, N):
    """Score of t minus the N-th best other unseen item (> 0: t is in the top-N)."""
    s = model.rank_scores(theta[model.off:]).copy()
    s[seen] = -np.inf
    st = s[t]
    s[t] = -np.inf
    nth = np.partition(-s, N - 1)[N - 1]
    return float(st + nth)


def relative_drop(model, items, ratings, removed, t, seen, N, m0):
    """Share of the margin m0 lost when `removed` is deleted, or None if nothing would be left."""
    keep = ~np.isin(items, np.asarray(removed, dtype=items.dtype))
    if keep.sum() < 1:
        return None
    return (m0 - margin(model, solve(model, items[keep], ratings[keep]), t, seen, N)) / m0


def verify_then_explain(model, items, ratings, t, candidates, B=20, a=0.05, N=10, rng=None,
                        like_threshold=4.0):
    """Run the filter for one user.

    model       fitted ALS / iALS model (rsbench.als), item factors are kept fixed
    items       the user's training items; ratings: their ratings
    t           the recommended item to be explained
    candidates  dict fact -> list of the user's liked items that share the fact with t
                (iteration order is the order in which the null is drawn)
    B, a        number of null draws and level; the fact is shown if its drop
                exceeds the (1 - a) quantile of the null maxima
    rng         numpy Generator (default: np.random.default_rng())

    Returns a dict with
      fact        the candidate with the largest exact drop (None if no candidate)
      shown       True if that fact passes the filter
      drop        its relative margin drop d_{f*}
      drops       {fact: relative drop} for every evaluated candidate
      null_max    the B null maxima
      threshold   the (1 - a) quantile of null_max
      percentile  share of null maxima below d_{f*}
    """
    items = np.asarray(items)
    ratings = np.asarray(ratings, float)
    rng = np.random.default_rng() if rng is None else rng
    seen = list(map(int, items))
    m0 = margin(model, solve(model, items, ratings), t, seen, N)
    liked = items[ratings >= like_threshold]
    drops, sizes = {}, []
    for f, S in candidates.items():
        d = relative_drop(model, items, ratings, S, t, seen, N, m0)
        if d is None:
            continue
        drops[f] = d
        sizes.append(len(S))
    out = {"fact": None, "shown": False, "drop": None, "drops": drops, "null_max": [],
           "threshold": None, "percentile": None, "margin0": m0}
    if not drops:
        return out
    best = max(drops, key=drops.get)
    null_max = []
    for _ in range(B):
        z = -np.inf
        for sz in sizes:
            pool = liked if len(liked) >= sz else items
            R = rng.choice(pool, sz, replace=False)
            d = relative_drop(model, items, ratings, R, t, seen, N, m0)
            if d is not None:
                z = max(z, d)
        null_max.append(z)
    thr = float(np.quantile(null_max, 1 - a))
    out.update(fact=best, drop=drops[best], null_max=null_max, threshold=thr,
               shown=bool(drops[best] > thr),
               percentile=float(np.mean(np.array(null_max) < drops[best])))
    return out
