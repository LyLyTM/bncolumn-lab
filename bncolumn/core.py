"""Column generation for Bayesian network structure learning, exact small model.

Explicit reconstruction of the mechanism in arXiv:2612.34740 (abstract only):
score-based BNSL as an integer program over exponentially many parent-set
columns, columns generated on demand, and a pricing subproblem whose objective
is a difference of submodular functions, attacked heuristically (DCA-style
linearisation / local search) or exactly (here: exhaustive over parent sets).

Model (all arithmetic exact Fraction):
- n variables.  For node i and parent set S (subset of V \\ {i}) the local
  score is  score_i(S) = A_i(S) - C_i(S) - B(S)  where
    A_i = coverage of "fit" factors (submodular),
    C_i = coverage of "confounder" factors (submodular),
    B   = l0 penalty: Gaussian family B = lam*|S| (modular),
          multinomial family B = lam*(r^|S| - 1) (supermodular, parameter
          count grows multiplicatively in the parents).
  So the Gaussian score is an explicit difference of submodular functions
  A - (C + B); the multinomial penalty breaks submodularity of the
  subtracted part, which is exactly where DCA-style pricing can stall.
- Master problem: choose one parent-set column per node, acyclicity via
  cluster constraints  sum_{i in C} sum_{S cap C = empty} x_{i,S} >= 1
  for every subset C, |C| >= 2 (a DAG restricted to C has a source).
  LP relaxation solved exactly (Fraction simplex, Bland's rule); cluster
  constraints are added as cuts by separation (branch-price-and-cut flavour,
  without the branching).  Pricing uses the LP duals:
    rc_i(S) = score_i(S) - alpha_i + sum_{C ni i, S cap C = empty} y_C.
- Integer optimum by subset DP over all parent sets (oracle), and over the
  generated columns only (what column generation actually delivers).
"""
from fractions import Fraction
from itertools import combinations
import random

F = Fraction


def subsets_of(items):
    items = list(items)
    for k in range(len(items) + 1):
        for comb in combinations(items, k):
            yield frozenset(comb)


def mask_of(s):
    m = 0
    for j in s:
        m |= 1 << j
    return m


def set_of(mask, n):
    return frozenset(j for j in range(n) if mask >> j & 1)


class Instance:
    """Local scores for one BNSL instance."""

    def __init__(self, n, family="gaussian", lam=F(1, 2), seed=0,
                 r=F(2), n_fit=6, n_conf=3, noise=F(0)):
        assert family in ("gaussian", "multinomial")
        self.n, self.family, self.lam, self.r = n, family, lam, r
        rng = random.Random(seed)
        # planted order 0..n-1, planted parents are earlier nodes
        self.planted = {}
        for i in range(n):
            self.planted[i] = frozenset(
                j for j in range(i) if rng.random() < 0.45)
        self.fit = {}   # i -> list of (weight, cover frozenset)
        self.conf = {}
        for i in range(n):
            cand = [j for j in range(n) if j != i]
            fit = []
            for _ in range(n_fit):
                cover = frozenset(
                    j for j in cand
                    if rng.random() < (0.55 if j in self.planted[i] else 0.15))
                fit.append((F(rng.randint(1, 5), 2), cover))
            conf = []
            for _ in range(n_conf):
                cover = frozenset(j for j in cand if rng.random() < 0.35)
                conf.append((F(rng.randint(1, 3), 2), cover))
            self.fit[i], self.conf[i] = fit, conf
        self.noise = {}
        if noise:
            for i in range(n):
                for S in subsets_of(j for j in range(n) if j != i):
                    self.noise[(i, S)] = F(rng.randint(-4, 4), 4) * noise
        self._score = {}
        self.fit_cov = {}
        self.conf_cov = {}
        for i in range(n):
            cand = [j for j in range(n) if j != i]
            pos = {j: k for k, j in enumerate(cand)}
            # factor-incidence bitmask per candidate, coverage via subset DP
            tables = []
            for factors in (self.fit[i], self.conf[i]):
                inc = [0] * len(cand)
                for fi, (w, cover) in enumerate(factors):
                    for j in cover:
                        inc[pos[j]] |= 1 << fi
                wsum = {0: F(0)}
                ormask = [0] * (1 << len(cand))
                cov = [F(0)] * (1 << len(cand))
                for mask in range(1, 1 << len(cand)):
                    low = mask & -mask
                    bit = low.bit_length() - 1
                    ormask[mask] = ormask[mask ^ low] | inc[bit]
                    fm = ormask[mask]
                    if fm not in wsum:
                        wsum[fm] = sum((factors[fi][0]
                                        for fi in range(len(factors))
                                        if fm >> fi & 1), F(0))
                    cov[mask] = wsum[fm]
                tables.append(cov)
            self.fit_cov[i] = {}
            self.conf_cov[i] = {}
            for mask in range(1 << len(cand)):
                S = frozenset(cand[k] for k in range(len(cand))
                              if mask >> k & 1)
                self.fit_cov[i][S] = tables[0][mask]
                self.conf_cov[i][S] = tables[1][mask]
                self._score[(i, S)] = (tables[0][mask] - tables[1][mask]
                                       - self.penalty(S)
                                       + self.noise.get((i, S), F(0)))

    def coverage(self, factors, S):
        return sum((w for w, cover in factors if S & cover), F(0))

    def penalty(self, S):
        if self.family == "gaussian":
            return self.lam * len(S)
        return self.lam * (self.r ** len(S) - 1)

    def _raw_score(self, i, S):
        return (self.coverage(self.fit[i], S)
                - self.coverage(self.conf[i], S)
                - self.penalty(S)
                + self.noise.get((i, S), F(0)))

    def score(self, i, S):
        return self._score[(i, frozenset(S))]

    def subtracted(self, i, S):
        """D_i(S) = C_i(S) + B(S): the part DCA linearises."""
        return self.coverage(self.conf[i], S) + self.penalty(S)

    def candidates(self, i):
        return [j for j in range(self.n) if j != i]


def is_submodular(fn, universe):
    """Exhaustive diminishing-returns check; returns (ok, n_violations)."""
    universe = list(universe)
    viol = 0
    for S in subsets_of(universe):
        for a in universe:
            if a in S:
                continue
            for b in universe:
                if b in S or b == a:
                    continue
                # marginal of a at S must be >= marginal at S + {b}
                if fn(S | {a}) - fn(S) < fn(S | {a, b}) - fn(S | {b}):
                    viol += 1
    return viol == 0, viol


def is_supermodular(fn, universe):
    ok, viol = is_submodular(lambda S: -fn(S), universe)
    return ok, viol


# ---------------------------------------------------------------- pricing

class Pricing:
    """rc_i(S) = score_i(S) - alpha + sum_C y_C * [S cap C = empty]."""

    def __init__(self, inst, i, alpha=F(0), cuts=()):
        # cuts: iterable of (C frozenset, y Fraction) with i in C, y >= 0
        self.inst, self.i, self.alpha = inst, i, alpha
        self.cuts = [(frozenset(C), y) for C, y in cuts if y > 0]
        self.evals = 0
        self._cache = {}

    def value(self, S):
        S = frozenset(S)
        if S in self._cache:
            return self._cache[S]
        self.evals += 1
        v = self.inst.score(self.i, S) - self.alpha
        for C, y in self.cuts:
            if not (S & C):
                v += y
        self._cache[S] = v
        return v

    def bonus(self, S):
        return sum((y for C, y in self.cuts if not (S & C)), F(0))


def price_exact(pr):
    cand = pr.inst.candidates(pr.i)
    best_S, best_v = None, None
    for S in subsets_of(cand):
        v = pr.value(S)
        if best_v is None or v > best_v:
            best_S, best_v = S, v
    return best_S, best_v


def _neighbours(cand, S):
    for j in cand:
        yield S ^ {j}                      # add / drop
    for j in cand:
        if j in S:
            for k in cand:
                if k not in S:
                    yield (S - {j}) | {k}  # swap


def price_local(pr, starts=None):
    """Greedy + add/drop/swap local search (multi-start)."""
    cand = pr.inst.candidates(pr.i)
    if starts is None:
        starts = [frozenset(), frozenset(cand)]
        # greedy start
        S, v = frozenset(), pr.value(frozenset())
        improved = True
        while improved:
            improved = False
            for j in cand:
                if j not in S:
                    tv = pr.value(S | {j})
                    if tv > v:
                        S, v = S | {j}, tv
                        improved = True
        starts.append(S)
    best_S, best_v = None, None
    for start in starts:
        S, v = frozenset(start), pr.value(start)
        improved = True
        while improved:
            improved = False
            for T in _neighbours(cand, S):
                tv = pr.value(T)
                if tv > v:
                    S, v, improved = T, tv, True
                    break
        if best_v is None or v > best_v:
            best_S, best_v = S, v
    return best_S, best_v


def price_dca(pr, exact_subproblem=True, start=None, max_iter=50):
    """DCA-style: linearise subtracted part D_i - bonus at current S,
    maximise A_i(S) - <g, S> (exactly by exhaustion, or locally)."""
    inst, i = pr.inst, pr.i
    cand = inst.candidates(i)

    def subtracted(S):
        return inst.subtracted(i, S) - pr.bonus(S)

    starts = [frozenset(), frozenset(cand)] if start is None else [frozenset(start)]
    best_S, best_v = None, None
    for start_S in starts:
        S, v = _dca_run(pr, subtracted, start_S, max_iter, exact_subproblem)
        if best_v is None or v > best_v:
            best_S, best_v = S, v
    return best_S, best_v


def _dca_run(pr, subtracted, S, max_iter, exact_subproblem):
    inst, i = pr.inst, pr.i
    cand = inst.candidates(i)
    seen = {S}
    best_S, best_v = S, pr.value(S)
    for _ in range(max_iter):
        base = subtracted(S)
        g = {}
        for j in cand:
            if j in S:
                g[j] = base - subtracted(S - {j})
            else:
                g[j] = subtracted(S | {j}) - base

        def sub_value(T):
            pr.evals += 1
            return inst.fit_cov[i][frozenset(T)] - sum((g[j] for j in T), F(0))

        if exact_subproblem:
            T = max(subsets_of(cand), key=sub_value)
        else:
            T, tv = S, sub_value(S)
            improved = True
            while improved:
                improved = False
                for U in _neighbours(cand, T):
                    uv = sub_value(U)
                    if uv > tv:
                        T, tv, improved = U, uv, True
                        break
        if pr.value(T) > best_v:
            best_S, best_v = T, pr.value(T)
        if T == S or T in seen:
            break
        seen.add(T)
        S = T
    return best_S, best_v


def price_dca_penalty(pr, multi_cardinality=False, max_iter=50):
    """Linearise only the l0 penalty B (marginal price g per parent),
    keep fit - confounder + cut bonus exact in the subproblem.
    Gaussian B is modular, so one exact subproblem solve is exact pricing;
    multinomial B is exponential in |S|, so the linear price depends
    violently on the cardinality it was linearised at."""
    inst, i = pr.inst, pr.i
    cand = inst.candidates(i)
    starts = range(len(cand) + 1) if multi_cardinality else [0]
    best_S, best_v = None, None
    for k0 in starts:
        # marginal penalty price at cardinality k0
        g = inst.lam if inst.family == "gaussian" else \
            inst.lam * (inst.r ** (k0 + 1) - inst.r ** k0)
        S, seen = frozenset(), set()
        for _ in range(max_iter):
            def sub(T):
                pr.evals += 1
                T = frozenset(T)
                return (inst.fit_cov[i][T] - inst.conf_cov[i][T]
                        + pr.bonus(T) - g * len(T) - pr.alpha)
            T = max(subsets_of(cand), key=sub)
            v = pr.value(T)
            if best_v is None or v > best_v:
                best_S, best_v = T, v
            if T in seen:
                break
            seen.add(T)
            S = T
            k = len(S)
            g = inst.lam if inst.family == "gaussian" else \
                inst.lam * (inst.r ** (k + 1) - inst.r ** k)
    return best_S, best_v


PRICERS = {
    "exact": price_exact,
    "local": price_local,
    "dca_exact": lambda pr: price_dca(pr, exact_subproblem=True),
    "dca_local": lambda pr: price_dca(pr, exact_subproblem=False),
    "dca_pen": lambda pr: price_dca_penalty(pr),
    "dca_pen_multi": lambda pr: price_dca_penalty(pr, multi_cardinality=True),
}


# ---------------------------------------------------------------- exact LP

def solve_lp(c, eq_rows, ge_rows):
    """max c.x  s.t. eq_rows: (a, b) a.x = b;  ge_rows: (a, b) a.x >= b; x >= 0.

    Exact Fraction simplex with Bland's rule (two-phase dictionary form).
    Returns (x list, objective, duals_eq list, duals_ge list) or None if
    infeasible/unbounded.  Dual sign convention: reduced cost of variable j
    is c_j - sum_eq dual*a_j - sum_ge dual*a_j, dual_ge >= 0 at optimum...
    (verified in tests against the pricing convention used by CG below,
    where ge rows are cluster constraints and rc gets +y_C*[column hits C],
    i.e. dual_ge as returned here is negated; see column_generation.)
    """
    n = len(c)
    rows = [(list(a), b, "eq") for a, b in eq_rows] + \
           [(list(a), b, "ge") for a, b in ge_rows]
    m = len(rows)
    # standard form variables: x (n), surplus for ge rows, artificials (m)
    surplus_id = {}
    nxt = n
    for idx, (_, _, kind) in enumerate(rows):
        if kind == "ge":
            surplus_id[idx] = nxt
            nxt += 1
    art0 = nxt
    N = art0 + m
    # dictionary: basic vars rows[i], x_basic = rhs[i] - sum_j T[i][j] x_j
    # (nonbasic j only; basic columns kept zero)
    T = [[F(0)] * N for _ in range(m)]
    rhs = [F(0)] * m
    basis = [0] * m
    for i, (a, b, kind) in enumerate(rows):
        sign = F(1)
        if b < 0:
            sign = F(-1)
        rhs[i] = sign * b
        for j in range(n):
            T[i][j] = sign * a[j]
        if kind == "ge":
            T[i][surplus_id[i]] = -sign
        basis[i] = art0 + i
    in_basis = [False] * N
    for bv in basis:
        in_basis[bv] = True

    def pivot(obj, enter, leave_row):
        piv = T[leave_row][enter]
        leave_var = basis[leave_row]
        inv = F(1) / piv
        new_row = [v * inv for v in T[leave_row]]
        new_rhs = rhs[leave_row] * inv
        new_row[enter] = F(0)
        new_row[leave_var] = inv
        for i in range(m):
            if i == leave_row:
                continue
            factor = T[i][enter]
            if factor:
                rhs[i] -= factor * new_rhs
                Ti = T[i]
                for j in range(N):
                    if new_row[j]:
                        Ti[j] -= factor * new_row[j]
                Ti[enter] = F(0)
        factor = obj[enter]
        if factor:
            obj_val[0] += factor * new_rhs
            for j in range(N):
                if new_row[j]:
                    obj[j] -= factor * new_row[j]
            obj[enter] = F(0)
        T[leave_row] = new_row
        rhs[leave_row] = new_rhs
        basis[leave_row] = enter
        in_basis[leave_var] = False
        in_basis[enter] = True

    def run(obj, banned):
        # maximise obj_val + sum_j obj[j] x_j over nonbasic j (Bland)
        while True:
            enter = None
            for j in range(N):
                if not in_basis[j] and j not in banned and obj[j] > 0:
                    enter = j
                    break
            if enter is None:
                return True
            leave_row, best_ratio = None, None
            for i in range(m):
                if T[i][enter] > 0:
                    ratio = rhs[i] / T[i][enter]
                    if (best_ratio is None or ratio < best_ratio
                            or (ratio == best_ratio
                                and basis[i] < basis[leave_row])):
                        leave_row, best_ratio = i, ratio
            if leave_row is None:
                return False  # unbounded
            pivot(obj, enter, leave_row)

    # phase I: maximise -sum artificials
    obj = [F(0)] * N
    obj_val = [F(0)]
    for i in range(m):
        obj_val[0] -= rhs[i]
        for j in range(N):
            obj[j] += T[i][j]
    for bv in basis:
        obj[bv] = F(0)
    if not run(obj, banned=set()):
        return None
    if obj_val[0] < 0:
        return None  # infeasible
    # drive artificials out of the basis
    for i in range(m):
        if basis[i] >= art0:
            for j in range(art0):
                if not in_basis[j] and T[i][j] != 0:
                    dummy = [F(0)] * N
                    pivot(dummy, j, i)
                    break
    # phase II: real objective, artificials banned from entering
    obj = [F(0)] * N
    obj_val = [F(0)]
    full_c = [F(0)] * N
    for j in range(n):
        full_c[j] = c[j]
    for i in range(m):
        cb = full_c[basis[i]]
        if cb:
            obj_val[0] += cb * rhs[i]
            for j in range(N):
                if T[i][j]:
                    obj[j] -= cb * T[i][j]
    for j in range(n):
        if not in_basis[j]:
            obj[j] += full_c[j]
    for bv in basis:
        obj[bv] = F(0)
    if not run(obj, banned=set(range(art0, N))):
        return None
    x = [F(0)] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = rhs[i]
    # duals: solve B^T y = c_B over standard-form rows (with sign flips)
    # Build B columns from original rows.
    def std_column(var):
        col = []
        for i, (a, b, kind) in enumerate(rows):
            sign = F(1) if b >= 0 else F(-1)
            if var < n:
                col.append(sign * a[var])
            elif var in surplus_id.values():
                col.append(-sign if surplus_id.get(i) == var else F(0))
            else:
                col.append(F(1) if art0 + i == var else F(0))
        return col

    Bcols = [std_column(bv) for bv in basis]
    cB = [full_c[bv] for bv in basis]
    # solve sum_i y_i * Bcols[k][i] = cB[k]
    A = [[Bcols[k][i] for i in range(m)] + [cB[k]] for k in range(m)]
    for col in range(m):
        piv = next((r for r in range(col, m) if A[r][col] != 0), None)
        if piv is None:
            continue
        A[col], A[piv] = A[piv], A[col]
        inv = F(1) / A[col][col]
        A[col] = [v * inv for v in A[col]]
        for r in range(m):
            if r != col and A[r][col]:
                factor = A[r][col]
                A[r] = [v - factor * w for v, w in zip(A[r], A[col])]
    y = [A[i][m] for i in range(m)]
    # undo row sign flips
    duals = []
    for i, (a, b, kind) in enumerate(rows):
        duals.append(y[i] if b >= 0 else -y[i])
    n_eq = len(eq_rows)
    return x, obj_val[0], duals[:n_eq], duals[n_eq:]


# ---------------------------------------------------------------- CG loop

def column_generation(inst, pricer="exact", max_iter=200):
    """Restricted master LP + cut separation + pricing.

    Returns dict with LP bound (valid upper bound only if pricing exact and
    loop converged), generated columns per node, cuts, iterations, and
    whether termination was certified by exact pricing.
    """
    n = inst.n
    columns = {i: {frozenset()} for i in range(n)}
    cuts = []          # list of frozenset C
    cut_set = set()
    price_fn = PRICERS[pricer]
    bound = None
    x = None
    col_list = []
    for iteration in range(1, max_iter + 1):
        col_list = [(i, S) for i in range(n) for S in sorted(
            columns[i], key=lambda S: (len(S), sorted(S)))]
        c = [inst.score(i, S) for i, S in col_list]
        eq_rows = []
        for i in range(n):
            eq_rows.append(([F(1) if ci == i else F(0)
                             for ci, _ in col_list], F(1)))
        ge_rows = []
        for C in cuts:
            ge_rows.append(([F(1) if (ci in C and not (S & C)) else F(0)
                             for ci, S in col_list], F(1)))
        sol = solve_lp(c, eq_rows, ge_rows)
        if sol is None:
            raise RuntimeError("master LP infeasible/unbounded")
        x, bound, alpha, y_ge = sol
        # solve_lp dual convention: rc = c - alpha - sum y_ge * a_ge.
        # Pricing convention wants rc = score - alpha + sum y_C [hit],
        # so y_C = -y_ge (y_ge <= 0 for >= rows in a max problem).
        y_cut = [-v for v in y_ge]
        # separation: violated cluster constraints
        xmap = dict(zip(col_list, x))
        added_cut = False
        worst = []
        for size in range(2, n + 1):
            for C in combinations(range(n), size):
                C = frozenset(C)
                if C in cut_set:
                    continue
                lhs = sum((xmap.get((i, S), F(0))
                           for i in C for S in columns[i]
                           if not (S & C)), F(0))
                if lhs < 1:
                    worst.append((lhs, C))
        worst.sort(key=lambda t: (t[0], sorted(t[1])))
        for lhs, C in worst[:3]:
            cuts.append(C)
            cut_set.add(C)
            added_cut = True
        if added_cut:
            continue
        # pricing
        added_col = False
        for i in range(n):
            node_cuts = [(C, y_cut[k]) for k, C in enumerate(cuts)
                         if i in C]
            pr = Pricing(inst, i, alpha=alpha[i], cuts=node_cuts)
            S, rc = price_fn(pr)
            if rc > 0 and S not in columns[i]:
                columns[i].add(S)
                added_col = True
        if not added_col:
            return {
                "bound": bound, "columns": columns, "cuts": cuts,
                "iterations": iteration, "certified": pricer == "exact",
                "x": xmap, "n_columns": sum(len(v) for v in columns.values()),
            }
    raise RuntimeError("column generation did not converge")


def integer_optimum(inst, columns=None):
    """Subset DP: best DAG score; columns=None means all parent sets."""
    n = inst.n
    # best[i][mask of allowed parents] via parent sets inside mask
    best_local = {}
    for i in range(n):
        cand = inst.candidates(i)
        allowed = (list(subsets_of(cand)) if columns is None
                   else list(columns[i]))
        for mask in range(1 << n):
            parents_allowed = set_of(mask, n)
            vals = [(inst.score(i, S), S) for S in allowed
                    if S <= parents_allowed]
            best_local[(i, mask)] = max(vals) if vals else (None, None)
    # DP over subsets: F[mask] = best score for nodes in mask (parents in mask)
    Fdp = {0: (F(0), {})}
    for mask in range(1, 1 << n):
        best = None
        for i in range(n):
            if not (mask >> i & 1):
                continue
            prev = mask ^ (1 << i)
            if prev not in Fdp or Fdp[prev][0] is None:
                continue
            val, S = best_local[(i, prev)]
            if val is None:
                continue
            total = Fdp[prev][0] + val
            if best is None or total > best[0]:
                choice = dict(Fdp[prev][1])
                choice[i] = S
                best = (total, choice)
        Fdp[mask] = best if best is not None else (None, {})
    total, choice = Fdp[(1 << n) - 1]
    return total, choice


def pool_size(n):
    return n * 2 ** (n - 1)
