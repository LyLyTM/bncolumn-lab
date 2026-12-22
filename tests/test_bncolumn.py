import random
import unittest
from fractions import Fraction as F

from bncolumn.core import (Instance, Pricing, PRICERS, column_generation,
                           integer_optimum, is_submodular, is_supermodular,
                           pool_size, price_dca_penalty, price_exact,
                           price_local, solve_lp, subsets_of)


def random_pricing(inst, i, seed):
    rng = random.Random(seed)
    cuts = []
    for _ in range(4):
        others = rng.sample([j for j in range(inst.n) if j != i],
                            rng.randint(1, 3))
        cuts.append((frozenset([i] + others), F(rng.randint(0, 4), 2)))
    return Pricing(inst, i, alpha=F(rng.randint(0, 8), 2), cuts=cuts)


class TestStructure(unittest.TestCase):
    def test_penalty_families(self):
        g = Instance(5, family="gaussian", lam=F(1, 2), seed=0)
        m = Instance(5, family="multinomial", lam=F(1, 2), r=F(2), seed=0)
        self.assertEqual(g.penalty(frozenset({1, 2, 3})), F(3, 2))
        self.assertEqual(m.penalty(frozenset({1, 2, 3})), F(7, 2))
        self.assertEqual(m.penalty(frozenset()), F(0))

    def test_coverage_components_submodular(self):
        inst = Instance(7, seed=0, n_fit=10, n_conf=6)
        cand = inst.candidates(3)
        self.assertTrue(is_submodular(lambda S: inst.fit_cov[3][S], cand)[0])
        self.assertTrue(is_submodular(lambda S: inst.conf_cov[3][S], cand)[0])

    def test_gaussian_subtracted_submodular_multinomial_not(self):
        g = Instance(7, family="gaussian", seed=0, n_fit=10, n_conf=6)
        m = Instance(7, family="multinomial", lam=F(1, 8), r=F(3),
                     seed=0, n_fit=10, n_conf=6)
        self.assertTrue(is_submodular(
            lambda S: g.subtracted(3, S), g.candidates(3))[0])
        ok, viol = is_submodular(lambda S: m.subtracted(3, S),
                                 m.candidates(3))
        self.assertFalse(ok)
        self.assertGreater(viol, 0)

    def test_score_neither_sub_nor_super(self):
        for fam, kw in [("gaussian", {}),
                        ("multinomial", {"lam": F(1, 8), "r": F(3)})]:
            inst = Instance(7, family=fam, seed=0, n_fit=10, n_conf=6, **kw)
            cand = inst.candidates(3)
            self.assertFalse(is_submodular(
                lambda S: inst.score(3, S), cand)[0])
            self.assertFalse(is_supermodular(
                lambda S: inst.score(3, S), cand)[0])

    def test_noise_breaks_submodularity(self):
        inst = Instance(8, seed=0, n_fit=10, n_conf=6, noise=F(1))
        ok, viol = is_submodular(lambda S: inst.subtracted(4, S),
                                 inst.candidates(4))
        # subtracted() itself has no noise; score does
        ok2, viol2 = is_submodular(lambda S: inst.score(4, S),
                                   inst.candidates(4))
        self.assertTrue(ok)
        self.assertFalse(ok2)
        self.assertGreater(viol2, 0)


class TestLP(unittest.TestCase):
    def test_lp_equality(self):
        x, obj, alpha, y = solve_lp([F(3), F(2)],
                                    [([F(1), F(1)], F(1))], [])
        self.assertEqual((x, obj), ([F(1), F(0)], F(3)))
        self.assertEqual(alpha, [F(3)])

    def test_lp_ge_row(self):
        x, obj, alpha, y = solve_lp(
            [F(3), F(2)], [([F(1), F(1)], F(1))],
            [([F(0), F(1)], F(1, 4))])
        self.assertEqual(x, [F(3, 4), F(1, 4)])
        self.assertEqual(obj, F(11, 4))
        # reduced costs c - alpha*a_eq - y*a_ge <= 0, equality if x > 0
        for j in range(2):
            rc = [F(3), F(2)][j] - alpha[0] - y[0] * [F(0), F(1)][j]
            self.assertLessEqual(rc, 0)
            if x[j] > 0:
                self.assertEqual(rc, 0)

    def test_lp_infeasible_and_unbounded(self):
        self.assertIsNone(solve_lp([F(1)], [([F(1)], F(1))],
                                   [([F(1)], F(2))]))
        self.assertIsNone(solve_lp([F(1)], [], [([F(1)], F(1))]))


class TestPricing(unittest.TestCase):
    def test_exact_dominates_heuristics(self):
        for fam, kw in [("gaussian", {"lam": F(1, 4)}),
                        ("multinomial", {"lam": F(1, 8), "r": F(3)})]:
            inst = Instance(9, family=fam, seed=1, n_fit=12, n_conf=7, **kw)
            for i in (0, 4, 8):
                vals = {name: fn(random_pricing(inst, i, 40 + i))[1]
                        for name, fn in PRICERS.items()}
                for name, v in vals.items():
                    self.assertLessEqual(v, vals["exact"], (fam, name))

    def test_dca_penalty_exact_for_gaussian(self):
        inst = Instance(9, family="gaussian", lam=F(1, 4), seed=2,
                         n_fit=12, n_conf=7)
        for i in range(9):
            pr = random_pricing(inst, i, 90 + i)
            self.assertEqual(price_dca_penalty(pr)[1],
                             price_exact(random_pricing(inst, i, 90 + i))[1])

    def test_dca_penalty_can_miss_multinomial(self):
        inst = Instance(10, family="multinomial", lam=F(1, 8), r=F(3),
                         seed=0, n_fit=14, n_conf=8)
        gaps = []
        for i in range(10):
            exact = price_exact(random_pricing(inst, i, 1000 + i))[1]
            heur = price_dca_penalty(random_pricing(inst, i, 1000 + i))[1]
            gaps.append(exact - heur)
        self.assertTrue(any(g > 0 for g in gaps))

    def test_local_at_least_empty_and_full(self):
        inst = Instance(8, seed=3, n_fit=10, n_conf=6)
        pr = random_pricing(inst, 2, 7)
        _, v = price_local(pr)
        self.assertGreaterEqual(v, pr.value(frozenset()))
        self.assertGreaterEqual(
            v, pr.value(frozenset(inst.candidates(2))))

    def test_pricing_bonus_only_when_avoiding_cut(self):
        inst = Instance(6, seed=0)
        pr = Pricing(inst, 0, alpha=F(1),
                     cuts=[(frozenset({0, 1, 2}), F(5, 2))])
        self.assertEqual(pr.bonus(frozenset({3, 4})), F(5, 2))
        self.assertEqual(pr.bonus(frozenset({1})), F(0))
        self.assertEqual(pr.value(frozenset({3})),
                         inst.score(0, frozenset({3})) - 1 + F(5, 2))


class TestColumnGeneration(unittest.TestCase):
    def test_exact_cg_bound_and_integer_recovery(self):
        for fam, kw in [("gaussian", {"lam": F(1, 4)}),
                        ("multinomial", {"lam": F(1, 8), "r": F(3)})]:
            for seed in range(3):
                inst = Instance(7, family=fam, seed=seed,
                                n_fit=10, n_conf=6, **kw)
                cg = column_generation(inst, "exact")
                opt, _ = integer_optimum(inst)
                cint, _ = integer_optimum(inst, cg["columns"])
                self.assertTrue(cg["certified"])
                self.assertGreaterEqual(cg["bound"], opt)
                self.assertEqual(cint, opt)
                self.assertLess(cg["n_columns"], pool_size(7))

    def test_heuristic_cg_bound_not_valid_multinomial(self):
        # dca_pen pricing stops early: restricted-master value falls below
        # the true integer optimum, so it is not an upper bound at all.
        found = False
        for seed in range(6):
            inst = Instance(7, family="multinomial", lam=F(1, 8), r=F(3),
                            seed=seed, n_fit=10, n_conf=6)
            cg = column_generation(inst, "dca_pen")
            opt, _ = integer_optimum(inst)
            self.assertFalse(cg["certified"])
            if cg["bound"] < opt:
                found = True
        self.assertTrue(found)

    def test_gaussian_dca_pen_cg_recovers_optimum(self):
        for seed in range(3):
            inst = Instance(7, family="gaussian", lam=F(1, 4), seed=seed,
                            n_fit=10, n_conf=6)
            cg = column_generation(inst, "dca_pen")
            opt, _ = integer_optimum(inst)
            cint, _ = integer_optimum(inst, cg["columns"])
            self.assertEqual(cint, opt)
            self.assertEqual(cg["bound"], opt)

    def test_integer_optimum_is_acyclic(self):
        inst = Instance(8, seed=4, n_fit=12, n_conf=7)
        total, choice = integer_optimum(inst)
        # Kahn topological check
        remaining = set(range(8))
        while remaining:
            sources = [i for i in remaining if not (choice[i] & remaining)]
            self.assertTrue(sources)
            remaining.remove(sources[0])
        self.assertEqual(total, sum((inst.score(i, choice[i])
                                     for i in range(8)), F(0)))

    def test_cluster_constraint_holds_for_optimum(self):
        inst = Instance(7, seed=5, n_fit=10, n_conf=6)
        _, choice = integer_optimum(inst)
        for size in range(2, 8):
            for C in subsets_of(range(7)):
                if len(C) == size:
                    lhs = sum(1 for i in C if not (choice[i] & C))
                    self.assertGreaterEqual(lhs, 1)

    def test_pool_size(self):
        self.assertEqual(pool_size(6), 192)
        self.assertEqual(pool_size(10), 5120)


if __name__ == "__main__":
    unittest.main()
