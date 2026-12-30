"""python3 -m unittest : the tests in bounds.py, checked against random small cases."""
import itertools
import unittest

import torch

import bounds


def case(gen, pages=6, d=4, scale=1.0):
    f = lambda *s: torch.rand(*s, generator=gen, dtype=torch.float64)
    read = 2 * f(d) - 1
    low = scale * f(pages) * 10 ** (-3 * f(pages))
    return read, low, low * (1 + 3 * f(pages)), read + scale * (2 * f(pages, d) - 1), scale * f(pages) * .5


def off(z, m, v, read):
    y = (read + m @ v) / (1 + m.sum())
    return float((y - z).norm() / y.norm())


class Bounds(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(1)
        self.cases = [case(self.gen, scale=10 ** (1 - 3.5 * (i % 10) / 9)) for i in range(400)]

    def test_a_counterexample_is_allowed_and_really_misses(self):
        found = 0
        for read, low, high, c, r in self.cases:
            got = bounds.counterexample(read, low, high, c, r)
            if got:
                found += 1
                m, v = got
                self.assertTrue(bool((m >= low - 1e-12).all() and (m <= high + 1e-12).all()))
                self.assertTrue(bool(((v - c).norm(dim=1) <= r + 1e-9).all()))
                self.assertGreater(off(read, m, v, read), .1 - 1e-9)
        self.assertGreater(found, 50)
        self.assertLess(found, 350)

    def test_yes_from_the_shares_test_survives_random_answers_and_both_searches(self):
        yes = 0
        for read, low, high, c, r in self.cases:
            if not bounds.shares_test(read, low, high, c, r):
                continue
            yes += 1
            self.assertIsNone(bounds.counterexample(read, low, high, c, r))
            self.assertIsNone(bounds.counterexample_any_answer(read, low, high, c, r))
            for _ in range(20):
                m = torch.where(torch.rand(len(low), generator=self.gen) < .5, low, high)
                u = torch.randn(c.shape, generator=self.gen, dtype=torch.float64)
                self.assertLessEqual(off(read, m, c + r[:, None] * u / u.norm(dim=1, keepdim=True), read), .1 + 1e-9)
        self.assertGreater(yes, 50)

    def test_two_answers_rule_out_every_answer(self):
        found = 0
        for read, low, high, c, r in self.cases:
            got = bounds.counterexample_any_answer(read, low, high, c, r)
            if got:
                found += 1
                a, b = got
                self.assertGreater(float((a - b).norm()), .1 * float(a.norm() + b.norm()))
                self.assertIsNotNone(bounds.counterexample(read, low, high, c, r))  # so the plain average fails too
        self.assertGreater(found, 50)

    def test_furthest_weights_match_trying_every_choice(self):
        for read, low, high, c, r in self.cases[:60]:
            b = c[:, 0]
            m = bounds.furthest_weights(b[None], low[None], high[None])[0]
            every = [torch.where(torch.tensor(on), high, low) for on in itertools.product([True, False], repeat=len(low))]
            self.assertAlmostEqual(float(m @ b / m.sum()), max(float(x @ b / x.sum()) for x in every), places=12)

    def test_a_layer_that_only_turns_one_head_agrees_with_the_head(self):
        same = 0
        for read, low, high, c, r in self.cases:
            W = torch.linalg.qr(torch.randn(len(read), len(read), generator=self.gen, dtype=torch.float64))[0][None]
            one = bounds.layer_counterexample(W, read[None], c[None], r[None], low[None], high[None])
            same += one == (bounds.counterexample(read, low, high, c, r) is not None)
        self.assertGreaterEqual(same, len(self.cases) - 1)

    def test_exact_edges(self):
        """One dimension, one page: the largest safe weight is known, so 0.1% less must pass and 0.1% more must fail."""
        T = lambda x: torch.tensor(x, dtype=torch.float64)
        read, W = T([1.]), T([[[1.]]])
        for c, rad, one, both in ((2., 0., 1 / 8, 2 / 7), (1., 1., .1, .1 / .9)):
            for k in (.999, 1.001):
                for u, any_answer in ((one, False), (both, True)):
                    args = (read, T([0.]), T([u * k]), T([[c]]), T([rad]))
                    whole = (W, read[None], T([[[c]]]), T([[rad]]), T([[0.]]), T([[u * k]]))
                    look = bounds.counterexample_any_answer if any_answer else bounds.counterexample
                    self.assertEqual(look(*args) is not None, k > 1)
                    self.assertEqual(bounds.layer_counterexample(*whole, any_answer=any_answer), k > 1)
                    if not any_answer:
                        self.assertEqual(bounds.shares_test(*args), k < 1)

    def test_a_layer_weighs_its_heads(self):
        """Two heads, output y1 + 3 y2. Only the second has an unread page, whose largest safe weight is 4/23."""
        T = lambda x: torch.tensor(x, dtype=torch.float64)
        for k in (.999, 1.001):
            got = bounds.layer_counterexample(T([[[1.]], [[3.]]]), T([[1.], [1.]]), T([[[2.]], [[2.]]]), T([[0.], [0.]]),
                                              T([[0.], [0.]]), T([[0.], [4 / 23 * k]]))
            self.assertEqual(got, k > 1)

    def test_rounding_cannot_make_one_up(self):
        T = lambda x: torch.tensor(x, dtype=torch.float64)
        self.assertIsNone(bounds.counterexample(T([1., 0.]), T([1e160]), T([1e160]), T([[1., 0.]]), T([0.])))
        self.assertIsNone(bounds.counterexample(T([99.]), T([1.]), T([1.]), T([[101.]]), T([30.])))

    def test_fewest(self):
        for P in (1, 2, 7, 30):
            for k in range(P + 1):
                self.assertEqual(bounds.fewest(lambda i: i >= k, P), k)


class EightBits(unittest.TestCase):
    def test_the_true_weight_and_average_stay_inside(self):
        from check import eight_bits, from_eight_bits
        gen = torch.Generator().manual_seed(2)
        tight = 0
        for i in range(300):
            f = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)
            k, v, q = f(5, 16, 8) * f(1, 1, 8).exp(), f(5, 16, 3) + 3 * f(5, 1, 3), 10 ** (i % 4 - 1) * f(8)
            k8, half = eight_bits(k)
            self.assertTrue(bool(((k8 - k).abs() <= half[:, None] * (1 + 1e-9) + 1e-12).all()))
            mean = v.mean(1)
            off = (v - mean[:, None]).norm(dim=2)
            top = (k8 @ q).max()  # as in check.py, scores are counted from the highest one
            lo, hi, r = from_eight_bits(k8 @ q - top, half @ q.abs(), off.norm(dim=1), off.amax(1))
            self.assertTrue(bool(torch.isfinite(torch.stack([lo, hi, r])).all()))
            for true in (k, k8 + half[:, None] * q.sign(), k8 - half[:, None] * q.sign(),
                         k8 + half[:, None] * q.sign() * (f(5, 16, 1) > 0).double().mul(2).sub(1)):  # any keys with this copy
                S = (true @ q - top).exp().sum(1)
                far = (((true @ q).softmax(1)[..., None] * v).sum(1) - mean).norm(dim=1)
                self.assertTrue(bool((lo <= S * (1 + 1e-9)).all() and (S <= hi * (1 + 1e-9)).all()))
                self.assertTrue(bool((far <= r + 1e-9).all()))
            tight += int((r < off.amax(1)).sum())
        self.assertGreater(tight, 300)

    def test_the_worst_keys_come_close_to_the_bound(self):
        from check import from_eight_bits
        v = torch.tensor([1.0, -1.0] * 8, dtype=torch.float64)  # equal scores in the copy, errors that all favour one side
        for rad in (.01, .1, .3, 1.0):
            rad = torch.tensor([rad], dtype=torch.float64)
            _, _, r = from_eight_bits(torch.zeros(1, 16, dtype=torch.float64), rad, torch.tensor([4.0]), torch.tensor([1.0]))
            far = float((v * rad).softmax(0) @ v)
            self.assertLessEqual(far, float(r))
            self.assertGreater(far, .8 * float(r))

    def test_the_check_survives_pages_with_almost_no_weight(self):
        from check import holds_average
        gen = torch.Generator().manual_seed(3)
        v = torch.randn(400, 8, 128, generator=gen, dtype=torch.float64) * 2
        for low in (0, -380, -1100):  # a real layer has both kinds: weights whose square has no digits left, and weights that round to 0
            a = low + 3 * torch.randn(400, 8, generator=gen, dtype=torch.float64)
            centre = v.mean(1)
            distance = ((a.softmax(1)[..., None] * v).sum(1) - centre).norm(dim=1)
            self.assertTrue(holds_average(a, v, centre, distance))
            short = distance.clone()
            short[7] *= .999
            self.assertFalse(holds_average(a, v, centre, short))

    def test_rounding_and_huge_errors(self):
        from check import eight_bits, from_eight_bits
        k = 1000 + 1e-3 * torch.randn(50, 8, 16, generator=torch.Generator().manual_seed(4))  # 32 bits, large and close together
        copy, off = eight_bits(k)
        self.assertTrue(bool(((k - copy).abs() <= off[:, None]).all()))
        for rad in (1.0, 360.0, 800.0):  # a page whose values are all equal has no doubt about its average
            r = from_eight_bits(torch.zeros(1, 8), torch.tensor([rad]), torch.zeros(1), torch.zeros(1))[2]
            self.assertEqual(float(r), 0)

    def test_closing_pages_together(self):
        from check import together
        need = torch.rand(100, generator=torch.Generator().manual_seed(5))
        opened = need > .3
        for passes in (lambda o: True, lambda o: bool(o[need > .8].all()), lambda o: int(o.sum()) >= 40, lambda o: bool(o[opened].all())):
            left = together(passes, opened, need)
            self.assertTrue(passes(left) and not bool((left & ~opened).any()))
        self.assertEqual(int(together(lambda o: True, opened, need).sum()), 0)
        self.assertLessEqual(int(together(lambda o: bool(o[need > .8].all()), opened, need).sum()), int((need > .8).sum()) + 2)
        self.assertTrue(torch.equal(together(lambda o: bool(o[opened].all()), opened, need), opened))


if __name__ == '__main__':
    unittest.main()
