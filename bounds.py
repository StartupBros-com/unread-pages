"""Can an answer that skipped some pages still be trusted to 10%? The tests, on their own.

One attention head has read some tokens. Take their total weight as 1 and their average value as `read`. Every unread page
j then has a weight somewhere in [low[j], high[j]] and an average value somewhere in the ball around center[j] with radius
radius[j]. The true answer is one of

    y = (read + sum_j m_j v_j) / (1 + sum_j m_j),    low <= m <= high,    |v_j - center_j| <= radius_j

and an answer z is safe when |y - z| <= 0.1 |y| for all of them.

`shares_test` says yes only when z is safe, for z = read. The `counterexample` functions look for a y (or two) that proves it
is not.
When one is found, no test that knows only these bounds can say yes, however clever. Finding none proves nothing.
"""
import torch


def shares_test(z, low, high, center, radius):
    """The earlier, cheaper sufficient test, for z equal to the average of what was read: each unread page takes a share of the
    slack, and the shares must fit in 1."""
    limit = 10 * z.norm()
    g, t, w = 99 * center - 100 * z, limit - 99 * radius, high - low
    x, tau = -z + low @ g, limit + low @ t
    if not tau > x.norm():
        return False
    dl, H = tau ** 2 - x @ x, g @ x - tau * t
    share = (w / dl * (H + (H ** 2 + dl * ((g * g).sum(1) - t * t)).clamp(min=0).sqrt())).clamp(min=0)
    return bool(share.sum() <= 1)


def counterexample(z, low, high, center, radius, iters=25):
    """An allowed y with |y - z| > 0.1 |y|, where z is also the average of what was read. Returns (weights, values) or None.

    |y - z| <= 0.1 |y| is the ball |99 y - 100 z| <= 10 |z|, so this climbs towards the y that sticks out furthest."""
    limit = 10 * z.norm()
    g, t, w = 99 * center - 100 * z, limit - 99 * radius, high - low
    x, tau = -z + low @ g, limit + low @ t
    top = (w * (g.norm(dim=1) - t)).topk(min(3, len(w))).indices
    starts = torch.stack([x, x + w @ g] + [g[i] for i in top])
    p = starts / starts.norm(dim=1, keepdim=True).clamp(min=1e-30)
    for _ in range(iters):
        on = (p @ g.T > t).to(w.dtype)
        s, room = x + (on * w) @ g, tau + (on * w) @ t
        out = s.norm(dim=1) > room
        p = s / s.norm(dim=1, keepdim=True).clamp(min=1e-30)
        for i in out.nonzero()[:, 0].tolist():
            m, v = low + on[i] * w, center + radius[:, None] * p[i]
            y = (z + m @ v) / (1 + m.sum())
            if bool((y - z).norm() > .1 * y.norm()):  # so that rounding can never make one up
                return m, v
    return None


def furthest_weights(b, low, high):
    """The weights that push the weighted average of b as high as it goes: `high` for the largest b, `low` for the rest.
    b, low and high are [cases, pages]."""
    o = b.argsort(dim=1, descending=True)
    bs, ls, w = b.gather(1, o), low.gather(1, o), (high - low).gather(1, o)
    num = (ls * bs).sum(1, keepdim=True) + torch.cumsum(w * bs, 1)
    den = ls.sum(1, keepdim=True) + torch.cumsum(w, 1)
    k = (num / den).argmax(1, keepdim=True)
    on = torch.arange(b.shape[1], device=b.device)[None] <= k
    return torch.zeros_like(b).scatter(1, o, ls + on * w)


def counterexample_any_answer(read, low, high, center, radius, iters=25):
    """Two allowed answers a and b with |a - b| > 0.1 (|a| + |b|): no z at all is within 10% of both. Returns them or None."""
    one = torch.ones(1, dtype=low.dtype, device=low.device)
    lo, hi, r = torch.cat([one, low]), torch.cat([one, high]), torch.cat([0 * one, radius])
    C = torch.cat([read[None], center])
    y0 = (hi @ C) / hi.sum()
    p = torch.stack([read, C[(hi * ((C - y0).norm(dim=1) + r)).argmax()] - y0, center.mean(0) - read])
    p, best = p / p.norm(dim=1, keepdim=True).clamp(min=1e-30), 0.0
    for _ in range(iters):
        way = torch.cat([p, -p])
        m = furthest_weights(way @ C.T + r, lo.expand(len(way), -1), hi.expand(len(way), -1))
        y = (m @ C + (m @ r)[:, None] * way) / m.sum(1, keepdim=True)
        a, b = y.chunk(2)
        d = a - b
        out = d.norm(dim=1) > .1 * (a.norm(dim=1) + b.norm(dim=1))
        if bool(out.any()):
            i = int(out.nonzero()[0])
            return a[i], b[i]
        wide = float(d.norm(dim=1).max())
        if wide <= best * (1 + 1e-6):
            return None
        best, p = wide, d / d.norm(dim=1, keepdim=True).clamp(min=1e-30)
    return None


def layer_counterexample(W, z, center, radius, low, high, any_answer=False, iters=12):
    """The same question for a whole layer, whose output is sum_h W[h] y[h]. W is [heads, out, d], z [heads, d] the average of
    what each head read, center [heads, pages, d], the rest [heads, pages]. True when a counterexample was found."""
    H = len(W)
    base = torch.einsum('hod,hd->o', W, z)
    one = torch.ones(H, 1, dtype=z.dtype, device=z.device)
    lo, hi, r = torch.cat([one, low], 1), torch.cat([one, high], 1), torch.cat([0 * one, radius], 1)
    C = torch.cat([z[:, None], center], 1)
    mid = (low + high) / 2
    drift = (torch.einsum('hp,hpd->hd', mid, center) + z) / (1 + mid.sum(1, keepdim=True)) - z
    each = torch.einsum('hod,hd->ho', W, drift)

    def furthest(p):
        pw = torch.einsum('hod,o->hd', W, p)
        size = pw.norm(dim=1, keepdim=True).clamp(min=1e-30)
        m = furthest_weights(torch.einsum('hpd,hd->hp', C, pw) + r * size, lo, hi)
        y = (torch.einsum('hp,hpd->hd', m, C) + (m * r).sum(1, keepdim=True) * pw / size) / m.sum(1, keepdim=True)
        return torch.einsum('hod,hd->o', W, y)

    for p in (base, -base, each.sum(0), each[each.norm(dim=1).argmax()]):
        for _ in range(iters):
            p = p / p.norm().clamp(min=1e-30)
            o = furthest(p)
            if any_answer:
                b = furthest(-p)
                if bool((o - b).norm() > .1 * (o.norm() + b.norm())):
                    return True
                p = o - b
            else:
                if bool(10 * (o - base).norm() > o.norm()):
                    return True
                p = 99 * o - 100 * base
    return False


def fewest(ok, P):
    """A number of pages at which ok() holds and one fewer does not (doubling, then halving): the smallest such number if ok()
    stays true once it is true. ok(P) must hold."""
    if ok(0):
        return 0
    lo, hi = 0, 1
    while hi < P and not ok(hi):
        lo, hi = hi, hi * 2
    hi = min(hi, P)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi
