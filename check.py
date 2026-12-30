"""How much of a long context must an attention head read before a 10% guarantee says "safe"?

    python3 check.py --model Qwen/Qwen2.5-0.5B-Instruct --text texts/a.txt --tokens 4096 --queries 2 --out rows.jsonl
    python3 table.py rows.jsonl

--do picks what to measure:
  pages    one head at a time: pages read before each test passes
  grouped  the same, with pages made of similar keys instead of neighbours
  shared   (with pages) the pages opened by the heads that share the same keys and values: each picking alone, or together
  layer    all heads of a layer together
  storage  every page read, but kept in 3, 4, 6 or 8 bits: the real error, and whether 10% could still be promised
  sample   no guarantee: read a few tokens drawn by a cheap guess of their scores, and see how often that misses 10%

Exact numbers are used wherever the method would add error, and the page order is worked out from the true answer, which no
real reader has. Both favour the method. The order is a good one, not proven to be the best one.
"""
import argparse
import json
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bounds import counterexample, counterexample_any_answer, fewest, layer_counterexample, shares_test
from sketch import code_keys, rotate

NEEDED = 'best first, true error known'


@torch.no_grad()
def capture(model, ids, m, layers):
    """For each layer: rotated keys and values of every token, rotated queries of the last m (divided by sqrt d), the output
    matrix, and the second moment of all earlier queries, which is what the 9-byte index is built from."""
    q, moment, G = {}, {}, model.config.num_key_value_heads
    past, T = None, ids.shape[1]

    def keep(l, o):
        q[l] = o.detach()
        if o.shape[1] == m and past is not None and past.get_seq_length() >= T - m:
            return  # the queries that are tested must not help to build the index
        d = model.model.layers[l].self_attn.head_dim
        x = o[0].float().view(o.shape[1], G, -1, d).transpose(0, 1).reshape(G, -1, d) / math.sqrt(d)
        moment[l] = moment.get(l, 0) + x.transpose(1, 2) @ x / ((T - m) * x.shape[1] / o.shape[1])

    hooks = [model.model.layers[l].self_attn.q_proj.register_forward_hook(lambda mod, i, o, l=l: keep(l, o)) for l in layers]
    for i in range(0, T - m, 4096):
        past = model.model(ids[:, i:min(i + 4096, T - m)], past_key_values=past, use_cache=True).past_key_values
    out = model.model(ids[:, -m:], past_key_values=past, use_cache=True)
    past = out.past_key_values
    for h in hooks:
        h.remove()
    inv_freq, at = model.model.rotary_emb.inv_freq, torch.arange(T - m, T, device=ids.device)
    res = {}
    for l in layers:
        K, V = past.layers[l].keys[0].float(), past.layers[l].values[0].float()  # kv heads, T, d
        d = K.shape[-1]
        Q = rotate(q[l][0].float().view(m, -1, d).transpose(0, 1), at, inv_freq) / math.sqrt(d)  # heads, m, d
        res[l] = (K, V, Q, model.model.layers[l].self_attn.o_proj.weight.detach().float(), moment[l])
    return res, inv_freq


def small_ball(v, steps=100):
    """Close to the smallest ball around the points of each page: keep stepping towards the furthest point, ever less."""
    c = v.mean(-2)
    best, r = c, (v - c.unsqueeze(-2)).norm(dim=-1).amax(-1)
    for i in range(steps):
        far = (v - c.unsqueeze(-2)).norm(dim=-1).argmax(-1)
        c = c + (v.gather(-2, far[..., None, None].expand(*far.shape, 1, v.shape[-1])).squeeze(-2) - c) / (i + 2)
        now = (v - c.unsqueeze(-2)).norm(dim=-1).amax(-1)
        best, r = torch.where((now < r)[..., None], c, best), torch.minimum(now, r)
    return best, r


def summaries(k, v, slow):
    """What is kept of each page: a box around its keys, a norm for the fast dimensions, a ball around its values."""
    lo, hi = k.amin(-2), k.amax(-2)
    c, r = small_ball(v)
    return (lo + hi) / 2, (hi - lo) / 2, k[..., ~slow].norm(dim=-1).amax(-1), c.double(), r.double()


def eight_bits(k):
    """An 8-bit copy of every key: 256 even steps between the lowest and highest value of each dimension within the page.
    Returns the copy and the most that any dimension is off: half a step, or a little more where rounding adds to it."""
    lo, hi = k.amin(-2, keepdim=True), k.amax(-2, keepdim=True)
    step = (hi - lo) / 255
    copy = lo + ((k - lo) / step.clamp(min=1e-30)).round() * step
    return copy, torch.maximum(step.squeeze(-2) / 2, (k - copy).abs().amax(-2))


def from_eight_bits(a, rad, spread, far_value):
    """What the copy says about each page: `a` [..., pages, B] holds the scores read from it, each within `rad` of the true one.
    Returns the lowest and highest weight of the page, and how far its average value can be from the plain mean of its values.
    `spread` is the root of the summed squared distances of the values from that mean, `far_value` the largest distance."""
    S = a.logsumexp(-1)
    p = a.softmax(-1)
    grow = (2 * rad).exp() - 1  # each token's share of the page is off by at most this factor, and
    moved = 2 * (rad / 2).tanh()  # all the shares together by at most this much
    even = 1 / a.shape[-1]  # the distances from the mean sum to 0, so an even share of each token cancels
    by_spread = ((p - even).norm(dim=-1) + grow * p.norm(dim=-1)) * spread
    by_far = torch.minimum((p - even).abs().sum(-1), (p - p.median(-1, keepdim=True).values).abs().sum(-1)) + moved
    by_spread = by_spread.nan_to_num(nan=torch.inf)  # equal values and a huge `rad`: infinity times 0
    return (S - rad).exp(), (S + rad).exp(), torch.minimum(torch.minimum(by_spread, by_far * far_value), far_value)


def holds_average(a, v, centre, radius):
    """Is every page's average value, weighted by its true scores `a`, inside its ball? Shares are used, not raw weights: a
    page's weight can be as low as 1e-162, and squaring that to get a length loses most of its digits."""
    average = torch.einsum('pb,pbd->pd', a.softmax(-1), v)
    return bool(((average - centre).norm(dim=-1) <= radius * (1 + 1e-4) + 1e-9).all())


def together(passes, opened, need):
    """Heads that share pages can use what the others opened. From the pages they opened between them, try to close blocks of
    those needed least, in ever smaller blocks, as long as every head still passes. `passes` takes the pages that are open."""
    open_, order = opened.clone(), need.masked_fill(~opened, torch.inf).argsort()[:int(opened.sum())]
    for blocks in (2, 4, 8, 16, 32, 64):
        for ix in order.chunk(blocks):
            if bool(open_[ix].any()):
                fewer = open_.clone()
                fewer[ix] = False
                if passes(fewer):
                    open_ = fewer
    return open_


def slow_dimensions(inv_freq, B):
    """The rotary dimensions that turn less than a quarter circle within a page."""
    s = inv_freq.abs() * max(B - 1, 1) < math.pi / 2
    return torch.cat([s, s])


def similar(k, B):
    """Order tokens so that each run of B holds similar keys: halve by the main direction, again and again."""
    out, todo = [], [torch.arange(len(k), device=k.device)]
    while todo:
        ix = todo.pop()
        pages = len(ix) // B
        if pages <= 1:
            out.append(ix)
            continue
        x = k[ix] - k[ix].mean(0)
        u = x[x.norm(dim=1).argmax()]
        for _ in range(6):
            u = x.T @ (x @ u)
            u = u / u.norm().clamp(min=1e-30)
        ix = ix[(x @ u).argsort()]
        half = pages // 2 * B
        todo += [ix[half:], ix[:half]]
    return torch.cat(out)


@torch.no_grad()
def pages(res, inv_freq, B, start, window, rows, meta, grouped=False):
    slow = slow_dimensions(inv_freq, B)
    for l, (K, V, Q, *_) in res.items():
        H, m, d = Q.shape
        G, T = K.shape[:2]
        first = T - m
        P = (first - start - window) // B
        far = slice(start, start + P * B)
        for h in range(H):
            kv = h * G // H
            if h % (H // G) == 0:
                k, v = K[kv], V[kv]
                if grouped:
                    ix = start + similar(k[far], B)
                    k, v = k.clone(), v.clone()
                    k[far], v[far] = K[kv][ix], V[kv][ix]
                vp = v[far].view(P, B, d)
                mu, rho, fast, c, r = summaries(k[far].view(P, B, d), vp, slow)
                k8, half = eight_bits(k[far].view(P, B, d))
                mean = vp.double().mean(1)
                off = (vp.double() - mean[:, None]).norm(dim=2)
                used = {}  # the pages that at least one of the heads sharing these keys and values opens
                sharing = [[] for _ in range(m)]  # for each query, what those heads know from the 8-bit keys
            for j in range(m):
                q, n = Q[h, j], first + j + 1
                a = k[:n] @ q
                base = a.max()
                a = (a - base).double()
                e, vd = a.exp(), v[:n].double()
                near = torch.ones(n, dtype=torch.bool, device=k.device)
                near[far] = False
                ZA, NA = e[near].sum(), e[near] @ vd[near]
                ep, ap = e[far].view(P, B), a[far].view(P, B)
                Zb, Nb = ep.sum(1), torch.einsum('pb,pbd->pd', ep, vp.double())
                Z = ZA + Zb.sum()
                y = (NA + Nb.sum(0)) / Z
                mid = mu[:, slow] @ q[slow]
                rad = rho[:, slow] @ q[slow].abs() + q[~slow].norm() * fast
                midf, radf = mu @ q, rho @ q.abs()
                score = {'page summaries': ((mid - rad - base).double(), (mid + rad - base).double()),
                         'box on every dimension': ((midf - radf - base).double(), (midf + radf - base).double()),
                         'exact highest and lowest score': (ap.amin(1), ap.amax(1))}
                for lo, hi in score.values():  # the bounds must hold
                    assert bool((lo <= ap.amin(1) + 1e-3).all() and (hi >= ap.amax(1) - 1e-3).all())
                weight = {name: (B * lo.exp(), B * hi.exp()) for name, (lo, hi) in score.items()}
                weight['exact page weight'] = (Zb, Zb)
                lo, hi, near_mean = from_eight_bits((k8 @ q - base).double(), (half @ q.abs()).double(), off.norm(dim=1), off.amax(1))
                weight['8-bit keys'] = (lo, hi)
                tighter = near_mean < r
                ball = {'8-bit keys': (torch.where(tighter[:, None], mean, c), torch.where(tighter, near_mean, r))}
                assert bool((lo <= Zb * (1 + 1e-4)).all() and (hi >= Zb * (1 - 1e-4)).all())
                assert holds_average(ap, vp.double(), *ball['8-bit keys'])
                row = dict(meta, kind='grouped' if grouped else 'pages', B=B, layer=l, head=h, query=j, pages=P,
                           far_weight=float(Zb.sum() / Z), error_if_unread=float((NA / ZA - y).norm() / y.norm()))

                def reader(order):
                    cz, cn = torch.cumsum(Zb[order], 0), torch.cumsum(Nb[order], 0)
                    return lambda i: (ZA, NA, order) if i == 0 else (ZA + cz[i - 1], NA + cn[i - 1], order[i:])

                best = (Nb - Zb[:, None] * y).norm(dim=1).argsort(descending=True)
                read = reader(best)

                def close(i):
                    za, na, _ = read(i)
                    return bool((na / za - y).norm() <= .1 * y.norm())

                row[NEEDED] = fewest(close, P)

                def use(name, ix):
                    used.setdefault((j, name), torch.zeros(P, dtype=torch.bool, device=k.device))[ix] = True

                use(NEEDED, best[:row[NEEDED]])
                for name, (lo, hi) in weight.items():
                    cn, rn = ball.get(name, (c, r))
                    order = (hi * ((cn - y).norm(dim=1) + rn)).argsort(descending=True)
                    read_by = reader(order)

                    def ask(test, i):
                        za, na, rest = read_by(i)
                        return test(na / za, lo[rest] / za, hi[rest] / za, cn[rest], rn[rest])

                    row[name + ': shares test'] = fewest(lambda i: i >= P or ask(shares_test, i), P)
                    row[name + ': no counterexample'] = fewest(lambda i: i >= P or ask(counterexample, i) is None, P)
                    row[name + ': no counterexample, any answer'] = fewest(
                        lambda i: i >= P or ask(counterexample_any_answer, i) is None, P)
                    for test in (': shares test', ': no counterexample, any answer'):
                        use(name + test, order[:row[name + test]])
                    if name == '8-bit keys':
                        sharing[j].append((ZA, NA, Zb, Nb, lo, hi, cn, rn, hi * ((cn - y).norm(dim=1) + rn) / (Z * y.norm())))
                rows.append(row)
            if not grouped and h % (H // G) == H // G - 1:
                for j in range(m):
                    def all_pass(open_):
                        shut = ~open_
                        for ZA, NA, Zb, Nb, lo, hi, cn, rn, _ in sharing[j]:
                            za, na = ZA + Zb[open_].sum(), NA + Nb[open_].sum(0)
                            if not shares_test(na / za, lo[shut] / za, hi[shut] / za, cn[shut], rn[shut]):
                                return False
                        return True

                    opened = used[j, '8-bit keys: shares test']
                    if not all_pass(opened):  # reading more moves the average, so on rare inputs a head can stop passing
                        opened = torch.ones_like(opened)
                    used[j, '8-bit keys, picked together: shares test'] = together(
                        all_pass, opened, torch.stack([x[-1] for x in sharing[j]]).amax(0))
                    rows.append(dict(meta, kind='shared', B=B, layer=l, group=kv, query=j, pages=P,
                                     **{name: int(ix.sum()) for (i, name), ix in used.items() if i == j}))


@torch.no_grad()
def layer(res, inv_freq, B, start, window, rows, meta):
    slow = slow_dimensions(inv_freq, B)
    for l, (K, V, Q, W, *_) in res.items():
        H, m, d = Q.shape
        G, T = K.shape[:2]
        first = T - m
        P = (first - start - window) // B
        far = slice(start, start + P * B)
        mu, rho, fast, c, r = summaries(K[:, far].reshape(G, P, B, d), V[:, far].reshape(G, P, B, d), slow)
        own = torch.arange(H, device=K.device) * G // H
        c, r = c[own], r[own]
        k8, half = eight_bits(K[:, far].reshape(G, P, B, d))
        vp = V[:, far].reshape(G, P, B, d).double()
        mean = vp.mean(2)
        off = (vp - mean[:, :, None]).norm(dim=3)
        mean, spread, far_value = mean[own], off.norm(dim=2)[own], off.amax(2)[own]
        del off
        W = W.double().view(-1, H, d).transpose(0, 1)  # heads, out, d
        size = torch.stack([torch.linalg.matrix_norm(w, 2) for w in W])
        for j in range(m):
            n, q = first + j + 1, Q[:, j]
            a = torch.einsum('htd,hd->ht', K[own, :n], q)
            base = a.amax(1, keepdim=True)
            e, v = (a - base).double().exp(), V[own, :n].double()
            near = torch.ones(n, dtype=torch.bool, device=K.device)
            near[far] = False
            ZA, NA = e[:, near].sum(1), torch.einsum('ht,htd->hd', e[:, near], v[:, near])
            ep = e[:, far].reshape(H, P, B)
            Zb, Nb = ep.sum(2), torch.einsum('hpb,hpbd->hpd', ep, v[:, far].reshape(H, P, B, d))
            Z = ZA + Zb.sum(1)
            y = (NA + Nb.sum(1)) / Z[:, None]
            truth = torch.einsum('hod,hd->o', W, y)
            ap = (a - base)[:, far].reshape(H, P, B).double()
            mid = torch.einsum('hpd,hd->hp', mu[own][..., slow], q[:, slow])
            rad = torch.einsum('hpd,hd->hp', rho[own][..., slow], q[:, slow].abs()) + q[:, ~slow].norm(dim=1, keepdim=True) * fast[own]
            weight = {'page summaries': (B * (mid - rad - base).double().exp(), B * (mid + rad - base).double().exp()),
                      'exact highest and lowest score': (B * ap.amin(2).exp(), B * ap.amax(2).exp()),
                      'exact page weight': (Zb, Zb)}
            a8 = torch.einsum('gpbd,gjd->gjpb', k8, q.view(G, -1, d)).reshape(H, P, B) - base[..., None]
            lo, hi, near_mean = from_eight_bits(a8.double(), torch.einsum('hpd,hd->hp', half[own], q.abs()).double(), spread, far_value)
            weight['8-bit keys'] = (lo, hi)
            ball = {'8-bit keys': (torch.where((near_mean < r)[..., None], mean, c), torch.minimum(near_mean, r))}
            assert bool((lo <= Zb * (1 + 1e-4)).all() and (hi >= Zb * (1 - 1e-4)).all())
            assert all(holds_average(ap[h], vp[own[h]], ball['8-bit keys'][0][h], ball['8-bit keys'][1][h]) for h in range(H))

            def read(order, i):
                za, na = ZA + Zb[:, order[:i]].sum(1), NA + Nb[:, order[:i]].sum(1)
                return za[:, None], na / za[:, None], order[i:]

            move = torch.einsum('hod,hpd->po', W, (Nb - Zb[..., None] * y[:, None]) / Z[:, None, None]).norm(dim=1)
            best = move.argsort(descending=True)
            row = dict(meta, kind='layer', B=B, layer=l, query=j, pages=P)
            row[NEEDED] = fewest(lambda i: bool(
                (torch.einsum('hod,hd->o', W, read(best, i)[1]) - truth).norm() <= .1 * truth.norm()), P)
            for name, (lo, hi) in weight.items():
                cn, rn = ball.get(name, (c, r))
                by = (size[:, None] * hi / ZA[:, None] * ((cn - y[:, None]).norm(dim=2) + rn)).sum(0).argsort(descending=True)

                def clear(i, any_answer):
                    if i >= P:
                        return True
                    za, z, rest = read(by, i)
                    return not layer_counterexample(W, z, cn[:, rest], rn[:, rest], lo[:, rest] / za, hi[:, rest] / za, any_answer)

                row[name + ': no counterexample'] = fewest(lambda i: clear(i, False), P)
                row[name + ': no counterexample, any answer'] = fewest(lambda i: clear(i, True), P)
            rows.append(row)


def round_to(x, bits, dim):
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    step = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-9)
    return lo + ((x - lo) / step).round() * step


@torch.no_grad()
def storage(res, inv_freq, B, start, window, rows, meta):
    """`room` is the radius r of the ball that must hold the true answer, over the length of its centre c. 10% can be promised
    up to r = |c| / 10, by returning 0.99 c. (Returning c itself allows only |c| / 11.)"""
    for l, (K, V, Q, *_) in res.items():
        H, m, d = Q.shape
        G, T = K.shape[:2]
        pos = torch.arange(T, device=K.device)
        far = slice(start, start + (T - m - window - start) // B * B)  # the first and the latest tokens stay exact
        for bits in (3, 4, 6, 8):
            for h in range(H):
                kv = h * G // H
                if h % (H // G) == 0:
                    k0, v = rotate(K[kv], -pos, inv_freq), V[kv].double()
                    kq, vq = k0.clone(), V[kv].clone()
                    kq[far] = round_to(k0[far].view(-1, B, d), bits, 1).view(-1, d)  # per page and channel
                    vq[far] = round_to(V[kv][far], bits, 1)  # per token
                    k_err, v_err = (k0 - kq).norm(dim=1), (v - vq.double()).norm(dim=1)
                    kr = rotate(kq, pos, inv_freq)
                    edge = v[(v - v.mean(0)).norm(dim=1).argmax()]
                    spread = float((v - edge).norm(dim=1).max())  # never more than the true spread, which favours the method
                for j in range(m):
                    q, n = Q[h, j], T - m + j + 1
                    a, at = (K[kv][:n] @ q).double(), (kr[:n] @ q).double()
                    pi = torch.softmax(at, 0)
                    z, y = pi @ vq[:n].double(), torch.softmax(a, 0) @ v[:n]
                    gap, val = a - at, float(pi @ v_err[:n])
                    width = {'room': 2 * float(q.norm() * k_err[:n].max()), 'room_best': float(gap.max() - gap.min())}
                    rows.append(dict(meta, kind='storage', bits=bits, layer=l, head=h, query=j, error=float((z - y).norm() / y.norm()),
                                     **{name: float((spread * math.tanh(x / 4) + val) / z.norm()) for name, x in width.items()}))


@torch.no_grad()
def sample(res, coded, start, window, rows, meta, repeats=4):
    """Draw far tokens with chance proportional to exp(guessed score), weigh them back by the true score, and stop when
    twice the estimated standard error is under 10% of the answer. `read` counts the different far tokens read exactly; the
    first and latest tokens are read as well, and the guess scans the index entry of every far token."""
    gen = torch.Generator(device=next(iter(res.values()))[0].device).manual_seed(0)
    for l, (K, V, Q, *_) in res.items():
        H, m, d = Q.shape
        G, T = K.shape[:2]
        first = T - m
        far = slice(start, first - window)
        for h in range(H):
            kv = h * G // H
            for j in range(m):
                q, n = Q[h, j], first + j + 1
                a = K[kv, :n] @ q
                base = a.max()
                a = (a - base).double()
                e, v = a.exp(), V[kv, :n].double()
                y = e @ v / e.sum()
                near = torch.ones(n, dtype=torch.bool, device=K.device)
                near[far] = False
                ZA, NA = e[near].sum(), e[near] @ v[near]
                af, vf = a[far], v[far]
                for name, guess in (('exact scores', af), ('9-byte index', (coded[l][kv, far] @ q - base).double())):
                    S, p = guess.exp().sum(), torch.softmax(guess, 0)
                    for rep in range(repeats):
                        s, seen = 32, torch.empty(0, dtype=torch.long, device=K.device)
                        while True:
                            seen = torch.cat([seen, torch.multinomial(p, s - len(seen), True, generator=gen)])
                            w = (af[seen] - guess[seen]).exp() * S
                            D, N = ZA + w.mean(), NA + (w[:, None] * vf[seen]).mean(0)
                            z = N / D
                            e_i = w[:, None] * (vf[seen] - z) / D
                            se = ((e_i - e_i.mean(0)) ** 2).sum(1).sum() / (s - 1) / s
                            if 2 * float(se) ** .5 <= .1 * float(z.norm()):
                                break
                            if s >= len(af) // 2:  # give up and read everything
                                z, seen = y, torch.arange(len(af), device=K.device)
                                break
                            s *= 2
                        rows.append(dict(meta, kind='sample', guess=name, layer=l, head=h, query=j, repeat=rep, far=len(af),
                                         read=int(seen.unique().numel()), error=float((z - y).norm() / y.norm()),
                                         error_if_unread=float((NA / ZA - y).norm() / y.norm())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--text', default='texts/a.txt', help='the question asked at the end is read from NAME.question.txt')
    ap.add_argument('--tokens', type=int, default=131072)
    ap.add_argument('--out', default='rows.jsonl')
    ap.add_argument('--layers', help='for example 0,7,14 (default: 5 spread over the model)')
    ap.add_argument('--queries', type=int, default=8, help='how many of the last tokens to test')
    ap.add_argument('--page', type=int, default=64, help='tokens in a page')
    ap.add_argument('--window', type=int, default=1024, help='latest tokens that are always read')
    ap.add_argument('--start', type=int, default=64, help='first tokens that are always read')
    ap.add_argument('--do', default='pages')
    A = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(A.model)
    model = AutoModelForCausalLM.from_pretrained(A.model, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev)
    model.train(False)
    t = tok(open(A.text.removesuffix('.txt') + '.question.txt').read())['input_ids']
    ids = tok(open(A.text).read())['input_ids'][:A.tokens - len(t)] + t
    assert len(ids) == A.tokens, 'the text has only %d tokens' % len(ids)
    n = model.config.num_hidden_layers
    layers = [int(x) for x in A.layers.split(',')] if A.layers else [round(i * (n - 1) / 4) for i in range(5)]
    t0, rows = time.time(), []
    res, inv_freq = capture(model, torch.tensor([ids], device=dev), A.queries, layers)
    del model
    meta = dict(model=A.model.rstrip('/').split('/')[-1], tokens=A.tokens, text=A.text.split('/')[-1], page=A.page, window=A.window, start=A.start)
    for what in A.do.split(','):
        if what == 'sample':
            half = lambda K: torch.full(K.shape[:2], .5, device=dev)  # every token gets the same precision
            coded = {l: code_keys(K, M, half(K), inv_freq, 9.0)[0] for l, (K, V, Q, W, M) in res.items()}
            sample(res, coded, A.start, A.window, rows, meta)
        else:
            f = {'pages': pages, 'grouped': pages, 'layer': layer, 'storage': storage}[what]
            f(res, inv_freq, A.page, A.start, A.window, rows, meta, *([True] if what == 'grouped' else []))
        print(what, len(rows), 'rows', round(time.time() - t0), 's', flush=True)
    with open(A.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
