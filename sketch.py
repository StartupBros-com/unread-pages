"""A key sketch with the same number of bytes as VerKV's 2-bit one, coded for the queries that will read it.

The planner only uses a sketched key k_hat through q . k_hat, so what matters is the error in q . k for the queries to
come, not the error in k. Per KV head:

1. Turn every key back to position 0. The position is known, so this is free, and RoPE no longer smears the directions.
2. Whiten by the second moment of the queries, taken from the context's own queries at prefill and averaged over the
   distances at which a token will be seen. Plain squared error is then squared error in q . k.
3. Sort the tail tokens (keep probability r < 1) into 4 classes by r. The planner stores r already, so the classes cost
   nothing. A class with a larger r gets a finer code.
4. Rotate to the principal directions and give each (class, direction) 0 to 4 bits, always taking the step that removes
   the most weighted error per byte (greedy reverse water-filling). Values are rounded to even steps between the
   minimum and maximum of each run of 128 tokens, as in the 2-bit sketch.

Charged to the budget: the codes, an fp16 minimum and step per run and coded direction, the fp16 directions, the fp16
mean, and the bit table. pack.py writes these bytes out and rebuilds the keys from them.

Copied from https://github.com/StartupBros-com/verifiedKV (branch coded-sketch, experiments/coded_sketch), where pack.py is
and where the planner is VerKV's.
"""

import heapq

import torch

CLASSES = 4
MAX_BITS = 4
GROUP = 128  # tokens that share a minimum and a step
RIDGE = 1e-3
DISTANCES = 48  # points at which the query moment is averaged over distance
AHEAD = 128  # tokens past the context that count as "to come"
# Mean squared error of the best b-bit quantiser of a unit normal, b = 0..4: how much each further bit is worth
NORMAL_MSE = (1.0, 0.36338017189498373, 0.11748180595490203, 0.034547754172528984, 0.009500991669052387)


def rotate(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """RoPE as transformers applies it: channel j pairs with j + d/2. ``x`` is [..., T, d], ``positions`` [T]."""
    half = x.shape[-1] // 2
    angle = positions.double()[:, None] * inv_freq.to(x.device, torch.float64)
    cos, sin = angle.cos().float(), angle.sin().float()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def query_moment(queries: torch.Tensor, inv_freq: torch.Tensor, ctx: int) -> torch.Tensor:
    """Second moment [n_kv, d, d] of the context's queries, turned back to position 0.

    ``queries`` is [n_kv, G * ctx, d]: post-RoPE and scaled, the G query heads of a KV head one after the other."""
    n_kv, _, d = queries.shape
    positions = torch.arange(ctx, device=queries.device)
    q0 = rotate(queries.view(n_kv, -1, ctx, d), -positions, inv_freq).reshape(n_kv, -1, d)
    moment = torch.zeros(n_kv, d, d, device=queries.device)
    for a in range(0, q0.shape[1], 65536):
        block = q0[:, a: a + 65536]
        moment += block.transpose(1, 2) @ block
    return moment / q0.shape[1]


def classes_of(r: torch.Tensor) -> list[torch.Tensor]:
    """The tail tokens of one KV head by class, largest r first: 1/8, 1/8, 1/4 and 1/2 of them. ``r`` alone decides, so
    a reader that has r needs no list. Tokens with r = 0 are never drawn and come last. Resident tokens (r >= 1) are in
    no class. Each entry is in the order used by the coder; classes that would be empty are left out."""
    drawn = (r > 0) & (r < 1)
    order = torch.argsort(torch.where(drawn, r, r * 0 - 1), descending=True, stable=True)
    tail = torch.cat([order[: int(drawn.sum())], (r <= 0).nonzero()[:, 0]])
    m, start, out = tail.numel(), 0, []
    for c in range(CLASSES):
        end = m if c == CLASSES - 1 else round(m * 2.0 ** -(CLASSES - 1 - c))
        if end > start:
            out.append(tail[start:end])
            start = end
    return out


def share_bits(var: list[list[float]], weight: list[float], count: list[int], d: int, budget: float):
    """Bits per class and direction, and the bytes they cost, at most ``budget``.

    Every step is one more bit, or the first two at once, because the first bit also pays for the minimum and step of
    each run and, if no class uses the direction yet, for the direction itself."""
    bits = [[0] * d for _ in count]
    opened: set[int] = set()
    heap: list = []
    spent = 0.0

    def push(p, j):
        have = bits[p][j]
        for more in range(1, 3 if have == 0 else 2):
            if have + more <= MAX_BITS:
                cost = count[p] * more / 8
                if have == 0:
                    cost += 4 * -(-count[p] // GROUP)
                if j not in opened:
                    cost += 2 * d
                gain = weight[p] * count[p] * var[p][j] * (NORMAL_MSE[have] - NORMAL_MSE[have + more])
                heapq.heappush(heap, (-gain / cost, p, j, have, have + more, cost, j in opened))

    for p in range(len(count)):
        for j in range(d):
            push(p, j)
    while heap:
        _, p, j, have, want, cost, was_open = heapq.heappop(heap)
        if bits[p][j] != have:
            continue
        if was_open != (j in opened):  # another class has paid for this direction since: price the step again
            push(p, j)
            continue
        if spent + cost > budget:
            continue
        spent += cost
        bits[p][j] = want
        opened.add(j)
        push(p, j)
    return bits, spent


def round_run(x: torch.Tensor, bits: int):
    """Even steps between the minimum and maximum of each run. ``x`` is [runs, GROUP]."""
    levels = 2**bits - 1
    low = x.amin(1, keepdim=True).half().float()
    step = ((x.amax(1, keepdim=True) - low) / levels).clamp_min(1e-7).half().float()
    code = ((x - low) / step).round().clamp(0, levels)
    return low, step, code


def code_keys(keys: torch.Tensor, moment: torch.Tensor, r: torch.Tensor, inv_freq: torch.Tensor,
              bytes_per_entry: float = 9.0, record: list | None = None) -> tuple[torch.Tensor, float]:
    """Sketch one layer's keys.

    ``keys`` [n_kv, ctx, d] as cached (post-RoPE), ``moment`` from ``query_moment``, ``r`` [n_kv, ctx] keep
    probabilities. Returns the dequantised keys (resident tokens stay exact) and the mean bytes charged per entry.
    With ``record`` a list, what pack.py needs to write each KV head out is appended to it (None if nothing is coded).
    """
    n_kv, n, d = keys.shape
    dev = keys.device
    keys, r = keys.float(), r.float()
    positions = torch.arange(n, device=dev)
    at_zero = rotate(keys, -positions, inv_freq)
    eye = torch.eye(d, device=dev)
    # a query seen from a token at distance x is the position-0 query turned by x
    turns = [rotate(eye[:, None, :], x[None], inv_freq)[:, 0]
             for x in torch.linspace(1, n + AHEAD, DISTANCES, device=dev)]
    out, charged = torch.empty_like(keys), []

    for h in range(n_kv):
        classes = classes_of(r[h])
        if not classes:  # every token is resident
            out[h] = keys[h]
            if record is not None:
                record.append(None)
            continue
        tail = torch.cat(classes)
        ends = torch.tensor([len(c) for c in classes]).cumsum(0).tolist()
        spans = list(zip([0] + ends[:-1], ends))

        # 2. whiten by the queries to come
        s = sum(t.T @ moment[h] @ t for t in turns) / DISTANCES
        e, u = torch.linalg.eigh(s.double() + RIDGE * s.diagonal().mean().double() * eye.double())
        e = e.clamp_min(1e-12)
        whiten = ((u * e.sqrt()) @ u.T).float()
        unwhiten = ((u / e.sqrt()) @ u.T).float()
        y = (at_zero[h] @ whiten)[tail]
        mean = y.mean(0)
        x = y - mean

        # 4. principal directions, weighted by r
        w = r[h].clamp_min(1e-12)[tail][:, None]
        _, v = torch.linalg.eigh(((x * w).T @ x / w.sum()).double())
        v = v.flip(1).float()
        z = x @ v
        var = torch.stack([z[a:b].var(0, unbiased=False) for a, b in spans]).tolist()
        weight = [float(w[a:b].mean()) for a, b in spans]
        fixed = 2 * d + 2 * d * len(spans)  # the mean and the bit table
        bits, spent = share_bits(var, weight, [b - a for a, b in spans], d, bytes_per_entry * n - fixed)
        charged.append((spent + fixed) / n)

        directions = (v.T @ unwhiten).half()
        mean0 = (mean @ unwhiten).half()
        used = [j for j in range(d) if any(row[j] for row in bits)]
        codes = {}
        z_hat = torch.zeros_like(z)
        for p, (a, b) in enumerate(spans):
            m, runs = b - a, -(-(b - a) // GROUP)
            order = torch.argsort(tail[a:b])  # document order, so a run is a stretch of neighbours
            order = torch.cat([order, order[-1:].expand(runs * GROUP - m)])
            for j in used:
                if bits[p][j]:
                    low, step, code = round_run(z[a:b, j][order].view(runs, GROUP), bits[p][j])
                    z_hat[a + order[:m], j] = (low + code * step).view(-1)[:m]
                    if record is not None:
                        codes[p, j] = (low[:, 0].cpu(), step[:, 0].cpu(), code.view(-1)[:m].long().cpu())
        if record is not None:
            record.append({"bits": bits, "directions": {j: directions[j].cpu() for j in used}, "mean": mean0.cpu(),
                           "codes": codes})

        k0 = torch.zeros(n, d, device=dev)
        k0[tail] = z_hat @ directions.float() + mean0.float()
        out[h] = torch.where((r[h] >= 1)[:, None], keys[h], rotate(k0, positions, inv_freq))
    return out, sum(charged) / max(1, len(charged))
