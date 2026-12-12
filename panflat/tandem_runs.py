"""Enumerate primitive tandem runs using Lyndon roots and exact LCE queries."""

from collections.abc import Hashable, Iterator, Sequence


def _suffix_ranks(values: Sequence[int]) -> tuple[list[int], list[int]]:
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0] * n
    for i in range(1, n):
        ranks[order[i]] = ranks[order[i - 1]] + (
            values[order[i]] != values[order[i - 1]]
        )
    k = 1
    while k < n and ranks[order[-1]] < n - 1:
        order.sort(key=lambda i: (ranks[i], ranks[i + k] if i + k < n else -1))
        new = [0] * n
        for j in range(1, n):
            a, b = order[j - 1], order[j]
            new[b] = new[a] + (
                (ranks[a], ranks[a + k] if a + k < n else -1)
                != (ranks[b], ranks[b + k] if b + k < n else -1)
            )
        ranks = new
        k *= 2
    return ranks, order


class _LCE:
    """Kasai LCP array and a range-minimum tree for exact suffix comparisons."""

    def __init__(self, values: Sequence[int]) -> None:
        self.n = len(values)
        self.rank, order = _suffix_ranks(values)
        lcp = [0] * self.n
        h = 0
        for i in range(self.n):
            r = self.rank[i]
            if not r:
                h = 0
                continue
            j = order[r - 1]
            while i + h < self.n and j + h < self.n and values[i + h] == values[j + h]:
                h += 1
            lcp[r] = h
            h = max(0, h - 1)
        self.tree = [self.n] * self.n + lcp
        for i in range(self.n - 1, 0, -1):
            self.tree[i] = min(self.tree[2 * i], self.tree[2 * i + 1])

    def query(self, i: int, j: int) -> int:
        if i == j:
            return self.n - i
        a, b = sorted((self.rank[i], self.rank[j]))
        a += self.n + 1
        b += self.n + 1
        ans = self.n
        while a < b:
            if a & 1:
                ans = min(ans, self.tree[a])
                a += 1
            if b & 1:
                b -= 1
                ans = min(ans, self.tree[b])
            a //= 2
            b //= 2
        return ans


def primitive_runs(tokens: Sequence[Hashable | None]) -> Iterator[tuple[int, int, int]]:
    """Yield maximal periodic intervals (start, end, least period)."""
    n = len(tokens)
    if n < 2:
        return
    # Partial steps are unique sentinels, and therefore cannot participate.
    alphabet = {
        t: i for i, t in enumerate(dict.fromkeys(t for t in tokens if t is not None))
    }
    values = [
        alphabet[t] if t is not None else len(alphabet) + i
        for i, t in enumerate(tokens)
    ]
    fwd = _LCE(values)
    rev = _LCE(values[::-1])
    found = set()
    # The next smaller suffix in one of the two alphabet orders
    # identifies a Lyndon root of every run. Extend in both directions
    # to recover maximal bounds, then deduplicate roots of the same run.
    for ranks in (fwd.rank, _suffix_ranks([-v for v in values])[0]):
        stack = []
        for i in range(n - 1, -1, -1):
            while stack and ranks[stack[-1]] > ranks[i]:
                stack.pop()
            if stack:
                j = stack[-1]
                p = j - i
                right = fwd.query(i, j)
                left = rev.query(n - i, n - j) if i else 0
                if left + right >= p:
                    found.add((i - left, j + right, p))
            stack.append(i)
    yield from sorted(found)
