#!/usr/bin/env python3
"""Exact finite checks and a numerical test of the Weyl boundary constants.
Run with Python 3.8 or later. Only the standard library is needed.
Pass --quadrature to run the separate floating-point diagnostic.
"""

from fractions import Fraction as Q
from functools import lru_cache, reduce
from sys import argv
from math import factorial, isqrt, comb, exp, fsum, gcd, lgamma, pi, sin, sqrt

try:
    from math import lcm
except ImportError:  # Python 3.8

    def lcm(*values):
        return reduce(lambda a, b: a // gcd(a, b) * b, values, 1)


from itertools import product

if not __debug__:
    raise RuntimeError("Run without -O so that every assertion is checked.")


def display(x):
    """Decimal display only. All sign and threshold tests use the full value."""
    n = round(x * 10**9)
    a, b = divmod(abs(n), 10**9)
    return ("-" if n < 0 else "") + f"{a}.{b:09d}"


def inner(a, b):
    """Integral of the product on [0,1], in increasing powers."""
    return sum(Q(x * y, i + j + 1) for i, x in enumerate(a) for j, y in enumerate(b))


def derivative(a):
    return [i * a[i] for i in range(1, len(a))]


def interval_matrices(knots):
    """Assemble the three Gram matrices, with unscaled nodal derivatives."""
    n = 2 * len(knots)
    grams = [[[Q(0)] * n for i in range(n)] for k in range(3)]
    for q, (u, v) in enumerate(zip(knots, knots[1:])):
        h = v - u
        f = [[1, 0, -3, 2], [0, h, -2 * h, h], [0, 0, 3, -2], [0, 0, -h, h]]
        for k in range(3):
            for i, j in product(range(4), repeat=2):
                grams[k][2 * q + i][2 * q + j] += h ** (1 - 2 * k) * inner(f[i], f[j])
            f = [derivative(p) for p in f]
    return grams


def bareiss(a):
    """Symmetric fraction-free elimination. Nonzero leading minors suffice."""
    n = len(a)
    prev = 1
    signs = []
    for k in range(n):
        p = a[k][k]
        assert p != 0
        signs.append(1 if p > 0 else -1)
        row = a[k]
        for i in range(k + 1, n):
            r = a[i]
            f = row[i]
            for j in range(i, n):
                if r[j] or (f and row[j]):
                    r[j], rem = divmod(p * r[j] - f * row[j], prev)
                    assert rem == 0
        prev = p
    return signs, prev


def check_hermite_edges(X, Y, ix, parity, a, b=None):
    """Test the value and normal-derivative traces for every retained
    tensor coordinate on each clamped element edge of the quarter.
    At an endpoint only the Hermite value and slope DOFs at that
    endpoint contribute. Active columns on one span have either
    endpoint of the span as their node.
    """
    assert X[0] == Y[0] == 0 and X[-1] == Y[-1] == Q(1, 2)
    assert a in X and (b is None or b in Y)
    assert len(set(ix)) == len(ix)
    for i, j in ix:
        assert 0 <= i < 2 * len(X) and 0 <= j < 2 * len(Y)
        # Even reflection in x, prescribed parity in s.
        assert i != 2 * len(X) - 1 and j != 1 - parity
    for r, (u, v) in enumerate(zip(X, X[1:])):
        assert u < v and not u < a < v
        for i, j in ix:
            if i // 2 in (r, r + 1):
                assert j // 2 != len(Y) - 1  # top
                if v <= a:
                    assert j // 2 != 0  # horizontal slit
    for r, (u, v) in enumerate(zip(Y, Y[1:])):
        assert u < v and (b is None or not u < b < v)
        for i, j in ix:
            if j // 2 in (r, r + 1):
                assert i // 2 != 0  # left side
                if b is not None and u >= b:
                    assert i // 2 != len(X) - 1  # vertical slit


def plate():
    # Dimensionless coordinates in the upper left quarter, y from the slit.
    X = [Q(i, 128) for i in (0, 16, 28, 31, 32, 33, 36, 48, 64)]
    Y = [Q(i, 128) for i in (0, 1, 4, 16, 32, 48, 64)]
    M, G, E = interval_matrices(X)
    m, g, e = interval_matrices(Y)
    t = Q(3, 5)
    for parity in [0, 1]:
        # Clamped at x=0 and y=1/2. Even reflection at x=1/2.
        indices = [
            (i, j)
            for i in range(2, 17)
            for j in range(12)
            if j != 1 - parity and (j >= 2 or i >= 10)
        ]
        assert len(indices) == 157
        check_hermite_edges(X, Y, indices, parity, Q(1, 4))

        def entry(i, j, k, l):
            return (
                E[i][k] * m[j][l]
                + 2 * t * G[i][k] * g[j][l]
                + t * t * M[i][k] * e[j][l]
                - 2891 * M[i][k] * m[j][l]
            )

        a = [[entry(i, j, k, l) for k, l in indices] for i, j in indices]
        den = lcm(*(x.denominator for row in a for x in row))
        z = [[int(x * den) for x in row] for row in a]
        h = reduce(gcd, (x for row in z for x in row))
        z = [[x // h for x in row] for row in z]
        signs, det = bareiss(z)
        print(
            "plate parity",
            parity,
            "negative leading minors",
            [i + 1 for i, v in enumerate(signs) if v < 0],
            "determinant mod 1000000007",
            det % 1000000007,
            flush=True,
        )
        assert det < 0 and signs == [1] * 156 + [-1]
        assert det % 1000000007 == (17502231, 997072147)[parity]


def planar_buckling():
    """Upper bound the small constraint Gram matrices by integer rounding."""
    N, scale = 256, 10**10
    T = Q(441, 50)
    # For odd m, sin(m theta)/sin(theta) with cos(2 theta)=1/5.
    vals = [Q(1), Q(7, 5)]
    while len(vals) < N // 2:
        vals.append(Q(2, 5) * vals[-1] - vals[-2])

    def weight(m, n):
        z = Q(5 * m * m + 3 * n * n, 5)
        return z * (z - T)

    assert [(i, j) for i, j in product(range(1, 5), repeat=2) if weight(i, j) <= 0] == [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 2),
    ]
    assert weight(1, 5) > 0 and weight(5, 1) > 0
    assert (Q(3, 5) - T / N**2) * Q(3, 5) > Q(1, 3)
    for a, b, piv in [(1, 1, [1, 6]), (2, 1, [3]), (2, 2, [2])]:

        def column(m, n):
            v = [n * (m == a)]
            if a == 1:
                v.append(n * (m == 3))
            v.append(m * (n == b))
            if a == 1:
                v.append(m * (n == 3))
            if b == 1:
                eps = (-1) ** (n // 2)
                v.append(eps * (0, 1, 1, 1, 0, -1, -1, -1)[m % 8])
                if a == 1:
                    v.append(eps * vals[m // 2])
            return v

        r = len(column(a, b))
        H = [[0] * r for i in range(r)]
        for m, n in product(range(a, N + 1, 2), range(b, N + 1, 2)):
            w = weight(m, n)
            c = column(m, n)
            nz = [i for i, x in enumerate(c) if x]
            for i in nz:
                for j in nz:
                    H[i][j] += (scale * c[i] * c[j]) // w
        for i, j in product(range(r), repeat=2):
            H[i][j] = Q(H[i][j], scale)
            if i == j:
                H[i][i] += Q(r * 128**2, scale)
                H[i][i] += Q(3, N - 1) if i < (4 if a == 1 else 2) else Q(15, N * N)
        assert detsigns(H) == piv
        print("slit parities", a, b, "negative pivots", piv)


def pi_check():
    def partial(x, n):
        return sum((-1) ** i * x ** (2 * i + 1) / (2 * i + 1) for i in range(n))

    p, q = Q(1, 5), Q(1, 239)
    lo, hi = Q(314159, 100000), Q(314160, 100000)
    assert lo < 16 * partial(p, 10) - 4 * partial(q, 5)
    assert hi > 16 * partial(p, 11) - 4 * partial(q, 4)
    assert Q(17, 5) * Q(441, 50) * lo**4 > Q(101, 100) * 2891
    return lo, hi


def interval_pair(c):
    # [x(1-x)]^2 (1+c x(1-x))
    f = [0, 0, 1, c - 2, 1 - 3 * c, 3 * c, -c]
    g = derivative(f)
    h = derivative(g)
    return inner(g, g) / inner(f, f), inner(h, h) / inner(f, f)


def ball_pair(d, c):
    # (1-r^2)^2 (1+c r^2)
    f = [1, c - 2, 1 - 2 * c, c]
    g = [2 * i * (2 * i + d - 2) * f[i] for i in range(1, 4)]

    def radial(p, q):
        return sum(
            Q(x * y, 2 * (i + j) + d) for i, x in enumerate(p) for j, y in enumerate(q)
        )

    return -radial(f, g) / radial(f, f), radial(g, g) / radial(f, f)


def bessel(n, x, k):
    term = s = Q(1)
    for i in range(1, k + 1):
        term *= -(x**2) / (4 * i * (n + i))
        s += term
    assert x * x < 4 * (k + 2) * (n + k + 2)
    return s


def boxes():
    lo, hi = pi_check()
    z = Q(9, 80)
    T = Q(383, 100)

    def lower(k):
        y = z * k

        def w(m):
            return (m * m + y) * (m * m + y - T)

        tail = Q(1, 40) / (1 - T / 441)
        return w(1) + 1 / (sum(Q(m * m, w(m)) for m in range(3, 21, 2)) + tail)

    sq = sorted(
        {
            n * n + p * p
            for n, p in product(range(1, 6), repeat=2)
            if 1 + z * (n * n + p * p) < T
        }
    )
    assert 1 + 37 * z > T and sq == [2, 5, 8, 10, 13, 17, 18, 20, 25]
    print("box reduced weights", [(k, display(lower(k))) for k in sq])
    assert all(
        lower(k) > Q(x, 1000)
        for k, x in zip(sq, [8, -143, -69, 106, 554, 1500, 1800, 2470, 4590])
    )
    for p in [1, 2]:
        tail = 1 / (14 * z * z * (1 - (T - 1 - z * p * p) / (64 * z)))
        cost = 16 / lower(16 + p * p) + 36 / lower(36 + p * p) + tail
        assert lower(4 + p * p) > -Q(3, 20) and cost < 24
        print("box even-line cost", p, display(cost))
    s, u = interval_pair(Q(1, 2))
    g, v = interval_pair(Q(-3, 2))
    assert (s, u, g, v) == (Q(5798, 473), Q(21528, 43), Q(5538, 499), Q(298584, 499))
    upper = (u + 2 * z * z * v + 4 * z * s * g + 2 * z * z * g * g) / lo**4
    assert upper < Q(596, 100)
    a = Q(25, 16)
    assert a**2 * Q(5, 4) ** 4 < Q(597, 100) < a * T
    assert 1 + 5 * z == a and 25 * a / hi**2 > T
    print("3D trial bounds", display(upper), display(a**2 * Q(5, 4) ** 4))
    k = Q(44, 25)
    assert bessel(Q(5, 2), Q(5), 9) > 0 and Q(5, 2) + lo > 5
    assert bessel(1, Q(383, 100), 9) > 0 and 1 + lo > Q(383, 100)
    assert bessel(3, Q(6), 9) > 0 and 3 + lo > 6
    assert bessel(Q(3, 2), Q(449, 100), 9) > 0 and Q(3, 2) + lo > Q(449, 100)
    assert 1 + Q(3, 8) * (Q(449, 100) / hi) ** 2 > k
    p, r = ball_pair(3, Q(0))
    assert (p, r) == (11, Q(495, 2))
    cyl = (u + 2 * Q(3, 8) * s * p + Q(3, 8) ** 2 * r) / lo**4
    assert ball_pair(4, Q(-2, 5))[1] == Q(10416, 23)
    four = ball_pair(4, Q(-2, 5))[1] * k * k / Q(383, 100) ** 4
    print("4D trial bounds", display(cyl), display(four))
    assert max(cyl, four) < Q(654, 100) < k * Q(93, 25)
    assert 36 * k / Q(383, 100) ** 2 > Q(93, 25)
    assert 4 * (Q(81, 16) - Q(81, 64) ** 2) > Q(93, 25) ** 2
    assert Q(81, 64) < 2


def dimensions():
    # The proof for general d is analytic. These are finite cross-checks.
    # At hole radius 1 in dimension 4, D w = log(s) - 1/2 + 1/(2s^2).
    # Represent a linear combination of powers and a constant times log(s).
    def derive(poly, log=0):
        out = {i - 1: i * x for i, x in poly.items() if i * x}
        if log:
            out[-1] = log
        return out

    def lap4(poly, log=0):
        grad = derive(poly, log)
        div = derive({i + 3: x for i, x in grad.items()})
        return {i - 3: x for i, x in div.items()}

    w = {0: -Q(1, 2), -2: Q(1, 2)}
    assert sum(w.values()) == sum(derive(w, 1).values()) == 0
    lap = lap4(w, 1)
    assert lap == {-2: 2} and lap4(lap) == {}
    assert {i + 3: -x for i, x in derive(lap).items()} == {0: 4}
    for d in range(4, 201):
        p = Q(d, d + 2)
        T = p * (1 + Q(4, d)) ** 2
        assert T < 2 or (T - 2) ** 2 < 4 * (1 - p)
        if d >= 5:
            radial = {0: 1, 4 - d: -Q(d - 2, 2), 2 - d: Q(d - 4, 2)}
            assert sum(radial.values()) == sum(i * x for i, x in radial.items()) == 0
            lap = {
                i - 2: i * (i + d - 2) * x for i, x in radial.items() if i * (i + d - 2)
            }
            assert lap == {2 - d: (d - 2) * (d - 4)}
            assert -sum(i * x for i, x in lap.items()) == (d - 2) ** 2 * (d - 4)
    # Summing the d coordinate trials costs d copies of the mass.
    for d in range(2, 201):
        assert Q(4 * d, d * d) == Q(4, d)
        assert Q(d, d + 2) * (1 + Q(4, d)) == Q(d + 4, d + 2)
    # b_(d+4)/b_d < e_(d+4)/e_d follows from the gamma recurrence.
    # This spot check does not prove the sign; the paper uses the integrals.
    for d in range(2, 99):
        assert Q(d, d + 1) * Q(d + 2, d + 3) < Q(d + 1, d + 3)
    print("finite dimension checks passed")


def weyl():
    """Independent floating-point diagnostic, not used to certify a bound.

    For power k use the area below arccos(t^k), integrate t first,
    and put theta = (1-u^2) pi/2 to remove endpoint singularities.
    """

    def integral(exponent):
        n = 8192

        def f(u):
            return u * sin(pi * u * u / 2) ** exponent

        terms = ((4 if i % 2 else 2) * f(i / n) for i in range(1, n))
        return (1 + fsum(terms)) / (3 * n)

    for d in [2, 3, 4, 5, 8, 21, 42, 99, 200]:
        b = exp(lgamma(d / 2) - lgamma((d + 1) / 2)) / (2 * sqrt(pi))
        e2 = exp(lgamma((d + 1) / 4) - lgamma((d + 3) / 4)) / (2 * sqrt(pi))
        err = max(abs(integral(d - 1) - b), abs(integral((d - 1) / 2) - e2))

        print("Weyl d=%d  2e-b=%.12g  quadrature error=%.2g" % (d, e2 - b, err))


def detsigns(rows):
    den = lcm(*(x.denominator for row in rows for x in row))
    a = [[int(x * den) for x in row] for row in rows]
    signs, _ = bareiss(a)
    seq = [1] + signs
    flips = [i for i in range(1, len(seq)) if seq[i] != seq[i - 1]]
    return flips


def double_legendre(n):
    """Twice integrate the Legendre polynomial on [-1,1] from -1."""
    # Rodrigues expansion in x on [0,1], P_n(2x-1).
    return [0, 0] + [
        Q(4 * (-1) ** (n - i) * comb(n, i) * comb(n + i, i), (i + 1) * (i + 2))
        for i in range(n + 1)
    ]


def transverse(d, coef):
    v = [0] * (d + 9)
    for k, c in enumerate(coef):
        for i, x in enumerate(double_legendre(d + 2 * k)):
            v[i] += c * x
    assert sum(v) == sum(derivative(v)) == 0
    return v


def convex_strip():
    D = Q(53, 5)
    T = Q(157, 10)
    assert 166 < D * T
    lim = [Q(3099, 1000), Q(257, 100), Q(1265, 1000)]
    assert all(D - i * i < x * x for i, x in enumerate(lim, 1)) and sum(lim) < Q(
        694, 100
    )

    def w(m, y):
        return (m * m + y) * (m * m + y - T)

    tail = 1 / (40 * (1 - T / 441))

    def pos(k, y):
        return sum(m * m / w(m, y) for m in range(k, 21, 2)) + tail

    K = []
    for i in range(134):
        a = Q(i, 20)
        z = 1 / (-w(1, a + Q(1, 20))) + 9 / (-w(3, a)) - pos(5, a)
        K.append(z)
    print("strip odd two-mode minimum", display(min(K)))
    assert Q(83, 100000) < min(K) < Q(84, 100000)
    for m, x in [(1, Q(378, 100)), (2, Q(315, 100))]:
        y = x * x
        assert T / 2 < m * m + y < T
        h = m * m / (-w(m, y)) - pos(m + 2, y)
        print("strip last-mode slack", m, display(h))
        assert h > Q(3, 1000)
    v = transverse(2, [13, 6, 2, 0])
    u = transverse(3, [41, -1, 2, 0])
    r = transverse(2, [-5, -85, 36, -8])
    pi, _ = pi_check()
    for x, space in [(Q(34, 10), [v]), (Q(275, 100), [u]), (Q(87, 100), [v, r])]:

        def gap(f, g):
            s = derivative(f)
            t = derivative(g)
            return (
                (166 - x**4) * inner(f, g)
                - 2 * x * x * inner(s, t) / pi**2
                - inner(derivative(s), derivative(t)) / pi**4
            )

        A = [[gap(f, g) for g in space] for f in space]
        assert not detsigns(A)
        assert (
            A[0][0]
            > {Q(34, 10): Q(34, 100), Q(275, 100): Q(82, 100), Q(87, 100): Q(160)}[x]
        )
        if len(A) > 1:
            assert A[0][0] * A[1][1] - A[0][1] ** 2 > 31
        print(
            "strip trial positive minors",
            display(x),
            display(A[0][0]),
            display(A[0][0] * A[1][1] - A[0][1] ** 2) if len(A) > 1 else None,
        )
    assert Q(34, 10) + Q(275, 100) + Q(87, 100) == Q(702, 100)
    assert Q(378, 100) + Q(315, 100) < Q(694, 100)
    assert Q(702 - 694, 100) * 57 - Q("3.53") >= 1


def up_index(A):
    """Lower bound on negative index by upper Schur complements.
    A is a list of sparse upper rows, scaled by 10^38. Each plate entry
    has been rounded down with absolute error at most one unit.
    """
    n = len(A)
    for i, row in enumerate(A):
        row[i] = row.get(i, 0) + n
    neg = 0
    for i, row in enumerate(A):
        p = row[i]
        assert p
        neg += p < 0
        J = sorted(j for j in row if j > i and row[j])
        for k, j in enumerate(J):
            r = A[j]
            v = row[j]
            for l in J[k:]:
                r[l] = r.get(l, 0) + ((-v) * row[l]) // p
            r[j] += len(J)
    return neg


def ceiling_root(q):
    x = isqrt(q.numerator // q.denominator)
    return x + (x * x < q)


def rect_count(t, T, a, b):
    """Upper bound on buckling count in one parity."""
    # Cut at even limits, no smaller than 64 and 64/sqrt(t).
    X, Y = 6, ceiling_root(9 / t)
    U, V = 64, 2 * ceiling_root(1024 / t)
    assert T < min(U * U, t * V * V) and X <= U // 2 and Y <= V // 2
    # Each reciprocal is rounded down to a multiple of 10^-50.
    # Upper-bound row sums of all reciprocal-rounding errors.
    D = 10**38
    W = 10**50
    s, r = t.numerator, t.denominator
    h, k = T.numerator, T.denominator
    num = r * r * k * W
    ns = range(b, V + 1, 2)
    yy = [s * n * n for n in ns]
    A = [{} for _ in range(X + Y)]
    cnt = 0
    assert U * V * max(U, V) ** 2 * D < W
    for i, m in enumerate(range(a, U + 1, 2)):
        for j, y in enumerate(yy):
            u = m * m * r + y
            den = u * (u * k - h * r)
            assert den
            cnt += den < 0
            if i >= X and j >= Y:
                continue
            w = num // den
            if i < X:
                n = ns[j]
                A[i][i] = A[i].get(i, 0) + n * n * w
                if j < Y:
                    A[i][X + j] = m * n * w
            if j < Y:
                row = A[X + j]
                row[X + j] = row.get(X + j, 0) + m * m * w
    rows = [1 / (2 * (V - 1) * t * (t - T / V**2))] * X + [
        1 / (2 * (U - 1) * (1 - T / U**2))
    ] * Y
    for i, row in enumerate(A):
        for j in row:
            row[j] = row[j] * D // W
        row[i] += int(rows[i] * D) + 2 * (X + Y)
    lost = up_index(A)
    assert 0 <= lost <= cnt
    return cnt - lost


def rectangle_membrane(t, j):
    # Count using the first j modes on each axis, pruning with an
    # upper bound supplied by positions (1,n), 1 <= n <= j.
    lim = 1 + t * j * j
    iy = [t * i * i for i in range(1, j + 1)]
    return sorted(
        m * m + y
        for m in range(1, min(j, ceiling_root(lim)) + 1)
        for y in iy
        if m * m + y <= lim
    )[j - 1]


def leg_pair(i, j):
    # F_i, F_j integrated on [0,1], with physical derivatives.
    # A Legendre coefficient is keyed by its degree.
    def once(c):
        v = {}
        for n, x in c.items():
            u = Q(x, 2 * n + 1)
            v[n + 1] = v.get(n + 1, 0) + u
            v[n - 1] = v.get(n - 1, 0) - u
        return v

    v, w = {i: 1}, {j: 1}
    gram = []
    for r in (2, 1, 0):
        gram.append(4**r * sum(Q(x * w.get(n, 0), 2 * n + 1) for n, x in v.items()))
        if r:
            v, w = once(v), once(w)
    return tuple(reversed(gram))


@lru_cache(None)
def leg_rows(a, n):
    return [
        [leg_pair(2 * i + 2 + a, 2 * j + 2 + a) for j in range(i, min(n, i + 3))]
        for i in range(n)
    ]


def integer_leg(a, n):
    def clear(c):
        d = lcm(*(x.denominator for x in c))
        return (d,) + tuple(int(x * d) for x in c)

    return [[clear(y) for y in row] for row in leg_rows(a, n)]


def rect_plate(t, H, j, a, b):
    # Long direction first. The nonzero band is independent of j.
    nx, ny = 6, (j + 1) // 2 + 5
    X, Y = integer_leg(a - 1, nx), integer_leg(b - 1, ny)
    A = [{} for _ in range(nx * ny)]
    c = H * Q("3.14159") ** 4
    d = lcm(c.denominator, t.denominator**2)
    d1, d2, d3 = int(2 * t * d), int(t * t * d), int(c * d)
    D = 10**38
    for j0, row in enumerate(Y):
        for dy, (q, m, g, e) in enumerate(row):
            for i0, col in enumerate(X):
                for dx, (r, M, G, E) in enumerate(col):
                    v = (
                        (d * m * E + d1 * g * G + d2 * e * M - d3 * m * M)
                        * D
                        // (q * r * d)
                    )
                    A[j0 * nx + i0][(j0 + dy) * nx + i0 + dx] = v
                    if dy and dx:
                        A[j0 * nx + i0 + dx][(j0 + dy) * nx + i0] = v
    return up_index(A)


# Four cuts. Sine/cosine values are multiplied by C and rounded
# with proved error below 2 units. All products thereafter are integers.
C = 10**28


def sine_table():
    def atan(x):
        return sum((-1) ** i * x ** (2 * i + 1) / (2 * i + 1) for i in range(30))

    # Alternating lower and upper bounds in Machin's formula.
    p, q = Q(1, 5), Q(1, 239)
    lo = 16 * atan(p) - 4 * (atan(q) + q**61 / 61)
    hi = 16 * (atan(p) + p**61 / 61) - 4 * atan(q)
    D = 10**36
    pi_int = int(D * lo)
    assert pi_int + 1 > D * hi
    tab = []
    # Round pi and then pi*h/1000 down in units of 10^-36. In the Taylor
    # recurrence each error is multiplied by at most 2^2/6.
    for h in range(501):
        x = pi_int * h // 1000
        a = v = x
        for i in range(1, 21):
            a = a * x * x // (D * D * 2 * i * (2 * i + 1))
            v += (-1) ** i * a
        tab.append(v * C // D)
    assert Q(100, D) + Q(2**43, factorial(43)) < Q(1, C)
    half = tab + tab[-2:0:-1]
    return half + [-x for x in half]


def cross_buckling():
    # Entries are sums of products f(m)g(n). Group terms to avoid
    # forming a dense outer product at each (m,n).
    sin = sine_table()
    N, W = 2000, 10**32
    horizontal = (310, 305, 292, 272, 244, 209, 167, 118, 62)
    vertical = (40, 38, 33, 25, 14)
    assert len(horizontal) + len(vertical) == 14
    assert 0 < min(horizontal) <= max(horizontal) <= 310
    assert 0 < min(vertical) <= max(vertical) <= 40
    T = Q(1689, 100)
    d = 1 - T / N**2
    assert 1 / ((N - 1) * d) < Q(102, 100 * N)
    assert 2 * 14 / (4 * (N - 1) ** 2 * d) < Q(8, N * N)
    # Normal derivative integrated on [0.17,0.31].
    assert (Q(1, N - 1) + Q(2, N**2)) / d * 2 < Q(3, N)
    assert 1 + (N + 1) ** 2 > T
    assert 2 / (2 * (N - 1) ** 2 * d) < Q(8, N * N)
    # Uniform entrywise error for the truncated matrix.
    err = Q(4 * N, C)
    assert 22 * (N // 2) ** 2 * (100 * err * (2 * N + err) + Q(N * N, W)) < Q(1, 10**11)
    for a, b, target, loss in [(1, 1, 3, 3), (1, 2, 2, 1), (2, 1, 2, 2), (2, 2, 1, 1)]:
        X = horizontal if a == b == 1 else ((310,) if b == 1 else ())
        Y = vertical if a == b == 1 else ()
        line = int(a == b == 2)
        size = 8 + len(X) + len(Y) + line
        H = [[0] * size for _ in range(size)]
        ms, ns = range(a, N + 1, 2), range(b, N + 1, 2)

        # h_i(m) times (-1)^(n//2); or times n*(-1)^(n//2)
        # for the integrated derivative. Vertical points use the
        # transposed factors. Each h is scaled by C.
        def values(m):
            if line:
                return [
                    (sin[(500 + 170 * m) % 2000] - sin[(500 + 310 * m) % 2000]) // m
                ]
            return [sin[m * x % 2000] for x in X]

        yvals = [[sin[n * y % 2000] for n in ns] for y in Y]
        colsum = [0] * len(ns)
        nn = [11 * n * n for n in ns]
        hn = [(-1) ** (n // 2) * (n if line else 1) for n in ns]
        cnt = 0
        for i, m in enumerate(ms):
            row = []
            for y in nn:
                u = 10 * m * m + y
                v = u * (10 * u - 1689)
                assert abs(v) >= 10
                cnt += v < 0
                row.append(1000 * W // v)
            h = values(m)
            # Edge derivatives on row i and the first four columns.
            sg = (-1) ** (m // 2)
            for j in range(4):
                w = row[j]
                H[4 + j][4 + j] += m * m * w * C * C
                if i < 4:
                    H[i][4 + j] = ns[j] * m * w * C * C
                for k, val in enumerate(h, 8):
                    H[4 + j][k] += m * w * val * hn[j] * C
                for k, vec in enumerate(yvals, 8 + len(h)):
                    H[4 + j][k] += m * w * sg * vec[j] * C
            if i < 4:
                H[i][i] = sum(n * n * w for n, w in zip(ns, row)) * C * C
                for k, val in enumerate(h, 8):
                    H[i][k] = sum(n * z * w for n, z, w in zip(ns, hn, row)) * val * C
                for k, vec in enumerate(yvals, 8 + len(h)):
                    H[i][k] = sum(n * w * z for n, w, z in zip(ns, row, vec)) * sg * C
            if h:
                v = sum(row) if not line else sum(n * n * w for n, w in zip(ns, row))
                for j in range(len(h)):
                    for k in range(j, len(h)):
                        H[8 + j][8 + k] += v * h[j] * h[k]
            if Y:
                colsum = [s + w for s, w in zip(colsum, row)]
                alt = [z * w for z, w in zip(hn, row)]
                for k, vec in enumerate(yvals, 8 + len(h)):
                    v = sg * sum(w * z for w, z in zip(alt, vec))
                    for j, val in enumerate(h, 8):
                        H[j][k] += v * val
        for j, vec in enumerate(yvals, 8 + len(X)):
            for k, vec2 in enumerate(yvals, 8 + len(X)):
                H[j][k] = sum(w * z * u for w, z, u in zip(colsum, vec, vec2))
        for i in range(size):
            for j in range(i, size):
                H[i][j] = H[j][i] = Q(H[i][j], C * C * W)
            H[i][i] += Q(1, 10**11)
            H[i][i] += Q(102, 100 * N) if i < 8 else Q(3, N) if line else Q(8, N * N)
        pivots = detsigns(H)
        print("four cuts", a, b, cnt, pivots, flush=True)
        assert cnt == target and len(pivots) == loss
        assert (
            pivots
            == {(1, 1): [1, 9, 20], (1, 2): [5], (2, 1): [1, 9], (2, 2): [9]}[a, b]
        )


def negative_vector(H):
    """Find an integer vector by rounded elimination, then test it exactly.
    H is a sparse upper triangle. No inference uses rounded pivot signs.
    """
    D = 10**32
    A = [{j: int(v * D) for j, v in row.items()} for row in H]
    for i, row in enumerate(A):
        p = row[i]
        if p < 0:
            break
        assert p > 0
        J = sorted(j for j in row if j > i and row[j])
        for k, j in enumerate(J):
            col = A[j]
            u = row[j]
            for l in J[k:]:
                col[l] = col.get(l, 0) - u * row[l] // p
    else:
        raise AssertionError("No negative direction found")
    x = [0] * len(A)
    x[i] = D
    for j in reversed(range(i)):
        x[j] = -sum(v * x[k] for k, v in A[j].items() if j < k <= i) // A[j][j]
    value = sum(
        (1 if i == j else 2) * v * x[i] * x[j]
        for i, row in enumerate(H)
        for j, v in row.items()
        if x[i] and x[j]
    )
    assert value < 0
    return i + 1, value / D**2, x, D


def element_check(X, Y, ix, parity, coefficients, scale, expected):
    """Reconstruct the bicubics from their corner data. Check the two
    traces and integrate the square of the actual Laplacian directly,
    independently of the tensor Gram matrices and integration by parts.
    """

    def cubic(a, b, c, d, h):
        # Endpoint values a,c and slopes b,d on an interval of length h.
        s, u = h * b, c - a
        return [a, s, 3 * u - 2 * s - h * d, -2 * u + s + h * d]

    def square_integral(P):
        terms = [(i, j, z) for i, row in enumerate(P) for j, z in enumerate(row) if z]
        return sum(
            Q(z * w, (i + k + 1) * (j + l + 1))
            for i, j, z in terms
            for k, l, w in terms
        )

    def ends(P):
        return (
            P[0],
            P[1],
            [sum(col) for col in zip(*P)],
            [sum(i * u for i, u in enumerate(col)) for col in zip(*P)],
        )

    assert len(ix) == len(coefficients)
    data = dict(zip(ix, coefficients))
    t, half = Q(11, 10), Q(1, 2)
    E = M = 0
    assert Q(".31") in X and Q(".46") in Y
    for i, (a, b) in enumerate(zip(X, X[1:])):
        for j, (c, d) in enumerate(zip(Y, Y[1:])):
            h, g = b - a, d - c
            rows = [
                cubic(*[data.get((2 * i + u, 2 * j + w), 0) for u in range(4)], h)
                for w in range(4)
            ]
            P = [cubic(*col, g) for col in zip(*rows)]
            left, dl, right, dr = ends(P)
            bot, db, top, dt = ends(list(zip(*P)))
            if a == 0:
                assert not any(left + dl)
            if b == half:
                assert not any(dr)
                if c >= Q(".46"):
                    assert not any(right)
            if d == half:
                assert not any(top + dt)
            if c == 0:
                assert not any(db if parity == 0 else bot)
                if b <= Q(".31"):
                    assert not any(bot + db)
            lap = [[Q(0)] * 4 for _ in range(4)]
            for k, l in product(range(4), repeat=2):
                if k >= 2:
                    lap[k - 2][l] += P[k][l] * k * (k - 1) / h**2
                if l >= 2:
                    lap[k][l - 2] += P[k][l] * l * (l - 1) * t / g**2
            E += h * g * square_integral(lap)
            M += h * g * square_integral(P)
    assert M > 0
    assert E - Q("91.2") * Q("3.14159") ** 4 * M == expected * scale**2


def cross_plate():
    a, b, c = Q(31, 100), Q(46, 100), Q(1, 2)
    P = [Q(1, 2**k) for k in range(6)]
    X = sorted({h for r in P for h in (a * (1 - r), a + (c - a) * r, c - (c - a) * r)})
    Y = sorted(
        {h for r in P for h in (b * r / 2, b - b * r / 2, b + (c - b) * r)} | {Q(0), b}
    )
    assert X[0] == Y[0] == 0 and X[-1] == Y[-1] == c
    assert a in X and b in Y
    M, G, E = interval_matrices(X)
    m, g, e = interval_matrices(Y)
    t = Q(11, 10)
    H = Q("91.2") * pi_check()[0] ** 4
    for parity in (0, 1):
        ix = [
            (i, j)
            for i in range(2, len(M) - 1)
            for j in range(len(m) - 2)
            if j != 1 - parity
            and (j >= 2 or X[i // 2] > a)
            and (i < len(M) - 2 or Y[j // 2] < b)
        ]
        check_hermite_edges(X, Y, ix, parity, a, b)
        A = []
        for h, (i, j) in enumerate(ix):
            row = {}
            for d in range(h, len(ix)):
                k, l = ix[d]
                if k // 2 - i // 2 > 1:
                    break
                if abs(l // 2 - j // 2) <= 1:
                    row[d] = (
                        E[i][k] * m[j][l]
                        + 2 * t * G[i][k] * g[j][l]
                        + M[i][k] * (t * t * e[j][l] - H * m[j][l])
                    )
            A.append(row)
        step, val, coeffs, scale = negative_vector(A)
        assert step == len(A) == 1061
        assert val < (-Q(97, 1000), -Q(254, 1000))[parity]
        element_check(X, Y, ix, parity, coeffs, scale, val)
        print("four-cut plate", parity, len(A), step, display(val), flush=True)


def p_mul(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


def p_sum(*args):
    a = [0] * max(len(p) for c, p in args)
    for c, p in args:
        for i, x in enumerate(p):
            a[i] += c * x
    return a


def p_pow(p, n):
    r = [1]
    for _ in range(n):
        r = p_mul(r, p)
    return r


def shifted(a, i):
    return [0] * i + a


def moment(a):
    # average over [-1,1]
    return sum(Q(a[i], i + 1) for i in range(0, len(a), 2))


def curved_grams(d, eta, t, a, b, k, nx, ny, nh):
    """Columns consist of h^2 X(r) Y(v), v=s/h(r)."""
    h = [1] + [0] * (2 * d - 1) + [-eta]
    hp = derivative(h)
    h2 = p_mul(h, h)
    hh = p_mul(h, hp)
    hpp = p_mul(hp, hp)
    hd = p_mul(h, derivative(hp))
    xy = p_pow([1, 0, -1], k)

    def space(p, n):
        return [shifted(xy, 2 * i + p) for i in range(n)]

    X = space(a, nx)
    Y = space(b, ny)

    # Expand -Delta/4 into a sum of separated factors
    def parts(f):
        v = p_mul(h2, f)
        w = p_mul(p_sum((2, hpp), (1, hd)), f)
        return [
            v,
            p_sum((-1, derivative(derivative(v)))),
            p_sum((2, p_mul(hh, derivative(f))), (1, w)),
            p_sum((-1, p_mul(hpp, f))),
            p_sum((-t, f)),
        ]

    def other(f):
        g = derivative(f)
        l = derivative(g)
        return [f, f, shifted(g, 1), shifted(l, 2), l]

    U = list(map(parts, X))
    V = list(map(other, Y))

    # Cache the one-dimensional moments of each product.
    def tab(F, weight):
        part = [[p_mul(weight, z) for z in r] for r in F]
        return [
            [[[moment(p_mul(z, w)) for w in s] for z in r] for s in F] for r in part
        ]

    A = tab(U, h)
    B = tab(V, [1])
    ix = list(product(range(nx), range(ny)))
    M, G, E = [], [], []
    for i, j in ix:
        m, g, e = [], [], []
        for l, r in ix:
            u, v = A[i][l], B[j][r]
            m.append(u[0][0] * v[0][0])
            g.append(4 * sum(u[0][p] * v[0][p] for p in range(1, 5)))
            e.append(
                16 * sum(u[p][q] * v[p][q] for p in range(1, 5) for q in range(1, 5))
            )
        M.append(m)
        G.append(g)
        E.append(e)
    assert G == list(map(list, zip(*G)))
    if nh:
        # Real part (b=0) or sqrt(t) times imaginary part (b=1)
        # of (r+i*s/sqrt(t))^n.
        ns = [a + b + 2 * u for u in range(nh)]
        L = 2 * max(ns) + max(len(X[-1]), len(Y[-1])) + 5
        # Cache moments needed for harmonic corrections.
        maxdeg = 2 * max(ns) + 2
        moms = []
        for l in range(maxdeg + 1):
            p = p_pow(h, l + 1)
            moms.append(
                [
                    sum(Q(x, k + i + 1) for k, x in enumerate(p) if x)
                    if i % 2 == 0
                    else 0
                    for i in range(L)
                ]
            )
        for i, j in ix:
            for n in ns:
                z = Q(0)
                for l in range(b, n + 1, 2):
                    factor = comb(n, l) * (-1 / t) ** (l // 2)
                    z += (
                        factor
                        * moment(shifted(Y[j], l))
                        * sum(x * moms[l + 2][n - l + r] for r, x in enumerate(X[i]))
                    )
                M[i * ny + j].append(z)
        for u, n in enumerate(ns):
            row = [M[i][len(ix) + u] for i in range(len(ix))]
            for m in ns:
                # product by explicit binomial sums
                row.append(
                    sum(
                        comb(n, l)
                        * comb(m, r)
                        * (-1 / t) ** ((l + r) // 2 - b)
                        * moms[l + r][n + m - l - r]
                        / (l + r + 1)
                        for l in range(b, n + 1, 2)
                        for r in range(b, m + 1, 2)
                    )
                )
            M.append(row)
    return M, G, E


def curved_pivots(d, eta, t, a, b, mode, U, V, nx, ny, nh=0):
    lo, hi = pi_check()
    M, G, E = curved_grams(d, eta, t, a, b, 2, nx, ny, nh)
    assert mode in ("P", "S")
    if mode == "P":
        A = [[z - U * lo**4 * w for z, w in zip(row, col)] for row, col in zip(E, M)]
    else:
        A = [[U * V * hi**4 * z for z in r] for r in M]
        for i, row in enumerate(E):
            for j, z in enumerate(row):
                A[i][j] += z - (U + V) * lo**2 * G[i][j]
    return detsigns(A)


def flux_pivots(d, eta, t, a, b, L, R, n):
    # D = 2(partial_r, sqrt(t) partial_s).  Use 2F=(P,Q/sqrt(t)).
    # For f=h^2 X Y take (P,Q)=(0,-h^3 X integral Y).
    # Divergence free corrections are (z_s,-z_r), z=h*r^i*v^j
    M, G, _ = curved_grams(d, eta, t, a, b, 1, n, n, 0)
    h = [1] + [0] * (2 * d - 1) + [-eta]
    hp = derivative(h)
    h3 = p_pow(h, 3)

    def primitive(p):
        return [0] + [Q(x, i + 1) for i, x in enumerate(p)]

    cols = []
    for i, j in product(range(n), repeat=2):
        X = shifted([1, 0, -1], a + 2 * i)
        Y = shifted([1, 0, -1], b + 2 * j)
        cols.append(([], [([-x for x in p_mul(h3, X)], primitive(Y))]))
    for i, j in product(range(1 - a, 2 * n + 2, 2), range(1 - b, 2 * n + 2, 2)):
        if i + j:
            r = shifted([1], i)
            p = shifted([1], j)
            q = p_sum((j - 1, shifted(hp, i)), (-1, p_mul(h, derivative(r))))
            cols.append(([(r, derivative(p))], [(q, p)]))
    lo, hi = pi_check()

    def dot(p, q):
        return sum(
            moment(p_mul(h, p_mul(x, z))) * moment(p_mul(y, w))
            for x, y in p
            for z, w in q
        )

    A = [
        [hi**4 * L * R * (dot(p, u) + dot(q, v) / t) / 4 for u, v in cols]
        for p, q in cols
    ]
    for i, row in enumerate(M):
        for j, x in enumerate(row):
            A[i][j] += G[i][j] - (L + R) * lo**2 * x
    return detsigns(A)


def planar_extensions():
    lo, hi = pi_check()
    # Four cuts plus a disk.
    L, T, H = Q("5.4"), Q("16.89"), Q("91.2")
    t = Q("1.1")
    assert H < L * T and 1 + 4 * t == L and 4 + t < L
    assert 9 + t > L and 4 + 4 * t > L
    assert 4 + 9 * t - L > 8 and 16 + t - L > 10
    # sin(2 pi x) integrated against the midline trace on [0,1/4]
    assert (Q(1, 4) + Q(1, 10)) / 16 < Q(1, 64) / (L - 4 - t)
    x = Q("2.4048")
    assert bessel(0, x, 9) > 0 and x < Q("3.83")
    assert bessel(2, Q(5), 9) > 0 and 2 + lo > 5
    assert Q(5) ** 2 * L > x * x * T
    assert ball_pair(2, -Q(1, 4))[1] == Q(10752, 103)
    assert Q(10752, 103) * L**2 < x**4 * H
    cross_buckling()
    cross_plate()
    # Two cuts plus a scaled rectangle.
    z, s = Q(".12"), Q("2.3")
    assert (1 + 4 * z) * s >= Q("3.4") and Q("3.84") * s >= Q("8.82")
    for a, b in product((1, 2), repeat=2):
        assert rect_count(z, Q("3.84"), a, b) == 0
    v, w = interval_pair(Q(1, 2))
    p, q = interval_pair(-Q(3, 2))
    assert w + 2 * z * v * p + z * z * q < Q("5.57") * lo**4
    assert Q("5.57") * hi**4 * s * s < 2891
    print("both planar extensions passed", flush=True)


def ovals():
    settings = [
        (
            5,
            1,
            ".25",
            ".2365",
            "5.12",
            "8.31",
            "42.5",
            [2, 2, 1, 1],
            [2, 2, 0, 0],
            [(1, 9, 4, 28), (3, 7, 3, 23)],
            None,
            5,
            [[1, 2], [1, 14], [11], []],
        ),
        (
            6,
            1,
            ".3",
            "6.14",
            "32.6",
            "52.3",
            "1702",
            [3, 1, 2, 1],
            [3, 1, 2, 0],
            [(0, 55, 5, 51), (3, 40, 4, 33)],
            (1, "56", 4, 8, 20),
            6,
            [[1, 7, 25], [13], [1, 7], []],
        ),
        (
            8,
            2,
            ".5",
            ".1216",
            "5.67",
            "8.6",
            "48.74",
            [3, 3, 2, 1],
            [3, 3, 1, 1],
            [(1, 8, 6, 67), (2, 7, 6, 69)],
            (3, "9.4", 7, 9, 58),
            7,
            [[1, 2, 4], [1, 2, 38], [1], [41]],
        ),
    ]
    for j, d, e, t, L, T, H, dc, sc, flux, sig, n, plate_piv in settings:
        e, t, L, T, H = map(Q, [e, t, L, T, H])
        assert H < L * T
        counts = []
        for p in range(4):
            a, b = divmod(p, 2)
            mu = [
                m * m + t * l * l
                for m in range(1 + a, 33, 2)
                for l in range(1 + b, 33, 2)
            ]
            assert 33**2 * min(t, 1) > max(L, 55)
            assert sum(x < L for x in mu) == dc[p]
            assert rect_count(t, T, a + 1, b + 1) == sc[p]
            if sig and sig[0] == p:
                assert rect_count(t, Q(sig[1]), a + 1, b + 1) == sc[p]
            for r, R, k, ix in flux:
                if r == p:
                    assert R > L and sum(x < R for x in mu) == dc[p]
                    assert flux_pivots(d, e, t, a, b, L, R, k) == [ix]
            piv = curved_pivots(d, e, t, a, b, "P", H, 0, n, n)
            assert piv == plate_piv[p]
            counts.append(len(piv))
        if sig:
            p, R, k, nh, ix = sig
            assert Q(R) > T
            assert curved_pivots(d, e, t, p // 2, p % 2, "S", T, Q(R), k, k, nh) == [ix]
        assert sum(dc) - len(flux) == sum(sc) - int(sig is not None) == j - 1
        assert sum(counts) == j
        print("curved sides", j, "plate counts", counts, flush=True)


def beam_rounding():
    # cosh(1.51*pi)*sin(.01*pi) > 1
    lo, hi = pi_check()
    assert (
        sum((lo * Q("1.51")) ** (2 * i) / factorial(2 * i) for i in range(5))
        * (lo / 100 - (hi / 100) ** 3 / 6)
        > 1
    )
    u = list(map(Q, ["3.099", "2.57", "1.265"]))
    v = list(map(Q, ["3.78", "3.15"]))
    w = list(map(Q, ["3.4", "2.75", ".87"]))
    assert 307 * (sum(w) - Q("6.94")) >= Q("3.53") * Q("6.94")
    for j in range(211, 307):

        def last(c):
            return sorted(i / x for x in c for i in range(1, j + 1))[j - 1]

        l = min(last(u), last(v))
        for c in (u, v):
            assert sum((-((-l * x) // 1) - 1) for x in c) < j
        assert sum((l * x - Q(".51")) // 1 for x in w) >= j
    print("beam and integer counts 211 through 306 passed", flush=True)


def rectangle_range():
    data = {
        7: ("0.184", "8.59"),
        9: ("0.14397", "8.9778"),
        10: ("0.37781", "15.609"),
        11: ("0.11773", "9.4096"),
        12: ("0.24836", "15.7012"),
        13: ("0.09934", "9.875"),
        14: ("0.2102", "15.7564"),
        15: ("0.18859", "15.7865"),
        16: ("0.46351", "24.3609"),
        17: ("0.07533", "10.8646"),
        18: ("0.05519", "9.9534"),
        19: ("1/15", "11.3659"),
        20: ("0.10317", "15.3652"),
        21: ("0.3", "24.7782"),
        22: ("0.04451", "10.6466"),
        23: ("0.08725", "15.5079"),
        24: ("0.21373", "23.9729"),
        25: ("0.0698", "15.5456"),
        26: ("0.07493", "15.7315"),
        27: ("0.171", "24.0098"),
        28: ("0.17923", "24.0981"),
        29: ("0.10002", "18.5924"),
        30: ("0.14562", "23.9341"),
        31: ("0.04769", "15.6996"),
        32: ("0.14919", "24.7007"),
        33: ("0.16299", "25.6584"),
        34: ("0.12513", "24.144"),
        35: ("0.27212", "35.8672"),
        36: ("0.28658", "36.5493"),
        37: ("0.10453", "24.1741"),
        38: ("0.15672", "28.1417"),
        39: ("0.22547", "35.7269"),
        40: ("0.23474", "36.4326"),
    }
    offsets = {
        42: "-0.5",
        44: 0,
        45: "1.5",
        46: 0,
        51: "1.25",
        54: 0,
        60: 0,
        62: 0,
        65: "1.25",
        67: "1.5",
        75: 0,
        78: "1.25",
    }
    for j in [7] + list(range(9, 211)):
        if j <= 40:
            t, T = map(Q, data[j])
        else:
            d = Q(offsets.get(j, 1))
            t, T = (Q("6.93") / (j + d)) ** 2, Q("15.75")
        L = rectangle_membrane(t, j)
        B = sum(rect_count(t, T, a, b) for a, b in product((1, 2), repeat=2))
        P = sum(rect_plate(t, L * T, j, a, b) for a, b in product((1, 2), repeat=2))
        assert B < j <= P, (j, B, P)
        if j == 19:
            assert (L, B, P) == (Q(136, 15), 18, 19)
        if j == 210:
            assert (B, P) == (209, 212)
        if j in (7, 9, 19, 40, 41, 100, 210):
            print(
                "rectangle",
                j,
                "membrane",
                L,
                "buckling <=",
                B,
                "plate >=",
                P,
                flush=True,
            )
    print("rectangle range 7 and 9 through 210 passed", flush=True)


if __name__ == "__main__":
    planar_buckling()
    plate()
    planar_extensions()
    ovals()
    rectangle_range()
    convex_strip()
    beam_rounding()
    boxes()
    dimensions()
    if "--quadrature" in argv:
        weyl()
    print("All finite checks passed.")
