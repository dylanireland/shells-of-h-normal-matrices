#!/usr/bin/env python3
"""Second program for the paper "The shell of an H-normal matrix is convex with polyhedral closure".

    python3 second_check.py          (Python 3.8 or later, no packages, no other files)

It shares no code with verify.py.  It makes its own matrices and follows the proof: from vectors w_1, ..., w_M that span the
space it builds one vector w with the same sum of values ([w,w], [Aw,w], [Aw,Aw]), without any search among the vectors w.

Simple blocks (section 5): A = N and its adjoint N' are commuting nilpotent matrices, and the form vanishes on the common kernel
of N and N'.  Direct sums of such blocks are allowed, as in Table 2.  For t = (x, y, z) let D_t = (b N + conj(b) N')/2 + z N'N
with b = x + iy.  T_j is the space of all t with D_t X = 0 for all products X of at least j factors N, N'.  A vector is made in
steps: first its class u modulo NW + N'W, then corrections by products of j = 1, 2, ... factors.  Only the choice of u needs an
equation of degree 2.  It is solved with an error below 10^-30.  Everything else is exact.
Double blocks (section 4): everything is exact.
"""
import random
import sys
from fractions import Fraction as Q
from math import gcd, isqrt

R = random.Random(2)


def check(ok, what):
    if not ok:
        raise SystemExit('ERROR: ' + what)


class C:
    """x + iy with rational x, y"""
    __slots__ = ('x', 'y')

    def __init__(self, x=0, y=0):
        self.x, self.y = Q(x), Q(y)

    def __add__(self, o):
        return C(self.x + o.x, self.y + o.y)

    def __sub__(self, o):
        return C(self.x - o.x, self.y - o.y)

    def __mul__(self, o):
        if isinstance(o, C):
            return C(self.x * o.x - self.y * o.y, self.x * o.y + self.y * o.x)
        return C(self.x * o, self.y * o)

    def __truediv__(self, o):
        d = o.x * o.x + o.y * o.y
        return self * C(o.x / d, -o.y / d)

    def __eq__(self, o):
        return self.x == o.x and self.y == o.y

    def __bool__(self):
        return self.x != 0 or self.y != 0

    def bar(self):
        return C(self.x, -self.y)

    def size(self):
        return max(abs(self.x), abs(self.y))


O, ONE, I = C(0), C(1), C(0, 1)


# ------------------------------------------------------------------------------------------- vectors, matrices, linear equations
def act(M, v):
    out = []
    for row in M:
        s = O
        for m, c in zip(row, v):
            if m and c:
                s = s + m * c
        out.append(s)
    return out


def plus(u, v, c=ONE):
    return [a + b * c if b else a for a, b in zip(u, v)]


def echelon(rows):
    """reduced echelon form over any field; returns the rows that are not 0 and the pivot positions"""
    rows, pivots, k = [list(r) for r in rows], [], 0
    for c in range(len(rows[0]) if rows else 0):
        p = next((i for i in range(k, len(rows)) if rows[i][c]), None)
        if p is None:
            continue
        rows[k], rows[p] = rows[p], rows[k]
        d = rows[k][c]
        rows[k] = [a / d if a else a for a in rows[k]]
        for i in range(len(rows)):
            f = rows[i][c]
            if i != k and f:
                rows[i] = [a - f * b if b else a for a, b in zip(rows[i], rows[k])]
        pivots.append(c)
        k += 1
        if k == len(rows):
            break
    return rows[:k], pivots


def rank(rows):
    return len(echelon(rows)[1])


def solve(rows, right, zero):
    """one solution of rows * z = right, or None"""
    n = len(rows[0])
    E, piv = echelon([list(r) + [b] for r, b in zip(rows, right)])
    if n in piv:
        return None
    z = [zero] * n
    for r, p in zip(E, piv):
        z[p] = r[n]
    return z


def kernel(rows, n, zero, one):
    E, piv = echelon(rows) if rows else ([], [])
    out = []
    for f in range(n):
        if f not in piv:
            z = [zero] * n
            z[f] = one
            for r, p in zip(E, piv):
                z[p] = zero - r[f]
            out.append(z)
    return out


def definite_sign(M):
    """(some positive value, some negative value) of a Hermitian matrix: which signs occur?"""
    M, plus_, minus = [r[:] for r in M], False, False
    while M:
        n = len(M)
        k = next((i for i in range(n) if M[i][i].x), None)
        if k is None:
            return (True, True) if any(c for r in M for c in r) else (plus_, minus)
        d = M[k][k].x
        plus_, minus = plus_ or d > 0, minus or d < 0
        M = [[M[i][j] - M[i][k] * M[k][j] * (1 / d) for j in range(n) if j != k] for i in range(n) if i != k]
    return plus_, minus


# ------------------------------------------------------------------------------------------- simple blocks
class Simple:
    def __init__(self, name, H, N, N1):
        self.name, self.n, self.H, self.N, self.N1 = name, len(H), H, N, N1
        n = self.n
        units = [[ONE if i == j else O for i in range(n)] for j in range(n)]
        check(all(act(N, act(N1, e)) == act(N1, act(N, e)) for e in units), 'N and N1 do not commute: ' + name)
        check(all(self.form(act(N, e), f) == self.form(e, act(N1, f)) for e in units for f in units), 'N1 is not the adjoint of N: ' + name)
        cols = [act(M, e) for M in (N, N1) for e in units]
        self.gens, have = [], [c for c in cols if any(c)]                                 # unit vectors that span W modulo mW
        r = rank(have) if have else 0
        for e in units:
            if rank(have + [e]) > r:
                self.gens.append(e)
                have.append(e)
                r += 1
        self.K = kernel(N + N1, n, O, ONE)
        self.isotropic = all(not self.form(k, l) for k in self.K for l in self.K)
        # level[j]: all vectors X e with a product X of j factors and a generator e, as a dictionary (a, b, number of e) -> vector
        self.level = [{(0, 0, i): e for i, e in enumerate(self.gens)}]
        while any(any(v) for v in self.level[-1].values()):
            new = {}
            for (a, b, i), v in self.level[-1].items():
                new[a + 1, b, i] = act(N, v)
                if a == 0:
                    new[a, b + 1, i] = act(N1, v)
            self.level.append(new)
            check(len(self.level) <= n + 2, 'N is not nilpotent: ' + name)
        self.T = [self.space(j) for j in range(len(self.level) + 1)]
        self.dims = [len(t) for t in self.T]

    def form(self, u, v):
        """[u, v] = v* H u"""
        s = O
        for a, b in zip(act(self.H, u), v):
            if a and b:
                s = s + a * b.bar()
        return s

    def D(self, t, v):
        a, b = act(self.N, v), act(self.N1, v)
        beta = C(t[0], t[1]) * Q(1, 2)
        out = plus([c * beta for c in a], b, beta.bar())
        return plus(out, act(self.N1, a), C(t[2])) if t[2] else out

    def rows(self, basis, vectors):
        """equations sum c_k D(basis_k) v = 0 for all given v, as rows of rational numbers"""
        out = []
        for v in vectors:
            im = [self.D(t, v) for t in basis]
            for i in range(self.n):
                out.append([w[i].x for w in im])
                out.append([w[i].y for w in im])
        return [r for r in out if any(r)]

    def space(self, j):
        """a basis of T_j.  It is enough to test products applied to generators."""
        E = [[Q(1), Q(0), Q(0)], [Q(0), Q(1), Q(0)], [Q(0), Q(0), Q(1)]]
        return kernel(self.rows(E, [v for lev in self.level[j:] for v in lev.values() if any(v)]), 3, Q(0), Q(1))

    def values(self, w):
        return self.form(w, w).x, self.form(act(self.N, w), w), self.form(act(self.N, w), act(self.N, w)).x

    def q(self, t, w):
        return self.form(self.D(t, w), w).x


def complement(small, large):
    """vectors of the list large that span the space of large modulo the space of small"""
    have, out = list(small), []
    r = len(small)
    for t in large:
        if rank(have + [t]) > r:
            have.append(t)
            out.append(t)
            r += 1
    return out


def lemma_dimensions(B):
    """Lemma on the spaces T_j: (a) to (d), and the pattern zeros, ones, at most one two, threes"""
    g, d = [Q(0), Q(0), Q(1)], B.dims
    has_g = lambda t: rank(t + [g]) == len(t)
    for j in range(len(d) - 1):
        check(d[j] <= d[j + 1] <= d[j] + 2 and rank(B.T[j] + B.T[j + 1]) == d[j + 1], 'T_j, inclusion or (c): ' + B.name)
        check(d[j + 1] < 3 or has_g(B.T[j]), 'T_j, (a): ' + B.name)
        check(d[j] < 2 or has_g(B.T[j]), 'T_j, (b): ' + B.name)
        check(d[j] != 2 or d[j + 1] == 3, 'T_j, (d): ' + B.name)
    check(d[-1] == 3 and d[0] < 3, 'T_j, first or last space: ' + B.name)


def lemma_bad(B):
    """The sets of all classes u with D_t X u = 0 for all products X of j factors, for different t in T_(j+1) modulo T_j:
    each of them is a proper subspace, and any two of them are orthogonal for all forms [D_s X ., .] with s in T_(j+1)."""
    found = 0
    for j in range(1, len(B.level)):
        new = complement(B.T[j], B.T[j + 1])
        if len(new) != 2:
            continue
        words = sorted({k[:2] for k in B.level[j]})
        spaces = []
        for a in range(0, 4):
            for b in range(-3, 4):
                if gcd(a, b) == 1 and (a > 0 or b > 0):
                    t = [a * p + b * r for p, r in zip(*new)]
                    im = {k: B.D(t, v) for k, v in B.level[j].items()}
                    rows = [[im[w + (i,)][r] for i in range(len(B.gens))] for w in words for r in range(B.n)]
                    S = kernel([r for r in rows if any(r)], len(B.gens), O, ONE)
                    check(len(S) < len(B.gens), 'a set of the lemma on Bad is not proper: ' + B.name)
                    if S:
                        spaces.append(S)
        found += len(spaces)
        for m, S in enumerate(spaces):
            for S2 in spaces[m + 1:]:
                for c in S:
                    for c2 in S2:
                        e2 = combination(B.gens, c2)
                        for w in words:
                            x = combination([B.level[j][w + (i,)] for i in range(len(B.gens))], c)
                            check(all(not B.form(B.D(s, x), e2) for s in B.T[j + 1]), 'orthogonality in the lemma on Bad: ' + B.name)
    return found


def combination(vectors, coeffs):
    out = [O] * len(vectors[0])
    for v, c in zip(vectors, coeffs):
        if c:
            out = plus(out, v, c)
    return out


def raise_class(B, coeffs, q, h):
    """Proposition "from the class to the vector".  coeffs: a class u, not 0 and not in Bad, for which the equations for T_1 hold;
    q(t), h: the prescribed values of [D_t w, w] and [w, w].  Returns w, or None if u is in Bad."""
    w = combination(B.gens, coeffs)
    for j in range(1, len(B.T) - 1):
        new = complement(B.T[j], B.T[j + 1])
        if not new:
            continue
        need = [q(t) - B.q(t, w) for t in new]
        cols, vals = [], []
        for r in B.level[j].values():                                                      # corrections r and i r
            if any(r):
                z = [B.form(B.D(t, r), w) for t in new]
                cols += [r, [I * c for c in r]]
                vals += [[2 * c.x for c in z], [-2 * c.y for c in z]]
        # one or two corrections whose values span the space of all functionals on T_(j+1) modulo T_j, as far from dependent as possible
        if rank(vals) < len(new):
            return None
        fl = [[float(x) for x in v] for v in vals]
        if len(new) == 1:
            use = [max(range(len(vals)), key=lambda i: abs(fl[i][0]))]
        else:
            use = list(max(((i, k) for i in range(len(vals)) for k in range(i)), key=lambda p: abs(fl[p[0]][0] * fl[p[1]][1] - fl[p[0]][1] * fl[p[1]][0])))
        sol = solve([list(r) for r in zip(*[vals[i] for i in use])], need, Q(0))
        for i, c in zip(use, sol):
            w = plus(w, cols[i], C(c))
    k = next((k for k in B.K if B.form(k, w)), None)
    if k is None:
        return None
    z = B.form(k, w)
    c = z.bar() * ((h - B.form(w, w).x) / (2 * (z.x ** 2 + z.y ** 2)))
    return plus(w, k, c)


def small(k=2):
    return C(R.randint(-k, k), R.randint(-k, k))


def test_exact(B, count):
    """for random classes u outside Bad, and for all kinds of prescribed values that agree with u on T_1"""
    done = 0
    for _ in range(20 * count):
        u = [small() for _ in B.gens]
        if not any(u):
            continue
        w0 = combination(B.gens, u)
        T = list(B.T[1]) + complement(B.T[1], [[Q(1), Q(0), Q(0)], [Q(0), Q(1), Q(0)], [Q(0), Q(0), Q(1)]])
        val = [B.q(t, w0) for t in B.T[1]] + [Q(R.randint(-5, 5)) for _ in range(3 - len(B.T[1]))]
        M = [list(r) for r in zip(*T)]
        q = lambda t: sum((c * v for c, v in zip(solve(M, t, Q(0)), val)), Q(0))
        h = Q(R.randint(-5, 5))
        w = raise_class(B, u, q, h)
        if w is None:
            continue
        check(B.form(w, w).x == h and all(B.q(t, w) == v for t, v in zip(T, val)), 'exact construction: ' + B.name)
        done += 1
        if done == count:
            break
    check(done == count, 'no class outside Bad found: ' + B.name)
    return done


def root(x):
    """rational approximation of a square root, relative error about 2^-120"""
    s = 240 + 2 * x.denominator.bit_length()
    return Q(isqrt((x.numerator << s) // x.denominator), 1 << (s // 2))


def cut(c):
    k = 1 << 130
    return C(Q(round(c.x * k), k), Q(round(c.y * k), k))


def choose_class(B, forms, goal):
    """Proposition "choice of the class": Newton's method for at most two equations b_t(u) = goal, u in coordinates for the generators"""
    m = len(B.gens)
    F = [[[complex(c.x, c.y) for c in r] for r in M] for M in forms]
    g = [float(x) for x in goal]
    while True:
        u = [complex(R.gauss(0, 1), R.gauss(0, 1)) for _ in range(m)]
        if F:
            for _ in range(60):
                W = [[sum(a * b for a, b in zip(r, u)) for r in M] for M in F]
                e = [x - sum((a.conjugate() * b).real for a, b in zip(u, w)) for x, w in zip(g, W)]
                G = [[4 * sum((a.conjugate() * b).real for a, b in zip(p, r)) for r in W] for p in W]
                s = small_solve(G, e)
                if s is None:
                    break
                u = [c + 2 * sum(x * w[i] for x, w in zip(s, W)) for i, c in enumerate(u)]
            if s is None or max(map(abs, e)) > 1e-9 or not .01 < max(map(abs, u)) < 1e3:
                continue
        v = [cut(C(Q(c.real), Q(c.imag))) for c in u]
        for _ in range(4 if F else 0):                                                       # the same steps with 130 binary digits
            W = [act(M, v) for M in forms]
            e = [x - sum((a.bar() * b).x for a, b in zip(v, w)) for x, w in zip(goal, W)]
            G = [[4 * sum((a.bar() * b).x for a, b in zip(p, r)) for r in W] for p in W]
            s = solve(G, e, Q(0))
            if s is None:
                break
            for x, w in zip(s, W):
                v = plus(v, w, C(2 * x))
            v = [cut(c) for c in v]
        else:
            return v


def small_solve(G, e):
    if len(e) == 1:
        return [e[0] / G[0][0]] if G[0][0] > 1e-12 else None
    d = G[0][0] * G[1][1] - G[0][1] * G[1][0]
    if abs(d) < 1e-12:
        return None
    return [(e[0] * G[1][1] - e[1] * G[0][1]) / d, (e[1] * G[0][0] - e[0] * G[1][0]) / d]


def test_family(B, zero):
    """vectors that span the block; zero: with sum b_t(w_i) = 0 for some t in T_1, if the form b_t is indefinite.
    Returns True if the family was of this special kind."""
    while True:
        fam = [[small() for _ in range(B.n)] for _ in range(B.n + 1)]
        if rank(fam) == B.n:
            break
    new = complement(B.T[0], B.T[1])
    special = False
    if zero and new:
        t = new[R.randrange(len(new))]
        val = [B.q(t, w) for w in fam]
        pos, neg = sum(v for v in val if v > 0), -sum(v for v in val if v < 0)
        if pos > 0 and neg > 0:
            c = C(root(neg / pos))
            fam = [[x * c for x in w] if v > 0 else w for w, v in zip(fam, val)]
            special = True
    tot = [B.values(w) for w in fam]
    h, z, r = sum(v[0] for v in tot), C(sum(v[1].x for v in tot), sum(v[1].y for v in tot)), sum(v[2] for v in tot)
    q = lambda t: t[0] * z.x - t[1] * z.y + t[2] * r
    forms = [[[B.form(B.D(t, e), f) for e in B.gens] for f in B.gens] for t in new]
    for _ in range(40):
        u = choose_class(B, forms, [q(t) for t in new])
        w = raise_class(B, u, q, h)
        if w is not None and max(c.size() for c in w) < 10 ** 7:
            break
    else:
        check(False, 'no vector found for a family: ' + B.name)
    h1, z1, r1 = B.values(w)
    err = max(abs(h1 - h), abs(z1.x - z.x), abs(z1.y - z.y), abs(r1 - r))
    check(err < Q(1, 10 ** 30), 'the values of w are wrong: %s, error %.1e' % (B.name, float(err)))
    return special


def test_dual(B):
    """Section 6: [(a + D_t) w, w] >= 0 for all w only if a = 0 and t is in T_1 (the form is indefinite)"""
    H, n = B.H, B.n
    units = [[ONE if i == j else O for i in range(n)] for j in range(n)]
    check(definite_sign(H) == (True, True), 'the form of the block is not indefinite: ' + B.name)

    def gram(a, t):
        im = [plus([c * a for c in e], B.D(t, e)) for e in units]
        return [[B.form(im[j], units[i]) for j in range(n)] for i in range(n)]
    out = complement(B.T[1], [[Q(1), Q(0), Q(0)], [Q(0), Q(1), Q(0)], [Q(0), Q(0), Q(1)]])
    inside = 0
    for _ in range(4):
        t = [Q(0)] * 3
        for b in B.T[1]:
            c = R.randint(-3, 3)
            t = [x + c * y for x, y in zip(t, b)]
        inside += not definite_sign(gram(Q(0), t))[1]
        for a in (Q(1, 50), Q(-1, 50)):
            check(definite_sign(gram(a, t))[1], 'dual cone, a is not 0: ' + B.name)
        for b in out:
            for c in (Q(1, 50), Q(-1, 50)):
                check(definite_sign(gram(Q(0), [x + c * y for x, y in zip(t, b)]))[1], 'dual cone, t is not in T_1: ' + B.name)
    return inside


# ------------------------------------------------------------------------------------------- where the blocks come from
def toeplitz(parts, name):
    """direct sum of polynomials in Jordan blocks; parts: (order, sign, coefficients of J, J^2, ...)"""
    n = sum(p[0] for p in parts)
    H, N, N1 = [[[O] * n for _ in range(n)] for _ in range(3)]
    k = 0
    for m, sign, co in parts:
        for i in range(m):
            H[k + i][k + m - 1 - i] = C(sign)
            for d, c in enumerate(co, 1):
                if i + d < m:
                    N[k + i][k + i + d], N1[k + i][k + i + d] = c, c.bar()
        k += m
    return Simple(name, H, N, N1)


def from_functional(k, deg, kind):
    """k generators; [N^a N'^b e_i, e_j] = f(i, j, a, b), arbitrary numbers for a + b <= deg with the symmetry of a Hermitian form, 0 for a + b > deg.
    The block is the space of all combinations of the N^a N'^b e_i, divided by the radical of this form."""
    f = {}
    for i in range(k):
        for j in range(i, k):
            for s in range(deg + 1):
                for a in range(s + 1):
                    b = s - a
                    if (i, j, a, b) not in f:
                        c = small(1) if s == deg or kind != 'top' and R.random() < .4 else O
                        if kind == 'balanced' and a != b:
                            c = O
                        if i == j and a == b:
                            c = C(c.x)
                        f[i, j, a, b], f[j, i, b, a] = c, c.bar()
    get = lambda p, q, x=0, y=0: f.get((p[0], q[0], p[1] + x + q[2], p[2] + y + q[1]), O)
    words = [(i, a, s - a) for s in range(deg + 1) for a in range(s + 1) for i in range(k)]
    keep = echelon([list(r) for r in zip(*[[get(p, q) for q in words] for p in words])])[1]      # words that are a basis modulo the radical
    base = [words[i] for i in keep]
    n = len(base)
    if n == 0:
        return None
    H = [[get(p, q) for p in base] for q in base]
    mats = []
    for x, y in ((1, 0), (0, 1)):
        E, piv = echelon([H[r] + [get(p, base[r], x, y) for p in base] for r in range(n)])
        if piv != list(range(n)):
            return None
        mats.append([r[n:] for r in E])
    return Simple('%d generators, degree %d, %s' % (k, deg, kind), H, *mats)


def table():
    """the examples of Table 2 with the dimensions that are given there"""
    J = [C(1)]
    iJ = [I]
    return [((0, 0, 2, 3), toeplitz([(3, 1, J), (4, 1, iJ)], 'J3 + iJ4')), ((1, 1, 2, 3), toeplitz([(4, 1, J)], 'J4')),
            ((2, 3), toeplitz([(2, 1, J)], 'J2')), ((1, 2, 3), toeplitz([(3, 1, J)], 'J3')),
            ((0, 1, 2, 3), toeplitz([(4, 1, [I, O, C(1)])], 'iJ4 + J4^3')), ((0, 1, 3), toeplitz([(3, 1, J), (3, 1, iJ)], 'J3 + iJ3')),
            ((1, 3), toeplitz([(2, 1, J), (2, 1, iJ)], 'J2 + iJ2')), ((0, 2, 3), toeplitz([(2, 1, J), (3, 1, iJ)], 'J2 + iJ3'))]


def main_simple():
    blocks = []
    for dims, B in table():
        check(tuple(B.dims[:len(dims)]) == dims and set(B.dims[len(dims):]) <= {3}, 'Table 2: ' + B.name)
        blocks.append(B)
    print('Table 2: all dimensions are right')
    signs = [toeplitz([(m, s, c), (m2, s2, c2)], 'two Toeplitz blocks') for m, s, c, m2, s2, c2 in
             [(3, 1, [C(1)], 3, -1, [I]), (2, 1, [C(1)], 2, -1, [I]), (2, 1, [C(1)], 2, -1, [C(1)]), (4, 1, [C(1)], 4, -1, [I, C(1)]), (3, 1, [C(1)], 3, -1, [C(3, 4)])]]
    blocks += signs + [toeplitz([(2, 1, [C(1)]), (2, -1, [I]), (3, 1, [I]), (3, -1, [I])], 'four Toeplitz blocks'),
                       toeplitz([(3, 1, [C(1)]), (3, -1, [I]), (3, -1, [C(3, 4)])], 'three Toeplitz blocks')]
    for k, deg, kind, count in [(1, 2, 'general', 4), (1, 3, 'general', 4), (1, 4, 'general', 2), (2, 1, 'general', 3), (2, 2, 'general', 8), (2, 2, 'top', 6),
                                (2, 2, 'balanced', 4), (2, 3, 'general', 3), (3, 1, 'top', 3), (3, 2, 'top', 2), (1, 4, 'balanced', 2)]:
        got = 0
        while got < count:
            B = from_functional(k, deg, kind)
            if B is not None and B.isotropic and B.dims[0] < 3:
                blocks.append(B)
                got += 1
    kinds, exact, fam, special, bad, inside = {}, 0, 0, 0, 0, 0
    for B in blocks:
        check(B.isotropic, 'the common kernel is not isotropic: ' + B.name)
        lemma_dimensions(B)
        bad += lemma_bad(B)
        exact += test_exact(B, 3)
        for r in range(4):
            special += test_family(B, r % 2)
            fam += 1
        inside += test_dual(B)
        d = tuple(B.dims[:B.dims.index(3) + 1])
        kinds.setdefault(d, []).append(B.n)
    print('simple blocks and sums of them: %d, of order %d to %d' % (len(blocks), min(B.n for B in blocks), max(B.n for B in blocks)))
    print('  dimensions of T_0, T_1, ...   number   orders')
    for d in sorted(kinds, key=lambda d: (len(d), d)):
        print('  %-28s %7d   %s' % (', '.join(map(str, d)), len(kinds[d]), ' '.join(map(str, sorted(set(kinds[d]))))))
    print('exact constructions from a class u and prescribed values: %d' % exact)
    print('constructions from vectors that span the block: %d, %d of them with sum b(w_i) = 0 for an indefinite form b; all errors below 10^-30' % (fam, special))
    print('lemma on Bad: %d subspaces that are not 0, all proper, and orthogonal as claimed' % bad)
    print('dual cones: %d elements found, and none outside of the predicted space' % inside)


def main_double(count):
    """W = W' + W'' with [w', w''] = w''* w'; on W': A = a + X, A' = k + Y with commuting nilpotent X, Y; on W'': their adjoints"""
    for no in range(count):
        p, r = R.choice([(1, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 2)])
        m = p + r
        a = small()
        k = small()
        while k == a.bar():
            k = small()
        A1, K1 = [[[c if i == j else (small(1) if i < p <= j else O) for j in range(m)] for i in range(m)] for c in (a, k)]
        star = lambda M: [[M[j][i].bar() for j in range(m)] for i in range(m)]
        zero = [[O] * m for _ in range(m)]
        put = lambda M, M2: [x + y for x, y in zip(M, zero)] + [x + y for x, y in zip(zero, M2)]
        A, B = put(A1, star(K1)), put(K1, star(A1))
        form = lambda u, v: sum((x * y.bar() for x, y in zip(u[:m], v[m:])), O) + sum((x * y.bar() for x, y in zip(u[m:], v[:m])), O)
        vals = lambda w: [form(w, w).x, form(act(A, w), w).x, form(act(A, w), w).y, form(act(A, w), act(A, w)).x]
        fam = [[small() for _ in range(2 * m)] for _ in range(R.randint(1, 4))]
        goal = [sum(c) for c in zip(*map(vals, fam))]
        half = Q(1, 2)
        for _ in range(30):
            v1 = [small(3) for _ in range(m)]
            w = v1 + [O] * m
            Aw, Bw = act(A, w), act(B, w)
            im = [w, [(x + y) * half for x, y in zip(Aw, Bw)], [(x - y) * C(0, -half) for x, y in zip(Aw, Bw)], act(B, Aw)]
            # 2 Re [x, v''] = goal for the four vectors x in im: linear equations for the real and imaginary parts of v''
            rows = [[2 * c.x for c in x[:m]] + [2 * c.y for c in x[:m]] for x in im]
            s = solve(rows, goal, Q(0))
            if s is not None:
                break
        else:
            check(False, 'double block: no solution')
        w = v1 + [C(x, y) for x, y in zip(s[:m], s[m:])]
        check(vals(w) == goal, 'double block: wrong values')
    print('double blocks: %d exact constructions, orders 2 to 10' % count)


if __name__ == '__main__':
    main_simple()
    main_double(200)
    print('CONFIRMED')
