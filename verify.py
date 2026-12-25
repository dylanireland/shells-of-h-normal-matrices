#!/usr/bin/env python3
"""First program for the paper "The shell of an H-normal matrix is convex with polyhedral closure".

    python3 verify.py          (Python 3.8 or later, no packages, matrices.json has to be in the same folder)

The program knows only the definitions.  H is a Hermitian matrix, [x,y] = y* H x, and the shell of A is the set of
all points ([Av,v], [Av,Av]) with [v,v] = 1.  A point (z, r) of C x R is written as (x, y, r) with z = x + iy.

For every pair (H, A) in matrices.json the program checks
  1. A is H-normal: A* H A = H A H^+ A* H, where H^+ is the Moore-Penrose inverse,
  2. the midpoint of two points of the shell is a point of the shell, for many random pairs of points,
  3. every listed half space c0 + c1 x + c2 y + c3 r >= 0 contains the shell, and the intersection of these half
     spaces is not larger than the closure of the shell: points close to its corners, and points far out in its
     unbounded directions, belong to the shell.
Then it checks the examples of the paper.  All decisions are made in exact arithmetic.

How a point is shown to belong to the shell.  Let F(v) be the vector of the numbers [v,v], Re[Av,v], Im[Av,v], [Av,Av],
and q the vector that we want.  A search with floating point numbers finds v with F(v) close to q.  F is quadratic:
F(v+d) = F(v) + F'(v)d + F(d) with |F(d)| <= M |d|^2, where M^2 is the sum of the squares of all entries of the four matrices.
If s is the smallest singular value of F'(v) and 4 M |F(v) - q| < s^2, then the map d -> R(q - F(v) - F(d)), where R is the
right inverse of F'(v) of norm 1/s, maps the ball of radius 2|F(v) - q|/s to itself and is a contraction there.
So there is an exact solution of F(v+d) = q.  The program tests the inequality with whole numbers.
"""
import itertools
import json
import os
import random
import sys
from fractions import Fraction

rnd = random.Random(1)
PAIRS = 40                       # pairs of points for every matrix
DELTA = Fraction(1, 30)          # how close to a corner; 1/DELTA: how far out in an unbounded direction


def need(ok, text):
    if not ok:
        print('ERROR:', text)
        sys.exit(1)


# ---------------------------------------------------------------- exact complex matrices, entries are pairs (re, im)
def num(s):
    p = str(s).split(',')
    return (Fraction(p[0]), Fraction(p[1]) if len(p) > 1 else Fraction(0))


def matrix(rows): return [[num(x) for x in r] for r in rows]
def times(p, q): return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])
def adj(A): return [[(A[i][j][0], -A[i][j][1]) for i in range(len(A))] for j in range(len(A[0]))]
def unit(n): return [[(Fraction(i == j), Fraction(0)) for j in range(n)] for i in range(n)]


def comb(*terms):
    """linear combination: comb((c, A), (d, B), ...) with complex numbers c, d as pairs"""
    n, m = len(terms[0][1]), len(terms[0][1][0])
    out = [[(Fraction(0), Fraction(0))] * m for _ in range(n)]
    for c, A in terms:
        for i in range(n):
            for j in range(m):
                t = times(c, A[i][j])
                out[i][j] = (out[i][j][0] + t[0], out[i][j][1] + t[1])
    return out


def prod(*Ms):
    A = Ms[0]
    for B in Ms[1:]:
        C = []
        for row in A:
            line = []
            for j in range(len(B[0])):
                a = b = Fraction(0)
                for x, brow in zip(row, B):
                    y = brow[j]
                    if (x[0] or x[1]) and (y[0] or y[1]):
                        a += x[0] * y[0] - x[1] * y[1]
                        b += x[0] * y[1] + x[1] * y[0]
                line.append((a, b))
            C.append(line)
        A = C
    return A


def reduced(A):
    """row echelon form of A without zero rows, and the pivot columns"""
    A, piv, r = [row[:] for row in A], [], 0
    for c in range(len(A[0])):
        p = next((k for k in range(r, len(A)) if A[k][c][0] or A[k][c][1]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        a, b = A[r][c]
        d = a * a + b * b
        A[r] = [times((a / d, -b / d), x) for x in A[r]]
        for k in range(len(A)):
            if k != r and (A[k][c][0] or A[k][c][1]):
                f = A[k][c]
                A[k] = [(x[0] - t[0], x[1] - t[1]) for x, t in ((x, times(f, y)) for x, y in zip(A[k], A[r]))]
        piv.append(c)
        r += 1
        if r == len(A):
            break
    return A[:r], piv


def kernel(rows, n):
    """basis of all v with rows * v = 0"""
    rows, piv = reduced(rows) if rows else ([], [])
    out = []
    for f in range(n):
        if f not in piv:
            v = [(Fraction(i == f), Fraction(0)) for i in range(n)]
            for r, p in zip(rows, piv):
                v[p] = (-r[f][0], -r[f][1])
            out.append(v)
    return out


def inverse(A):
    n = len(A)
    R, piv = reduced([r + e for r, e in zip(A, unit(n))])
    need(piv == list(range(n)), 'a matrix is not invertible')
    return [r[n:] for r in R]


def moore_penrose(H):
    """H = B G with B (some columns of H) and G (echelon form) of full rank; the four conditions are tested afterwards"""
    G, piv = reduced(H)
    B = [[r[c] for c in piv] for r in H]
    P = prod(adj(G), inverse(prod(G, adj(G))), inverse(prod(adj(B), B)), adj(B))
    HP, PH = prod(H, P), prod(P, H)
    need(prod(HP, H) == H and prod(PH, P) == P and adj(HP) == HP and adj(PH) == PH, 'Moore-Penrose inverse')
    return P


def is_normal(H, A):
    As = adj(A)
    return prod(As, H, A) == prod(H, A, moore_penrose(H), As, H)


def four(H, A):
    """Hermitian matrices of the forms [v,v], Re[Av,v], Im[Av,v], [Av,Av]"""
    HA, half = prod(H, A), Fraction(1, 2)
    return [H, comb(((half, 0), HA), ((half, 0), adj(HA))), comb(((0, -half), HA), ((0, half), adj(HA))), prod(adj(A), HA)]


def value(M, v):
    """v* M v for a Hermitian matrix M"""
    w = prod(M, [[x] for x in v])
    return sum(x[0] * y[0][0] + x[1] * y[0][1] for x, y in zip(v, w))


def nonnegative(M):
    """is the Hermitian matrix M positive semidefinite?"""
    M = [r[:] for r in M]
    while M:
        if any(M[i][i][0] < 0 for i in range(len(M))):
            return False
        k = next((i for i in range(len(M)) if M[i][i][0] > 0), None)
        if k is None:
            return not any(x[0] or x[1] for r in M for x in r)
        d, rest = M[k][k][0], [i for i in range(len(M)) if i != k]
        M = [[(M[i][j][0] - t[0] / d, M[i][j][1] - t[1] / d) for j, t in ((j, times(M[i][k], M[k][j])) for j in rest)] for i in rest]
    return True


# ---------------------------------------------------------------- real linear algebra and cones in four dimensions
def nullspace(rows, n):
    return [[x[0] for x in v] for v in kernel([[(Fraction(x), Fraction(0)) for x in r] for r in rows if any(r)], n)]


def dot(p, q): return sum(a * b for a, b in zip(p, q))


def generators(half):
    """vectors that generate the cone of all p in R^4 with c.p >= 0 for all c in half"""
    lines = nullspace(half, 4)
    out = [w for v in lines for w in (v, [-x for x in v])]
    for r in range(4):
        for S in itertools.combinations(half, r):
            N = nullspace(list(S) + lines, 4)
            if len(N) == 1:
                for v in (N[0], [-x for x in N[0]]):
                    m = max(abs(x) for x in v)
                    v = [x / m for x in v]
                    if all(dot(c, v) >= 0 for c in half) and v not in out:
                        out.append(v)
    return out


def positive(G):
    """is the real symmetric matrix G positive definite?"""
    G = [r[:] for r in G]
    for k in range(len(G)):
        if G[k][k] <= 0:
            return False
        for i in range(k + 1, len(G)):
            f = G[i][k] / G[k][k]
            G[i] = [x - f * y for x, y in zip(G[i], G[k])]
    return True


def small_system(G, e):
    """solution of G s = e for a small real matrix, by elimination; None if a pivot is 0"""
    k = len(e)
    A = [G[i][:] + [e[i]] for i in range(k)]
    for c in range(k):
        p = max(range(c, k), key=lambda i: abs(A[i][c]))
        A[c], A[p] = A[p], A[c]
        if A[c][c] == 0:
            return None
        for i in range(c + 1, k):
            f = A[i][c] / A[c][c]
            for j in range(c, k + 1):
                A[i][j] -= f * A[c][j]
    s = [0] * k
    for i in range(k - 1, -1, -1):
        s[i] = (A[i][k] - sum(A[i][j] * s[j] for j in range(i + 1, k))) / A[i][i]
    return s


# ---------------------------------------------------------------- which points belong to the shell?
def search(Ms, goal, relative):
    """damped Newton steps for v* M v = goal, in floating point numbers, from a random vector with components of different sizes.
    If relative is true, a component may move more if it is large."""
    size = 1 + max(map(abs, goal))
    v = [size ** .5 * 10 ** rnd.uniform(-1, 3) * complex(rnd.gauss(0, 1), rnd.gauss(0, 1)) for _ in Ms[0]]

    def look(v):
        W = [[sum(m * x for m, x in zip(r, v)) for r in M] for M in Ms]
        return W, [g - sum((x.conjugate() * w).real for x, w in zip(v, ww)) for g, ww in zip(goal, W)]
    k, lam = len(Ms), 1e-2
    W, e = look(v)
    r = max(map(abs, e))
    for _ in range(150):
        if r < 1e-14 * size or lam > 1e9:
            break
        c = [abs(x) ** 2 for x in v] if relative else [1.0] * len(v)
        low = 1e-3 * (1 + sum(c) / len(c))
        c = [x + low for x in c]
        G = [[4 * sum(f * (x.conjugate() * y).real for f, x, y in zip(c, p, q)) for q in W] for p in W]
        t = sum(G[i][i] for i in range(k)) / k
        for i in range(k):
            G[i][i] += (lam * min(1, r / size) + 1e-15) * t
        s = small_system(G, e)
        if s is None:
            return None
        w = [x + 2 * f * sum(a * u[j] for a, u in zip(s, W)) for j, (x, f) in enumerate(zip(v, c))]
        W2, e2 = look(w)
        r2 = max(map(abs, e2))
        if r2 < r:
            v, W, e, r, lam = w, W2, e2, r2, lam / 4
        else:
            lam = lam * 8 + 1e-9
    return v if r < 1e-9 * size else None


class Shell:
    """M: the Hermitian matrices of the forms [v,v], Re[Av,v], Im[Av,v], [Av,Av]; half: known half spaces that contain the shell"""

    def __init__(self, M, half=()):
        self.n, self.M, self.half = len(M[0]), M, half
        # real linear relations between the four matrices, and a maximal independent set of them that contains the first
        ent = [[x for r in X for y in r for x in y] for X in M]
        self.relations = nullspace(list(zip(*ent)), 4)
        self.use = [0]
        for k in range(1, 4):
            if not nullspace(list(zip(*[ent[i] for i in self.use + [k]])), len(self.use) + 1):
                self.use.append(k)
        self.den = 1
        for x in (x for e in ent for x in e):
            self.den *= (x * self.den).denominator
        self.whole = [[[(int(x * self.den), int(y * self.den)) for x, y in r] for r in M[k]] for k in self.use]
        self.near = [[[complex(x, y) for x, y in r] for r in M[k]] for k in self.use]
        self.bound = sum(x * x + y * y for X in self.whole for r in X for x, y in r)              # den^2 M^2

    def plane(self, half):
        """the vectors of the points in the boundary planes of the given half spaces"""
        return kernel([r for c in half for r in comb(*[((x, 0), X) for x, X in zip(c, self.M)])], self.n)

    def inside(self, vectors):
        """the same forms on the subspace that is spanned by the given independent vectors"""
        B = adj([[(x[0], -x[1]) for x in v] for v in vectors])
        return Shell([prod(adj(B), X, B) for X in self.M])

    def random_point(self):
        """(1, x, y, r) for a random point (x, y, r) of the shell; None if [v,v] > 0 seems impossible"""
        for _ in range(1000):
            v = [(Fraction(rnd.randint(-3, 3)), Fraction(rnd.randint(-3, 3))) for _ in range(self.n)]
            h = value(self.M[0], v)
            if h > 0:
                return [value(X, v) / h for X in self.M]
        return None

    def certified(self, v, q):
        """exact test that some vector near v gives the point q; if v is not good enough, it is improved by a few Newton steps in long numbers"""
        K = 2 ** 64
        x = [round(Fraction(c.real) * K) for c in v] + [round(Fraction(c.imag) * K) for c in v]
        n, scale = self.n, self.den * K * K
        for _ in range(5):
            W = []                                                         # the vectors M x, multiplied by den K
            for X in self.whole:
                a = [sum(p * s - r * t for (p, r), s, t in zip(row, x[:n], x[n:])) for row in X]
                W.append(a + [sum(p * t + r * s for (p, r), s, t in zip(row, x[:n], x[n:])) for row in X])
            e = [q[k] - Fraction(dot(x, w), scale) for w, k in zip(W, self.use)]
            err = sum(y * y for y in e)
            gram = [[Fraction(4 * dot(p, r), (self.den * K) ** 2) for r in W] for p in W]                      # F'(v) F'(v)^T
            s2 = sum(gram[i][i] for i in range(len(W)))
            for _ in range(80):                                                                       # s2 becomes a lower bound of s^2
                if positive([[gram[i][j] - (s2 if i == j else 0) for j in range(len(W))] for i in range(len(W))]):
                    break
                s2 /= 2
            else:
                return False
            if 16 * err * self.bound < s2 * s2 * self.den ** 2:
                return True
            c = small_system(gram, e)
            x = [y + round(2 * sum(f * w[i] for f, w in zip(c, W)) / self.den) for i, y in enumerate(x)]
        return False

    def contains(self, q, tries=500):
        """is q = (1, x, y, r) given by a vector?"""
        need(q[0] == 1 and all(dot(rel, q) == 0 for rel in self.relations), 'the point is not in the affine hull of the shell')
        planes = [c for c in self.half if dot(c, q) == 0]
        if planes:
            V = self.plane(planes)
            if len(V) < self.n:                                            # only these vectors can give q
                return len(V) > 0 and self.inside(V).contains(q, tries)
        goal = [float(q[k]) for k in self.use]
        for t in range(tries):
            v = search(self.near, goal, t % 2 == 0)
            if v is not None and self.certified(v, q):
                return True
        return False

    def midpoints(self, count, text):
        """for random pairs of points of the shell: does the midpoint belong to the shell?"""
        for _ in range(count):
            mid = [(x + y) / 2 for x, y in zip(self.random_point(), self.random_point())]
            need(self.contains(mid), 'midpoint not reached: %s, %s' % (text, [str(x) for x in mid]))
        return count


# ---------------------------------------------------------------- the list of matrices
def test_list():
    folder = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(folder, 'matrices.json'), encoding='utf-8') as f:
        items = json.load(f)
    pairs = planes = corners = closures = 0
    print('  no.  order  half spaces  corners and directions  description')
    for no, it in enumerate(items, 1):
        H, A = matrix(it['H']), matrix(it['A'])
        need(adj(H) == H, 'H is not Hermitian in no. %d' % no)
        need(is_normal(H, A), 'A is not H-normal in no. %d' % no)
        half = [[Fraction(x) for x in c] for c in it['halfspaces'] or []]
        S = Shell(four(H, A), half)
        for c in half:
            need(nonnegative(comb(*[((x, 0), M) for x, M in zip(c, S.M)])), 'a half space does not contain the shell in no. %d' % no)
        pairs += S.midpoints(PAIRS, 'no. %d' % no)
        gen = []
        if it['halfspaces'] is not None:
            closures += 1
            for c in half:
                V = S.plane([c])
                if 0 < len(V) < len(H):
                    P = Shell(S.inside(V).M, half)
                    if P.random_point():
                        planes += P.midpoints(5, 'no. %d, in a boundary plane' % no)
            centre = [sum(p) / 8 for p in zip(*[S.random_point() for _ in range(8)])]
            gen = generators(half + [[Fraction(1), Fraction(0), Fraction(0), Fraction(0)]])
            for g in gen:
                q = [x + DELTA * y for x, y in zip(g, centre)]
                q = [x / q[0] for x in q]
                need(S.contains(q), 'a corner or a direction is not reached in no. %d: %s' % (no, [str(x) for x in g]))
                corners += 1
        print('  %3d  %5d  %11s  %22s  %s' % (no, len(H), '-' if it['halfspaces'] is None else len(half), len(gen) or '-', it['name']))
        sys.stdout.flush()
    print('H-normal matrices: %d, orders %d to %d, %d of them with singular H' % (len(items), min(i['n'] for i in items), max(i['n'] for i in items),
                                                                              sum('singular' in i['name'] for i in items)))
    print('midpoints that belong to the shell: all %d, and all %d in boundary planes' % (pairs, planes))
    print('closures compared with an intersection of half spaces: %d, by %d points near corners and in unbounded directions' % (closures, corners))


# ---------------------------------------------------------------- the examples of the paper
def E(n, *places):
    M = [[(Fraction(0), Fraction(0))] * n for _ in range(n)]
    for i, j, x in places:
        M[i - 1][j - 1] = num(x)
    return M


def test_examples():
    J, one, two = E(2, (1, 2, 1)), unit(2), E(2, (1, 1, 1), (2, 2, -1))
    Z = E(2, (1, 2, 1), (2, 1, 1))
    need(not is_normal(one, J) and not is_normal(two, J) and is_normal(Z, J), 'Table 1, normality')
    for _ in range(200):
        v = [(Fraction(rnd.randint(-9, 9)), Fraction(rnd.randint(-9, 9))) for _ in range(2)]
        for H, sign in ((one, 1), (two, -1)):                                                   # |z|^2 = r (h - r) and |z|^2 = r (h + r)
            h, x, y, r = [value(M, v) for M in four(H, J)]
            need(x * x + y * y == r * (h - sign * r) and r >= 0, 'Table 1, equation of the shell')
        h, x, y, r = [value(M, v) for M in four(Z, J)]
        need(x == v[1][0] ** 2 + v[1][1] ** 2 and y == r == 0, 'Table 1, the half line')
    print('Table 1: the shell of one matrix for three inner products. The midpoint (0, 1/2) of (0, 0) and (0, 1) violates |z|^2 = r(1-r).')
    need(not Shell(four(one, J)).contains([Fraction(1), Fraction(0), Fraction(0), Fraction(1, 2)]), 'control')
    print('  control: the search used above does not find this midpoint')
    H, N = E(4, (1, 4, 1), (4, 1, 1), (2, 2, 1), (3, 3, 1)), E(4, (1, 3, 1), (2, 4, 1))
    need(is_normal(H, N) and prod(H, N) == E(4, (2, 4, 1), (4, 3, 1)) and prod(adj(N), H, N) == E(4, (4, 4, 1)), 'block of order 4')
    print('block of order 4: [Nv,v] = conj(v2) v4 + v3 conj(v4) and [Nv,Nv] = |v4|^2')
    H, A = E(3, (1, 1, 1), (2, 2, -1)), E(3, (1, 3, 1), (2, 3, 1))
    S, U = E(3, (1, 1, 1), (2, 2, 1), (3, 3, 1), (3, 1, 1)), E(3, (1, 1, 1), (2, 2, 1), (3, 3, 1), (3, 1, -1))
    need(prod(S, U) == unit(3) and prod(adj(S), H, S) == H and is_normal(H, A) and not is_normal(H, prod(U, A, S)), 'change of coordinates')
    print('singular H: S* H S = H and A is H-normal, but S^(-1) A S is not')
    H, A = two, E(2, (1, 1, 1), (1, 2, 2), (2, 2, -1))
    M = four(H, A)
    need(not is_normal(H, A) and M[3] == comb(((2, 0), M[1]), ((-1, 0), M[0])) and M[1] == E(2, (1, 1, 1), (1, 2, 1), (2, 1, 1), (2, 2, 1)), 'half plane')
    print('a matrix that is not H-normal: r = 2x - 1 and x = |v1 + v2|^2 on its shell')
    # one more form: basis k1, k2, f1, f2, f3, f4, e1, e2
    H = E(8, (1, 7, 1), (7, 1, 1), (2, 8, 1), (8, 2, 1), (3, 3, 1), (5, 5, 1), (4, 4, -1), (6, 6, -1), (4, 5, 1), (5, 4, 1))
    A = E(8, (3, 7, 1), (4, 8, 1), (1, 4, 1), (1, 5, 1), (2, 6, -1))
    B = E(8, (5, 7, 1), (6, 8, 1), (1, 3, 1), (2, 4, -1), (2, 5, 1))
    need(is_normal(H, A) and prod(A, B) == prod(B, A) and prod(H, A) == prod(adj(B), H), 'one more form: normality')
    HA = prod(H, A)
    need(prod(adj(A), HA) == E(8, (7, 7, 1), (8, 8, -1)) and prod(HA, A) == E(8, (7, 8, 1)), 'one more form: [Av,Av] and [A^2 v,v]')
    need(not any(x for r in HA[:6] for y in r[:6] for x in y), 'one more form: [Av,v] = 0 if the last two coordinates are 0')
    a, b = [num(int(i in (4, 6))) for i in range(8)], [num(int(i == 7)) for i in range(8)]
    M = four(H, A)
    need([value(X, a) for X in M[1:]] == [1, 0, 1] and [value(X, b) for X in M[1:]] == [0, 0, -1], 'one more form: two values')
    print('one more form: the values of ([v,v], [Av,v], [A^2 v,v], [Av,Av]) do not form a convex cone, order 8')


if __name__ == '__main__':
    test_list()
    test_examples()
    print('CONFIRMED')
