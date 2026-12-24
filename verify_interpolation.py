#!/usr/bin/env python3
"""Verify the rational inequalities in Discos_Interpolation.tex.

Run with Python 3.8 or later. See sections S1 to S3 of the supplement. No third-party modules or data files are required.
All checks use exact integers and rational numbers. Each printed decimal is
rounded outwards. The analytical arguments underlying the estimates are
separate from these checks.
"""
from fractions import Fraction as F
from math import factorial, isqrt


def check(condition, description):
    # Do not use assert, so that python -O performs exactly the same checks.
    if not condition:
        raise ArithmeticError(description)


def display(x, upper):
    # Floor for a lower bound, ceiling for an upper bound.
    scale = 10**10
    n = -(-x * scale // 1) if upper else x * scale // 1
    a, b = divmod(abs(n), scale)
    return ("-" if n < 0 else "") + f"{a}.{b:010d}"


def above(label, lower, threshold):
    check(lower > threshold, label)
    print(f"{label:<38} >= {display(lower, False)}")


def below(label, upper, threshold):
    check(upper < threshold, label)
    print(f"{label:<38} <= {display(upper, True)}")


def atan_pair(x):
    # Alternating partial sums for 0 < x < 1, ending at n = 21 and n = 20.
    s = sum((-1)**n * x**(2*n+1) / (2*n+1) for n in range(21))
    return s - x**43 / 43, s


# Machin's identity. Use short rational endpoints afterwards to keep
# denominators small when powers of pi are required.
al, au = atan_pair(F(1, 5))
bl, bu = atan_pair(F(1, 239))
pl = F("3.14159265358979323846")
pu = pl + F(1, 10**20)
check(pl < 16*al - 4*bu < 16*au - 4*bl < pu, "Machin enclosure")


def root_pair(n):
    """Rational enclosure of sqrt(n) from integer square roots."""
    d = 10**14
    a = isqrt(n*d*d)
    return F(a, d), F(a+1, d)


def bessel_pair(ylo, yhi):
    """Enclose J_0(sqrt(y)) for ylo <= y <= yhi.

    Evaluate both Taylor polynomials with signed interval endpoints.
    The omitted terms alternate with decreasing absolute values because
    y/(4*(m+1)^2) < 1 after term m = 36, even at the largest argument.
    """
    check(0 <= ylo <= yhi < 4*37**2, "J0 tail")
    def term(y, n):
        return (-1)**n * (y/4)**n / factorial(n)**2
    lo = sum(term(ylo if n % 2 == 0 else yhi, n) for n in range(38))
    hi = sum(term(yhi if n % 2 == 0 else ylo, n) for n in range(37))
    return lo, hi


def trig_pair(x, parity):
    """Alternating Taylor bounds for cosine (0) or sine (1)."""
    check(0 <= x <= 2 and parity in (0, 1), "trigonometric arguments")
    s = sum((-1)**n * x**(2*n+parity) / factorial(2*n+parity)
            for n in range(11))
    return s - x**(22+parity) / factorial(22+parity), s


print("S3. First Bessel zero and sheet constant")
Jl, Ju = F("5.783"), F("5.784")
# For 0 < x <= 3 put u = x^2/4. The alternating series for 2 J_1(x)/x
# is bounded below by 1-u/2+u^2/12-u^3/144. Its derivative is negative
# on [0,9/4]. Thus J_0' = -J_1 < 0 there and the second zero exceeds 3.
u = F(9, 4)
check(-F(1, 2) + u/6 < 0 and 1-u/2+u**2/12-u**3/144 > 0, "J1 positive")
above("J0(sqrt(5.783))", bessel_pair(Jl, Jl)[0], 0)
below("J0(sqrt(5.784))", bessel_pair(Ju, Ju)[1], 0)


def sheet_abs(m, n):
    """Enclose |M_mn|. Indices start at zero."""
    a, b = root_pair((m+1)*(n+1))
    d = abs(1-4*(m-n)**2) * (2*m+2*n+3) * (2*m+2*n+5)
    return 16*a/(pu*d), 16*b/(pl*d)


Ql, Qu = F("2.7"), F("2.756")
# The off-diagonal entries are negative, so both cross terms are positive.
v = F(".35")
ritz = (sheet_abs(0, 0)[0] + 2*v*sheet_abs(0, 1)[0]
        + v**2*sheet_abs(1, 1)[0]) / (1+v**2)
above("Ritz quotient", ritz, F(".36289"))
check(F(".36289") > 1/Qu, "upper bound on Q")
w = (8, 3, 1, 1, 1)
for m, cap in enumerate((".368", ".364", ".351")):
    head = sum(sheet_abs(m, n)[1]*w[n] for n in range(5))/w[m]
    tail = 32/(15*pl*(m+7)*2*(9-2*m)*w[m])
    below(f"Schur row {m}", head+tail, F(cap))
m = 3  # The general row bound decreases for m >= 3.
rest = 32/(15*pl*(m+2)) * (2 + F(7, 4*m*m-1) + F(2, 4*(m-1)**2-1))
below("Schur rows m >= 3", rest, F(".318"))
check(F(".368") < 1/Ql, "lower bound on Q")

print("\nS1. Thin-disc range")
t, z = F(".48"), F(".95")
sl, su = trig_pair(z, 1)
cl, cu = trig_pair(z, 0)
check(0 < sl <= su and 0 < cl <= cu, "positive sine and cosine")
above("z tan(z) at z = 0.95", z*sl/cu, Qu*t)
below("csc^2(z) - cot(z)/z at z = 0.95", 1/sl**2-cl/(z*su), F(".759"))
above("J/Q^2", Jl/Qu**2, F(".761"))

print("\nS2. Trial current for larger aspect ratios")
# J_0(pi), J_0(2 pi) and J_1(2 pi). For the latter, enclose the
# alternating series pi * sum (-1)^m pi^(2m) / (m! (m+1)!).
def j1_twopi():
    def series(n, lb, ub):
        return sum((-1)**i * (lb if i % 2 == 0 else ub)**(2*i+1)
                   / (factorial(i)*factorial(i+1)) for i in range(n+1))
    check(pu**2 < 37*38, "J1 tail")
    return series(37, pl, pu), series(36, pu, pl)


first = max(map(abs, bessel_pair(pl**2, pu**2)))
second = max(map(abs, bessel_pair(4*pl**2, 4*pu**2)))
j1 = max(map(abs, j1_twopi()))
below("|J0(pi)|", first, F(".3043"))
below("J0(2pi)^2 + J1(2pi)^2", second**2 + j1**2, F(".1"))
check(pl**2 > Ju, "denominator for Fourier series")
C = pu/(2*Jl**2) + pu*(F(".3043")/(pl**2-Ju))**2
C += F(".1")*F(5, 48)/(pl**3*(1-Ju/(4*pl**2))**2)
below("C including the tail", C, F(".0649"))

a = F(".078")
below("1/4 - 1/J", F(1, 4)-1/Ju, a)
check(1-9*a > 0, "nonnegative polynomial on [0,3]")
# Integrate the degree-11 Taylor minorant for exp(-2tu) times (1-a u^2)^2.
def moment(n):
    return F(3**(n+1), n+1)


integral = sum((-2*t)**n / factorial(n) *
               (moment(n)-2*a*moment(n+2)+a*a*moment(n+4))
               for n in range(12))
A = F(".01174")
above("epsilon I lower estimate", t*integral/Ju**2, A)
# Prove 2 sqrt(A/D) - AD/q > .06495 by squaring positive quantities.
check(F(".0649") < F(".06495"), "strict gap between the bounds")
check(4*A/Ju > (F(".06495")+A*Ju/Ql)**2, "arithmetic-geometric means")
print("2 sqrt(A/D) - AD/q > 0.06495")

print("\nS1. Uniform relative error")
r, zl, zu = F("1.1461"), F(".894"), F(".8942")
check(r**2*Jl > Qu**2, "r > Q/sqrt(J)")


def G_pair(z):
    x = 2*z
    sa, sb = trig_pair(x, 1)
    ca, cb = trig_pair(x, 0)
    check(0 < sa <= sb and ca <= cb < 0, "signs for G")
    # The cosine is negative. Check both endpoints of the cotangent.
    return (1-x*cb/sb)/x**2, (1-x*ca/sa)/x**2


below("G(0.894)", G_pair(zl)[1], 1/(2*r))
above("G(0.8942)", G_pair(zu)[0], 1/(2*r))
U = trig_pair(zu, 1)[1]**2 + r*trig_pair(2*zl, 1)[1]/(2*zl)
below("upper bound on decay time ratio", U, F("1.234"))
check(F("1.234") < F(100, 81), "relative error below 19 percent")
print("\nAll rational checks passed.")
