# Claim 1: true (a famous proof that 22/7 > pi, since the integrand is positive)
c1 = sp.integrate(x**4 * (1 - x)**4 / (1 + x**2), (x, 0, 1))
print("1:", c1, "  difference:", sp.simplify(c1 - (sp.Rational(22, 7) - sp.pi)))

# Claim 2: the derivative really is 0 ...
print("2: derivative =", sp.simplify(sp.diff(sp.atan(x) + sp.atan(1 / x), x)))
# ... but x = 0 is not in the domain, so the function is only constant on each side of 0:
for v in [2, sp.Rational(1, 3), -1, -5]:
    print(f"   x = {v}: {sp.nsimplify(sp.N(sp.atan(v) + sp.atan(1 / sp.S(v)), 30), [sp.pi])}")
print("   -> pi/2 for x > 0, but -pi/2 for x < 0: the claim is FALSE for negative x")

# Claim 3: false. sum 1/n^3 is zeta(3) = 1.2020569..., while pi^3/32 = 0.9689461...
# (pi^3/32 is the value of a different series: 1 - 1/3^3 + 1/5^3 - 1/7^3 + ...)
c3 = sp.summation(1 / k**3, (k, 1, sp.oo))
print("3:", c3, "=", sp.N(c3, 15), "   pi^3/32 =", sp.N(sp.pi**3 / 32, 15))
m = sp.symbols("m", integer=True, nonnegative=True)
print("   the alternating odd series:", sp.N(sp.Sum((-1)**m / (2 * m + 1)**3, (m, 0, sp.oo)), 15))
