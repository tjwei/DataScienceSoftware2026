x = z3.BitVec("x", 32)
is_pow2 = z3.Or([x == (1 << i) for i in range(32)])

# Claim 1: look for an x where the two sides disagree
s = z3.Solver()
s.add((x & (x - 1) == 0) != is_pow2)
if s.check() == z3.sat:
    print("Claim 1 is FALSE, counterexample:", s.model())    # x = 0: 0 & 0xFFFFFFFF == 0, but 0 is not a power of two
else:
    print("Claim 1 is true")

# Claim 2
s = z3.Solver()
s.add((x * 0xAAAAAAAB == 1) != (x == 3))
if s.check() == z3.sat:
    print("Claim 2 is FALSE, counterexample:", s.model())
else:
    print("Claim 2 is true for all 2**32 values of x")

# Bonus: why it works. 3 * 0xAAAAAAAB = 0x200000001, which is 1 modulo 2**32,
# so 0xAAAAAAAB is the inverse of 3 in 32-bit arithmetic.
print(hex(3 * 0xAAAAAAAB), (3 * 0xAAAAAAAB) % 2**32)
