P = 1_000_000_007

@njit
def nb_sum_sq_mod(n):
    s = 0
    for i in range(n):
        s = (s + i * i) % P     # i * i < 10**14 and s < P: no overflow
    return s

n = 10_000_000
exact = (n - 1) * n * (2 * n - 1) // 6 % P     # Python integers: exact
print(nb_sum_sq_mod(n), exact, nb_sum_sq_mod(n) == exact)
