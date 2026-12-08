import time

def collatz_steps(n):
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps

def py_longest(limit):
    best, best_n = 0, 1
    for n in range(1, limit):
        s = collatz_steps(n)
        if s > best:
            best, best_n = s, n
    return best_n, best

t = time.perf_counter()
print("Python, below 100,000:", py_longest(100_000), f"{time.perf_counter() - t:.2f}s")

nb_collatz_steps = njit(collatz_steps)

@njit
def nb_longest(limit):
    best, best_n = 0, 1
    for n in range(1, limit):
        s = nb_collatz_steps(n)
        if s > best:
            best, best_n = s, n
    return best_n, best

nb_longest(10)   # compile
t = time.perf_counter()
print("Numba, below 100,000:", nb_longest(100_000), f"{time.perf_counter() - t:.3f}s")
t = time.perf_counter()
print("Numba, below 1,000,000:", nb_longest(1_000_000), f"{time.perf_counter() - t:.3f}s")
