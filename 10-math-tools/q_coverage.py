rng = np.random.default_rng(0)
true_mean = 1.0
print(f"{'n':>4}  {'normal':>8}  {'exponential':>11}")
for n in [5, 10, 30, 100]:
    row = []
    for sample in [lambda size: rng.normal(true_mean, 1, size), lambda size: rng.exponential(true_mean, size)]:
        X = sample((100_000, n))
        m = X.mean(axis=1)
        half = stats.t.ppf(0.975, n - 1) * X.std(axis=1, ddof=1) / np.sqrt(n)
        row.append(np.mean((m - half <= true_mean) & (true_mean <= m + half)))
    print(f"{n:>4}  {row[0]:8.4f}  {row[1]:11.4f}")
print("The claim holds for normal data at every n. For skewed (exponential) data")
print("the coverage is below 95% for small n, and approaches 95% as n grows (central limit theorem).")
