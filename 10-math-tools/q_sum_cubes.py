s3 = sp.factor(sp.summation(i**3, (i, 1, n)))
print(s3)
print(sp.simplify(s3 - (n * (n + 1) / 2) ** 2) == 0)
