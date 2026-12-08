def f(x):
    return x ** 3 - 2 * x - 5

df = jax.grad(f)
x = 2.0
for i in range(6):
    x = x - f(x) / df(x)
    print(i, x, f(x))

# The error stops at about 1e-6 because JAX uses float32 by default.
# For float64: jax.config.update("jax_enable_x64", True) at the start of the notebook.
print(jax.grad(f)(jnp.float32(x)), 3 * x**2 - 2)    # check f'(x) = 3x^2 - 2
