def julia_jax(c, xmin, xmax, ymin, ymax, W, H, max_iter):
    x = jnp.linspace(xmin, xmax, W)
    y = jnp.linspace(ymin, ymax, H)
    z0 = x[None, :] + 1j * y[:, None]          # the pixel is the starting point

    def step(i, state):
        z, count = state
        z = jnp.where(jnp.abs(z) <= 2, z * z + c, z)
        count = count + (jnp.abs(z) <= 2)
        return z, count

    _, count = lax.fori_loop(0, max_iter, step, (z0, jnp.zeros(z0.shape, jnp.int32)))
    return count

julia_jax = jax.jit(julia_jax, static_argnums=(5, 6, 7))
j = julia_jax(-0.8 + 0.156j, -1.6, 1.6, -1.0, 1.0, 1600, 1000, 300)
plt.figure(figsize=(10, 6.25)); plt.imshow(np.log1p(np.asarray(j)), cmap="inferno"); plt.axis("off"); plt.show()
