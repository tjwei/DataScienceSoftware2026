def loss_single(params, x, y):
    return loss_fn(params, x[None], y[None])      # one example as a batch of size 1

Xs, ys = X_test[:200], y_test[:200]
grads = jax.vmap(jax.grad(loss_single), in_axes=(None, 0, 0))(params, Xs, ys)
# every leaf now has an extra leading axis of size 200; add up the squares over everything else
sq = [jnp.sum(g ** 2, axis=tuple(range(1, g.ndim))) for g in jax.tree.leaves(grads)]
norms = jnp.sqrt(sum(sq))

pred = np.asarray(model(params, Xs).argmax(1))
wrong = pred != ys
print("wrong predictions:", wrong.sum())
print("mean gradient norm, correct:", norms[~wrong].mean(), " wrong:", norms[wrong].mean())

order = np.argsort(-np.asarray(norms))[:8]
fig, axes = plt.subplots(1, 8, figsize=(12, 2))
for ax, i in zip(axes, order):
    ax.imshow(Xs[i].reshape(8, 8), cmap="gray_r")
    ax.set_title(f"y={ys[i]} pred={pred[i]}", fontsize=9)
    ax.axis("off")
plt.show()
