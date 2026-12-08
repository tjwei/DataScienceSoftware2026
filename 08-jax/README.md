# 08 JAX

Runs on Google Colab, preferably with a T4 GPU (`Runtime → Change runtime type → T4 GPU`); a CPU runtime also works, just slower. JAX is preinstalled.
We recommend finishing [05-pytorch](../05-pytorch) and [07-numba](../07-numba) first: this unit is short because it builds on both.

| Notebook | Topics | Colab |
|---|---|---|
| [01-JAX-Quick-Tour](01-JAX-Quick-Tour.ipynb) | `jax.numpy`, immutable arrays, `jit` vs. Numba (tracing, jaxprs, one compilation per shape, `lax.cond` / `fori_loop`), Mandelbrot in JAX, `grad` and `hessian`, `vmap` and per-example gradients, explicit random keys, pytrees, an MLP in pure JAX; what PyTorch borrowed from JAX (`torch.func`, `torch.vmap`, `functional_call`, `torch.compile`, XLA on TPU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/08-jax/01-JAX-Quick-Tour.ipynb) |

## Exercises (Q) and reference solutions

Sections marked `## Q` are exercises; reference solutions are in `q_*.py` and are downloaded automatically on Colab.
* `%run -i q_xxx.py` runs a solution
* `!cat q_xxx.py` shows its code

Tested in December 2026 with JAX 0.12 (CPU) and PyTorch 2.15.
