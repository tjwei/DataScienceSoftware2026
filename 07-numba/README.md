# 07 Numba

Every notebook runs on Google Colab. The first two need only a CPU runtime; the GPU section of the third needs `Runtime → Change runtime type → T4 GPU`.

| Notebook | Topics | Colab |
|---|---|---|
| [01-Numba-Basics](01-Numba-Basics.ipynb) | Why Python loops are slow, `@njit`, JIT compilation and type specialization, integer overflow, what Numba can compile; painting circles with loops that skip work; Mandelbrot and Julia sets; Collatz | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/07-numba/01-Numba-Basics.ipynb) |
| [02-Loops-You-Cannot-Vectorize](02-Loops-You-Cannot-Vectorize.ipynb) | Sequential algorithms: gambler's ruin (simulation vs. exact formula), edit distance and LCS (dynamic programming), the Ising model (Metropolis, Onsager's exact magnetization) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/07-numba/02-Loops-You-Cannot-Vectorize.ipynb) |
| [03-Parallel-ufuncs-and-GPU](03-Parallel-ufuncs-and-GPU.ipynb) | `parallel=True` and `prange`, race conditions and how to avoid them, Game of Life (animated), `@vectorize` ufuncs, writing your own CUDA kernel with `numba.cuda`; NumPy vs. Numba vs. `torch.compile` vs. JAX | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/07-numba/03-Parallel-ufuncs-and-GPU.ipynb) |

## Exercises (Q) and reference solutions

Sections marked `## Q` are exercises; reference solutions are in `q_*.py`.
On Colab, the first code cell of each notebook downloads the solution files automatically.
* `%run -i q_xxx.py` runs a solution
* `!cat q_xxx.py` shows its code (in Jupyter you can also use `%load q_xxx.py` to load it into the cell)

## Notes

* Colab has only 2 CPU cores, so `prange` gives at most about 2x there.
* GPU kernels need the `numba-cuda` package. If `cuda.is_available()` is `False` on a T4 runtime, run `!pip install numba-cuda[cu12]` and restart the session.
* Tested in December 2026 with Numba 0.68, numba-cuda 0.30 and NumPy 2.3 (numba-cuda 0.30 does not import with NumPy 2.5).
