# 09 Rust and Polars

Both notebooks need only a CPU runtime on Google Colab.

| Notebook | Topics | Colab |
|---|---|---|
| [01-Rust-and-Python-Extensions](01-Rust-and-Python-Extensions.ipynb) | Why Rust (and which Python tools are written in it), installing Rust on Colab, a taste of the language, ownership and borrowing (reading a compiler error), a Python module in Rust with PyO3 + maturin, Python vs. Numba vs. Rust | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/09-rust-polars/01-Rust-and-Python-Extensions.ipynb) |
| [02-Polars](02-Polars.ipynb) | A DataFrame library in Rust: expressions and contexts, group by, joins, window functions (`over`), lazy queries and the query optimizer (`explain`, projection and predicate pushdown), SQL, interop with pandas / NumPy / Numba; timing against pandas | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/09-rust-polars/02-Polars.ipynb) |

The Rust notebook is a demonstration, not a Rust course. To learn more: [The Rust Book](https://doc.rust-lang.org/book/), [Rust by Example](https://doc.rust-lang.org/rust-by-example/), [the PyO3 guide](https://pyo3.rs).

## Exercises (Q) and reference solutions

Sections marked `## Q` are exercises; reference solutions are in `q_*.py` and are downloaded automatically on Colab.
* `%run -i q_xxx.py` runs a solution
* `!cat q_xxx.py` shows its code

## Notes

* Installing Rust on Colab takes about a minute; the first PyO3 build downloads and compiles its crates (one to two minutes), later builds take seconds.
* A Python process cannot reload a compiled extension module: after changing the Rust code, restart the session or build under a new module name.
* Polars 2 changed defaults: lazy queries run on the streaming engine, and `group_by` results have no guaranteed order (sort explicitly). The notebook works with Polars 1 and 2.
* Tested in December 2026 with Rust 1.100, PyO3 0.30, maturin 1.16, Polars 2.2, pandas 3.1.
