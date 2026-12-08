# 10 Math Tools: Checking Math with a Computer

All notebooks need only a CPU runtime on Google Colab.

When you meet a math problem, or an AI gives you a mathematical answer, don't just trust it: check it with a tool. This unit is a short tour of such tools, with SymPy as the main one.

| Notebook | Topics | Colab |
|---|---|---|
| [01-SymPy](01-SymPy.ipynb) | Exact symbolic computation: algebra, calculus, sums, equations, matrices, recurrences, ODEs; **checking claims** (identities, the gambler's ruin formula, an integral SymPy can't do, a counterexample), assumptions, `lambdify`; how to ask an AI for a verification script | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/10-math-tools/01-SymPy.ipynb) |
| [02-More-Math-and-Stats-Tools](02-More-Math-and-Stats-Tools.ipynb) | mpmath (arbitrary precision, `identify`), SciPy (integrals, roots, minimization), Z3 (proving facts about bits and integers, finding counterexamples, puzzles), statistics (an A/B test three ways including a permutation test, regression with `statsmodels`, checking a confidence interval claim by simulation); which tool for which question | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/10-math-tools/02-More-Math-and-Stats-Tools.ipynb) |
| [03-Lean-Taste](03-Lean-Taste.ipynb) | **Slides** (nothing to install): what Lean is and why it matters with AI, programs and proofs, tactics (`omega`, `decide`, `grind`), induction, what Lean rejects, `sorry` and `#print axioms`, a checklist for proofs written by an AI, Mathlib. Every example has a link that runs it in [live.lean-lang.org](https://live.lean-lang.org) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tjwei/DataScienceSoftware2026/blob/main/10-math-tools/03-Lean-Taste.ipynb) |

To go further with Lean: [The Natural Number Game](https://adam.math.hhu.de/#/g/leanprover-community/nng4), [live.lean-lang.org](https://live.lean-lang.org) (Lean + Mathlib in the browser), [Mathematics in Lean](https://leanprover-community.github.io/mathematics_in_lean/).

## Exercises (Q) and reference solutions

Sections marked `## Q` are exercises; reference solutions are in `q_*.py` and are downloaded automatically on Colab.
* `%run -i q_xxx.py` runs a solution
* `!cat q_xxx.py` shows its code

## Notes

* 03-Lean-Taste is a slide deck in notebook form (Jupyter slideshow metadata). Present it with RISE in Jupyter (`jupyterlab-rise` in JupyterLab), or make a reveal.js page with `jupyter nbconvert --to slides 03-Lean-Taste.ipynb`; on Colab it reads as a normal notebook. Its Lean examples run in the browser; the outputs shown are from Lean v4.36.0.
* Tested in December 2026 with SymPy 1.14, mpmath 1.3, SciPy 1.18, statsmodels 0.15, z3-solver 5.5, Lean v4.36.0.
