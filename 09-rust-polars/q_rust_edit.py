import os, subprocess, sys, glob

os.makedirs("fastedit/src", exist_ok=True)
with open("fastedit/Cargo.toml", "w") as f:
    f.write('''[package]
name = "fastedit"
version = "0.1.0"
edition = "2024"

[lib]
name = "fastedit"
crate-type = ["cdylib"]

[dependencies]
pyo3 = "0.30"
''')
with open("fastedit/pyproject.toml", "w") as f:
    f.write('''[build-system]
requires = ["maturin>=1.0,<2.0"]
build-backend = "maturin"

[project]
name = "fastedit"
version = "0.1.0"
''')
with open("fastedit/src/lib.rs", "w") as f:
    f.write('''#[pyo3::pymodule]
mod fastedit {
    use pyo3::prelude::*;

    /// Edit distance between two strings, keeping only two rows of the table.
    #[pyfunction]
    fn edit_distance(a: &str, b: &str) -> usize {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        let mut prev: Vec<usize> = (0..=b.len()).collect();   // row i - 1
        let mut cur = vec![0; b.len() + 1];                    // row i
        for i in 1..=a.len() {
            cur[0] = i;
            for j in 1..=b.len() {
                let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
                cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[b.len()]
    }
}
''')

subprocess.run("cd fastedit && maturin build --release", shell=True, check=True, capture_output=True)
wheel = glob.glob("fastedit/target/wheels/fastedit-*.whl")[0]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", wheel], check=True)

import fastedit
print(fastedit.edit_distance("kitten", "sitting"))

# compare with the Numba version on two random "DNA" strings of length 3000
import numpy as np
from numba import njit

@njit
def nb_edit_distance(a, b):
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=np.int64)
    for i in range(n + 1):
        D[i, 0] = i
    for j in range(m + 1):
        D[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + cost)
    return D[n, m]

rng = np.random.default_rng(0)
s1 = "".join(rng.choice(list("ACGT"), 3000))
s2 = "".join(rng.choice(list("ACGT"), 3000))
# Numba is slow with Python strings (every character becomes a small string object);
# the same function on arrays of byte codes is much faster.
b1 = np.frombuffer(s1.encode(), dtype=np.uint8)
b2 = np.frombuffer(s2.encode(), dtype=np.uint8)
nb_edit_distance("ab", "cd")        # compile for str
nb_edit_distance(b1[:2], b2[:2])    # compile for uint8 arrays
for name, fn, x, y in [("Numba, str", nb_edit_distance, s1, s2),
                       ("Numba, uint8 array", nb_edit_distance, b1, b2),
                       ("Rust", fastedit.edit_distance, s1, s2)]:
    t = time.perf_counter()
    d = fn(x, y)
    print(f"{name:20s}: {d}  {time.perf_counter() - t:.3f}s")
