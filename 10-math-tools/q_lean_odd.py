import subprocess

proof = """
def sumOdd : Nat → Nat
  | 0 => 0
  | n + 1 => sumOdd n + (2 * n + 1)

theorem sumOdd_eq (n : Nat) : sumOdd n = n * n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumOdd]
    grind

#print axioms sumOdd_eq
"""
with open("sum_odd.lean", "w") as f:
    f.write(proof)
result = subprocess.run(["lean", "sum_odd.lean"], capture_output=True, text=True)
print(result.stdout, result.stderr)
print("accepted" if result.returncode == 0 and "sorryAx" not in result.stdout else "NOT accepted")
