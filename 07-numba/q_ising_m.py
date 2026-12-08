L = 64
Ts = np.linspace(1.0, 4.0, 31)
ms = []
nb_seed(2)
for T in Ts:
    s = np.ones((L, L), dtype=np.int64)
    nb_ising_sweeps(s, T, 1000)
    ms.append(abs(s.mean()))

Tc = 2 / np.log(1 + np.sqrt(2))
T_exact = np.linspace(1.0, 4.0, 500)
m_exact = np.where(T_exact < Tc,
                   np.clip(1 - np.sinh(2 / T_exact)**-4, 0, None)**(1 / 8), 0)

plt.plot(Ts, ms, "o", label=f"simulation, L={L}")
plt.plot(T_exact, m_exact, label="Onsager (infinite grid)")
plt.axvline(Tc, color="gray", ls="--", label="$T_c$")
plt.xlabel("T"); plt.ylabel("|m|"); plt.legend()
plt.show()
