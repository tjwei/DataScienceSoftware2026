@njit
def nb_ruin_games2(k, N, p, n_games):
    wins = 0
    total_bets = 0
    for g in range(n_games):
        money = k
        while 0 < money < N:
            if np.random.random() < p:
                money += 1
            else:
                money -= 1
            total_bets += 1
        if money == N:
            wins += 1
    return wins / n_games, total_bets / n_games

for k, N in [(50, 100), (10, 100)]:
    prob, bets = nb_ruin_games2(k, N, 0.5, 100_000)
    print(f"k={k}, N={N}: P(goal)={prob:.4f} (exact {k / N}), average bets={bets:.1f} (exact {k * (N - k)})")
