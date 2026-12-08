@njit(parallel=True)
def highlife_step(grid):
    H, W = grid.shape
    new = np.empty_like(grid)
    for i in prange(H):
        for j in range(W):
            n = 0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di != 0 or dj != 0:
                        n += grid[(i + di) % H, (j + dj) % W]
            if grid[i, j] == 1:
                new[i, j] = 1 if (n == 2 or n == 3) else 0
            else:
                new[i, j] = 1 if (n == 3 or n == 6) else 0    # born with 3 or 6 neighbors
    return new

frames = [replicator]
for _ in range(200):
    frames.append(highlife_step(frames[-1]))
display(to_gif(frames, scale=4))
