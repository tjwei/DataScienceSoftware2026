@njit
def nb_alpha_circles(img, cxs, cys, rs, colors, alpha):
    H, W = img.shape[:2]
    for k in range(len(rs)):
        cx, cy, r = cxs[k], cys[k], rs[k]
        for y in range(max(cy - r, 0), min(cy + r + 1, H)):
            for x in range(max(cx - r, 0), min(cx + r + 1, W)):
                if (x - cx)**2 + (y - cy)**2 < r * r:
                    for ch in range(3):
                        img[y, x, ch] = (1 - alpha) * img[y, x, ch] + alpha * colors[k, ch]

rng = np.random.default_rng(1)
N = 2000
cxs = rng.integers(0, 600, N)
cys = rng.integers(0, 400, N)
rs = rng.integers(3, 30, N)
colors = rng.random((N, 3))          # colors in [0, 1)
img = np.ones((400, 600, 3))
nb_alpha_circles(img, cxs, cys, rs, colors, 0.3)
show((img * 255).astype(np.uint8))
