@njit
def julia_numba(c, xmin, xmax, ymin, ymax, W, H, max_iter):
    count = np.empty((H, W), dtype=np.int32)
    for row in range(H):
        for col in range(W):
            z = complex(xmin + (xmax - xmin) * col / (W - 1),
                        ymin + (ymax - ymin) * row / (H - 1))
            n = 0
            while n < max_iter and z.real * z.real + z.imag * z.imag <= 4.0:
                z = z * z + c
                n += 1
            count[row, col] = n
    return count

j = julia_numba(-0.8 + 0.156j, -1.6, 1.6, -1.0, 1.0, 640, 400, 300)
show(colorize(j, "inferno"))
