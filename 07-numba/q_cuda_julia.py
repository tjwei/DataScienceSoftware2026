if has_gpu:
    @cuda.jit
    def julia_kernel(count, c, xmin, xmax, ymin, ymax, max_iter):
        row, col = cuda.grid(2)
        H, W = count.shape
        if row < H and col < W:
            z = complex(xmin + (xmax - xmin) * col / (W - 1), ymin + (ymax - ymin) * row / (H - 1))
            n = 0
            while n < max_iter and z.real * z.real + z.imag * z.imag <= 4.0:
                z = z * z + c
                n += 1
            count[row, col] = n

    W, H = 1600, 1000
    count = cuda.device_array((H, W), dtype=np.int32)
    blocks = (math.ceil(H / 16), math.ceil(W / 16))
    julia_kernel[blocks, (16, 16)](count, -0.8 + 0.156j, -1.6, 1.6, -1.0, 1.0, 300)
    show(colorize(count.copy_to_host(), "inferno"))
else:
    print("No GPU: switch to a T4 runtime to run this exercise.")
