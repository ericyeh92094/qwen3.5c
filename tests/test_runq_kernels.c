#define main runq_main
#include "../runq.c"
#undef main

static void check_close(const char *name, float actual, float expected) {
    if (!isfinite(actual) || fabsf(actual - expected) > 1e-4f * fmaxf(1.0f, fabsf(expected))) {
        fprintf(stderr, "%s: got %.9g, expected %.9g\n", name, actual, expected);
        exit(EXIT_FAILURE);
    }
}

static void test_quantized_matmul(void) {
    const int groups[] = {1, 7, 16, 17, 31, 64, 128};
    enum { MAX_N = 384, ROWS = 257 };
    int8_t xq[MAX_N + 1], wq[ROWS * MAX_N + 1];
    float xs[MAX_N], ws[ROWS * MAX_N], output[ROWS], batch_output[ROWS];
    QuantizedTensor x = {xq + 1, xs}, w = {wq + 1, ws};
    for (int g = 0; g < (int)(sizeof(groups) / sizeof(groups[0])); g++) {
        int group_size = groups[g];
        int n = 3 * group_size;
        for (int j = 0; j < n; j++)
            x.q[j] = (int8_t)((j * 73 % 256) - 128);
        for (int j = 0; j < ROWS * n; j++)
            w.q[j] = (int8_t)((j * 37 % 256) - 128);
        // Include the signed int8 extreme in adjacent lanes.
        for (int j = 0; j < n && j < 32; j++)
            x.q[j] = w.q[j] = -128;
        for (int j = 0; j < 3; j++)
            xs[j] = (j + 1) * 0.125f;
        for (int j = 0; j < ROWS * 3; j++)
            ws[j] = (j % 7 + 1) * 0.0625f;

        matmul(output, &x, &w, n, ROWS, group_size);
        float *outputs[] = {batch_output, output};
        QuantizedTensor *weights[] = {&w, &w};
        const int dimensions[] = {ROWS, ROWS - 1};
        matmul_batch(&x, n, 2, outputs, weights, dimensions, group_size);
        for (int row = 0; row < ROWS; row++) {
            float expected = 0.0f;
            for (int j = 0; j < n; j += group_size) {
                int32_t sum = 0;
                for (int k = 0; k < group_size; k++)
                    sum += (int32_t)x.q[j + k] * w.q[row * n + j + k];
                expected += (float)sum * ws[(row * n + j) / group_size] * xs[j / group_size];
            }
            check_close("matmul_row", matmul_row(&x, &w, n, row, group_size), expected);
            check_close("matmul", output[row], expected);
            check_close("matmul_batch", batch_output[row], expected);
        }
    }
}

static void test_float_kernels(void) {
    float a[132], b[132], out[132], expected[132];
    for (int n = 0; n <= 129; n++) {
        for (int i = 0; i < 132; i++) {
            a[i] = (i % 13 - 6) * 0.125f;
            b[i] = (i % 7 - 3) * 0.25f;
            out[i] = expected[i] = (i % 5 - 2) * 0.5f;
        }
        float dot = 0.0f;
        for (int i = 1; i <= n; i++) {
            dot += a[i] * b[i];
            expected[i] += -0.375f * b[i];
        }
        check_close("dot_f32", dot_f32(a + 1, b + 1, n), dot);
        weighted_sum_f32(out + 1, b + 1, -0.375f, n);
        for (int i = 0; i < 132; i++)
            check_close("weighted_sum_f32", out[i], expected[i]);
    }
}

int main(void) {
    test_quantized_matmul();
    test_float_kernels();
    puts("CPU kernel tests passed");
    return EXIT_SUCCESS;
}
