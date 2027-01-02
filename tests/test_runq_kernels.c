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

        float *output_lane = output;
        matmul(&output_lane, &x, 1, &w, n, ROWS, group_size);
        float *lanes[] = {batch_output, output};
        float **outputs[] = {&lanes[0], &lanes[1]};
        QuantizedTensor *weights[] = {&w, &w};
        const int dimensions[] = {ROWS, ROWS - 1};
        matmul_batch(&x, 1, n, 2, outputs, weights, dimensions, group_size);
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

        // several inputs at once give exactly the results of each one alone
        static float together[MAX_BATCH][ROWS], alone[MAX_BATCH][ROWS];
        int8_t inputs_q[MAX_BATCH][MAX_N];
        float inputs_s[MAX_BATCH][3], *together_lanes[MAX_BATCH];
        QuantizedTensor inputs[MAX_BATCH];
        for (int t = 0; t < MAX_BATCH; t++) {
            for (int j = 0; j < n; j++)
                inputs_q[t][j] = (int8_t)((j * (31 + 2 * t) + t) % 255 - 127);
            for (int j = 0; j < 3; j++)
                inputs_s[t][j] = 0.013f * (t + 1) / (j + 3);
            inputs[t] = (QuantizedTensor) {inputs_q[t], inputs_s[t]};
            together_lanes[t] = together[t];
            float *lane = alone[t];
            matmul(&lane, &inputs[t], 1, &w, n, ROWS, group_size);
        }
        for (int count = 1; count <= MAX_BATCH; count++) {
            memset(together, 0, sizeof(together));
            matmul(together_lanes, inputs, count, &w, n, ROWS, group_size);
            if (memcmp(together, alone, (size_t)count * sizeof(alone[0])) != 0) {
                fprintf(stderr, "%d inputs with groups of %d differ from single ones\n", count, group_size);
                exit(EXIT_FAILURE);
            }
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

// Merges by rescanning every pair, which defines the order merge_tokens() must reproduce.
static void merge_by_scanning(Tokenizer *t, int *tokens, int *n) {
    for (;;) {
        int best = -1, best_id = -1;
        for (int i = 0; i + 1 < *n; i++) {
            char pair[64];
            snprintf(pair, sizeof(pair), "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = token_lookup(t, pair);
            if (id != -1 && t->merge_scores[id] > UNMERGED_SCORE &&
                (best < 0 || t->merge_scores[id] > t->merge_scores[best_id])) {
                best = i;
                best_id = id;
            }
        }
        if (best < 0)
            return;
        tokens[best] = best_id;
        memmove(tokens + best + 1, tokens + best + 2, (size_t)(*n - best - 2) * sizeof(int));
        (*n)--;
    }
}

static void test_token_merging(void) {
    // equal scores for "aa" and "ba" check the leftmost rule; "<b>" must never be merged
    static char *vocab[] = {"a", "b", "<", ">", "aa", "ab", "ba", "aab", "aaaa", "<b", "abab", "<b>"};
    static float scores[] = {-1e6f, -1e6f, -1e6f, -1e6f, -2, -3, -2, -1, -4, -5, -0.5f, -1e6f};
    enum { VOCAB = 12, INDEX = 32, LENGTH = 200 };
    int index[INDEX], fast[LENGTH], slow[LENGTH];
    Tokenizer t = {.vocab = vocab, .merge_scores = scores, .token_index = index,
                   .token_index_capacity = INDEX, .vocab_size = VOCAB, .max_token_length = 4};
    for (int i = 0; i < INDEX; i++)
        index[i] = -1;
    for (int id = 0; id < VOCAB; id++) {
        size_t slot = token_hash(vocab[id]) & (INDEX - 1);
        while (index[slot] >= 0)
            slot = (slot + 1) & (INDEX - 1);
        index[slot] = id;
    }
    unsigned int random = 1;
    for (int round = 0; round < 2000; round++) {
        int length = round % (LENGTH + 1), fast_count = length, slow_count = length;
        for (int i = 0; i < length; i++) {
            random = random * 1103515245u + 12345u;
            int pick = (int)(random >> 16) % 10;
            fast[i] = slow[i] = pick < 5 ? 0 : pick < 8 ? 1 : pick - 6;
        }
        int ok = merge_tokens(&t, fast, &fast_count);
        merge_by_scanning(&t, slow, &slow_count);
        if (!ok || fast_count != slow_count ||
            memcmp(fast, slow, (size_t)slow_count * sizeof(int)) != 0) {
            fprintf(stderr, "token merging differs for length %d\n", length);
            exit(EXIT_FAILURE);
        }
    }
}

// Follows the definition step by step: decay, recall, write the difference, read out.
static void test_gated_delta(void) {
    enum { KEY = 3, VALUE = 2, STEPS = 4 };
    float state[KEY * VALUE] = {0}, expected_state[KEY * VALUE] = {0};
    for (int step = 0; step < STEPS; step++) {
        float query[KEY], key[KEY], value[VALUE], expected[VALUE];
        const float decay = 0.25f + 0.125f * step, beta = 0.75f;
        for (int i = 0; i < KEY; i++) {
            query[i] = 0.5f - 0.25f * ((step + i) % 4);
            key[i] = 0.25f * ((step * 2 + i) % 5) - 0.5f;
        }
        for (int d = 0; d < VALUE; d++)
            value[d] = 1.0f + step - 1.5f * d;
        for (int c = 0; c < KEY * VALUE; c++)
            expected_state[c] *= decay;
        for (int d = 0; d < VALUE; d++) {
            float recalled = 0.0f;
            for (int i = 0; i < KEY; i++)
                recalled += expected_state[i * VALUE + d] * key[i];
            for (int i = 0; i < KEY; i++)
                expected_state[i * VALUE + d] += key[i] * beta * (value[d] - recalled);
            expected[d] = 0.0f;
            for (int i = 0; i < KEY; i++)
                expected[d] += expected_state[i * VALUE + d] * query[i] / sqrtf(KEY);
        }
        gated_delta_step(state, query, key, value, decay, beta, KEY, VALUE);
        for (int d = 0; d < VALUE; d++)
            check_close("gated delta output", value[d], expected[d]);
        for (int c = 0; c < KEY * VALUE; c++)
            check_close("gated delta state", state[c], expected_state[c]);
    }
}

static void test_core_selection(void) {
    static const struct {
        int capacity[8];
        int picked;
        const char *fast;
    } cases[] = {
        {{414, 414, 414, 414, 1024, 1024, 1024, 1024}, 4, "00001111"},  // RK3588
        {{414, 414, 414, 414, 1002, 1002, 1024, 1024}, 4, "00001111"},  // slightly slower bin
        {{0, 0, 414, 414, 0, 0, 0, 1024}, 1, "00000001"},               // restricted affinity
        {{1024, 1024, 1024, 1024, 0, 0, 0, 0}, 0, NULL},                // one kind of core
        {{0}, 0, NULL}
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        unsigned char fast[8];
        int picked = pick_fast_cores(cases[c].capacity, 8, fast);
        int same = picked == cases[c].picked;
        for (int i = 0; same && picked && i < 8; i++)
            same = fast[i] == (cases[c].fast[i] == '1');
        if (!same) {
            fprintf(stderr, "core selection case %d is wrong\n", (int)c);
            exit(EXIT_FAILURE);
        }
    }
#ifdef __linux__
    cpu_set_t before, after;
    sched_getaffinity(0, sizeof(before), &before);
    int count = rq_use_fast_cores();
    sched_getaffinity(0, sizeof(after), &after);
    if (count ? CPU_COUNT(&after) != count || count >= CPU_COUNT(&before)
              : !CPU_EQUAL(&before, &after)) {
        fprintf(stderr, "rq_use_fast_cores left an unexpected affinity\n");
        exit(EXIT_FAILURE);
    }
    printf("fast cores in use: %d of %d\n", count, CPU_COUNT(&before));
#endif
}

int main(void) {
    test_core_selection();
    test_token_merging();
    test_gated_delta();
    test_quantized_matmul();
    test_float_kernels();
    puts("CPU kernel and tokenizer tests passed");
    return EXIT_SUCCESS;
}
