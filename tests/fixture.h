/* Writes small checkpoints with deterministic random weights in export.py's layout.
 * They exercise the real loader and forward pass but are not trained models. */
#ifndef RUNQ_TEST_FIXTURE_H
#define RUNQ_TEST_FIXTURE_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    FIXTURE_DIM = 32,
    FIXTURE_HIDDEN = 64,
    FIXTURE_LAYERS = 4,
    FIXTURE_HEADS = 2,
    FIXTURE_KV_HEADS = 1,
    FIXTURE_HEAD_DIM = 32, /* heads * head_dim != dim, as in released Qwen3/Qwen3.5 models */
    FIXTURE_VOCAB = 300,
    FIXTURE_TOKENS = 262,  /* fewer than FIXTURE_VOCAB: exported vocabularies are padded */
    FIXTURE_SEQ = 128,
    FIXTURE_GROUP = 16,
    FIXTURE_EOS = 257,
    FIXTURE_BOS = 258,
    FIXTURE_LINEAR_HEADS = 2,
    FIXTURE_LINEAR_KEY = 8,
    FIXTURE_LINEAR_VALUE = 16,
    FIXTURE_CONV_KERNEL = 4,
    FIXTURE_MASK = 0xA
};

#define FIXTURE_SYSTEM "<|im_start|>S\n%s<|im_end|>\n"
#define FIXTURE_USER "<|im_start|>U\n%s<|im_end|>\n"
#define FIXTURE_REPLY "<|im_start|>assistant\n"

static uint32_t fixture_random(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static void fixture_floats(FILE *f, uint32_t *rng, int count, float center, float spread) {
    for (int i = 0; i < count; i++) {
        float unit = (float)(fixture_random(rng) >> 8) / 16777216.0f;
        float value = center + spread * (2.0f * unit - 1.0f);
        fwrite(&value, sizeof(value), 1, f);
    }
}

static void fixture_tensors(FILE *f, uint32_t *rng, int count, int size) {
    for (int t = 0; t < count; t++) {
        for (int i = 0; i < size; i++) {
            int8_t value = (int8_t)((int)(fixture_random(rng) >> 8) % 255 - 127);
            fwrite(&value, 1, 1, f);
        }
        fixture_floats(f, rng, size / FIXTURE_GROUP, 0.004f, 0.002f);
    }
}

static int fixture_sidecar(const char *path, const char *suffix, const char *text) {
    char name[512];
    snprintf(name, sizeof(name), "%s%s", path, suffix);
    FILE *f = fopen(name, "wb");
    if (!f)
        return 0;
    int ok = fwrite(text, 1, strlen(text), f) == strlen(text);
    return fclose(f) == 0 && ok;
}

static int fixture_tokenizer(const char *path) {
    char name[512];
    snprintf(name, sizeof(name), "%s.tokenizer", path);
    FILE *f = fopen(name, "wb");
    if (!f)
        return 0;
    const uint32_t header[3] = {12, FIXTURE_BOS, FIXTURE_EOS};
    fwrite(header, sizeof(header), 1, f);
    for (int id = 0; id < FIXTURE_TOKENS; id++) {
        static const char *const extra[] = {"he", "<|im_end|>", "<bos>", "ll", "<|im_start|>",
                                            "<tool_call>"};
        char byte = (char)id; /* id 0 is the NUL byte, which byte-level BPE vocabularies contain */
        const char *text = id < 256 ? &byte : extra[id - 256];
        uint32_t length = id < 256 ? 1 : (uint32_t)strlen(text);
        float score = id == 256 ? -0.5f : id == 259 ? -0.7f : -1e6f;
        fwrite(&score, sizeof(score), 1, f);
        fwrite(&length, sizeof(length), 1, f);
        fwrite(text, 1, length, f);
    }
    return fclose(f) == 0;
}

static int fixture_checkpoint(const char *path, int version, int32_t mask) {
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    uint32_t rng = 0x12345678u + (uint32_t)version;
    const int heads = FIXTURE_HEADS * FIXTURE_HEAD_DIM;
    const int kv = FIXTURE_KV_HEADS * FIXTURE_HEAD_DIM;
    const int full = version == 2 ? 2 : FIXTURE_LAYERS;
    const int linear = FIXTURE_LAYERS - full;
    const int value = FIXTURE_LINEAR_HEADS * FIXTURE_LINEAR_VALUE;
    const int conv = 2 * FIXTURE_LINEAR_HEADS * FIXTURE_LINEAR_KEY + value;
    int32_t header[64] = {
        0x616a6331, version, FIXTURE_DIM, FIXTURE_HIDDEN, FIXTURE_LAYERS, FIXTURE_HEADS,
        FIXTURE_KV_HEADS, FIXTURE_VOCAB, FIXTURE_SEQ, FIXTURE_HEAD_DIM, 1, FIXTURE_GROUP
    };
    if (version == 2) {
        const int32_t hybrid[] = {
            full, linear, FIXTURE_LINEAR_HEADS, FIXTURE_LINEAR_HEADS, FIXTURE_LINEAR_KEY,
            FIXTURE_LINEAR_VALUE, FIXTURE_CONV_KERNEL, FIXTURE_HEAD_DIM / 2, 10000, 1, mask
        };
        memcpy(header + 12, hybrid, sizeof(hybrid));
    }
    fwrite(header, sizeof(header), 1, f);

    float norm = version == 2 ? 0.0f : 1.0f;
    fixture_floats(f, &rng, 2 * FIXTURE_LAYERS * FIXTURE_DIM, norm, 0.2f);
    fixture_floats(f, &rng, FIXTURE_DIM, norm, 0.2f);
    fixture_floats(f, &rng, 2 * full * FIXTURE_HEAD_DIM, norm, 0.2f);
    if (version == 2) {
        fixture_floats(f, &rng, linear * FIXTURE_LINEAR_HEADS, 0.0f, 0.5f);
        fixture_floats(f, &rng, linear * FIXTURE_LINEAR_HEADS, -2.0f, 0.5f);
        fixture_floats(f, &rng, linear * FIXTURE_LINEAR_VALUE, 1.0f, 0.2f);
    }
    fixture_tensors(f, &rng, 1, FIXTURE_VOCAB * FIXTURE_DIM);
    fixture_tensors(f, &rng, full, FIXTURE_DIM * heads * (version == 2 ? 2 : 1));
    fixture_tensors(f, &rng, 2 * full, FIXTURE_DIM * kv);
    fixture_tensors(f, &rng, full, heads * FIXTURE_DIM);
    if (version == 2) {
        fixture_tensors(f, &rng, linear, FIXTURE_DIM * conv);
        fixture_tensors(f, &rng, linear, FIXTURE_DIM * value);
        fixture_tensors(f, &rng, 2 * linear, FIXTURE_DIM * FIXTURE_LINEAR_HEADS);
        fixture_tensors(f, &rng, linear, conv * FIXTURE_CONV_KERNEL);
        fixture_tensors(f, &rng, linear, value * FIXTURE_DIM);
    }
    fixture_tensors(f, &rng, 3 * FIXTURE_LAYERS, FIXTURE_DIM * FIXTURE_HIDDEN);
    int ok = !ferror(f);
    return fclose(f) == 0 && ok;
}

static int fixture_write(const char *path, int version) {
    return fixture_checkpoint(path, version, FIXTURE_MASK) && fixture_tokenizer(path) &&
        fixture_sidecar(path, ".template", FIXTURE_USER FIXTURE_REPLY) &&
        fixture_sidecar(path, ".template.with-system", FIXTURE_SYSTEM FIXTURE_USER FIXTURE_REPLY) &&
        fixture_sidecar(path, ".template.with-thinking", FIXTURE_USER FIXTURE_REPLY "<t>") &&
        fixture_sidecar(path, ".template.with-system-and-thinking", FIXTURE_SYSTEM FIXTURE_USER FIXTURE_REPLY "<t>");
}

static void fixture_remove(const char *path) {
    static const char *const suffixes[] = {
        "", ".tokenizer", ".template", ".template.with-system",
        ".template.with-thinking", ".template.with-system-and-thinking"
    };
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++) {
        char name[512];
        snprintf(name, sizeof(name), "%s%s", path, suffixes[i]);
        remove(name);
    }
}

#endif
