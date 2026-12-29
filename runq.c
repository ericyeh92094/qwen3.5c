/* Inference for Qwen-3 Transformer model in pure C, int8 quantized forward pass.
 * Build with -DUSE_VULKAN (see `make vulkan`) to run the whole forward pass, with batched
 * prompt prefill, on a Vulkan compute device. CPU kernels are shared by all builds. */

#if defined(__linux__)
#define _GNU_SOURCE // sched_setaffinity
#elif !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <limits.h>
#include "runq.h"

#if defined(RUNQ_LIBRARY) && defined(USE_VULKAN)
#error "The embeddable runq library is CPU-only; Vulkan remains a CLI-only backend."
#endif
#ifdef _OPENMP
    #include <omp.h>
#endif
#if defined(__AVX2__) || defined(_M_AVX2)
    #include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    #include <arm_neon.h>
#endif
#ifdef USE_VULKAN
    #include "vulkan_backend.h"
#endif
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif

#if defined(__linux__)
    #include <sched.h>
#endif

// MSVC only provides C11 atomics behind an experimental switch
#if defined(_MSC_VER) && !defined(__clang__)
typedef volatile LONG CancelFlag;
#define cancel_flag_set(flag, value) ((void)InterlockedExchange((flag), (value)))
#define cancel_flag_get(flag) (InterlockedCompareExchange((flag), 0, 0) != 0)
#else
#include <stdatomic.h>
typedef atomic_int CancelFlag;
#define cancel_flag_set(flag, value) atomic_store((flag), (value))
#define cancel_flag_get(flag) (atomic_load(flag) != 0)
#endif

// ----------------------------------------------------------------------------
// Thread placement

// Marks the cores within 80% of the fastest one, which tolerates small differences between
// cores of the same type. Capacities <= 0 are unusable cores. Returns how many are marked,
// or 0 if that would be all usable cores.
static int pick_fast_cores(const int *capacity, int count, unsigned char *fast) {
    int best = 0, usable = 0, picked = 0;
    for (int i = 0; i < count; i++) {
        usable += capacity[i] > 0;
        if (capacity[i] > best)
            best = capacity[i];
    }
    for (int i = 0; i < count; i++) {
        fast[i] = capacity[i] > 0 && (int64_t)capacity[i] * 5 >= (int64_t)best * 4;
        picked += fast[i];
    }
    return picked < usable ? picked : 0;
}

int rq_use_fast_cores(void) {
#if defined(__linux__)
    if (getenv("OMP_PROC_BIND") || getenv("OMP_PLACES") || getenv("GOMP_CPU_AFFINITY"))
        return 0;
    cpu_set_t allowed, chosen;
    int capacity[CPU_SETSIZE] = {0};
    unsigned char fast[CPU_SETSIZE];
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
        return 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &allowed))
            continue;
        char path[64];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        FILE *file = fopen(path, "r");
        int ok = file && fscanf(file, "%d", &capacity[cpu]) == 1 && capacity[cpu] > 0;
        if (file)
            fclose(file);
        if (!ok)
            return 0;
    }
    int count = pick_fast_cores(capacity, CPU_SETSIZE, fast);
    if (count == 0)
        return 0;
    #ifdef _OPENMP
    // more threads than fast cores were asked for: leave their placement to the system
    if (getenv("OMP_NUM_THREADS") && omp_get_max_threads() > count)
        return 0;
    #endif
    CPU_ZERO(&chosen);
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
        if (fast[cpu])
            CPU_SET(cpu, &chosen);
    if (sched_setaffinity(0, sizeof(chosen), &chosen) != 0)
        return 0;
    #ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(count);
    #endif
    return count;
#else
    return 0;
#endif
}

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int magic_number; // checkpoint magic number
    int version; // file format version
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
    int head_dim; // head dimension
    int shared_classifier; // 1 if wcls == p_tokens
    int group_size; // quantization group size (export.py uses 64)
    int n_full_layers; // version 2: number of full-attention layers
    int n_linear_layers; // version 2: number of gated-delta layers
    int linear_n_key_heads;
    int linear_n_value_heads;
    int linear_key_head_dim;
    int linear_value_head_dim;
    int linear_conv_kernel_dim;
    int rope_dim;
    int rope_theta;
    int zero_centered_norm;
    unsigned int full_attention_mask;
    unsigned int reserved;
} Config;

typedef struct {
    int8_t *q;    // quantized values
    float *s; // scaling factors
} QuantizedTensor;

typedef struct {
    // token embedding table
    QuantizedTensor *q_tokens; // (vocab_size, dim)
    float *token_embedding_table; // same, but dequantized
    // weights for rmsnorms
    float *rms_att_weight; // (layer, dim) rmsnorm weights
    float *rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    QuantizedTensor *wq; // (layer, dim, n_heads * head_size)
    QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
    // QK-RMSNorm for Qwen3
    float *q_norm_weights;
    float *k_norm_weights;
    // Qwen3.5 gated delta-net weights
    QuantizedTensor *linear_qkv;
    QuantizedTensor *linear_z;
    QuantizedTensor *linear_b;
    QuantizedTensor *linear_a;
    QuantizedTensor *linear_conv;
    QuantizedTensor *linear_out;
    float *linear_A_log;
    float *linear_dt_bias;
    float *linear_norm_weights;
    // weights for ffn
    QuantizedTensor *w1; // (layer, hidden_dim, dim)
    QuantizedTensor *w2; // (layer, dim, hidden_dim)
    QuantizedTensor *w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float *rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    QuantizedTensor xq; // quantized x (dim,)
    QuantizedTensor hq; // quantized hb (hidden_dim,)
    float *q; // query (dim,)
    float *k_full; // output of K projection (kv_dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float *key_cache;   // (layer, seq_len, dim)
    float *value_cache; // (layer, seq_len, dim)
    // Qwen3.5 full-attention output gate and linear-attention recurrent state
    float *q_gate;
    float *linear_qkv;
    float *linear_z;
    float *linear_b;
    float *linear_a;
    float *linear_conv_state;
    float *linear_recurrent_state;
    float *linear_kept; // both states after each token but the last, see forward_cpu()
    float *rope_cos;
    float *rope_sin;
    float attention_scale;
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    float *data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

static void free_run_state(RunState *s);
static void free_transformer(Transformer *t);

#ifndef RUNQ_LIBRARY
typedef struct {
    double start_time;
    double first_token_time;
    double prefill_end_time;
    int prompt_tokens;
    int generated_tokens;
} InferenceStats;

double seconds_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec / 1000000000.0;
}

void print_inference_stats(InferenceStats *stats) {
    double end = seconds_now();
    double elapsed = end - stats->start_time;
    double prefill = stats->prefill_end_time - stats->start_time;
    double ttft = stats->first_token_time > 0.0
        ? stats->first_token_time - stats->start_time : 0.0;
    double decode_elapsed = stats->first_token_time > 0.0
        ? end - stats->first_token_time : 0.0;
    double prompt_tps = prefill > 0.0 ? stats->prompt_tokens / prefill : 0.0;
    double decode_tps = decode_elapsed > 0.0
        ? stats->generated_tokens / decode_elapsed : 0.0;
    double total_tps = elapsed > 0.0
        ? (stats->prompt_tokens + stats->generated_tokens) / elapsed : 0.0;

    fprintf(stderr,
        "\n[inference] prompt=%d generated=%d elapsed=%.3fs prefill=%.3fs "
        "prompt_tok/s=%.2f ttft=%.3fs decode_tok/s=%.2f total_tok/s=%.2f\n",
        stats->prompt_tokens, stats->generated_tokens, elapsed, prefill,
        prompt_tps, ttft, decode_tps, total_tps);
}
#endif

static int max_int(int a, int b) {
    return a > b ? a : b;
}

static void recurrent_sizes(const Config *p, size_t *conv_values, size_t *recurrent_values) {
    size_t value_dim = (size_t)p->linear_n_value_heads * (size_t)p->linear_value_head_dim;
    size_t conv_dim = 2 * (size_t)p->linear_n_key_heads * (size_t)p->linear_key_head_dim + value_dim;
    int hybrid = p->version == 2;
    *conv_values = hybrid ? (size_t)p->n_linear_layers * conv_dim
        * (size_t)(p->linear_conv_kernel_dim - 1) : 0;
    *recurrent_values = hybrid ? (size_t)p->n_linear_layers * value_dim
        * (size_t)p->linear_key_head_dim : 0;
}

// Zeroed memory for the large buffers of a session. On Linux it is mapped directly, so that
// pages are only used once they are touched, and go back to the system when the buffer is
// freed. The malloc of glibc does neither after it has seen a large block being freed.
#define BUFFER_HEADER 64

static void *alloc_buffer(uint64_t count, size_t size) {
    if (count > (SIZE_MAX - BUFFER_HEADER) / size)
        return NULL;
    size_t mapped = 0, total = (size_t)count * size + BUFFER_HEADER;
    char *block = NULL;
    #if defined(__linux__)
    if (total >= (size_t)1 << 20) {
        block = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (block == MAP_FAILED)
            return NULL;
        mapped = total;
    }
    #endif
    if (!mapped)
        block = calloc(1, total);
    if (!block)
        return NULL;
    memcpy(block, &mapped, sizeof(mapped));
    return block + BUFFER_HEADER;
}

static void free_buffer(void *buffer) {
    if (!buffer)
        return;
    char *block = (char *)buffer - BUFFER_HEADER;
    size_t mapped;
    memcpy(&mapped, block, sizeof(mapped));
    #if defined(__linux__)
    if (mapped) {
        munmap(block, mapped);
        return;
    }
    #endif
    free(block);
}

// tokens that forward_cpu() can process together
#define MAX_BATCH 8
// predicted tokens that can be evaluated together with the last one
#define MAX_DRAFT 3

// Allocates the per-session buffers, or only adds up their size when `s` is NULL.
static uint64_t layout_run_state(RunState *s, const Config *p) {
    uint64_t total = 0;
    // the caches and recurrent state must start at zero
    #define STATE_BUFFER(field, count) do { \
        uint64_t n_ = (uint64_t)(count); \
        total += n_ * sizeof(*((RunState *)0)->field); \
        if (s) s->field = alloc_buffer(n_, sizeof(*s->field)); \
    } while (0)
    int all_heads_dim = p->n_heads * p->head_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int linear_heads = p->linear_n_value_heads;
    int linear_value_dim = linear_heads * p->linear_value_head_dim;
    int linear_conv_dim = 2 * p->linear_n_key_heads * p->linear_key_head_dim + linear_value_dim;
    int x_dim = max_int(p->dim, all_heads_dim);
    int h_dim = p->version == 2 ? max_int(p->hidden_dim, linear_value_dim) : p->hidden_dim;

    STATE_BUFFER(x, (uint64_t)MAX_BATCH * (p->dim));
    STATE_BUFFER(xb, (uint64_t)MAX_BATCH * (x_dim));
    STATE_BUFFER(hb, (uint64_t)MAX_BATCH * (p->hidden_dim));
    STATE_BUFFER(hb2, (uint64_t)MAX_BATCH * (p->hidden_dim));
    STATE_BUFFER(xq.q, (uint64_t)MAX_BATCH * (x_dim));
    STATE_BUFFER(xq.s, (uint64_t)MAX_BATCH * (x_dim / p->group_size));
    STATE_BUFFER(hq.q, (uint64_t)MAX_BATCH * (h_dim));
    STATE_BUFFER(hq.s, (uint64_t)MAX_BATCH * (h_dim / p->group_size));
    STATE_BUFFER(q, (uint64_t)MAX_BATCH * (p->version == 2 ? all_heads_dim * 2 : all_heads_dim));
    STATE_BUFFER(k_full, (uint64_t)MAX_BATCH * (kv_dim));
    STATE_BUFFER(att, (uint64_t)p->n_heads * p->seq_len);
    STATE_BUFFER(logits, (uint64_t)(MAX_DRAFT + 1) * p->vocab_size);
    int cache_layers = p->version == 2 ? p->n_full_layers : p->n_layers;
    STATE_BUFFER(key_cache, cache_layers * (uint64_t)p->seq_len * kv_dim);
    STATE_BUFFER(value_cache, cache_layers * (uint64_t)p->seq_len * kv_dim);
    int rotary_half = (p->version == 2 ? p->rope_dim : p->head_dim) / 2;
    STATE_BUFFER(rope_cos, (uint64_t)p->seq_len * rotary_half);
    STATE_BUFFER(rope_sin, (uint64_t)p->seq_len * rotary_half);
    if (p->version == 2) {
        STATE_BUFFER(q_gate, (uint64_t)MAX_BATCH * (all_heads_dim));
        STATE_BUFFER(linear_qkv, (uint64_t)MAX_BATCH * (linear_conv_dim));
        STATE_BUFFER(linear_z, (uint64_t)MAX_BATCH * (linear_value_dim));
        STATE_BUFFER(linear_b, (uint64_t)MAX_BATCH * (linear_heads));
        STATE_BUFFER(linear_a, (uint64_t)MAX_BATCH * (linear_heads));
        STATE_BUFFER(linear_conv_state,
            p->n_linear_layers * (uint64_t)linear_conv_dim * (p->linear_conv_kernel_dim - 1));
        STATE_BUFFER(linear_recurrent_state,
            p->n_linear_layers * (uint64_t)linear_heads * p->linear_key_head_dim * p->linear_value_head_dim);
        size_t conv, recurrent;
        recurrent_sizes(p, &conv, &recurrent);
        STATE_BUFFER(linear_kept, (uint64_t)MAX_DRAFT * (conv + recurrent));
    }
    #undef STATE_BUFFER
    return total;
}

static int malloc_run_state(RunState* s, Config *p) {
    memset(s, 0, sizeof(*s));
    layout_run_state(s, p);
    int rotary_dim = p->version == 2 ? p->rope_dim : p->head_dim;
    int rotary_half = rotary_dim / 2;
    s->attention_scale = 1.0f / sqrtf((float)p->head_dim);

    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->hb || !s->hb2 || !s->q || !s->k_full || !s->att ||
        !s->logits || !s->key_cache || !s->value_cache ||
        !s->xq.q || !s->xq.s || !s->hq.q || !s->hq.s ||
        !s->rope_cos || !s->rope_sin ||
        (p->version == 2 && (!s->q_gate || !s->linear_qkv || !s->linear_z ||
        !s->linear_b || !s->linear_a || !s->linear_conv_state || !s->linear_recurrent_state || !s->linear_kept))) {
        free_run_state(s);
        memset(s, 0, sizeof(*s));
        return 0;
    }

    float rope_theta = p->version == 2 ? (float)p->rope_theta : 1000000.0f;
    for (int pos = 0; pos < p->seq_len; pos++) {
        float *cos_values = s->rope_cos + (uint64_t)pos * rotary_half;
        float *sin_values = s->rope_sin + (uint64_t)pos * rotary_half;
        for (int j = 0; j < rotary_half; j++) {
            float freq = powf(rope_theta, -(float)j * 2.0f / rotary_dim);
            cos_values[j] = cosf(pos * freq);
            sin_values[j] = sinf(pos * freq);
        }
    }
    return 1;
}

static void free_run_state(RunState* s) {
    free_buffer(s->x);
    free_buffer(s->xb);
    free_buffer(s->hb);
    free_buffer(s->hb2);
    free_buffer(s->xq.q);
    free_buffer(s->xq.s);
    free_buffer(s->hq.q);
    free_buffer(s->hq.s);
    free_buffer(s->q);
    free_buffer(s->k_full);
    free_buffer(s->att);
    free_buffer(s->logits);
    free_buffer(s->key_cache);
    free_buffer(s->value_cache);
    free_buffer(s->q_gate);
    free_buffer(s->linear_qkv);
    free_buffer(s->linear_z);
    free_buffer(s->linear_b);
    free_buffer(s->linear_a);
    free_buffer(s->linear_conv_state);
    free_buffer(s->linear_recurrent_state);
    free_buffer(s->linear_kept);
    free_buffer(s->rope_cos);
    free_buffer(s->rope_sin);
}

const char *rq_status_message(rq_status status) {
    switch (status) {
    case RQ_OK: return "success";
    case RQ_INVALID_ARGUMENT: return "invalid argument";
    case RQ_IO_ERROR: return "I/O error";
    case RQ_FORMAT_ERROR: return "invalid or unsupported checkpoint";
    case RQ_OUT_OF_MEMORY: return "out of memory";
    case RQ_OVERFLOW: return "size overflow";
    case RQ_BUSY: return "resource is busy";
    case RQ_INVALID_STATE: return "invalid session state";
    case RQ_CANCELLED: return "cancelled";
    case RQ_DONE: return "generation complete";
    case RQ_CONTEXT_OVERFLOW: return "prompt and reply budget exceed the context window";
    }
    return "unknown error";
}

// ----------------------------------------------------------------------------
// Quantization functions

#ifndef RUNQ_LIBRARY
static void dequantize(QuantizedTensor *qx, float *x, int n, int group_size) {
    for (int i = 0; i < n; i++)
        x[i] = qx->q[i] * qx->s[i / group_size];
}
#endif

static void quantize(QuantizedTensor *qx, float *x, int n, int group_size) {
    int group;
    #pragma omp parallel for if(n >= 1024) schedule(static)
    for (group = 0; group < n / group_size; group++) {
        // find the max absolute value in the current group
        float wmax = 0;
        for (int i = 0; i < group_size; i++) {
            float val = fabs(x[group * group_size + i]);
            if (val > wmax)
                wmax = val;
        }

        // calculate and write the scaling factor
        float scale = wmax == 0.0f ? 1.0f : wmax / 127.0f;
        qx->s[group] = scale;

        // calculate and write the quantized values
        for (int i = 0; i < group_size; i++) {
            float quant_value = x[group * group_size + i] / scale; // scale
            int8_t quantized = (int8_t) round(quant_value); // round and clamp
            qx->q[group * group_size + i] = quantized;
        }
    }
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
static QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each, int group_size) {
    if (n <= 0 || size_each <= 0 || group_size <= 0 ||
        size_each % group_size != 0 ||
        (size_t)n > SIZE_MAX / sizeof(QuantizedTensor))
        return NULL;
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
    if (!res)
        return NULL;

    for (int i = 0; i < n; i++) {
        // map quantized int8 values
        res[i].q = (int8_t*)*ptr;
        *ptr = (int8_t*)*ptr + size_each;
        // map scale factors
        res[i].s = (float*)*ptr;
        *ptr = (float*)*ptr + size_each / group_size;
    }
    return res;
}

static int memory_map_weights(TransformerWeights *w, Config *p, void *ptr) {
    // first are the parameters that are kept in fp32 (the rmsnorm (1D) weights)
    float *fptr = (float*) ptr; // cast our pointer to float*

    w->rms_att_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_ffn_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr;
    fptr += p->dim;
    w->q_norm_weights = fptr;
    fptr += (p->version == 1 ? p->n_layers : p->n_full_layers) * p->head_dim;
    w->k_norm_weights = fptr;
    fptr += (p->version == 1 ? p->n_layers : p->n_full_layers) * p->head_dim;

    if (p->version == 2) {
        w->linear_A_log = fptr;
        fptr += p->n_linear_layers * p->linear_n_value_heads;
        w->linear_dt_bias = fptr;
        fptr += p->n_linear_layers * p->linear_n_value_heads;
        w->linear_norm_weights = fptr;
        fptr += p->n_linear_layers * p->linear_value_head_dim;
    }

    // now read all the quantized weights
    ptr = (void *)fptr; // now cast the pointer back to void*
    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim, p->group_size);
    if (!w->q_tokens)
        return 0;
    w->token_embedding_table = NULL;

    if (p->version == 1) {
        w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * p->head_dim), p->group_size);
        w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * p->head_dim), p->group_size);
        w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * p->head_dim), p->group_size);
        w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * p->head_dim) * p->dim, p->group_size);
    } else {
        int linear_conv_dim = 2 * p->linear_n_key_heads * p->linear_key_head_dim
            + p->linear_n_value_heads * p->linear_value_head_dim;
        w->wq = init_quantized_tensors(&ptr, p->n_full_layers, p->dim * (p->n_heads * p->head_dim * 2), p->group_size);
        w->wk = init_quantized_tensors(&ptr, p->n_full_layers, p->dim * (p->n_kv_heads * p->head_dim), p->group_size);
        w->wv = init_quantized_tensors(&ptr, p->n_full_layers, p->dim * (p->n_kv_heads * p->head_dim), p->group_size);
        w->wo = init_quantized_tensors(&ptr, p->n_full_layers, (p->n_heads * p->head_dim) * p->dim, p->group_size);
        w->linear_qkv = init_quantized_tensors(&ptr, p->n_linear_layers, p->dim * linear_conv_dim, p->group_size);
        w->linear_z = init_quantized_tensors(
            &ptr, p->n_linear_layers, p->dim * (p->linear_n_value_heads * p->linear_value_head_dim), p->group_size);
        w->linear_b = init_quantized_tensors(
            &ptr, p->n_linear_layers, p->dim * p->linear_n_value_heads, p->group_size);
        w->linear_a = init_quantized_tensors(&ptr, p->n_linear_layers, p->dim * p->linear_n_value_heads, p->group_size);
        w->linear_conv = init_quantized_tensors(
            &ptr, p->n_linear_layers, linear_conv_dim * p->linear_conv_kernel_dim, p->group_size);
        w->linear_out = init_quantized_tensors(
            &ptr, p->n_linear_layers,
            (p->linear_n_value_heads * p->linear_value_head_dim) * p->dim, p->group_size);
    }

    if (!w->wq || !w->wk || !w->wv || !w->wo ||
        (p->version == 2 && (!w->linear_qkv || !w->linear_z || !w->linear_b ||
        !w->linear_a || !w->linear_conv || !w->linear_out)))
        return 0;
    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim, p->group_size);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim, p->group_size);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim, p->group_size);
    if (!w->w1 || !w->w2 || !w->w3)
        return 0;

    w->wcls = p->shared_classifier ? w->q_tokens :
        init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size, p->group_size);
    return w->wq && w->wk && w->wv && w->wo && w->w1 && w->w2 && w->w3 &&
        (p->version != 2 || (w->linear_qkv && w->linear_z && w->linear_b &&
        w->linear_a && w->linear_conv && w->linear_out)) && w->wcls;
}

static int checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a)
        return 0;
    *out = a * b;
    return 1;
}

static int checked_add_u64(uint64_t *value, uint64_t addend) {
    if (addend > UINT64_MAX - *value)
        return 0;
    *value += addend;
    return 1;
}

static int add_f32_values(uint64_t *count, uint64_t n, uint64_t each) {
    uint64_t values;
    return checked_mul_u64(n, each, &values) && checked_add_u64(count, values);
}

static int add_q8_tensors(uint64_t *bytes, const Config *p, uint64_t count, uint64_t each) {
    uint64_t values, scales, scale_bytes;
    if (each == 0 || each > INT_MAX || each % (uint64_t)p->group_size != 0 ||
        !checked_mul_u64(count, each, &values) ||
        !checked_mul_u64(count, each / (uint64_t)p->group_size, &scales) ||
        !checked_mul_u64(scales, sizeof(float), &scale_bytes) ||
        !checked_add_u64(bytes, values) ||
        !checked_add_u64(bytes, scale_bytes))
        return 0;
    return 1;
}

static int tensor_product(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t product;
    if (!checked_mul_u64(a, b, &product) ||
        !checked_mul_u64(product, c, out) || *out > INT_MAX)
        return 0;
    return 1;
}

static int checkpoint_payload_size(const Config *p, uint64_t *payload_size) {
    uint64_t floats = 0, bytes = 0, heads, kv_heads, attention_scores;
    uint64_t layer_dim, attention_norm, embed, q_weights, kv_weights, output_weights;
    uint64_t ffn_up, ffn_down, classifier, linear_conv = 0, linear_values = 0;
    uint64_t linear_qkv = 0, linear_z = 0, linear_heads = 0;
    uint64_t linear_conv_weights = 0, linear_out = 0;
    if (p->version != 1 && p->version != 2)
        return 0;
    if (p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 ||
        p->n_heads <= 0 || p->n_kv_heads <= 0 || p->vocab_size <= 0 ||
        p->seq_len <= 0 || p->head_dim <= 0 || p->group_size <= 0 ||
        p->dim % p->group_size != 0 || (p->shared_classifier != 0 && p->shared_classifier != 1) ||
        p->n_heads % p->n_kv_heads != 0 ||
        p->zero_centered_norm < 0 || p->zero_centered_norm > 1 ||
        !checked_mul_u64((uint64_t)p->n_heads, (uint64_t)p->head_dim, &heads) ||
        !checked_mul_u64((uint64_t)p->n_kv_heads, (uint64_t)p->head_dim, &kv_heads) ||
        !checked_mul_u64((uint64_t)p->n_heads, (uint64_t)p->seq_len, &attention_scores) ||
        heads > INT_MAX || kv_heads > INT_MAX || attention_scores > INT_MAX ||
        !tensor_product((uint64_t)p->n_layers, (uint64_t)p->dim, 1, &layer_dim) ||
        !tensor_product((uint64_t)p->n_layers, (uint64_t)p->head_dim, 1, &attention_norm) ||
        !tensor_product((uint64_t)p->vocab_size, (uint64_t)p->dim, 1, &embed) ||
        !tensor_product((uint64_t)p->dim, heads, 1, &q_weights) ||
        !tensor_product((uint64_t)p->dim, kv_heads, 1, &kv_weights) ||
        !tensor_product(heads, (uint64_t)p->dim, 1, &output_weights) ||
        !tensor_product((uint64_t)p->dim, (uint64_t)p->hidden_dim, 1, &ffn_up) ||
        !tensor_product((uint64_t)p->hidden_dim, (uint64_t)p->dim, 1, &ffn_down) ||
        !tensor_product((uint64_t)p->dim, (uint64_t)p->vocab_size, 1, &classifier))
        return 0;
    // head_dim is independent of dim, but every quantized activation must fill whole groups
    if (heads % (uint64_t)p->group_size != 0 || p->hidden_dim % p->group_size != 0)
        return 0;
    if (p->version == 2 &&
        (p->n_full_layers <= 0 || p->n_linear_layers <= 0 ||
         (uint64_t)p->n_full_layers + (uint64_t)p->n_linear_layers != (uint64_t)p->n_layers ||
         p->n_layers > 32 || p->linear_n_key_heads <= 0 ||
         p->linear_n_value_heads <= 0 ||
         p->linear_n_value_heads % p->linear_n_key_heads != 0 ||
         p->linear_key_head_dim <= 0 || p->linear_value_head_dim <= 0 ||
         p->linear_conv_kernel_dim < 2 ||
         p->rope_theta <= 0 ||
         p->rope_dim <= 0 || p->rope_dim > p->head_dim || p->rope_dim % 2 != 0))
        return 0;
    if (p->version == 2) {
        // forward() indexes per-type layer arrays from this mask
        int full_layers = 0;
        for (int layer = 0; layer < 32; layer++) {
            if (!(p->full_attention_mask & (1u << layer)))
                continue;
            if (layer >= p->n_layers)
                return 0;
            full_layers++;
        }
        if (full_layers != p->n_full_layers)
            return 0;
    }

    uint64_t attention_layers = p->version == 1 ? (uint64_t)p->n_layers : (uint64_t)p->n_full_layers;
    if (!add_f32_values(&floats, 2, layer_dim) ||
        !checked_add_u64(&floats, (uint64_t)p->dim) ||
        !checked_mul_u64(attention_layers, (uint64_t)p->head_dim, &attention_norm) ||
        attention_norm > INT_MAX ||
        !add_f32_values(&floats, 2, attention_norm))
        return 0;
    if (p->version == 2) {
        if (!checked_mul_u64(2, (uint64_t)p->n_linear_layers, &linear_values) ||
            !checked_mul_u64(linear_values, (uint64_t)p->linear_n_value_heads, &linear_values) ||
            linear_values > INT_MAX ||
            !checked_add_u64(&floats, linear_values) ||
            !add_f32_values(&floats, (uint64_t)p->n_linear_layers,
                            (uint64_t)p->linear_value_head_dim))
            return 0;
    }
    if (!checked_mul_u64(floats, sizeof(float), &bytes))
        return 0;

    int ok = add_q8_tensors(&bytes, p, 1, embed);
    if (p->version == 1) {
        ok = ok &&
            add_q8_tensors(&bytes, p, p->n_layers, q_weights) &&
            add_q8_tensors(&bytes, p, p->n_layers, kv_weights) &&
            add_q8_tensors(&bytes, p, p->n_layers, kv_weights) &&
            add_q8_tensors(&bytes, p, p->n_layers, output_weights);
    } else {
        uint64_t qwen35_q_weights, key_part;
        if (!checked_mul_u64(q_weights, 2, &qwen35_q_weights) ||
            qwen35_q_weights > INT_MAX ||
            !tensor_product(2, (uint64_t)p->linear_n_key_heads,
                            (uint64_t)p->linear_key_head_dim, &key_part) ||
            !tensor_product((uint64_t)p->linear_n_value_heads,
                            (uint64_t)p->linear_value_head_dim, 1, &linear_values) ||
            linear_values % (uint64_t)p->group_size != 0 ||
            !checked_add_u64(&key_part, linear_values) || key_part > INT_MAX ||
            !tensor_product((uint64_t)p->dim, key_part, 1, &linear_qkv) ||
            !tensor_product((uint64_t)p->dim, linear_values, 1, &linear_z) ||
            !tensor_product((uint64_t)p->dim,
                            (uint64_t)p->linear_n_value_heads, 1, &linear_heads) ||
            !tensor_product(key_part, (uint64_t)p->linear_conv_kernel_dim,
                            1, &linear_conv_weights) ||
            !tensor_product(linear_values, (uint64_t)p->dim, 1, &linear_out))
            return 0;
        linear_conv = key_part;
        ok = ok &&
            add_q8_tensors(&bytes, p, p->n_full_layers, qwen35_q_weights) &&
            add_q8_tensors(&bytes, p, p->n_full_layers, kv_weights) &&
            add_q8_tensors(&bytes, p, p->n_full_layers, kv_weights) &&
            add_q8_tensors(&bytes, p, p->n_full_layers, output_weights) &&
            add_q8_tensors(&bytes, p, p->n_linear_layers, linear_qkv) &&
            add_q8_tensors(&bytes, p, p->n_linear_layers, linear_z) &&
            add_q8_tensors(&bytes, p, p->n_linear_layers, linear_heads) &&
            add_q8_tensors(&bytes, p, p->n_linear_layers, linear_heads) &&
            add_q8_tensors(&bytes, p, p->n_linear_layers, linear_conv_weights) &&
            add_q8_tensors(&bytes, p, p->n_linear_layers, linear_out);
    }
    ok = ok &&
        add_q8_tensors(&bytes, p, p->n_layers, ffn_up) &&
        add_q8_tensors(&bytes, p, p->n_layers, ffn_down) &&
        add_q8_tensors(&bytes, p, p->n_layers, ffn_up);
    if (!p->shared_classifier)
        ok = ok && add_q8_tensors(&bytes, p, 1, classifier);
    if (p->version == 2) {
        uint64_t state_values, intermediate, linear_norm;
        if (!checked_mul_u64((uint64_t)p->n_linear_layers, linear_conv, &state_values) ||
            !checked_mul_u64(state_values, (uint64_t)(p->linear_conv_kernel_dim - 1),
                             &state_values) ||
            !checked_mul_u64((uint64_t)p->n_linear_layers,
                             (uint64_t)p->linear_n_value_heads, &intermediate) ||
            !checked_mul_u64(intermediate, (uint64_t)p->linear_key_head_dim, &intermediate) ||
            !checked_mul_u64(intermediate, (uint64_t)p->linear_value_head_dim, &intermediate) ||
            !checked_mul_u64((uint64_t)p->n_linear_layers,
                             (uint64_t)p->linear_value_head_dim, &linear_norm) ||
            state_values > SIZE_MAX / sizeof(float) ||
            intermediate > SIZE_MAX / sizeof(float) ||
            linear_norm > INT_MAX)
            return 0;
    }
    uint64_t cache_values, rotary_values;
    uint64_t cache_layers = p->version == 2 ? (uint64_t)p->n_full_layers : (uint64_t)p->n_layers;
    if (!checked_mul_u64(cache_layers, (uint64_t)p->seq_len, &cache_values) ||
        !checked_mul_u64(cache_values, kv_heads, &cache_values) ||
        cache_values > SIZE_MAX / sizeof(float) ||
        !checked_mul_u64((uint64_t)p->seq_len,
                         (uint64_t)(p->version == 2 ? p->rope_dim : p->head_dim) / 2,
                         &rotary_values) ||
        rotary_values > SIZE_MAX / sizeof(float))
        return 0;
    if (!ok || bytes > SIZE_MAX - 256)
        return 0;
    *payload_size = bytes;
    return 1;
}

static rq_status read_checkpoint(
    const char *checkpoint, Config *config, TransformerWeights *weights,
    float **data, ssize_t *file_size, int ctx_length
) {
    if (!checkpoint || !config || !weights || !data || !file_size || ctx_length < 0)
        return RQ_INVALID_ARGUMENT;
    *data = MAP_FAILED;
    *file_size = 0;
    FILE *file = fopen(checkpoint, "rb");
    if (!file)
        return RQ_IO_ERROR;

    int seek_failed;
#if defined _WIN32
    seek_failed = _fseeki64(file, 0, SEEK_END) != 0;
    *file_size = seek_failed ? -1 : _ftelli64(file);
#else
    seek_failed = fseek(file, 0, SEEK_END) != 0;
    *file_size = seek_failed ? -1 : ftell(file);
#endif
    if (seek_failed) {
        fclose(file);
        return RQ_IO_ERROR;
    }
    if (*file_size < 0) {
        fclose(file);
        return RQ_IO_ERROR;
    }
    if (*file_size < 256 || (uint64_t)*file_size > SIZE_MAX) {
        fclose(file);
        return RQ_FORMAT_ERROR;
    }

    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (*data == MAP_FAILED) {
        fclose(file);
        return RQ_IO_ERROR;
    }
    fclose(file);

    // checkpoint format is 256-byte header, and then the model weights

    memcpy(config, *data, sizeof(Config));
    uint64_t expected_payload_size;
    if (config->magic_number != 0x616a6331 ||
        !checkpoint_payload_size(config, &expected_payload_size) ||
        (uint64_t)*file_size < 256 + expected_payload_size) {
        munmap(*data, *file_size);
        *data = MAP_FAILED;
        return RQ_FORMAT_ERROR;
    }

    if (ctx_length != 0 && ctx_length <= config->seq_len)
        config->seq_len = ctx_length;

    void *weights_ptr = ((char *)*data) + 256; // skip the header (256 bytes)
    if (!memory_map_weights(weights, config, weights_ptr))
        return RQ_OUT_OF_MEMORY;
    return RQ_OK;
}

#ifndef RUNQ_LIBRARY
void build_transformer(Transformer *t, char *checkpoint_path, int ctx_length) {
    memset(t, 0, sizeof(Transformer));
    t->data = MAP_FAILED;
    rq_status status = read_checkpoint(
        checkpoint_path, &t->config, &t->weights, &t->data, &t->file_size, ctx_length);
    if (status != RQ_OK) {
        fprintf(stderr, "Couldn't load checkpoint %s: %s\n",
                checkpoint_path, rq_status_message(status));
        free_transformer(t);
        exit(EXIT_FAILURE);
    }
    if (!malloc_run_state(&t->state, &t->config)) {
        fprintf(stderr, "Couldn't allocate inference state.\n");
        free_transformer(t);
        exit(EXIT_FAILURE);
    }
}
#endif

static void free_transformer(Transformer *t) {
    // free QuantizedTensors
    free(t->weights.q_tokens);
    free(t->weights.token_embedding_table);
    free(t->weights.wq);
    free(t->weights.wk);
    free(t->weights.wv);
    free(t->weights.wo);
    free(t->weights.w1);
    free(t->weights.w2);
    free(t->weights.w3);
    free(t->weights.linear_qkv);
    free(t->weights.linear_z);
    free(t->weights.linear_b);
    free(t->weights.linear_a);
    free(t->weights.linear_conv);
    free(t->weights.linear_out);
    if(t->weights.wcls != t->weights.q_tokens) free(t->weights.wcls);
    // close the memory mapping
    if (t->data != MAP_FAILED) munmap(t->data, t->file_size);
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

static void rmsnorm(float *o, float *x, float *weight, int size, float eps, int zero_centered) {
    // calculate sum of squares
    float ss = 0;
    for (int j = 0; j < size; j++)
        ss += x[j] * x[j];

    ss = 1.0f / sqrtf((ss / size) + eps);

    // normalize and scale
    for (int j = 0; j < size; j++)
        o[j] = (weight[j] + (zero_centered ? 1.0f : 0.0f)) * (ss * x[j]);
}

static void softmax(float *x, int size) {
    // find max value (for numerical stability)
    float max_val = -INFINITY;
    for (int i = 0; i < size; i++)
        if (x[i] > max_val)
            max_val = x[i];

    // exp and sum
    float sum = 0;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    // normalize
    for (int i = 0; i < size; i++)
        x[i] /= sum;
}

static inline float matmul_row(
    QuantizedTensor *x, QuantizedTensor *w, int n, int row, int group_size
) {
    float val = 0;
    int in = row * n;

    for (int j = 0; j <= n - group_size; j += group_size) {
        int32_t ival = 0;
        int k = 0;
        #if defined(__AVX2__) || defined(_M_AVX2)
        __m256i sum = _mm256_setzero_si256();
        for (; k <= group_size - 16; k += 16) {
            __m128i x8 = _mm_loadu_si128((const __m128i *)(x->q + j + k));
            __m128i w8 = _mm_loadu_si128((const __m128i *)(w->q + in + j + k));
            __m256i x16 = _mm256_cvtepi8_epi16(x8);
            __m256i w16 = _mm256_cvtepi8_epi16(w8);
            sum = _mm256_add_epi32(
                sum, _mm256_madd_epi16(x16, w16));
        }
        __m128i low = _mm256_castsi256_si128(sum);
        __m128i high = _mm256_extracti128_si256(sum, 1);
        __m128i reduced = _mm_add_epi32(low, high);
        reduced = _mm_hadd_epi32(reduced, reduced);
        reduced = _mm_hadd_epi32(reduced, reduced);
        ival = _mm_cvtsi128_si32(reduced);
        #elif defined(__aarch64__) && defined(__ARM_NEON)
        int32x4_t sum = vdupq_n_s32(0);
        for (; k <= group_size - 16; k += 16) {
            int8x16_t x8 = vld1q_s8(x->q + j + k);
            int8x16_t w8 = vld1q_s8(w->q + in + j + k);
            #if defined(__ARM_FEATURE_DOTPROD)
            sum = vdotq_s32(sum, x8, w8);
            #else
            // Widen before summing so pairs containing -128 cannot overflow int16.
            sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(x8), vget_low_s8(w8)));
            sum = vpadalq_s16(sum, vmull_s8(vget_high_s8(x8), vget_high_s8(w8)));
            #endif
        }
        ival = vaddvq_s32(sum);
        #endif
        for (; k < group_size; k++)
            ival += x->q[j + k] * w->q[in + j + k];

        val += ((float) ival) * w->s[(in + j) / group_size] * x->s[j / group_size];
    }
    return val;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define FAST_MATMUL
// Interleaved scales of the inputs, see matmul_four_inputs(). Wider matrices use matmul_row().
#define MAX_GROUPS 512
typedef float InputScales[MAX_BATCH / 4][MAX_GROUPS][4];

static inline float32x4_t dot_four(const int8_t *const a[4], const int8_t *b, int from, int to) {
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    for (int k = from; k < to; k += 16) {
        int8x16_t common = vld1q_s8(b + k);
        s0 = vdotq_s32(s0, vld1q_s8(a[0] + k), common);
        s1 = vdotq_s32(s1, vld1q_s8(a[1] + k), common);
        s2 = vdotq_s32(s2, vld1q_s8(a[2] + k), common);
        s3 = vdotq_s32(s3, vld1q_s8(a[3] + k), common);
    }
    return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3)));
}

// In both functions the scale of the row is applied first and the last multiplication is
// fused with the addition, which is what compilers make of matmul_row().
static inline void matmul_four_inputs(
    const int8_t *const inputs[4], float input_scales[][4],
    const int8_t *row, const float *row_scales, int n, int group_size, float *out
) {
    float32x4_t values = vdupq_n_f32(0.0f);
    for (int group = 0, j = 0; j < n; group++, j += group_size) {
        float32x4_t sums = dot_four(inputs, row, j, j + group_size);
        values = vfmaq_f32(values, vmulq_n_f32(sums, row_scales[group]), vld1q_f32(input_scales[group]));
    }
    vst1q_f32(out, values);
}

static inline void matmul_four_rows(
    const QuantizedTensor *x, const QuantizedTensor *w, int n, int row, int group_size, float *out
) {
    const int8_t *rows[4];
    const float *scales[4];
    for (int i = 0; i < 4; i++) {
        rows[i] = w->q + (size_t)(row + i) * n;
        scales[i] = w->s + (size_t)(row + i) * n / group_size;
    }
    float32x4_t values = vdupq_n_f32(0.0f);
    for (int group = 0, j = 0; j < n; group++, j += group_size) {
        float32x4_t row_scales = {
            scales[0][group], scales[1][group], scales[2][group], scales[3][group]
        };
        float32x4_t sums = dot_four(rows, x->q, j, j + group_size);
        values = vfmaq_n_f32(values, vmulq_f32(sums, row_scales), x->s[group]);
    }
    vst1q_f32(out, values);
}
#endif

static inline float dot_f32(const float *a, const float *b, int n) {
    #if defined(__AVX2__) || defined(_M_AVX2)
    int i = 0;
    __m256 sum = _mm256_setzero_ps();
    for (; i <= n - 8; i += 8) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
        #if defined(__FMA__) || defined(_MSC_VER)
        sum = _mm256_fmadd_ps(av, bv, sum);
        #else
        sum = _mm256_add_ps(_mm256_mul_ps(av, bv), sum);
        #endif
    }
    __m128 low = _mm256_castps256_ps128(sum);
    __m128 high = _mm256_extractf128_ps(sum, 1);
    __m128 total = _mm_add_ps(low, high);
    total = _mm_hadd_ps(total, total);
    total = _mm_hadd_ps(total, total);
    float value = _mm_cvtss_f32(total);
    for (; i < n; i++)
        value += a[i] * b[i];
    return value;
    #elif defined(__aarch64__) && defined(__ARM_NEON)
    int i = 0;
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (; i <= n - 4; i += 4)
        sum = vfmaq_f32(sum, vld1q_f32(a + i), vld1q_f32(b + i));
    float value = vaddvq_f32(sum);
    for (; i < n; i++)
        value += a[i] * b[i];
    return value;
    #else
    float value = 0.0f;
    for (int i = 0; i < n; i++)
        value += a[i] * b[i];
    return value;
    #endif
}

static inline void weighted_sum_f32(float *out, const float *v, float weight, int n) {
    int i = 0;
    #if defined(__AVX2__) || defined(_M_AVX2)
    __m256 weights = _mm256_set1_ps(weight);
    for (; i <= n - 8; i += 8) {
        __m256 value = _mm256_loadu_ps(v + i);
        __m256 output = _mm256_loadu_ps(out + i);
        #if defined(__FMA__) || defined(_MSC_VER)
        output = _mm256_fmadd_ps(weights, value, output);
        #else
        output = _mm256_add_ps(_mm256_mul_ps(weights, value), output);
        #endif
        _mm256_storeu_ps(out + i, output);
    }
    #elif defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t weights = vdupq_n_f32(weight);
    for (; i <= n - 4; i += 4)
        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), weights, vld1q_f32(v + i)));
    #endif
    for (; i < n; i++)
        out[i] += weight * v[i];
}

// Multiplies `count` inputs with several matrices of the same width. outputs[m][t] receives
// matrix m times input t. The results do not depend on how many inputs come together.
static void matmul_batch(
    QuantizedTensor *x, int count, int n, int matrices,
    float ***outputs, QuantizedTensor **weights, const int *dimensions, int group_size
) {
    int rows = 0;
    for (int m = 0; m < matrices; m++)
        rows = max_int(rows, dimensions[m]);

    #ifdef FAST_MATMUL
    int groups = n / group_size;
    int fast = group_size % 16 == 0 && n % group_size == 0 && groups <= MAX_GROUPS;
    const int8_t *inputs[MAX_BATCH];
    InputScales scales;
    if (fast) {
        // with fewer inputs the last one is repeated, which costs almost nothing
        for (int t = 0; t < (count + 3) / 4 * 4; t++) {
            const QuantizedTensor *input = &x[t < count ? t : count - 1];
            inputs[t] = input->q;
            for (int group = 0; group < groups; group++)
                scales[t / 4][group][t % 4] = input->s[group];
        }
    }
    #endif

    #pragma omp parallel if(rows >= 256)
    for (int m = 0; m < matrices; m++) {
        QuantizedTensor *w = weights[m];
        int block;
        #pragma omp for schedule(static) nowait
        for (block = 0; block < (dimensions[m] + 3) / 4; block++) {
            int first = 4 * block, end = first + 4 < dimensions[m] ? first + 4 : dimensions[m];
            #ifdef FAST_MATMUL
            if (fast && count == 1 && end - first == 4) {
                matmul_four_rows(x, w, n, first, group_size, outputs[m][0] + first);
                continue;
            }
            #endif
            for (int row = first; row < end; row++) {
                float values[MAX_BATCH];
                #ifdef FAST_MATMUL
                for (int t = 0; fast && t < count; t += 4)
                    matmul_four_inputs(inputs + t, scales[t / 4], w->q + (size_t)row * n,
                                       w->s + (size_t)row * n / group_size, n, group_size, values + t);
                if (!fast)
                #endif
                for (int t = 0; t < count; t++)
                    values[t] = matmul_row(&x[t], w, n, row, group_size);
                for (int t = 0; t < count; t++)
                    outputs[m][t][row] = values[t];
            }
        }
    }
}

static void matmul(
    float **xout, QuantizedTensor *x, int count, QuantizedTensor *w, int n, int d, int group_size
) {
    matmul_batch(x, count, n, 1, &xout, &w, &d, group_size);
}

static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float silu(float x) {
    return x * sigmoidf_fast(x);
}

static inline float softplusf(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static inline void rope(
    float *x, int head_dim, int rotary_dim, int pos,
    const float *rope_cos, const float *rope_sin, int seq_len
) {
    int half = rotary_dim / 2;
    const float *cos_values = rope_cos + (uint64_t)pos * half;
    const float *sin_values = rope_sin + (uint64_t)pos * half;
    for (int j = 0; j < half; j++) {
        float cos_freq = cos_values[j];
        float sin_freq = sin_values[j];
        float left = x[j];
        float right = x[j + half];
        x[j] = left * cos_freq - right * sin_freq;
        x[j + half] = left * sin_freq + right * cos_freq;
    }
    (void)head_dim;
    (void)seq_len;
}

static void l2_normalize(float *x, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; i++)
        sum += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum + 1e-6f);
    for (int i = 0; i < size; i++)
        x[i] *= scale;
}

// Advances one head's (key_dim, value_dim) state by a token and replaces `value` with the
// head's output. The state decays first; what it recalls for `key` comes from the decayed
// state, and only the difference to `value` is written back.
static void gated_delta_step(
    float *state, const float *query, const float *key, float *value,
    float decay, float beta, int key_dim, int value_dim
) {
    for (int d = 0; d < value_dim; d++) {
        float memory = 0.0f;
        for (int i = 0; i < key_dim; i++)
            memory += state[i * value_dim + d] * decay * key[i];
        float delta = (value[d] - memory) * beta;
        float output = 0.0f;
        for (int i = 0; i < key_dim; i++) {
            float *cell = state + i * value_dim + d;
            *cell = *cell * decay + key[i] * delta;
            output += *cell * query[i] / sqrtf((float)key_dim);
        }
        value[d] = output;
    }
}

// Runs `count` consecutive tokens (at most MAX_BATCH) starting at position `pos`, layer by
// layer. Weights are then read from memory once for all of them, which is what limits the
// speed of a single token. Recurrent state and cache are still updated in token order, and
// the results do not depend on how a sequence is divided.
// Computes the logits after each of the last `logits_count` tokens, which is 0, 1 or, at most
// MAX_DRAFT + 1, `count`. In that case linear_kept receives the recurrent state after every
// token but the last, so that evaluating the later ones can be undone.
static float *forward_cpu(
    Transformer *transformer, const int *tokens, int count, int pos, int logits_count
) {
    Config *p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int all_heads_dim = p->n_heads * p->head_dim;
    int full_layer = 0;
    int linear_layer = 0;
    float norm_eps = 1e-6f;
    int group_size = p->group_size;

    // per-token slices of the scratch buffers
    int value_dim = p->linear_n_value_heads * p->linear_value_head_dim;
    int key_dim = p->linear_n_key_heads * p->linear_key_head_dim;
    int conv_dim = 2 * key_dim + value_dim;
    int keep_states = p->version == 2 && logits_count > 1;
    size_t conv_size, recurrent_size;
    recurrent_sizes(p, &conv_size, &recurrent_size);
    size_t state_size = conv_size + recurrent_size;
    int x_dim = max_int(p->dim, all_heads_dim);
    int h_dim = p->version == 2 ? max_int(p->hidden_dim, value_dim) : p->hidden_dim;
    int q_dim = p->version == 2 ? all_heads_dim * 2 : all_heads_dim;
    float *x[MAX_BATCH], *xb[MAX_BATCH], *hb[MAX_BATCH], *hb2[MAX_BATCH];
    float *q[MAX_BATCH], *k_full[MAX_BATCH], *v_out[MAX_BATCH], *q_gate[MAX_BATCH];
    float *qkv[MAX_BATCH], *z[MAX_BATCH], *b[MAX_BATCH], *a[MAX_BATCH];
    QuantizedTensor xq[MAX_BATCH], hq[MAX_BATCH];
    for (int t = 0; t < count; t++) {
        x[t] = s->x + (size_t)t * p->dim;
        xb[t] = s->xb + (size_t)t * x_dim;
        hb[t] = s->hb + (size_t)t * p->hidden_dim;
        hb2[t] = s->hb2 + (size_t)t * p->hidden_dim;
        q[t] = s->q + (size_t)t * q_dim;
        k_full[t] = s->k_full + (size_t)t * kv_dim;
        xq[t] = (QuantizedTensor) {s->xq.q + (size_t)t * x_dim, s->xq.s + (size_t)t * (x_dim / group_size)};
        hq[t] = (QuantizedTensor) {s->hq.q + (size_t)t * h_dim, s->hq.s + (size_t)t * (h_dim / group_size)};
        if (p->version == 2) {
            q_gate[t] = s->q_gate + (size_t)t * all_heads_dim;
            qkv[t] = s->linear_qkv + (size_t)t * conv_dim;
            z[t] = s->linear_z + (size_t)t * value_dim;
            b[t] = s->linear_b + (size_t)t * p->linear_n_value_heads;
            a[t] = s->linear_a + (size_t)t * p->linear_n_value_heads;
        }
    }

    if (p->version == 2 && pos == 0) {
        memset(s->linear_conv_state, 0, p->n_linear_layers * (size_t)conv_dim
            * (p->linear_conv_kernel_dim - 1) * sizeof(float));
        memset(s->linear_recurrent_state, 0,
            p->n_linear_layers * (size_t)value_dim * p->linear_key_head_dim * sizeof(float));
    }

    for (int t = 0; t < count; t++) {
        for (int i = 0; i < p->dim; i++) {
            int embedding_offset = tokens[t] * p->dim + i;
            x[t][i] = w->q_tokens->q[embedding_offset] * w->q_tokens->s[embedding_offset / group_size];
        }
    }

    // forward all the layers
    for (int l = 0; l < p->n_layers; l++) {
        // attention rmsnorm
        for (int t = 0; t < count; t++) {
            rmsnorm(xb[t], x[t], w->rms_att_weight + l * p->dim, p->dim, norm_eps, p->version == 2);
            quantize(&xq[t], xb[t], p->dim, group_size);
        }

        if (p->version == 2 && !(p->full_attention_mask & (1u << l))) {
            int li = linear_layer++;
            float **linear_outputs[] = { qkv, z, b, a };
            QuantizedTensor *linear_weights[] = {
                w->linear_qkv + li, w->linear_z + li, w->linear_b + li, w->linear_a + li
            };
            int linear_dimensions[] = {
                conv_dim, value_dim, p->linear_n_value_heads, p->linear_n_value_heads
            };
            matmul_batch(xq, count, p->dim, 4,
                         linear_outputs, linear_weights, linear_dimensions, group_size);

            int kernel = p->linear_conv_kernel_dim;
            uint64_t conv_base = li * (uint64_t)conv_dim * (kernel - 1);
            QuantizedTensor *conv = w->linear_conv + li;
            int c;
            #pragma omp parallel for schedule(static)
            for (c = 0; c < conv_dim; c++) {
                float *state = s->linear_conv_state + conv_base + (size_t)c * (kernel - 1);
                int weight_offset = c * kernel;
                for (int t = 0; t < count; t++) {
                    float value = 0.0f;
                    for (int d = 0; d < kernel - 1; d++)
                        value += state[d] * conv->q[weight_offset + d]
                            * conv->s[(weight_offset + d) / group_size];
                    value += qkv[t][c] * conv->q[weight_offset + kernel - 1]
                        * conv->s[(weight_offset + kernel - 1) / group_size];
                    memmove(state, state + 1, (kernel - 2) * sizeof(float));
                    state[kernel - 2] = qkv[t][c];
                    qkv[t][c] = silu(value);
                    if (keep_states && t < count - 1)
                        memcpy(s->linear_kept + (size_t)t * state_size + conv_base
                            + (size_t)c * (kernel - 1), state, (kernel - 1) * sizeof(float));
                }
            }

            for (int t = 0; t < count; t++)
                for (int h = 0; h < 2 * p->linear_n_key_heads; h++)
                    l2_normalize(qkv[t] + h * p->linear_key_head_dim, p->linear_key_head_dim);

            uint64_t state_base = li * (uint64_t)value_dim * p->linear_key_head_dim;
            int value_per_key = p->linear_n_value_heads / p->linear_n_key_heads;
            int h;
            #pragma omp parallel for schedule(static)
            for (h = 0; h < p->linear_n_value_heads; h++) {
                float *state = s->linear_recurrent_state + state_base
                    + h * (uint64_t)p->linear_key_head_dim * p->linear_value_head_dim;
                for (int t = 0; t < count; t++) {
                    float *query = qkv[t] + (h / value_per_key) * p->linear_key_head_dim;
                    float *key = query + key_dim;
                    float *value = qkv[t] + 2 * key_dim + h * p->linear_value_head_dim;
                    float decay_input = -expf(w->linear_A_log[li * p->linear_n_value_heads + h])
                        * softplusf(a[t][h] + w->linear_dt_bias[li * p->linear_n_value_heads + h]);
                    float decay = expf(decay_input);
                    float beta = sigmoidf_fast(b[t][h]);
                    gated_delta_step(state, query, key, value, decay, beta,
                                     p->linear_key_head_dim, p->linear_value_head_dim);
                    if (keep_states && t < count - 1)
                        memcpy(s->linear_kept + (size_t)t * state_size + conv_size
                            + (state - s->linear_recurrent_state), state,
                            (size_t)p->linear_key_head_dim * p->linear_value_head_dim * sizeof(float));

                    float mean_square = 0.0f;
                    for (int d = 0; d < p->linear_value_head_dim; d++)
                        mean_square += value[d] * value[d];
                    float norm_scale = 1.0f / sqrtf(mean_square / p->linear_value_head_dim + norm_eps);
                    for (int d = 0; d < p->linear_value_head_dim; d++) {
                        value[d] *= norm_scale * w->linear_norm_weights[
                            li * p->linear_value_head_dim + d];
                        value[d] *= silu(z[t][h * p->linear_value_head_dim + d]);
                    }
                }
            }
            for (int t = 0; t < count; t++)
                quantize(&hq[t], qkv[t] + 2 * key_dim, value_dim, group_size);
            matmul(xb, hq, count, w->linear_out + li, value_dim, p->dim, group_size);
        } else {
            int fl = p->version == 1 ? l : full_layer++;
            float *layer_keys = s->key_cache + fl * (uint64_t)p->seq_len * kv_dim;
            float *layer_values = s->value_cache + fl * (uint64_t)p->seq_len * kv_dim;
            for (int t = 0; t < count; t++)
                v_out[t] = layer_values + (uint64_t)(pos + t) * kv_dim;
            float **attention_outputs[] = { q, k_full, v_out };
            QuantizedTensor *attention_weights[] = {
                w->wq + fl, w->wk + fl, w->wv + fl
            };
            int attention_dimensions[] = { q_dim, kv_dim, kv_dim };
            matmul_batch(xq, count, p->dim, 3,
                         attention_outputs, attention_weights, attention_dimensions, group_size);

            int rotary_dim = p->version == 2 ? p->rope_dim : p->head_dim;
            for (int t = 0; t < count; t++) {
                if (p->version == 2) {
                    for (int h = 0; h < p->n_heads; h++) {
                        memcpy(q_gate[t] + h * p->head_dim,
                               q[t] + h * p->head_dim * 2 + p->head_dim, p->head_dim * sizeof(float));
                        memmove(q[t] + h * p->head_dim,
                                q[t] + h * p->head_dim * 2, p->head_dim * sizeof(float));
                    }
                }
                for (int h = 0; h < p->n_heads; h++) {
                    float *head = q[t] + h * p->head_dim;
                    rmsnorm(head, head, w->q_norm_weights + fl * p->head_dim, p->head_dim,
                            norm_eps, p->zero_centered_norm);
                    rope(head, p->head_dim, rotary_dim, pos + t, s->rope_cos, s->rope_sin, p->seq_len);
                }
                float *k = layer_keys + (uint64_t)(pos + t) * kv_dim;
                for (int h = 0; h < p->n_kv_heads; h++) {
                    float *head = k_full[t] + h * p->head_dim;
                    rmsnorm(head, head, w->k_norm_weights + fl * p->head_dim, p->head_dim,
                            norm_eps, p->zero_centered_norm);
                    rope(head, p->head_dim, rotary_dim, pos + t, s->rope_cos, s->rope_sin, p->seq_len);
                    memcpy(k + h * p->head_dim, head, p->head_dim * sizeof(float));
                }
            }

            int h;
            #pragma omp parallel for schedule(static)
            for (h = 0; h < p->n_heads; h++) {
                float *att = s->att + h * p->seq_len;
                size_t kv_head = (size_t)(h / kv_mul) * p->head_dim;
                for (int t = 0; t < count; t++) {
                    float *query = q[t] + h * p->head_dim;
                    float *out = xb[t] + h * p->head_dim;
                    int length = pos + t + 1;
                    for (int i = 0; i < length; i++)
                        att[i] = dot_f32(query, layer_keys + (size_t)i * kv_dim + kv_head, p->head_dim)
                            * s->attention_scale;
                    softmax(att, length);
                    memset(out, 0, p->head_dim * sizeof(float));
                    for (int i = 0; i < length; i++)
                        weighted_sum_f32(out, layer_values + (size_t)i * kv_dim + kv_head,
                                         att[i], p->head_dim);
                    if (p->version == 2) {
                        for (int i = 0; i < p->head_dim; i++)
                            out[i] *= sigmoidf_fast(q_gate[t][h * p->head_dim + i]);
                    }
                }
            }
            for (int t = 0; t < count; t++)
                quantize(&xq[t], xb[t], all_heads_dim, group_size);
            matmul(xb, xq, count, w->wo + fl, all_heads_dim, p->dim, group_size);
        }

        for (int t = 0; t < count; t++) {
            // residual connection back into x
            for (int i = 0; i < p->dim; i++)
                x[t][i] += xb[t][i];

            // ffn rmsnorm
            rmsnorm(xb[t], x[t], w->rms_ffn_weight + l * p->dim, p->dim,
                    norm_eps, p->zero_centered_norm);
            quantize(&xq[t], xb[t], p->dim, group_size);
        }

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        float **ffn_outputs[] = { hb, hb2 };
        QuantizedTensor *ffn_weights[] = { w->w1 + l, w->w3 + l };
        int ffn_dimensions[] = { p->hidden_dim, p->hidden_dim };
        matmul_batch(xq, count, p->dim, 2, ffn_outputs, ffn_weights, ffn_dimensions, group_size);

        // SwiGLU non-linearity
        // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
        for (int t = 0; t < count; t++) {
            int i;
            #pragma omp parallel for schedule(static)
            for (i = 0; i < p->hidden_dim; i++)
                hb[t][i] = silu(hb[t][i]) * hb2[t][i];
            quantize(&hq[t], hb[t], p->hidden_dim, group_size);
        }

        // final matmul to get the output of the ffn
        matmul(xb, hq, count, w->w2 + l, p->hidden_dim, p->dim, group_size);

        // residual connection
        for (int t = 0; t < count; t++)
            for (int i = 0; i < p->dim; i++)
                x[t][i] += xb[t][i];
    }

    if (logits_count == 0)
        return NULL;

    float *logits[MAX_BATCH];
    for (int i = 0; i < logits_count; i++) {
        float *last = x[count - logits_count + i];
        rmsnorm(last, last, w->rms_final_weight, p->dim, norm_eps, p->zero_centered_norm);
        quantize(&xq[i], last, p->dim, group_size);
        logits[i] = s->logits + (size_t)i * p->vocab_size;
    }
    matmul(logits, xq, logits_count, w->wcls, p->dim, p->vocab_size, group_size);
    return s->logits;
}

// ----------------------------------------------------------------------------
// Vulkan engine: the whole forward pass on the GPU (see vulkan_backend.h)

#ifdef USE_VULKAN
static int use_vulkan = 0;
static int vulkan_verify = 0;           // VKQ_VERIFY=1 cross-checks every decoded token on the CPU
static long verify_steps, verify_top1_match;
static float verify_max_diff, verify_max_logit;

static VkqTensor **vulkan_upload_array(
    QuantizedTensor *t, int count, uint64_t n_each, int group_size, size_t *bytes
) {
    VkqTensor **result = calloc(count > 0 ? count : 1, sizeof(*result));
    if (!result)
        return NULL;
    for (int i = 0; i < count; i++) {
        result[i] = vkq_upload(t[i].q, t[i].s, n_each);
        if (!result[i]) {
            free(result);
            return NULL;
        }
        *bytes += n_each + n_each / group_size * sizeof(float);
    }
    return result;
}

static void vulkan_embed(Transformer *t, int token, float *out) {
    QuantizedTensor *table = t->weights.q_tokens;
    for (int i = 0; i < t->config.dim; i++) {
        uint64_t index = (uint64_t)token * t->config.dim + i;
        out[i] = table->q[index] * table->s[index / t->config.group_size];
    }
}

// Starts the Vulkan device, uploads all weights and builds the GPU engine. Returns 1 on success.
static int vulkan_enable(Transformer *t) {
    Config *p = &t->config;
    TransformerWeights *w = &t->weights;
    RunState *s = &t->state;
    if (p->version != 2 || p->n_layers > 32) {
        fprintf(stderr, "Vulkan: only Qwen3.5 (version 2) checkpoints run on the GPU; using the CPU\n");
        return 0;
    }
    if (vkq_init(p->group_size) != 0) {
        vkq_shutdown();
        return 0;
    }
    int all_heads = p->n_heads * p->head_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int key_total = p->linear_n_key_heads * p->linear_key_head_dim;
    int value_total = p->linear_n_value_heads * p->linear_value_head_dim;
    int conv_dim = 2 * key_total + value_total;
    size_t bytes = 0;
    VkqModelDesc d;
    memset(&d, 0, sizeof(d));
    d.dim = p->dim; d.hidden = p->hidden_dim; d.n_layers = p->n_layers;
    d.n_heads = p->n_heads; d.n_kv_heads = p->n_kv_heads; d.head_dim = p->head_dim;
    d.rope_dim = p->rope_dim; d.seq_len = p->seq_len; d.group_size = p->group_size;
    d.vocab = p->vocab_size; d.n_full = p->n_full_layers; d.n_linear = p->n_linear_layers;
    d.key_heads = p->linear_n_key_heads; d.value_heads = p->linear_n_value_heads;
    d.key_dim = p->linear_key_head_dim; d.value_dim = p->linear_value_head_dim;
    d.conv_k = p->linear_conv_kernel_dim; d.zero_centered = p->zero_centered_norm;
    d.att_scale = s->attention_scale; d.full_mask = p->full_attention_mask;
    d.rms_att = w->rms_att_weight; d.rms_ffn = w->rms_ffn_weight; d.rms_final = w->rms_final_weight;
    d.q_norm = w->q_norm_weights; d.k_norm = w->k_norm_weights;
    d.a_log = w->linear_A_log; d.dt_bias = w->linear_dt_bias; d.lin_norm = w->linear_norm_weights;
    d.rope_cos = s->rope_cos; d.rope_sin = s->rope_sin;

    int ok = 1;
    #define UPLOAD(field, src, count, n_each) \
        do { if (ok && !(d.field = vulkan_upload_array(src, count, n_each, p->group_size, &bytes))) ok = 0; } while (0)
    UPLOAD(wq, w->wq, p->n_full_layers, (uint64_t)p->dim * all_heads * 2);
    UPLOAD(wk, w->wk, p->n_full_layers, (uint64_t)p->dim * kv_dim);
    UPLOAD(wv, w->wv, p->n_full_layers, (uint64_t)p->dim * kv_dim);
    UPLOAD(wo, w->wo, p->n_full_layers, (uint64_t)all_heads * p->dim);
    UPLOAD(lin_qkv, w->linear_qkv, p->n_linear_layers, (uint64_t)p->dim * conv_dim);
    UPLOAD(lin_z, w->linear_z, p->n_linear_layers, (uint64_t)p->dim * value_total);
    UPLOAD(lin_b, w->linear_b, p->n_linear_layers, (uint64_t)p->dim * p->linear_n_value_heads);
    UPLOAD(lin_a, w->linear_a, p->n_linear_layers, (uint64_t)p->dim * p->linear_n_value_heads);
    UPLOAD(lin_conv, w->linear_conv, p->n_linear_layers, (uint64_t)conv_dim * p->linear_conv_kernel_dim);
    UPLOAD(lin_out, w->linear_out, p->n_linear_layers, (uint64_t)value_total * p->dim);
    UPLOAD(w1, w->w1, p->n_layers, (uint64_t)p->dim * p->hidden_dim);
    UPLOAD(w2, w->w2, p->n_layers, (uint64_t)p->hidden_dim * p->dim);
    UPLOAD(w3, w->w3, p->n_layers, (uint64_t)p->dim * p->hidden_dim);
    #undef UPLOAD

    // the classifier may exceed the device's buffer limit, so it is uploaded as row chunks
    if (ok) {
        uint64_t row_bytes = (uint64_t)p->dim +
            (uint64_t)p->dim / p->group_size * sizeof(float);
        uint64_t rows = vkq.max_buffer / row_bytes;
        if (rows < 1 || rows > (uint64_t)p->vocab_size)
            rows = rows < 1 ? 0 : (uint64_t)p->vocab_size;
        if (rows == 0) {
            ok = 0;
        } else {
            d.cls_chunk_rows = (int)rows;
            d.cls_chunks = (int)(((uint64_t)p->vocab_size + rows - 1) / rows);
            d.wcls = calloc(d.cls_chunks, sizeof(*d.wcls));
            for (int c = 0; ok && c < d.cls_chunks; c++) {
                uint64_t row0 = (uint64_t)c * rows;
                uint64_t n_rows = (uint64_t)p->vocab_size - row0;
                if (n_rows > rows) n_rows = rows;
                d.wcls[c] = vkq_upload(w->wcls->q + row0 * p->dim,
                                       w->wcls->s + row0 * p->dim / p->group_size,
                                       n_rows * p->dim);
                if (!d.wcls[c]) ok = 0;
                else bytes += n_rows * row_bytes;
            }
        }
    }
    if (!ok || vkq_engine_setup(&d) != 0) {
        fprintf(stderr, "Vulkan: GPU setup failed; using the CPU\n");
        vkq_shutdown();
        return 0;
    }
    fprintf(stderr, "Vulkan: using %s, %.1f MiB of weights on the device, batches of %d tokens\n",
            vkq.device_name, bytes / (1024.0 * 1024.0), VKQ_TB);
    vulkan_verify = getenv("VKQ_VERIFY") != NULL && atoi(getenv("VKQ_VERIFY")) != 0;
    use_vulkan = 1;
    return 1;
}

static void vulkan_report(void) {
    if (vulkan_verify && verify_steps > 0)
        fprintf(stderr, "[vulkan verify] %ld tokens, greedy top-1 agreement %ld/%ld, "
                "max |logit diff| %.4g (max |logit| %.4g)\n",
                verify_steps, verify_top1_match, verify_steps, verify_max_diff, verify_max_logit);
}

// Processes `count` prompt tokens starting at position pos0 in batches of VKQ_TB without
// computing logits. Returns 1 if the GPU handled them.
static int vulkan_prefill(Transformer *t, const int *tokens, int count, int pos0) {
    if (!use_vulkan)
        return 0;
    int dim = t->config.dim;
    float *embeddings = malloc((size_t)VKQ_TB * dim * sizeof(float));
    if (!embeddings)
        return 0;
    int done = 0;
    while (done < count) {
        int batch = count - done < VKQ_TB ? count - done : VKQ_TB;
        for (int i = 0; i < batch; i++)
            vulkan_embed(t, tokens[done + i], embeddings + (size_t)i * dim);
        if (vkq_forward(embeddings, batch, pos0 + done, 0, NULL) != 0) {
            fprintf(stderr, "Vulkan: batched prefill failed\n");
            exit(EXIT_FAILURE);
        }
        if (vulkan_verify)
            for (int i = 0; i < batch; i++)
                forward_cpu(t, tokens + done + i, 1, pos0 + done + i, 0);
        done += batch;
    }
    free(embeddings);
    return 1;
}
#endif

static float *forward(Transformer *transformer, int token, int pos, int compute_logits) {
    #ifdef USE_VULKAN
    if (use_vulkan) {
        RunState *s = &transformer->state;
        int vocab = transformer->config.vocab_size;
        float *embedding = s->x;
        if (vulkan_verify)
            embedding = malloc((size_t)transformer->config.dim * sizeof(float));
        vulkan_embed(transformer, token, embedding);
        float *gpu_logits = vulkan_verify && compute_logits ? malloc((size_t)vocab * sizeof(float)) : s->logits;
        if (vkq_forward(embedding, 1, pos, compute_logits, gpu_logits) != 0) {
            fprintf(stderr, "Vulkan: forward pass failed\n");
            exit(EXIT_FAILURE);
        }
        if (!vulkan_verify)
            return compute_logits ? s->logits : NULL;
        free(embedding);
        float *cpu_logits = forward_cpu(transformer, &token, 1, pos, compute_logits);
        if (cpu_logits) {
            int gpu_best = 0, cpu_best = 0;
            for (int i = 0; i < vocab; i++) {
                float diff = fabsf(gpu_logits[i] - cpu_logits[i]);
                if (diff > verify_max_diff) verify_max_diff = diff;
                if (fabsf(cpu_logits[i]) > verify_max_logit) verify_max_logit = fabsf(cpu_logits[i]);
                if (gpu_logits[i] > gpu_logits[gpu_best]) gpu_best = i;
                if (cpu_logits[i] > cpu_logits[cpu_best]) cpu_best = i;
            }
            verify_steps++;
            verify_top1_match += gpu_best == cpu_best;
            free(gpu_logits);
        }
        return cpu_logits;
    }
    #endif
    return forward_cpu(transformer, &token, 1, pos, compute_logits);
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char **vocab;
    float *merge_scores;
    int *token_index;
    size_t token_index_capacity;
    int vocab_size;
    unsigned int max_token_length;
    unsigned int bos_token_id;
    unsigned int eos_token_id;
    char prompt_template[1024];
    char system_prompt_template[1024];
    uint64_t heap_bytes;
} Tokenizer;

// marks a missing BOS token; no vocabulary is this large
#define NO_TOKEN UINT32_MAX

static uint32_t token_hash(const char *str) {
    uint32_t hash = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        hash ^= *p;
        hash *= 16777619u;
    }
    return hash;
}

static int token_lookup(Tokenizer *t, const char *str) {
    if (!t->token_index_capacity)
        return -1;
    size_t slot = token_hash(str) & (t->token_index_capacity - 1);
    for (size_t probe = 0; probe < t->token_index_capacity; probe++) {
        int id = t->token_index[slot];
        if (id < 0)
            return -1;
        if (strcmp(str, t->vocab[id]) == 0)
            return id;
        slot = (slot + 1) & (t->token_index_capacity - 1);
    }
    return -1;
}

static void free_tokenizer(Tokenizer *t);

static rq_status load_prompt_template(
    const char *checkpoint_path, char *out_template, int with_system_prompt, int enable_thinking
) {
    const char *suffix;
    if (with_system_prompt)
        suffix = enable_thinking ? ".template.with-system-and-thinking" : ".template.with-system";
    else
        suffix = enable_thinking ? ".template.with-thinking" : ".template";
    size_t path_length = strlen(checkpoint_path);
    size_t suffix_length = strlen(suffix);
    if (path_length > SIZE_MAX - suffix_length - 1)
        return RQ_OVERFLOW;
    char *prompt_path = malloc(path_length + suffix_length + 1);
    if (!prompt_path)
        return RQ_OUT_OF_MEMORY;
    memcpy(prompt_path, checkpoint_path, path_length);
    memcpy(prompt_path + path_length, suffix, suffix_length + 1);
    FILE *file = fopen(prompt_path, "rb");
    free(prompt_path);
    if (!file)
        return RQ_IO_ERROR;
    size_t length = fread(out_template, 1, 1023, file);
    int failed = ferror(file);
    int too_long = !failed && fgetc(file) != EOF;
    failed = failed || ferror(file);
    fclose(file);
    if (failed || too_long || length == 0 || memchr(out_template, '\0', length) != NULL)
        return RQ_FORMAT_ERROR;
    out_template[length] = '\0';
    return RQ_OK;
}

static rq_status build_tokenizer(
    Tokenizer *t, const char *checkpoint_path, int vocab_size, int enable_thinking
) {
    memset(t, 0, sizeof(*t));
    if (vocab_size <= 0 || vocab_size > INT_MAX / 2)
        return RQ_FORMAT_ERROR;
    static const char suffix[] = ".tokenizer";
    size_t path_length = strlen(checkpoint_path);
    if (path_length > SIZE_MAX - sizeof(suffix))
        return RQ_OVERFLOW;
    char *tokenizer_path = malloc(path_length + sizeof(suffix));
    if (!tokenizer_path)
        return RQ_OUT_OF_MEMORY;
    memcpy(tokenizer_path, checkpoint_path, path_length);
    memcpy(tokenizer_path + path_length, suffix, sizeof(suffix));
    FILE *file = fopen(tokenizer_path, "rb");
    free(tokenizer_path);
    if (!file)
        return RQ_IO_ERROR;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return RQ_IO_ERROR;
    }
    long tokenizer_size = ftell(file);
    if (tokenizer_size < 12 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return RQ_FORMAT_ERROR;
    }
    t->vocab_size = vocab_size;
    t->vocab = calloc((size_t)vocab_size, sizeof(char *));
    t->merge_scores = malloc((size_t)vocab_size * sizeof(float));
    if (!t->vocab || !t->merge_scores) {
        fclose(file);
        free_tokenizer(t);
        return RQ_OUT_OF_MEMORY;
    }
    uint32_t max_token_length, bos_token_id, eos_token_id;
    if (fread(&max_token_length, sizeof(max_token_length), 1, file) != 1 ||
        fread(&bos_token_id, sizeof(bos_token_id), 1, file) != 1 ||
        fread(&eos_token_id, sizeof(eos_token_id), 1, file) != 1 ||
        max_token_length == 0 ||
        max_token_length > (uint64_t)tokenizer_size - 12 ||
        eos_token_id >= (uint32_t)vocab_size) {
        fclose(file);
        free_tokenizer(t);
        return RQ_FORMAT_ERROR;
    }
    t->max_token_length = max_token_length;
    t->bos_token_id = bos_token_id;
    t->eos_token_id = eos_token_id;
    int token_count = 0;
    for (; token_count < vocab_size; token_count++) {
        uint32_t token_length;
        size_t score_bytes = fread(t->merge_scores + token_count, 1, sizeof(float), file);
        if (score_bytes == 0 && feof(file))
            break;
        if (score_bytes != sizeof(float) || !isfinite(t->merge_scores[token_count]) ||
            fread(&token_length, sizeof(token_length), 1, file) != 1 ||
            token_length > (uint64_t)tokenizer_size)
            goto tokenizer_format_error;
        char *text = t->vocab[token_count] = malloc((size_t)token_length + 1);
        if (!text)
            goto tokenizer_memory_error;
        if (fread(text, 1, token_length, file) != token_length)
            goto tokenizer_format_error;
        text[token_length] = '\0';
        // the header counts characters, which can be fewer than UTF-8 bytes
        if (token_length > t->max_token_length)
            t->max_token_length = token_length;
    }
    if ((bos_token_id != NO_TOKEN && bos_token_id >= (uint32_t)token_count) ||
        eos_token_id >= (uint32_t)token_count)
        goto tokenizer_format_error;
    // Older exports wrote 0 for models without a BOS token, which is "!" in Qwen3.5 and
    // ended replies at that character. Control tokens are never a single byte.
    if (bos_token_id != NO_TOKEN && strlen(t->vocab[bos_token_id]) <= 1)
        t->bos_token_id = NO_TOKEN;
    // model vocabularies are padded past the last tokenizer entry
    for (int i = token_count; i < vocab_size; i++) {
        t->merge_scores[i] = 0.0f;
        t->vocab[i] = calloc(1, 1);
        if (!t->vocab[i])
            goto tokenizer_memory_error;
    }
    if (fgetc(file) != EOF || ferror(file))
        goto tokenizer_format_error;
    fclose(file);

    t->token_index_capacity = 1;
    while (t->token_index_capacity < (size_t)vocab_size * 2) {
        if (t->token_index_capacity > SIZE_MAX / 2)
            goto tokenizer_overflow_error;
        t->token_index_capacity *= 2;
    }
    if (t->token_index_capacity > SIZE_MAX / sizeof(int))
        goto tokenizer_overflow_error;
    t->token_index = malloc(t->token_index_capacity * sizeof(int));
    if (!t->token_index)
        goto tokenizer_memory_error_closed;
    for (size_t i = 0; i < t->token_index_capacity; i++)
        t->token_index[i] = -1;
    for (int id = 0; id < vocab_size; id++) {
        size_t slot = token_hash(t->vocab[id]) & (t->token_index_capacity - 1);
        while (t->token_index[slot] >= 0)
            slot = (slot + 1) & (t->token_index_capacity - 1);
        t->token_index[slot] = id;
    }

    // small allocations carry a header and are rounded up; 32 bytes covers common allocators
    t->heap_bytes = (uint64_t)vocab_size * (sizeof(char *) + sizeof(float))
        + (uint64_t)t->token_index_capacity * sizeof(int);
    for (int id = 0; id < vocab_size; id++)
        t->heap_bytes += (strlen(t->vocab[id]) + 1 + 8 + 31) / 32 * 32;

    rq_status status = load_prompt_template(
        checkpoint_path, t->prompt_template, 0, enable_thinking);
    if (status == RQ_OK)
        status = load_prompt_template(
            checkpoint_path, t->system_prompt_template, 1, enable_thinking);
    if (status != RQ_OK) {
        free_tokenizer(t);
        return status;
    }
    return RQ_OK;

tokenizer_format_error:
    fclose(file);
    free_tokenizer(t);
    return RQ_FORMAT_ERROR;
tokenizer_memory_error:
    fclose(file);
    free_tokenizer(t);
    return RQ_OUT_OF_MEMORY;
tokenizer_overflow_error:
    free_tokenizer(t);
    return RQ_OVERFLOW;
tokenizer_memory_error_closed:
    free_tokenizer(t);
    return RQ_OUT_OF_MEMORY;
}

static void free_tokenizer(Tokenizer *t) {
    if (!t)
        return;
    if (t->vocab)
        for (int i = 0; i < t->vocab_size; i++)
            free(t->vocab[i]);
    free(t->vocab);
    free(t->merge_scores);
    free(t->token_index);
    memset(t, 0, sizeof(*t));
}

#ifndef RUNQ_LIBRARY
static char *decode(Tokenizer *t, int token) {
    return t->vocab[token];
}
#endif

// export.py gives this score to every token that is not the product of a BPE merge
#define UNMERGED_SCORE (-1e6f)

// Appends one token per byte. With `special`, a "<...>" sequence that is in the vocabulary
// becomes that token; without it, control tokens such as <|im_end|> stay ordinary text.
static int append_text(
    Tokenizer *t, const char *text, size_t length, int special,
    int *tokens, int token_capacity, int *n_tokens
) {
    for (size_t i = 0; i < length; i++) {
        int id = -1;
        if (special && text[i] == '<') {
            char special_token[64 + 1];
            for (size_t k = 0; k < 64 && i + k < length; k++) {
                special_token[k] = text[i + k];
                if (text[i + k] == '>') {
                    special_token[k + 1] = 0;
                    id = token_lookup(t, special_token);
                    if (id != -1)
                        i += k;
                    break;
                }
            }
        }
        if (id == -1) {
            char byte[2] = {text[i], 0};
            id = token_lookup(t, byte);
        }
        if (id == -1 || *n_tokens >= token_capacity)
            return 0;
        tokens[(*n_tokens)++] = id;
    }
    return 1;
}

// A pair of adjacent tokens that can be merged. It is stale once either token has changed.
typedef struct {
    float score;
    int left;
    int left_token;
    int right_token;
    int merged;
} MergeCandidate;

// best score first, then the leftmost pair
static int merges_before(const MergeCandidate *a, const MergeCandidate *b) {
    return a->score > b->score || (a->score == b->score && a->left < b->left);
}

static void push_merge(
    Tokenizer *t, MergeCandidate *heap, size_t *heap_size, char *buffer,
    const int *tokens, int left, int right
) {
    size_t left_length = strlen(t->vocab[tokens[left]]);
    size_t right_length = strlen(t->vocab[tokens[right]]);
    if (left_length + right_length > t->max_token_length)
        return;
    memcpy(buffer, t->vocab[tokens[left]], left_length);
    memcpy(buffer + left_length, t->vocab[tokens[right]], right_length + 1);
    int id = token_lookup(t, buffer);
    if (id == -1 || t->merge_scores[id] <= UNMERGED_SCORE)
        return;
    MergeCandidate candidate = {t->merge_scores[id], left, tokens[left], tokens[right], id};
    size_t slot = (*heap_size)++;
    while (slot > 0 && merges_before(&candidate, &heap[(slot - 1) / 2])) {
        heap[slot] = heap[(slot - 1) / 2];
        slot = (slot - 1) / 2;
    }
    heap[slot] = candidate;
}

static MergeCandidate pop_merge(MergeCandidate *heap, size_t *heap_size) {
    MergeCandidate top = heap[0], last = heap[--(*heap_size)];
    size_t slot = 0;
    for (;;) {
        size_t child = 2 * slot + 1;
        if (child >= *heap_size)
            break;
        if (child + 1 < *heap_size && merges_before(&heap[child + 1], &heap[child]))
            child++;
        if (!merges_before(&heap[child], &last))
            break;
        heap[slot] = heap[child];
        slot = child;
    }
    heap[slot] = last;
    return top;
}

// Repeatedly merges the best adjacent pair, in O(n log n).
static int merge_tokens(Tokenizer *t, int *tokens, int *n_tokens) {
    int n = *n_tokens;
    if (n < 2)
        return 1;
    // every merge adds at most two candidates
    if ((size_t)n > SIZE_MAX / (3 * sizeof(MergeCandidate)))
        return 0;
    int *previous = malloc((size_t)n * sizeof(int));
    int *next = malloc((size_t)n * sizeof(int));
    MergeCandidate *heap = malloc(3 * (size_t)n * sizeof(MergeCandidate));
    char *buffer = malloc((size_t)t->max_token_length + 1);
    int ok = previous && next && heap && buffer;
    if (ok) {
        size_t heap_size = 0;
        for (int i = 0; i < n; i++) {
            previous[i] = i - 1;
            next[i] = i + 1 < n ? i + 1 : -1;
        }
        for (int i = 0; i + 1 < n; i++)
            push_merge(t, heap, &heap_size, buffer, tokens, i, i + 1);
        while (heap_size > 0) {
            MergeCandidate best = pop_merge(heap, &heap_size);
            int left = best.left, right = next[left];
            if (tokens[left] != best.left_token || right < 0 || tokens[right] != best.right_token)
                continue;
            tokens[left] = best.merged;
            tokens[right] = -1;
            next[left] = next[right];
            if (next[left] >= 0) {
                previous[next[left]] = left;
                push_merge(t, heap, &heap_size, buffer, tokens, left, next[left]);
            }
            if (previous[left] >= 0)
                push_merge(t, heap, &heap_size, buffer, tokens, previous[left], left);
        }
        int count = 0;
        for (int i = 0; i >= 0; i = next[i])
            tokens[count++] = tokens[i];
        *n_tokens = count;
    }
    free(previous);
    free(next);
    free(heap);
    free(buffer);
    return ok;
}

static int encode(Tokenizer *t, const char *text, int *tokens, int token_capacity, int *n_tokens) {
    if (!t || !text || !tokens || !n_tokens || token_capacity <= 0)
        return 0;
    *n_tokens = 0;
    return append_text(t, text, strlen(text), 1, tokens, token_capacity, n_tokens) &&
        merge_tokens(t, tokens, n_tokens);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex *probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

struct rq_model {
    Transformer transformer;
    Tokenizer tokenizer;
    size_t active_sessions;
};

// The recurrent state after `length` tokens. Unlike the attention cache, which is indexed by
// position, it cannot be cut back, so it is saved where a later prompt may continue from.
enum { SNAPSHOT_SHARED, SNAPSHOT_QUESTION, SNAPSHOT_PROMPT, SNAPSHOTS };
typedef struct {
    size_t length; // 0 if unused
    float *state;  // convolution state, then recurrent state
} Snapshot;

// Where a chat prompt is likely to part from the next one, in tokens; 0 if unknown.
typedef struct {
    size_t shared;   // after the system message: another conversation
    size_t question; // after the last question: the next question in this conversation, because
                     // the template leaves the lead of a reply out of all earlier replies
} Branches;

// Predictions pay off only if evaluating several tokens takes little longer than one, which
// needs the fast kernels and enough threads to be limited by memory instead of arithmetic.
static int default_draft(void) {
    #if defined(FAST_MATMUL) && defined(_OPENMP)
    return omp_get_max_threads() >= 4 ? MAX_DRAFT : 0;
    #else
    return 0;
    #endif
}

struct rq_session {
    rq_model *model;
    Transformer transformer;
    Sampler sampler;
    CancelFlag cancel_requested;
    int *prompt_tokens;
    size_t prompt_token_count;
    size_t prefill_position;
    size_t position;
    size_t used_positions;  // cache rows that have been written since the last reset
    size_t reused_tokens;
    int *evaluated;         // the `position` tokens that the state and the cache stand for
    Branches branches;      // of the current prompt
    Snapshot snapshots[SNAPSHOTS];
    size_t max_new_tokens;
    size_t generated_tokens;
    int next_input_token;
    // The latest evaluation covered `batch_count` tokens, the last ones of `position`. All but
    // the first were predictions. `batch_row` is the one whose logits are current.
    int batch_count;
    int batch_row;
    int kept_used;          // linear_kept has been written since the last reset
    int logits_ready;
    int max_draft;          // -1 for the default
    int *draft_text;        // tokens that replies are likely to contain
    size_t draft_text_count;
    size_t drafted_tokens;
    int started;
    int finished;
    rq_status terminal_status;
    float temperature;
    float top_p;
    uint64_t seed;
};

static int sample_argmax(float *probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

static int sample_mult(float *probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf)
            return i;
    }
    return n - 1; // in case of rounding errors
}

static int compare(const void *a, const void *b) {
    ProbIndex *a_ = (ProbIndex *) a;
    ProbIndex *b_ = (ProbIndex *) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

static int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf)
            return probindex[i].index;
    }
    return probindex[last_idx].index; // in case of rounding errors
}

static void build_sampler(Sampler *sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = alloc_buffer(sampler->vocab_size, sizeof(ProbIndex));
}

static void free_sampler(Sampler *sampler) {
    free_buffer(sampler->probindex);
}

static unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
static float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

static int sample(Sampler *sampler, float *logits) {
    // sample the token given the logits and some hyperparameters
    if (sampler->temperature == 0) {
        // greedy argmax sampling: take the token with the highest probability
        return sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        for (int q = 0; q < sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            return sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            return sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
}

// ----------------------------------------------------------------------------
// generation loop

#ifndef RUNQ_LIBRARY
void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    int num_prompt_tokens = 0;
    size_t prompt_capacity = strlen(prompt) + 3;
    int *prompt_tokens = (int*)malloc(prompt_capacity * sizeof(int));
    if (!prompt_tokens) {
        fprintf(stderr, "Failed to allocate token buffer.\n");
        exit(EXIT_FAILURE);
    }
    if (!encode(tokenizer, prompt, prompt_tokens, prompt_capacity, &num_prompt_tokens) ||
        num_prompt_tokens > transformer->config.seq_len) {
        fprintf(stderr, "Prompt exceeds the %d-token context window.\n",
                transformer->config.seq_len);
        free(prompt_tokens);
        exit(EXIT_FAILURE);
    }
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "Please provide a prompt using -i <string> on the command line.\n");
        exit(EXIT_FAILURE);
    }
    InferenceStats stats = {
        .start_time = seconds_now(),
        .prompt_tokens = num_prompt_tokens,
    };

    // start the main loop
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence

    #ifdef USE_VULKAN
    // run all but the last prompt token through the GPU in batches
    if (num_prompt_tokens > 1 && vulkan_prefill(transformer, prompt_tokens, num_prompt_tokens - 1, 0)) {
        for (int i = 0; i < num_prompt_tokens - 1; i++)
            printf("%s", decode(tokenizer, prompt_tokens[i]));
        fflush(stdout);
        pos = num_prompt_tokens - 1;
        token = prompt_tokens[pos];
    }
    #endif

    #ifndef RUNQ_LIBRARY

    while (pos < transformer->config.seq_len) {
        // forward the transformer to get logits for the next token
        float *logits = forward(transformer, token, pos, pos >= num_prompt_tokens - 1);

        // advance the state state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            next = sample(sampler, logits);
            stats.generated_tokens++;
            if (stats.prefill_end_time == 0.0) {
                stats.prefill_end_time = seconds_now();
                stats.first_token_time = stats.prefill_end_time;
            }
        }
        pos++;

        // print the token as string, decode it with the Tokenizer object
        printf("%s", decode(tokenizer, token));
        fflush(stdout);
        token = next;

        // data-dependent terminating condition: the BOS token delimits sequences
        if (pos >= num_prompt_tokens && (next == tokenizer->bos_token_id || next == tokenizer->eos_token_id))
            break;
    }
    if (stats.prefill_end_time == 0.0)
        stats.prefill_end_time = seconds_now();
    print_inference_stats(&stats);
    printf("\n");
    free(prompt_tokens);
}
#endif

#ifndef RUNQ_LIBRARY
char *read_stdin(const char *guide) {
    printf("%s", guide);
    fflush(stdout);
    size_t capacity = 4096;
    size_t length = 0;
    char *buffer = malloc(capacity);
    if (!buffer)
        return NULL;

    int c;
    while ((c = fgetc(stdin)) != EOF) {
        if (c == '\n')
            break;
        if (length + 1 >= capacity) {
            if (capacity > SIZE_MAX / 2) {
                free(buffer);
                return NULL;
            }
            capacity *= 2;
            char *grown = realloc(buffer, capacity);
            if (!grown) {
                free(buffer);
                return NULL;
            }
            buffer = grown;
        }
        buffer[length++] = (char)c;
    }
    buffer[length] = 0;
    return buffer;
}
#endif
#endif

static char *render_prompt(const char *template, const char *first, const char *second) {
    if (!template || !first)
        return NULL;
    size_t first_len = strlen(first);
    size_t second_len = second ? strlen(second) : 0;
    size_t placeholders = 0;
    const char *cursor = template;
    while ((cursor = strstr(cursor, "%s")) != NULL) {
        placeholders++;
        cursor += 2;
    }
    if (placeholders == 0) {
        char *out = malloc(strlen(template) + 1);
        if (out)
            strcpy(out, template);
        return out;
    }

    size_t replacement_count = second ? 2 : 1;
    if (placeholders != replacement_count)
        return NULL;
    size_t template_length = strlen(template);
    if (template_length > SIZE_MAX - first_len ||
        template_length + first_len > SIZE_MAX - second_len - 1)
        return NULL;
    size_t capacity = template_length + first_len + second_len + 1;
    char *out = malloc(capacity);
    if (!out)
        return NULL;
    const char *replacement[2] = {first, second};
    size_t lengths[2] = {first_len, second_len};
    size_t replacement_index = 0;
    char *write = out;
    for (const char *read = template; *read; ) {
        if (read[0] == '%' && read[1] == 's') {
            memcpy(write, replacement[replacement_index], lengths[replacement_index]);
            write += lengths[replacement_index++];
            read += 2;
        } else {
            *write++ = *read++;
        }
    }
    *write = '\0';
    return out;
}

#ifndef RUNQ_LIBRARY
char *read_text_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return NULL;

    size_t capacity = 4096;
    size_t length = 0;
    char *text = malloc(capacity + 1);
    if (!text) {
        fclose(file);
        return NULL;
    }

    for (;;) {
        if (length == capacity) {
            if (capacity > (SIZE_MAX - 1) / 2) {
                free(text);
                fclose(file);
                return NULL;
            }
            capacity *= 2;
            char *grown = realloc(text, capacity + 1);
            if (!grown) {
                free(text);
                fclose(file);
                return NULL;
            }
            text = grown;
        }
        size_t count = fread(text + length, 1, capacity - length, file);
        length += count;
        if (count == 0)
            break;
    }
    if (ferror(file)) {
        free(text);
        fclose(file);
        return NULL;
    }
    text[length] = 0;
    fclose(file);
    return text;
}

char *build_summary_prompt(const char *text) {
    const char *instruction =
        "Summarize the following text clearly and concisely. "
        "Preserve the main facts, decisions, and important numbers.\n\n";
    size_t prefix_length = strlen(instruction);
    size_t text_length = strlen(text);
    if (prefix_length > SIZE_MAX - text_length - 1)
        return NULL;
    char *prompt = malloc(prefix_length + text_length + 1);
    if (!prompt)
        return NULL;
    memcpy(prompt, instruction, prefix_length);
    memcpy(prompt + prefix_length, text, text_length + 1);
    return prompt;
}
#endif

static void save_snapshot(rq_session *session, int which) {
    RunState *s = &session->transformer.state;
    Snapshot *snapshot = &session->snapshots[which];
    size_t conv, recurrent;
    recurrent_sizes(&session->transformer.config, &conv, &recurrent);
    if (!snapshot->state || snapshot->length == session->position)
        return;
    memcpy(snapshot->state, s->linear_conv_state, conv * sizeof(float));
    memcpy(snapshot->state + conv, s->linear_recurrent_state, recurrent * sizeof(float));
    snapshot->length = session->position;
}

// Keeps as much of the evaluated sequence as the new prompt starts with. At least the last
// prompt token is evaluated again, because its logits are needed.
static void reuse_prefix(rq_session *session) {
    RunState *s = &session->transformer.state;
    size_t limit = session->prompt_token_count - 1, common = 0, reused = 0;
    if (limit > session->position)
        limit = session->position;
    while (common < limit && session->evaluated[common] == session->prompt_tokens[common])
        common++;
    if (session->transformer.config.version != 2 || common == session->position) {
        reused = common;
    } else {
        size_t conv, recurrent;
        Snapshot *best = NULL;
        for (int i = 0; i < SNAPSHOTS; i++) {
            Snapshot *snapshot = &session->snapshots[i];
            if (snapshot->length > reused && snapshot->length <= common) {
                best = snapshot;
                reused = snapshot->length;
            }
        }
        if (best) {
            recurrent_sizes(&session->transformer.config, &conv, &recurrent);
            memcpy(s->linear_conv_state, best->state, conv * sizeof(float));
            memcpy(s->linear_recurrent_state, best->state + conv, recurrent * sizeof(float));
        }
    }
    // the cache behind the reused part is about to be overwritten
    for (int i = 0; i < SNAPSHOTS; i++)
        if (session->snapshots[i].length > reused)
            session->snapshots[i].length = 0;
    session->position = reused;
    session->prefill_position = reused;
    session->reused_tokens = reused;
}

// Everything else in RunState is scratch that forward() overwrites before reading, or the
// constant rotary tables; forward() clears the recurrent state at position 0. Only the used
// cache rows are cleared, so untouched pages of a large context stay unmapped.
static void clear_run_state(RunState *s, const Config *p, size_t used_positions, int used_kept) {
    size_t kv_dim = (size_t)p->n_kv_heads * (size_t)p->head_dim;
    size_t conv, recurrent;
    int cache_layers = p->version == 2 ? p->n_full_layers : p->n_layers;
    for (int layer = 0; layer < cache_layers; layer++) {
        size_t offset = (size_t)layer * (size_t)p->seq_len * kv_dim;
        memset(s->key_cache + offset, 0, used_positions * kv_dim * sizeof(float));
        memset(s->value_cache + offset, 0, used_positions * kv_dim * sizeof(float));
    }
    memset(s->logits, 0, (size_t)(MAX_DRAFT + 1) * p->vocab_size * sizeof(float));
    recurrent_sizes(p, &conv, &recurrent);
    if (conv)
        memset(s->linear_conv_state, 0, conv * sizeof(float));
    if (recurrent)
        memset(s->linear_recurrent_state, 0, recurrent * sizeof(float));
    if (used_kept && conv + recurrent)
        memset(s->linear_kept, 0, (size_t)MAX_DRAFT * (conv + recurrent) * sizeof(float));
}

rq_status rq_model_open(
    const char *checkpoint_path,
    int context_length,
    int enable_thinking,
    rq_model **out_model
) {
    if (!out_model)
        return RQ_INVALID_ARGUMENT;
    *out_model = NULL;
    if (!checkpoint_path || context_length < 0 ||
        (enable_thinking != 0 && enable_thinking != 1))
        return RQ_INVALID_ARGUMENT;
    rq_model *model = calloc(1, sizeof(*model));
    if (!model)
        return RQ_OUT_OF_MEMORY;
    model->transformer.data = MAP_FAILED;
    rq_status status = read_checkpoint(
        checkpoint_path, &model->transformer.config, &model->transformer.weights,
        &model->transformer.data, &model->transformer.file_size, context_length);
    if (status == RQ_OK && context_length > model->transformer.config.seq_len)
        status = RQ_INVALID_ARGUMENT;
    if (status == RQ_OK)
        status = build_tokenizer(&model->tokenizer, checkpoint_path,
                                 model->transformer.config.vocab_size, enable_thinking);
    if (status != RQ_OK) {
        free_tokenizer(&model->tokenizer);
        free_transformer(&model->transformer);
        free(model);
        return status;
    }
    *out_model = model;
    return RQ_OK;
}

rq_status rq_model_close(rq_model *model) {
    if (!model)
        return RQ_INVALID_ARGUMENT;
    if (model->active_sessions != 0)
        return RQ_BUSY;
    free_tokenizer(&model->tokenizer);
    free_transformer(&model->transformer);
    free(model);
    return RQ_OK;
}

int rq_model_context_length(const rq_model *model) {
    return model ? model->transformer.config.seq_len : 0;
}

rq_status rq_model_get_info(const rq_model *model, rq_model_info *info) {
    if (!model || !info || info->struct_size < sizeof(*info))
        return RQ_INVALID_ARGUMENT;
    const Config *config = &model->transformer.config;
    info->abi_version = RQ_ABI_VERSION;
    info->checkpoint_version = config->version;
    info->vocab_size = config->vocab_size;
    info->context_length = config->seq_len;
    info->mapped_bytes = (uint64_t)model->transformer.file_size;
    size_t conv, recurrent;
    recurrent_sizes(config, &conv, &recurrent);
    info->session_bytes = layout_run_state(NULL, config)
        + (uint64_t)SNAPSHOTS * (conv + recurrent) * sizeof(float)
        + (uint64_t)config->seq_len * sizeof(int)
        + (uint64_t)config->vocab_size * sizeof(ProbIndex) + sizeof(rq_session);
    info->heap_bytes = model->tokenizer.heap_bytes + sizeof(rq_model);
    return RQ_OK;
}

static void free_session(rq_session *session) {
    free(session->prompt_tokens);
    free(session->evaluated);
    free(session->draft_text);
    for (int i = 0; i < SNAPSHOTS; i++)
        free_buffer(session->snapshots[i].state);
    free_sampler(&session->sampler);
    free_run_state(&session->transformer.state);
    free(session);
}

rq_status rq_session_create(
    rq_model *model,
    uint64_t seed,
    float temperature,
    float top_p,
    rq_session **out_session
) {
    if (!out_session)
        return RQ_INVALID_ARGUMENT;
    *out_session = NULL;
    if (!model || !isfinite(temperature) || temperature < 0.0f ||
        !isfinite(top_p) || top_p < 0.0f || top_p > 1.0f)
        return RQ_INVALID_ARGUMENT;
    rq_session *session = calloc(1, sizeof(*session));
    if (!session)
        return RQ_OUT_OF_MEMORY;
    session->model = model;
    session->transformer.config = model->transformer.config;
    session->transformer.weights = model->transformer.weights;
    session->transformer.data = model->transformer.data;
    session->transformer.file_size = model->transformer.file_size;
    if (!malloc_run_state(&session->transformer.state, &session->transformer.config)) {
        free(session);
        return RQ_OUT_OF_MEMORY;
    }
    session->temperature = temperature;
    session->top_p = top_p;
    session->seed = seed == 0 ? (uint64_t)time(NULL) : seed;
    build_sampler(&session->sampler, model->transformer.config.vocab_size,
                  temperature, top_p, session->seed);
    size_t conv, recurrent;
    recurrent_sizes(&session->transformer.config, &conv, &recurrent);
    session->max_draft = -1;
    session->evaluated = malloc((size_t)model->transformer.config.seq_len * sizeof(int));
    int ok = session->sampler.probindex && session->evaluated;
    for (int i = 0; ok && conv + recurrent > 0 && i < SNAPSHOTS; i++) {
        session->snapshots[i].state = alloc_buffer(conv + recurrent, sizeof(float));
        ok = session->snapshots[i].state != NULL;
    }
    if (!ok) {
        free_session(session);
        return RQ_OUT_OF_MEMORY;
    }
    cancel_flag_set(&session->cancel_requested, 0);
    model->active_sessions++;
    *out_session = session;
    return RQ_OK;
}

// Undoes the evaluation of predictions that came after the current row.
static void drop_predictions(rq_session *session) {
    int extra = session->batch_count - 1 - session->batch_row;
    if (extra <= 0)
        return;
    session->position -= (size_t)extra;
    session->batch_count -= extra;
    if (session->transformer.config.version == 2) {
        RunState *s = &session->transformer.state;
        size_t conv, recurrent;
        recurrent_sizes(&session->transformer.config, &conv, &recurrent);
        const float *kept = s->linear_kept + (size_t)session->batch_row * (conv + recurrent);
        memcpy(s->linear_conv_state, kept, conv * sizeof(float));
        memcpy(s->linear_recurrent_state, kept + conv, recurrent * sizeof(float));
    }
}

// Ends the current prompt, keeping the evaluated tokens for reuse_prefix().
static void end_prompt(rq_session *session) {
    drop_predictions(session);
    session->batch_count = 0;
    session->batch_row = 0;
    session->drafted_tokens = 0;
    free(session->prompt_tokens);
    session->prompt_tokens = NULL;
    session->prompt_token_count = 0;
    session->prefill_position = 0;
    session->reused_tokens = 0;
    session->branches = (Branches){0, 0};
    session->max_new_tokens = 0;
    session->generated_tokens = 0;
    session->next_input_token = 0;
    session->logits_ready = 0;
    session->started = 0;
    session->finished = 0;
    session->terminal_status = RQ_OK;
    session->sampler.rng_state = session->seed;
    cancel_flag_set(&session->cancel_requested, 0);
}

rq_status rq_session_reset(rq_session *session) {
    if (!session)
        return RQ_INVALID_ARGUMENT;
    size_t conv, recurrent;
    recurrent_sizes(&session->transformer.config, &conv, &recurrent);
    drop_predictions(session);
    clear_run_state(&session->transformer.state, &session->transformer.config,
                    session->used_positions, session->kept_used);
    session->kept_used = 0;
    for (int i = 0; i < SNAPSHOTS; i++) {
        if (session->snapshots[i].state)
            memset(session->snapshots[i].state, 0, (conv + recurrent) * sizeof(float));
        session->snapshots[i].length = 0;
    }
    end_prompt(session);
    session->position = 0;
    session->used_positions = 0;
    return RQ_OK;
}

rq_status rq_session_destroy(rq_session *session) {
    if (!session)
        return RQ_INVALID_ARGUMENT;
    if (session->model->active_sessions > 0)
        session->model->active_sessions--;
    free_session(session);
    return RQ_OK;
}

static char *copy_text(const char *text, size_t length) {
    char *copy = malloc(length + 1);
    if (copy) {
        memcpy(copy, text, length);
        copy[length] = '\0';
    }
    return copy;
}

// Renders and tokenizes a prompt; the caller frees *out_tokens.
static rq_status encode_prompt(
    rq_model *model,
    const char *prompt,
    size_t prompt_length,
    const char *system_prompt,
    size_t system_prompt_length,
    rq_prompt_format format,
    int **out_tokens,
    size_t *out_count
) {
    if (!prompt || prompt_length == 0 ||
        (system_prompt_length > 0 && !system_prompt) ||
        (format != RQ_PROMPT_RAW && format != RQ_PROMPT_CHAT) ||
        (format == RQ_PROMPT_RAW && system_prompt_length != 0) ||
        prompt_length > (size_t)INT_MAX - 3 ||
        system_prompt_length > (size_t)INT_MAX - 3 ||
        memchr(prompt, '\0', prompt_length) != NULL ||
        (system_prompt_length > 0 && memchr(system_prompt, '\0', system_prompt_length) != NULL))
        return RQ_INVALID_ARGUMENT;

    rq_status status = RQ_OUT_OF_MEMORY;
    char *system_copy = NULL;
    int *tokens = NULL;
    char *input = copy_text(prompt, prompt_length);
    if (!input)
        goto cleanup;
    if (system_prompt_length > 0) {
        system_copy = copy_text(system_prompt, system_prompt_length);
        if (!system_copy)
            goto cleanup;
    }
    if (format == RQ_PROMPT_CHAT) {
        char *rendered = system_copy
            ? render_prompt(model->tokenizer.system_prompt_template, system_copy, input)
            : render_prompt(model->tokenizer.prompt_template, input, NULL);
        if (!rendered) {
            status = RQ_FORMAT_ERROR;
            goto cleanup;
        }
        free(input);
        input = rendered;
    }

    size_t input_length = strlen(input);
    if (input_length > (size_t)INT_MAX - 3 || input_length > SIZE_MAX / sizeof(int) - 3) {
        status = RQ_OVERFLOW;
        goto cleanup;
    }
    size_t token_capacity = input_length + 3;
    int token_count = 0;
    tokens = malloc(token_capacity * sizeof(int));
    if (!tokens)
        goto cleanup;
    if (!encode(&model->tokenizer, input, tokens, (int)token_capacity, &token_count) ||
        token_count <= 0) {
        status = RQ_FORMAT_ERROR;
        goto cleanup;
    }
    *out_tokens = tokens;
    *out_count = (size_t)token_count;
    tokens = NULL;
    status = RQ_OK;

cleanup:
    free(tokens);
    free(system_copy);
    free(input);
    return status;
}

rq_status rq_model_count_tokens(
    rq_model *model,
    const char *prompt,
    size_t prompt_length,
    const char *system_prompt,
    size_t system_prompt_length,
    rq_prompt_format format,
    size_t *token_count
) {
    if (!token_count)
        return RQ_INVALID_ARGUMENT;
    *token_count = 0;
    if (!model)
        return RQ_INVALID_ARGUMENT;
    int *tokens = NULL;
    rq_status status = encode_prompt(model, prompt, prompt_length, system_prompt,
                                     system_prompt_length, format, &tokens, token_count);
    free(tokens);
    return status;
}

// Takes ownership of `tokens`.
static rq_status start_tokens(
    rq_session *session, int *tokens, size_t token_count, Branches branches, size_t max_new_tokens
) {
    size_t context_length = (size_t)session->transformer.config.seq_len;
    if (token_count > context_length || max_new_tokens > context_length - token_count) {
        free(tokens);
        return RQ_CONTEXT_OVERFLOW;
    }
    session->prompt_tokens = tokens;
    session->prompt_token_count = token_count;
    session->max_new_tokens = max_new_tokens;
    session->branches = branches;
    session->started = 1;
    reuse_prefix(session);
    return RQ_OK;
}

rq_status rq_session_start(
    rq_session *session,
    const char *prompt,
    size_t prompt_length,
    const char *system_prompt,
    size_t system_prompt_length,
    rq_prompt_format format,
    size_t max_new_tokens
) {
    if (!session)
        return RQ_INVALID_ARGUMENT;
    end_prompt(session);
    if (max_new_tokens == 0 || max_new_tokens > (size_t)session->transformer.config.seq_len)
        return RQ_INVALID_ARGUMENT;
    int *tokens = NULL;
    size_t token_count = 0;
    rq_status status = encode_prompt(session->model, prompt, prompt_length, system_prompt,
                                     system_prompt_length, format, &tokens, &token_count);
    return status == RQ_OK ? start_tokens(session, tokens, token_count, (Branches){0, 0}, max_new_tokens) : status;
}

rq_status rq_session_set_max_draft(rq_session *session, int max_draft) {
    if (!session || max_draft < 0 || max_draft > MAX_DRAFT)
        return RQ_INVALID_ARGUMENT;
    session->max_draft = max_draft;
    return RQ_OK;
}

typedef struct {
    Tokenizer *tokenizer;
    int *tokens;
    int capacity;
    int count;
    int ok;
} ChatEncoder;

static void chat_template_text(ChatEncoder *encoder, const char *text, size_t length) {
    encoder->ok = encoder->ok && append_text(encoder->tokenizer, text, length, 1,
        encoder->tokens, encoder->capacity, &encoder->count);
}

// Content is plain text, so that untrusted input cannot act as control tokens. The markers of
// tool calls are recognized where they are legitimate: in the host's instructions and in
// replies that the model itself wrote with them.
static void chat_content(ChatEncoder *encoder, const rq_message *message) {
    static const char *const markers[] = {"<tool_call>", "</tool_call>"};
    const char *text = message->content;
    size_t left = message->length, plain = 0;
    int recognized = message->role == RQ_ROLE_SYSTEM || message->role == RQ_ROLE_ASSISTANT;
    while (plain < left) {
        size_t marker = 0;
        for (int i = 0; recognized && i < 2; i++) {
            size_t length = strlen(markers[i]);
            if (left - plain >= length && memcmp(text + plain, markers[i], length) == 0)
                marker = length;
        }
        if (marker == 0) {
            plain++;
            continue;
        }
        encoder->ok = encoder->ok && append_text(encoder->tokenizer, text, plain, 0,
            encoder->tokens, encoder->capacity, &encoder->count);
        chat_template_text(encoder, text + plain, marker);
        text += plain + marker;
        left -= plain + marker;
        plain = 0;
    }
    encoder->ok = encoder->ok && append_text(encoder->tokenizer, text, plain, 0,
        encoder->tokens, encoder->capacity, &encoder->count);
}

rq_status rq_session_set_draft_text(rq_session *session, const char *text, size_t length) {
    if (!session || (length > 0 && !text) || length > INT_MAX / 2 ||
        (length > 0 && memchr(text, '\0', length)))
        return RQ_INVALID_ARGUMENT;
    int *tokens = NULL;
    int count = 0;
    if (length > 0) {
        rq_message reply = {RQ_ROLE_ASSISTANT, text, length};
        ChatEncoder encoder = {
            &session->model->tokenizer, malloc((length + 1) * sizeof(int)), (int)length + 1, 0, 1
        };
        if (!encoder.tokens)
            return RQ_OUT_OF_MEMORY;
        chat_content(&encoder, &reply);
        if (!encoder.ok || !merge_tokens(encoder.tokenizer, encoder.tokens, &encoder.count)) {
            rq_status status = encoder.ok ? RQ_OUT_OF_MEMORY : RQ_FORMAT_ERROR;
            free(encoder.tokens);
            return status;
        }
        tokens = encoder.tokens;
        count = encoder.count;
    }
    free(session->draft_text);
    session->draft_text = tokens;
    session->draft_text_count = (size_t)count;
    return RQ_OK;
}

// Encodes a conversation with the exported templates. Those only cover one user turn, so
// longer conversations rebuild the ChatML turns that the templates are made of.
static rq_status encode_chat(
    rq_model *model, const rq_message *messages, size_t count,
    int **out_tokens, size_t *out_count, Branches *out_branches
) {
    static const char assistant_header[] = "<|im_start|>assistant\n";
    static const char before_result[] = "<tool_response>\n", after_result[] = "\n</tool_response>";
    const size_t header_length = sizeof(assistant_header) - 1;
    if (!messages || count == 0)
        return RQ_INVALID_ARGUMENT;
    size_t first = messages[0].role == RQ_ROLE_SYSTEM ? 1 : 0;
    if ((count - first) % 2 != 1)
        return RQ_INVALID_ARGUMENT;
    uint64_t capacity = 2 * sizeof(model->tokenizer.prompt_template);
    size_t last_question = first;
    for (size_t i = 0; i < count; i++) {
        rq_role expected = i < first ? RQ_ROLE_SYSTEM
            : (i - first) % 2 == 0 ? RQ_ROLE_USER : RQ_ROLE_ASSISTANT;
        if (messages[i].role == RQ_ROLE_USER)
            last_question = i;
        // a tool result takes the place of a user message, but not of the first one
        if (messages[i].role == RQ_ROLE_TOOL && i > first)
            expected = expected == RQ_ROLE_USER ? RQ_ROLE_TOOL : expected;
        if (messages[i].role != expected || (messages[i].length > 0 && !messages[i].content) ||
            (messages[i].length > 0 && memchr(messages[i].content, '\0', messages[i].length)))
            return RQ_INVALID_ARGUMENT;
        if (messages[i].length > INT_MAX)
            return RQ_OVERFLOW;
        capacity += (uint64_t)messages[i].length + sizeof(model->tokenizer.prompt_template);
        if (capacity > INT_MAX)
            return RQ_OVERFLOW;
    }

    const char *before_user = model->tokenizer.prompt_template;
    const char *user_mark = strstr(before_user, "%s");
    if (!user_mark || strstr(user_mark + 2, "%s"))
        return RQ_FORMAT_ERROR;
    size_t before_user_length = (size_t)(user_mark - before_user);
    const char *reply_start = user_mark + 2;
    const char *header = strstr(reply_start, assistant_header);
    if (count - first > 1 && !header)
        return RQ_FORMAT_ERROR;
    size_t turn_end_length = header ? (size_t)(header - reply_start) : 0;
    // The template may put text between the header and the reply, such as an empty thinking
    // block. The model saw it when it wrote the replies since the last question.
    const char *reply_lead = header ? header + header_length : "";

    ChatEncoder encoder = {&model->tokenizer, malloc((size_t)capacity * sizeof(int)), (int)capacity, 0, 1};
    if (!encoder.tokens)
        return RQ_OUT_OF_MEMORY;
    if (first) {
        const char *before_system = model->tokenizer.system_prompt_template;
        const char *system_mark = strstr(before_system, "%s");
        const char *second_mark = system_mark ? strstr(system_mark + 2, "%s") : NULL;
        if (!second_mark || strstr(second_mark + 2, "%s")) {
            free(encoder.tokens);
            return RQ_FORMAT_ERROR;
        }
        chat_template_text(&encoder, before_system, (size_t)(system_mark - before_system));
        chat_content(&encoder, &messages[0]);
        chat_template_text(&encoder, system_mark + 2, (size_t)(second_mark - system_mark - 2));
    } else {
        chat_template_text(&encoder, before_user, before_user_length);
    }
    for (size_t i = first; i < count; i++) {
        if (messages[i].role == RQ_ROLE_ASSISTANT) {
            chat_template_text(&encoder, assistant_header, header_length);
            if (i > last_question)
                chat_template_text(&encoder, reply_lead, strlen(reply_lead));
        } else if (i > first) {
            chat_template_text(&encoder, before_user, before_user_length);
        }
        if (messages[i].role == RQ_ROLE_TOOL)
            chat_template_text(&encoder, before_result, sizeof(before_result) - 1);
        chat_content(&encoder, &messages[i]);
        if (messages[i].role == RQ_ROLE_TOOL)
            chat_template_text(&encoder, after_result, sizeof(after_result) - 1);
        if (i + 1 < count)
            chat_template_text(&encoder, reply_start, turn_end_length);
        else
            chat_template_text(&encoder, reply_start, strlen(reply_start));
    }
    if (!encoder.ok || encoder.count == 0) {
        free(encoder.tokens);
        return RQ_FORMAT_ERROR;
    }
    if (!merge_tokens(&model->tokenizer, encoder.tokens, &encoder.count)) {
        free(encoder.tokens);
        return RQ_OUT_OF_MEMORY;
    }
    // Other prompts can share everything up to the control token that opens the first user
    // turn, or the turn after the last question. No merge crosses a control token, so these
    // positions are certain, and content cannot contain one.
    *out_branches = (Branches){0, 0};
    for (int i = 1; first && i < encoder.count && out_branches->shared == 0; i++)
        if (encoder.tokens[i] == encoder.tokens[0])
            out_branches->shared = (size_t)i;
    size_t later_turns = header ? count - last_question : 0; // with that of the coming reply
    for (int i = encoder.count - 1; i > 0 && later_turns > 0; i--)
        if (encoder.tokens[i] == encoder.tokens[0] && --later_turns == 0)
            out_branches->question = (size_t)i;
    *out_tokens = encoder.tokens;
    *out_count = (size_t)encoder.count;
    return RQ_OK;
}

rq_status rq_model_count_chat_tokens(
    rq_model *model, const rq_message *messages, size_t count, size_t *token_count
) {
    if (!token_count)
        return RQ_INVALID_ARGUMENT;
    *token_count = 0;
    if (!model)
        return RQ_INVALID_ARGUMENT;
    int *tokens = NULL;
    Branches branches;
    rq_status status = encode_chat(model, messages, count, &tokens, token_count, &branches);
    free(tokens);
    return status;
}

rq_status rq_session_start_chat(
    rq_session *session, const rq_message *messages, size_t count, size_t max_new_tokens
) {
    if (!session)
        return RQ_INVALID_ARGUMENT;
    end_prompt(session);
    if (max_new_tokens == 0 || max_new_tokens > (size_t)session->transformer.config.seq_len)
        return RQ_INVALID_ARGUMENT;
    int *tokens = NULL;
    size_t token_count = 0;
    Branches branches = {0, 0};
    rq_status status = encode_chat(session->model, messages, count, &tokens, &token_count, &branches);
    return status == RQ_OK
        ? start_tokens(session, tokens, token_count, branches, max_new_tokens) : status;
}

rq_status rq_session_get_progress(const rq_session *session, rq_progress *progress) {
    if (!session || !progress || progress->struct_size < sizeof(*progress))
        return RQ_INVALID_ARGUMENT;
    progress->prompt_tokens = session->prompt_token_count;
    progress->prefilled_tokens = session->prefill_position;
    progress->generated_tokens = session->generated_tokens;
    progress->reused_tokens = session->reused_tokens;
    progress->drafted_tokens = session->drafted_tokens;
    return RQ_OK;
}

rq_status rq_session_logits(const rq_session *session, const float **logits, size_t *count) {
    if (!logits || !count)
        return RQ_INVALID_ARGUMENT;
    *logits = NULL;
    *count = 0;
    if (!session)
        return RQ_INVALID_ARGUMENT;
    // non-greedy sampling turns the buffer into probabilities in place
    if (!session->started || session->prefill_position != session->prompt_token_count ||
        (!session->logits_ready && session->temperature != 0.0f))
        return RQ_INVALID_STATE;
    *logits = session->transformer.state.logits
        + (size_t)session->batch_row * session->transformer.config.vocab_size;
    *count = (size_t)session->transformer.config.vocab_size;
    return RQ_OK;
}

// Feeds consecutive tokens to the model and remembers them.
static void evaluate(rq_session *session, const int *tokens, int count, int logits_count) {
    forward_cpu(&session->transformer, tokens, count, (int)session->position, logits_count);
    memcpy(session->evaluated + session->position, tokens, (size_t)count * sizeof(int));
    session->batch_count = logits_count;
    session->batch_row = 0;
    session->kept_used |= logits_count > 1;
    session->position += (size_t)count;
    if (session->position > session->used_positions)
        session->used_positions = session->position;
}

// Finds where the end of `text` (`count` tokens) occurred before in `source`, and returns the
// index of the token that followed. `*matched` is the length of the match to improve on.
static int find_continuation(
    const int *text, int count, const int *source, int source_count, int *matched
) {
    enum { LONGEST = 8 };
    int found = -1;
    for (int next = source_count - 1; next > 0 && *matched < LONGEST; next--) {
        int length = 0;
        while (length < LONGEST && length < next && length < count &&
               source[next - 1 - length] == text[count - 1 - length])
            length++;
        if (length > *matched) {
            *matched = length;
            found = next;
        }
    }
    return found;
}

// Fills batch[1..] with a prediction of what follows batch[0], the last sampled token, and
// returns the number of tokens in the batch.
static int predict(rq_session *session, int batch[MAX_DRAFT + 1]) {
    int position = (int)session->position, matched = 0, count = 1;
    size_t limit = (size_t)(session->max_draft < 0 ? default_draft() : session->max_draft);
    // later tokens have no use; as the reply budget fits into the context, neither do they
    // reach beyond its end
    size_t replies = session->max_new_tokens - session->generated_tokens - 1;
    batch[0] = session->next_input_token;
    if (limit > replies)
        limit = replies;
    if (limit == 0)
        return 1;
    // the text ends with a token that has not been evaluated yet; its slot is free
    session->evaluated[position] = batch[0];
    // the conversation must match better than the text that the host named
    const int *source = session->draft_text;
    int source_count = (int)session->draft_text_count;
    int next = find_continuation(session->evaluated, position + 1, source, source_count, &matched);
    int other = find_continuation(session->evaluated, position + 1, session->evaluated,
                                  position + 1, &matched);
    if (other >= 0) {
        next = other;
        source = session->evaluated;
        source_count = position + 1;
    }
    // a single matching token is weak evidence, but one more token costs next to nothing
    if (matched == 1)
        limit = 1;
    while (next >= 0 && next < source_count && count <= (int)limit)
        batch[count++] = source[next++];
    return count;
}

rq_status rq_session_prefill(
    rq_session *session,
    size_t max_tokens,
    size_t *processed_tokens
) {
    if (!processed_tokens)
        return RQ_INVALID_ARGUMENT;
    *processed_tokens = 0;
    if (!session || max_tokens == 0)
        return RQ_INVALID_ARGUMENT;
    if (!session->started)
        return RQ_INVALID_STATE;
    if (session->finished)
        return session->terminal_status;
    if (cancel_flag_get(&session->cancel_requested)) {
        session->finished = 1;
        session->terminal_status = RQ_CANCELLED;
        return RQ_CANCELLED;
    }
    if (session->prefill_position == session->prompt_token_count)
        return RQ_DONE;
    while (*processed_tokens < max_tokens &&
           session->prefill_position < session->prompt_token_count) {
        if (cancel_flag_get(&session->cancel_requested)) {
            session->finished = 1;
            session->terminal_status = RQ_CANCELLED;
            return RQ_CANCELLED;
        }
        // stop where a snapshot is due: at both branches and before the last token
        size_t position = session->prefill_position, last = session->prompt_token_count - 1;
        size_t count = session->prompt_token_count - position;
        size_t shared = session->branches.shared, question = session->branches.question;
        if (position < shared && count > shared - position)
            count = shared - position;
        else if (position < question && count > question - position)
            count = question - position;
        else if (position < last && count > last - position)
            count = last - position;
        if (count > max_tokens - *processed_tokens)
            count = max_tokens - *processed_tokens;
        if (count > MAX_BATCH)
            count = MAX_BATCH;
        evaluate(session, session->prompt_tokens + position, (int)count, position == last);
        session->prefill_position += count;
        *processed_tokens += count;
        if (session->position == shared)
            save_snapshot(session, SNAPSHOT_SHARED);
        else if (session->position == question)
            save_snapshot(session, SNAPSHOT_QUESTION);
        else if (session->position == last)
            save_snapshot(session, SNAPSHOT_PROMPT);
        if (cancel_flag_get(&session->cancel_requested)) {
            session->finished = 1;
            session->terminal_status = RQ_CANCELLED;
            return RQ_CANCELLED;
        }
    }
    if (session->prefill_position == session->prompt_token_count) {
        session->logits_ready = 1;
        return RQ_DONE;
    }
    return RQ_OK;
}

rq_status rq_session_next(
    rq_session *session,
    int *token_id,
    const char **token_text,
    size_t *token_text_length
) {
    if (!session || !token_id || !token_text || !token_text_length)
        return RQ_INVALID_ARGUMENT;
    *token_id = -1;
    *token_text = NULL;
    *token_text_length = 0;
    if (!session->started)
        return RQ_INVALID_STATE;
    if (session->finished)
        return session->terminal_status;
    if (session->prefill_position != session->prompt_token_count)
        return RQ_INVALID_STATE;
    if (cancel_flag_get(&session->cancel_requested)) {
        session->finished = 1;
        session->terminal_status = RQ_CANCELLED;
        return RQ_CANCELLED;
    }
    if (session->generated_tokens >= session->max_new_tokens) {
        session->finished = 1;
        session->terminal_status = RQ_DONE;
        return RQ_DONE;
    }
    if (!session->logits_ready && session->batch_row + 1 < session->batch_count &&
        session->evaluated[session->position - (size_t)(session->batch_count - 1 - session->batch_row)]
            == session->next_input_token) {
        // predicted correctly: its logits have been computed already
        session->batch_row++;
        session->drafted_tokens++;
        session->logits_ready = 1;
    }
    if (!session->logits_ready) {
        int batch[MAX_DRAFT + 1];
        drop_predictions(session);
        if (session->position >= (size_t)session->transformer.config.seq_len) {
            session->finished = 1;
            session->terminal_status = RQ_DONE;
            return RQ_DONE;
        }
        int count = predict(session, batch);
        evaluate(session, batch, count, count);
        if (cancel_flag_get(&session->cancel_requested)) {
            session->finished = 1;
            session->terminal_status = RQ_CANCELLED;
            return RQ_CANCELLED;
        }
        session->logits_ready = 1;
    }
    int next = sample(&session->sampler, session->transformer.state.logits
        + (size_t)session->batch_row * session->transformer.config.vocab_size);
    if (cancel_flag_get(&session->cancel_requested)) {
        session->finished = 1;
        session->terminal_status = RQ_CANCELLED;
        return RQ_CANCELLED;
    }
    session->generated_tokens++;
    if (next < 0 || next >= session->model->tokenizer.vocab_size) {
        session->finished = 1;
        session->terminal_status = RQ_FORMAT_ERROR;
        return RQ_FORMAT_ERROR;
    }
    if ((unsigned int)next == session->model->tokenizer.bos_token_id ||
        (unsigned int)next == session->model->tokenizer.eos_token_id) {
        session->finished = 1;
        session->terminal_status = RQ_DONE;
        return RQ_DONE;
    }
    const char *text = session->model->tokenizer.vocab[next];
    session->next_input_token = next;
    session->logits_ready = 0;
    *token_id = next;
    *token_text = text;
    *token_text_length = strlen(text);
    return RQ_OK;
}

rq_status rq_session_cancel(rq_session *session) {
    if (!session)
        return RQ_INVALID_ARGUMENT;
    cancel_flag_set(&session->cancel_requested, 1);
    return RQ_OK;
}

// ----------------------------------------------------------------------------
// chat loop

#ifndef RUNQ_LIBRARY
void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *cli_user_prompt, char *system_prompt) {
    char *user_prompt = NULL;
    char *rendered_prompt = NULL;
    int num_prompt_tokens = 0;
    int *prompt_tokens = (int *)malloc(transformer->config.seq_len * sizeof(int));
    size_t prompt_token_capacity = transformer->config.seq_len;
    if (!prompt_tokens) {
        fprintf(stderr, "Failed to allocate context-sized token buffer.\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    int user_turn = 1; // user starts
    int next;        // will store the next token in the sequence
    int token;       // stores the current token to feed into the transformer
    int pos = 0;     // position in the sequence
    InferenceStats stats = {0};
    int stats_reported = 1;

    while (1) {
        // if context window is exceeded, clear it
        if (pos >= transformer->config.seq_len) {
            printf("\n(context window full, clearing)\n");
            user_turn = 1;
            pos = 0;
        }

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the user prompt
            if (cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                if (pos > 0) {
                    if (!stats_reported) {
                        if (stats.prefill_end_time == 0.0)
                            stats.prefill_end_time = seconds_now();
                        print_inference_stats(&stats);
                    }
                    break;
                }
                user_prompt = malloc(strlen(cli_user_prompt) + 1);
                if (!user_prompt) {
                    fprintf(stderr, "Failed to allocate CLI prompt.\n");
                    goto cleanup_chat;
                }
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                free(user_prompt);
                user_prompt = read_stdin("\n> ");
                if (!user_prompt) {
                    fprintf(stderr, "Failed to read prompt.\n");
                    goto cleanup_chat;
                }
                // terminate if user enters a blank prompt
                if (!user_prompt[0])
                    break;
            }

            // render user/system prompts into the Qwen3 prompt template schema
            free(rendered_prompt);
            if (pos == 0 && system_prompt)
                rendered_prompt = render_prompt(
                    tokenizer->system_prompt_template, system_prompt, user_prompt);
            else
                rendered_prompt = render_prompt(
                    tokenizer->prompt_template, user_prompt, NULL);
            if (!rendered_prompt) {
                fprintf(stderr, "Failed to render prompt or invalid prompt template.\n");
                goto cleanup_chat;
            }

            // encode the rendered prompt into tokens
            size_t rendered_length = strlen(rendered_prompt) + 1;
            if (rendered_length > prompt_token_capacity) {
                int *grown = realloc(prompt_tokens, rendered_length * sizeof(int));
                if (!grown) {
                    fprintf(stderr, "Failed to grow token buffer.\n");
                    goto cleanup_chat;
                }
                prompt_tokens = grown;
                prompt_token_capacity = rendered_length;
            }
            if (!encode(tokenizer, rendered_prompt, prompt_tokens,
                        prompt_token_capacity, &num_prompt_tokens) ||
                num_prompt_tokens > transformer->config.seq_len) {
                fprintf(stderr, "Prompt exceeds the %d-token context window.\n",
                        transformer->config.seq_len);
                goto cleanup_chat;
            }
            pos = 0; // reset the user index
            user_turn = 0;
            stats = (InferenceStats) {
                .start_time = seconds_now(),
                .prompt_tokens = num_prompt_tokens,
            };
            stats_reported = 0;
            #ifdef USE_VULKAN
            if (num_prompt_tokens > 1 &&
                vulkan_prefill(transformer, prompt_tokens, num_prompt_tokens - 1, 0))
                pos = num_prompt_tokens - 1;
            #endif
        }

        // determine the token to pass into the transformer next
        if (pos < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[pos];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }

        // forward the transformer to get logits for the next token
        int prompt_token = pos < num_prompt_tokens;
        int is_last_prompt_token = pos == num_prompt_tokens - 1;
        float *logits = forward(
            transformer, token, pos++, !prompt_token || is_last_prompt_token);
        if (logits) {
            next = sample(sampler, logits);
            if (is_last_prompt_token && stats.prefill_end_time == 0.0) {
                stats.prefill_end_time = seconds_now();
                stats.first_token_time = stats.prefill_end_time;
                stats.generated_tokens = 1;
            } else if (!prompt_token) {
                stats.generated_tokens++;
            }
        }

        // assistant is responding
        if (pos >= num_prompt_tokens) {
            if (token == tokenizer->bos_token_id || token == tokenizer->eos_token_id) {
                // EOS token ends the assistant turn
                if (stats.prefill_end_time == 0.0)
                    stats.prefill_end_time = seconds_now();
                print_inference_stats(&stats);
                stats_reported = 1;
                printf("\n");
                user_turn = 1;
            } else if (next != tokenizer->bos_token_id && next != tokenizer->eos_token_id) {
                printf("%s", decode(tokenizer, next));
                fflush(stdout);
            }
        }
    }
cleanup_chat:
    free(rendered_prompt);
    free(user_prompt);
    free(prompt_tokens);
}

// ----------------------------------------------------------------------------
// CLI

void error_usage() {
    fprintf(stderr, "Usage:   runq <checkpoint> [options]\n");
    fprintf(stderr, "Example: runq Qwen3-4B.bin -r 1\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1], default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -c <int>    context window size, 0 (default) = max_seq_len\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: chat\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -f <file>   summarize a Windows text file, including multiple lines\n");
    fprintf(stderr, "  -y <string> system prompt in chat mode, default is none\n");
    fprintf(stderr, "  -r <int>    reasoning mode, 0 (default) = no thinking, 1 = thinking\n");
    #ifdef USE_VULKAN
    fprintf(stderr, "  -g <int>    run the whole forward pass on a Vulkan GPU, 1 (default) = on, 0 = CPU only\n");
    fprintf(stderr, "              (VKQ_DEVICE=<index> selects a device, VKQ_VERIFY=1 cross-checks against the CPU)\n");
    #endif
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {
    #if defined(_OPENMP) && !defined(__aarch64__) && !defined(__arm__)
    if (getenv("OMP_NUM_THREADS") == NULL)
        omp_set_num_threads(10);
    #endif
    rq_use_fast_cores();
    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    float temperature = 1.0f;   // 0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    char *prompt = NULL;        // prompt string
    unsigned long long rng_seed = 0; // seed rng with time by default
    char *mode = "chat";        // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode
    char *summary_prompt = NULL;
    int enable_thinking = 0;    // 1 enables thinking
    int ctx_length = 0;         // context length
    int want_vulkan = 1;        // -g 0 disables the Vulkan backend in USE_VULKAN builds

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') { temperature = atof(argv[i + 1]); }
        else if (argv[i][1] == 'p') { topp = atof(argv[i + 1]); }
        else if (argv[i][1] == 's') { rng_seed = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'c') { ctx_length = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'f') {
            char *file_text = read_text_file(argv[i + 1]);
            if (!file_text) {
                fprintf(stderr, "Couldn't read summary input file %s\n", argv[i + 1]);
                return EXIT_FAILURE;
            }
            summary_prompt = build_summary_prompt(file_text);
            free(file_text);
            if (!summary_prompt) {
                fprintf(stderr, "Couldn't allocate summary prompt\n");
                return EXIT_FAILURE;
            }
            prompt = summary_prompt;
        }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else if (argv[i][1] == 'r') { enable_thinking = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'g') { want_vulkan = atoi(argv[i + 1]); }
        else { error_usage(); }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0) temperature = 0;
    if (topp < 0 || 1.0 < topp) topp = 0.9;

    // build the Transformer via the model .bin file
    Transformer transformer;
    build_transformer(&transformer, checkpoint_path, ctx_length);
    #ifdef USE_VULKAN
    if (want_vulkan && !vulkan_enable(&transformer))
        fprintf(stderr, "Vulkan unavailable; using CPU kernels\n");
    #else
    (void)want_vulkan;
    #endif

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    rq_status tokenizer_status = build_tokenizer(
        &tokenizer, checkpoint_path, transformer.config.vocab_size, enable_thinking);
    if (tokenizer_status != RQ_OK) {
        fprintf(stderr, "Couldn't load tokenizer: %s\n", rq_status_message(tokenizer_status));
#ifdef USE_VULKAN
        vkq_shutdown();
#endif
        free_transformer(&transformer);
        free(summary_prompt);
        return EXIT_FAILURE;
    }

    // build the Sampler
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    if (!prompt)
        printf("hidden_size=%d, intermediate_size=%d, num_hidden_layers=%d, num_attention_heads=%d, num_kv_heads=%d, head_dim=%d, ctx_length=%d, vocab_size=%d, shared_classifier=%d, quantization_block_size=%d\n", transformer.config.dim, transformer.config.hidden_dim, transformer.config.n_layers, transformer.config.n_heads, transformer.config.n_kv_heads, transformer.config.head_dim, transformer.config.seq_len, transformer.config.vocab_size, transformer.config.shared_classifier, transformer.config.group_size);

    // run!
    if (strcmp(mode, "generate") == 0) {
        generate(&transformer, &tokenizer, &sampler, prompt);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        error_usage();
    }

    // memory and file handles cleanup
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    #ifdef USE_VULKAN
    vulkan_report();
    vkq_shutdown();
    #endif
    free_transformer(&transformer);
    free(summary_prompt);
    return 0;
}
#endif
