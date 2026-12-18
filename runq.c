/* Inference for Qwen-3 Transformer model in pure C, int8 quantized forward pass.
 * Build with -DUSE_VULKAN (see `make vulkan`) to run the whole forward pass, with batched
 * prompt prefill, on a Vulkan compute device. CPU kernels are shared by all builds. */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <limits.h>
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

// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights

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
    float *k; // key (dim,)
    float *v; // value (dim,)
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

void malloc_run_state(RunState* s, Config *p) {
    // we calloc instead of malloc to keep valgrind happy
    int all_heads_dim = p->n_heads * p->head_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int linear_heads = p->linear_n_value_heads;
    int linear_conv_dim = 2 * p->linear_n_key_heads * p->linear_key_head_dim
        + linear_heads * p->linear_value_head_dim;
    int linear_value_dim = linear_heads * p->linear_value_head_dim;

    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(all_heads_dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->xq = (QuantizedTensor) { .q = calloc(all_heads_dim, sizeof(int8_t)), .s = calloc(all_heads_dim / GS, sizeof(float)) };
    s->hq = (QuantizedTensor) { .q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim / GS, sizeof(float)) };
    s->q = calloc(p->version == 2 ? all_heads_dim * 2 : all_heads_dim, sizeof(float));
    s->k_full = calloc(kv_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    int cache_layers = p->version == 2 ? p->n_full_layers : p->n_layers;
    s->key_cache = calloc(cache_layers * (uint64_t)p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc(cache_layers * (uint64_t)p->seq_len * kv_dim, sizeof(float));
    int rotary_dim = p->version == 2 ? p->rope_dim : p->head_dim;
    int rotary_half = rotary_dim / 2;
    s->rope_cos = calloc((uint64_t)p->seq_len * rotary_half, sizeof(float));
    s->rope_sin = calloc((uint64_t)p->seq_len * rotary_half, sizeof(float));
    s->attention_scale = 1.0f / sqrtf((float)p->head_dim);
    if (p->version == 2) {
        s->q_gate = calloc(all_heads_dim, sizeof(float));
        s->linear_qkv = calloc(linear_conv_dim, sizeof(float));
        s->linear_z = calloc(linear_value_dim, sizeof(float));
        s->linear_b = calloc(linear_heads, sizeof(float));
        s->linear_a = calloc(linear_heads, sizeof(float));
        s->linear_conv_state = calloc(
            p->n_linear_layers * (uint64_t)linear_conv_dim * (p->linear_conv_kernel_dim - 1),
            sizeof(float));
        s->linear_recurrent_state = calloc(
            p->n_linear_layers * (uint64_t)linear_heads * p->linear_key_head_dim * p->linear_value_head_dim,
            sizeof(float));
    }

    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->hb || !s->hb2 || !s->q || !s->k_full || !s->att ||
        !s->logits || !s->key_cache || !s->value_cache ||
        !s->rope_cos || !s->rope_sin ||
        (p->version == 2 && (!s->q_gate || !s->linear_qkv || !s->linear_z ||
        !s->linear_b || !s->linear_a || !s->linear_conv_state || !s->linear_recurrent_state))) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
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
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->hq.q);
    free(s->hq.s);
    free(s->q);
    free(s->k_full);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
    free(s->q_gate);
    free(s->linear_qkv);
    free(s->linear_z);
    free(s->linear_b);
    free(s->linear_a);
    free(s->linear_conv_state);
    free(s->linear_recurrent_state);
    free(s->rope_cos);
    free(s->rope_sin);
}

// ----------------------------------------------------------------------------
// Quantization functions

void dequantize(QuantizedTensor *qx, float *x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = qx->q[i] * qx->s[i / GS];
}

void quantize(QuantizedTensor *qx, float *x, int n) {
    for (int group = 0; group < n / GS; group++) {
        // find the max absolute value in the current group
        float wmax = 0;
        for (int i = 0; i < GS; i++) {
            float val = fabs(x[group * GS + i]);
            if (val > wmax)
                wmax = val;
        }

        // calculate and write the scaling factor
        float scale = wmax == 0.0f ? 1.0f : wmax / 127.0f;
        qx->s[group] = scale;

        // calculate and write the quantized values
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale; // scale
            int8_t quantized = (int8_t) round(quant_value); // round and clamp
            qx->q[group * GS + i] = quantized;
        }
    }
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));

    for (int i = 0; i < n; i++) {
        // map quantized int8 values
        res[i].q = (int8_t*)*ptr;
        *ptr = (int8_t*)*ptr + size_each;
        // map scale factors
        res[i].s = (float*)*ptr;
        *ptr = (float*)*ptr + size_each / GS;
    }
    return res;
}

void memory_map_weights(TransformerWeights *w, Config *p, void *ptr) {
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
    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);
    w->token_embedding_table = NULL;

    if (p->version == 1) {
        w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * p->head_dim));
        w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * p->head_dim));
        w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * p->head_dim));
        w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * p->head_dim) * p->dim);
    } else {
        int linear_conv_dim = 2 * p->linear_n_key_heads * p->linear_key_head_dim
            + p->linear_n_value_heads * p->linear_value_head_dim;
        w->wq = init_quantized_tensors(&ptr, p->n_full_layers, p->dim * (p->n_heads * p->head_dim * 2));
        w->wk = init_quantized_tensors(&ptr, p->n_full_layers, p->dim * (p->n_kv_heads * p->head_dim));
        w->wv = init_quantized_tensors(&ptr, p->n_full_layers, p->dim * (p->n_kv_heads * p->head_dim));
        w->wo = init_quantized_tensors(&ptr, p->n_full_layers, (p->n_heads * p->head_dim) * p->dim);
        w->linear_qkv = init_quantized_tensors(&ptr, p->n_linear_layers, p->dim * linear_conv_dim);
        w->linear_z = init_quantized_tensors(
            &ptr, p->n_linear_layers, p->dim * (p->linear_n_value_heads * p->linear_value_head_dim));
        w->linear_b = init_quantized_tensors(&ptr, p->n_linear_layers, p->dim * p->linear_n_value_heads);
        w->linear_a = init_quantized_tensors(&ptr, p->n_linear_layers, p->dim * p->linear_n_value_heads);
        w->linear_conv = init_quantized_tensors(
            &ptr, p->n_linear_layers, linear_conv_dim * p->linear_conv_kernel_dim);
        w->linear_out = init_quantized_tensors(
            &ptr, p->n_linear_layers,
            (p->linear_n_value_heads * p->linear_value_head_dim) * p->dim);
    }

    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = p->shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

void read_checkpoint(char *checkpoint, Config *config, TransformerWeights* weights, float** data, ssize_t* file_size, int ctx_length) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open checkpoint %s\n", checkpoint); exit(EXIT_FAILURE); }

    #if defined _WIN32
        _fseeki64(file, 0, SEEK_END); // move file pointer to end of file
        *file_size = _ftelli64(file); // get the file size, in bytes
    #else
        fseek(file, 0, SEEK_END); // move file pointer to end of file
        *file_size = ftell(file); // get the file size, in bytes
    #endif

    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    fclose(file);

    // checkpoint format is 256-byte header, and then the model weights

    memcpy(config, *data, sizeof(Config));
    if (config->magic_number != 0x616a6331) { fprintf(stderr, "File %s is not a qwen3.c checkpoint\n", checkpoint); exit(EXIT_FAILURE); }
    if (config->version != 1 && config->version != 2) {
        fprintf(stderr, "Checkpoint %s is version %d; this runtime supports versions 1 and 2\n",
                checkpoint, config->version);
        exit(EXIT_FAILURE);
    }
    if (config->dim <= 0 || config->n_layers <= 0 || config->vocab_size <= 0 ||
        config->group_size <= 0 || config->dim % config->group_size != 0 ||
        config->head_dim <= 0 || config->n_heads <= 0 || config->n_kv_heads <= 0) {
        fprintf(stderr, "Checkpoint %s has invalid model dimensions\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    if (config->version == 2 &&
        (config->n_full_layers <= 0 || config->n_linear_layers <= 0 ||
         config->n_full_layers + config->n_linear_layers != config->n_layers ||
         config->n_layers > 32 || config->linear_n_key_heads <= 0 ||
         config->linear_n_value_heads <= 0 ||
         config->linear_n_value_heads % config->linear_n_key_heads != 0 ||
         config->linear_key_head_dim <= 0 || config->linear_value_head_dim <= 0 ||
         config->linear_conv_kernel_dim < 2 ||
         config->rope_dim <= 0 || config->rope_dim > config->head_dim ||
         config->rope_dim % 2 != 0)) {
        fprintf(stderr, "Checkpoint %s has invalid Qwen3.5 dimensions\n", checkpoint);
        exit(EXIT_FAILURE);
    }

    if (ctx_length != 0 && ctx_length <= config->seq_len)
        config->seq_len = ctx_length;

    GS = config->group_size; // set as global, as it will be used in many places

    void *weights_ptr = ((char *)*data) + 256; // skip the header (256 bytes)
    memory_map_weights(weights, config, weights_ptr);
}

void build_transformer(Transformer *t, char *checkpoint_path, int ctx_length) {
    memset(t, 0, sizeof(Transformer));
    t->data = MAP_FAILED;
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->data, &t->file_size, ctx_length);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer *t) {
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

void rmsnorm(float *o, float *x, float *weight, int size, float eps, int zero_centered) {
    // calculate sum of squares
    float ss = 0;
    for (int j = 0; j < size; j++)
        ss += x[j] * x[j];

    ss = 1.0f / sqrtf((ss / size) + eps);

    // normalize and scale
    for (int j = 0; j < size; j++)
        o[j] = (weight[j] + (zero_centered ? 1.0f : 0.0f)) * (ss * x[j]);
}

void softmax(float *x, int size) {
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

static inline float matmul_row(QuantizedTensor *x, QuantizedTensor *w, int n, int row) {
    float val = 0;
    int in = row * n;

    for (int j = 0; j <= n - GS; j += GS) {
        int32_t ival = 0;
        int k = 0;
        #if defined(__AVX2__) || defined(_M_AVX2)
        __m256i sum = _mm256_setzero_si256();
        for (; k <= GS - 16; k += 16) {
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
        for (; k <= GS - 16; k += 16) {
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
        for (; k < GS; k++)
            ival += x->q[j + k] * w->q[in + j + k];

        val += ((float) ival) * w->s[(in + j) / GS] * x->s[j / GS];
    }
    return val;
}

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

void matmul(float *xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    int i;
    #pragma omp parallel for if(d >= 256) schedule(static)
    for (i = 0; i < d; i++) {
        xout[i] = matmul_row(x, w, n, i);
    }
}

void matmul_batch(
    QuantizedTensor *x, int n, int count,
    float **outputs, QuantizedTensor **weights, const int *dimensions
) {
    int rows = 0;
    for (int projection = 0; projection < count; projection++)
        if (dimensions[projection] > rows)
            rows = dimensions[projection];

    int row;
    #pragma omp parallel for if(rows >= 256) schedule(static)
    for (row = 0; row < rows; row++) {
        for (int projection = 0; projection < count; projection++) {
            if (row < dimensions[projection])
                outputs[projection][row] = matmul_row(
                    x, weights[projection], n, row);
        }
    }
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

float *forward_cpu(Transformer *transformer, int token, int pos, int compute_logits) {
    Config *p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int all_heads_dim = p->n_heads * p->head_dim;
    int full_layer = 0;
    int linear_layer = 0;
    float norm_eps = p->version == 2 ? 1e-6f : 1e-6f;

    if (p->version == 2 && pos == 0) {
        int conv_dim = 2 * p->linear_n_key_heads * p->linear_key_head_dim
            + p->linear_n_value_heads * p->linear_value_head_dim;
        memset(s->linear_conv_state, 0, p->n_linear_layers * (size_t)conv_dim
            * (p->linear_conv_kernel_dim - 1) * sizeof(float));
        memset(s->linear_recurrent_state, 0,
            p->n_linear_layers * (size_t)p->linear_n_value_heads
            * p->linear_key_head_dim * p->linear_value_head_dim * sizeof(float));
    }

    for (int i = 0; i < p->dim; i++) {
        int embedding_offset = token * p->dim + i;
        s->x[i] = w->q_tokens->q[embedding_offset] * w->q_tokens->s[embedding_offset / GS];
    }

    // forward all the layers
    for (int l = 0; l < p->n_layers; l++) {
        // save key,value at this time step (pos) to our kv cache
        uint64_t loff = (p->version == 2 ? full_layer : l)
            * (uint64_t)p->seq_len * kv_dim;

        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // attention rmsnorm
        rmsnorm(s->xb, s->x, w->rms_att_weight + l * p->dim, p->dim,
                norm_eps, p->version == 2);
        quantize(&s->xq, s->xb, p->dim);

        if (p->version == 2 && !(p->full_attention_mask & (1u << l))) {
            int li = linear_layer++;
            int conv_dim = 2 * p->linear_n_key_heads * p->linear_key_head_dim
                + p->linear_n_value_heads * p->linear_value_head_dim;
            int key_dim = p->linear_n_key_heads * p->linear_key_head_dim;
            int value_dim = p->linear_n_value_heads * p->linear_value_head_dim;

            float *linear_outputs[] = {
                s->linear_qkv, s->linear_z, s->linear_b, s->linear_a
            };
            QuantizedTensor *linear_weights[] = {
                w->linear_qkv + li, w->linear_z + li,
                w->linear_b + li, w->linear_a + li
            };
            int linear_dimensions[] = {
                conv_dim, value_dim,
                p->linear_n_value_heads, p->linear_n_value_heads
            };
            matmul_batch(&s->xq, p->dim, 4,
                         linear_outputs, linear_weights, linear_dimensions);

            int kernel = p->linear_conv_kernel_dim;
            uint64_t conv_base = li * (uint64_t)conv_dim * (kernel - 1);
            for (int c = 0; c < conv_dim; c++) {
                float *state = s->linear_conv_state + conv_base + c * (kernel - 1);
                QuantizedTensor *conv = w->linear_conv + li;
                int weight_offset = c * kernel;
                float value = 0.0f;
                for (int d = 0; d < kernel - 1; d++)
                    value += state[d] * conv->q[weight_offset + d]
                        * conv->s[(weight_offset + d) / GS];
                value += s->linear_qkv[c] * conv->q[weight_offset + kernel - 1]
                    * conv->s[(weight_offset + kernel - 1) / GS];
                memmove(state, state + 1, (kernel - 2) * sizeof(float));
                state[kernel - 2] = s->linear_qkv[c];
                s->linear_qkv[c] = silu(value);
            }

            float *query = s->linear_qkv;
            float *key = query + key_dim;
            float *value = key + key_dim;
            for (int h = 0; h < p->linear_n_key_heads; h++)
                l2_normalize(query + h * p->linear_key_head_dim, p->linear_key_head_dim);
            for (int h = 0; h < p->linear_n_key_heads; h++)
                l2_normalize(key + h * p->linear_key_head_dim, p->linear_key_head_dim);

            uint64_t state_base = li * (uint64_t)p->linear_n_value_heads
                * p->linear_key_head_dim * p->linear_value_head_dim;
            int value_per_key = p->linear_n_value_heads / p->linear_n_key_heads;
            int h;
            #pragma omp parallel for schedule(static)
            for (h = 0; h < p->linear_n_value_heads; h++) {
                float *q = query + (h / value_per_key) * p->linear_key_head_dim;
                float *k = key + (h / value_per_key) * p->linear_key_head_dim;
                float *v = value + h * p->linear_value_head_dim;
                float *state = s->linear_recurrent_state + state_base
                    + h * (uint64_t)p->linear_key_head_dim * p->linear_value_head_dim;
                float decay_input = -expf(w->linear_A_log[li * p->linear_n_value_heads + h])
                    * softplusf(s->linear_a[h] + w->linear_dt_bias[li * p->linear_n_value_heads + h]);
                float decay = expf(decay_input);
                float beta = sigmoidf_fast(s->linear_b[h]);
                for (int d = 0; d < p->linear_value_head_dim; d++) {
                    float memory = 0.0f;
                    for (int i = 0; i < p->linear_key_head_dim; i++)
                        memory += state[i * p->linear_value_head_dim + d] * k[i];
                    float delta = (v[d] - memory) * beta;
                    float output = 0.0f;
                    for (int i = 0; i < p->linear_key_head_dim; i++) {
                        float *cell = state + i * p->linear_value_head_dim + d;
                        *cell = *cell * decay + k[i] * delta;
                        output += *cell * q[i] / sqrtf((float)p->linear_key_head_dim);
                    }
                    v[d] = output;
                }

                float mean_square = 0.0f;
                for (int d = 0; d < p->linear_value_head_dim; d++)
                    mean_square += v[d] * v[d];
                float norm_scale = 1.0f / sqrtf(mean_square / p->linear_value_head_dim + norm_eps);
                for (int d = 0; d < p->linear_value_head_dim; d++) {
                    v[d] *= norm_scale * w->linear_norm_weights[
                        li * p->linear_value_head_dim + d];
                    v[d] *= silu(s->linear_z[h * p->linear_value_head_dim + d]);
                }
            }
            quantize(&s->hq, value, value_dim);
            matmul(s->xb, &s->hq, w->linear_out + li, value_dim, p->dim);
        } else {
            int fl = p->version == 1 ? l : full_layer++;
            float *attention_outputs[] = { s->q, s->k_full, s->v };
            QuantizedTensor *attention_weights[] = {
                w->wq + fl, w->wk + fl, w->wv + fl
            };
            int attention_dimensions[] = {
                p->version == 2 ? all_heads_dim * 2 : all_heads_dim,
                kv_dim, kv_dim
            };
            matmul_batch(&s->xq, p->dim, 3,
                         attention_outputs, attention_weights, attention_dimensions);
            if (p->version == 2) {
                for (int h = 0; h < p->n_heads; h++) {
                    memcpy(s->q + h * p->head_dim,
                           s->q + h * p->head_dim * 2, p->head_dim * sizeof(float));
                    memcpy(s->q_gate + h * p->head_dim,
                           s->q + h * p->head_dim * 2 + p->head_dim, p->head_dim * sizeof(float));
                }
            }

            for (int h = 0; h < p->n_heads; h++) {
                float *q = s->q + h * p->head_dim;
                rmsnorm(q, q, w->q_norm_weights + fl * p->head_dim, p->head_dim,
                        norm_eps, p->zero_centered_norm);
                rope(q, p->head_dim, p->version == 2 ? p->rope_dim : p->head_dim,
                     pos, s->rope_cos, s->rope_sin, p->seq_len);
            }
            s->k = s->key_cache + loff + pos * kv_dim;
            for (int h = 0; h < p->n_kv_heads; h++) {
                float *k = s->k_full + h * p->head_dim;
                rmsnorm(k, k, w->k_norm_weights + fl * p->head_dim, p->head_dim,
                        norm_eps, p->zero_centered_norm);
                rope(k, p->head_dim, p->version == 2 ? p->rope_dim : p->head_dim,
                     pos, s->rope_cos, s->rope_sin, p->seq_len);
                memcpy(s->k + h * p->head_dim, k, p->head_dim * sizeof(float));
            }

            int h;
            #pragma omp parallel for schedule(static)
            for (h = 0; h < p->n_heads; h++) {
                float *q = s->q + h * p->head_dim;
                float *att = s->att + h * p->seq_len;
                for (int t = 0; t <= pos; t++) {
                    float *k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * p->head_dim;
                    att[t] = dot_f32(q, k, p->head_dim) * s->attention_scale;
                }
                softmax(att, pos + 1);
                float *xb = s->xb + h * p->head_dim;
                memset(xb, 0, p->head_dim * sizeof(float));
                for (int t = 0; t <= pos; t++) {
                    float *v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * p->head_dim;
                    weighted_sum_f32(xb, v, att[t], p->head_dim);
                }
                if (p->version == 2) {
                    for (int i = 0; i < p->head_dim; i++)
                        xb[i] *= sigmoidf_fast(s->q_gate[h * p->head_dim + i]);
                }
            }
            quantize(&s->xq, s->xb, all_heads_dim);
            matmul(s->xb, &s->xq, w->wo + fl, all_heads_dim, p->dim);
        }

        // residual connection back into s->x
        for (int i = 0; i < p->dim; i++)
            s->x[i] += s->xb[i];

        // ffn rmsnorm
        rmsnorm(s->xb, s->x, w->rms_ffn_weight + l * p->dim, p->dim,
                norm_eps, p->zero_centered_norm);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        quantize(&s->xq, s->xb, p->dim);
        float *ffn_outputs[] = { s->hb, s->hb2 };
        QuantizedTensor *ffn_weights[] = { w->w1 + l, w->w3 + l };
        int ffn_dimensions[] = { p->hidden_dim, p->hidden_dim };
        matmul_batch(&s->xq, p->dim, 2, ffn_outputs, ffn_weights, ffn_dimensions);

        // SwiGLU non-linearity
        // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
        for (int i = 0; i < p->hidden_dim; i++)
            s->hb[i] = silu(s->hb[i]) * s->hb2[i];

        // final matmul to get the output of the ffn
        quantize(&s->hq, s->hb, p->hidden_dim);
        matmul(s->xb, &s->hq, w->w2 + l, p->hidden_dim, p->dim);

        // residual connection
        for (int i = 0; i < p->dim; i++)
            s->x[i] += s->xb[i];
    }

    if (!compute_logits)
        return NULL;

    rmsnorm(s->x, s->x, w->rms_final_weight, p->dim, norm_eps, p->zero_centered_norm);
    quantize(&s->xq, s->x, p->dim);
    matmul(s->logits, &s->xq, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

// ----------------------------------------------------------------------------
// Vulkan engine: the whole forward pass on the GPU (see vulkan_backend.h)

#ifdef USE_VULKAN
static int use_vulkan = 0;
static int vulkan_verify = 0;           // VKQ_VERIFY=1 cross-checks every decoded token on the CPU
static long verify_steps, verify_top1_match;
static float verify_max_diff, verify_max_logit;

static VkqTensor **vulkan_upload_array(QuantizedTensor *t, int count, uint64_t n_each, size_t *bytes) {
    VkqTensor **result = calloc(count > 0 ? count : 1, sizeof(*result));
    if (!result)
        return NULL;
    for (int i = 0; i < count; i++) {
        result[i] = vkq_upload(t[i].q, t[i].s, n_each);
        if (!result[i]) {
            free(result);
            return NULL;
        }
        *bytes += n_each + n_each / GS * sizeof(float);
    }
    return result;
}

static void vulkan_embed(Transformer *t, int token, float *out) {
    QuantizedTensor *table = t->weights.q_tokens;
    for (int i = 0; i < t->config.dim; i++) {
        uint64_t index = (uint64_t)token * t->config.dim + i;
        out[i] = table->q[index] * table->s[index / GS];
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
    if (vkq_init(GS) != 0) {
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
    d.rope_dim = p->rope_dim; d.seq_len = p->seq_len; d.group_size = GS;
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
        do { if (ok && !(d.field = vulkan_upload_array(src, count, n_each, &bytes))) ok = 0; } while (0)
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
        uint64_t row_bytes = (uint64_t)p->dim + (uint64_t)p->dim / GS * sizeof(float);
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
                d.wcls[c] = vkq_upload(w->wcls->q + row0 * p->dim, w->wcls->s + row0 * p->dim / GS,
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
                forward_cpu(t, tokens[done + i], pos0 + done + i, 0);
        done += batch;
    }
    free(embeddings);
    return 1;
}
#endif

float *forward(Transformer *transformer, int token, int pos, int compute_logits) {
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
        float *cpu_logits = forward_cpu(transformer, token, pos, compute_logits);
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
    return forward_cpu(transformer, token, pos, compute_logits);
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char **vocab;
    float *merge_scores;
    int *token_index;
    int token_index_capacity;
    int vocab_size;
    unsigned int max_token_length;
    unsigned int bos_token_id;
    unsigned int eos_token_id;
    char prompt_template[1024];
    char system_prompt_template[1024];
} Tokenizer;

uint32_t token_hash(const char *str) {
    uint32_t hash = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        hash ^= *p;
        hash *= 16777619u;
    }
    return hash;
}

int token_lookup(Tokenizer *t, const char *str) {
    if (!t->token_index_capacity)
        return -1;
    unsigned int slot = token_hash(str) & (t->token_index_capacity - 1);
    for (int probe = 0; probe < t->token_index_capacity; probe++) {
        int id = t->token_index[slot];
        if (id < 0)
            return -1;
        if (strcmp(str, t->vocab[id]) == 0)
            return id;
        slot = (slot + 1) & (t->token_index_capacity - 1);
    }
    return -1;
}

void load_prompt_template(char *checkpoint_path, char *out_template, int with_system_prompt, int enable_thinking) {
    char prompt_path[1024];

    strcpy(prompt_path, checkpoint_path);
    if (with_system_prompt)
        strcat(prompt_path, enable_thinking ? ".template.with-system-and-thinking" : ".template.with-system");
    else
        strcat(prompt_path, enable_thinking ? ".template.with-thinking" : ".template");

    memset(out_template, 0, 1024);
    FILE *file = fopen(prompt_path, "rb");
    if (!file) { fprintf(stderr, "Couldn't load prompt template %s\n", prompt_path); exit(EXIT_FAILURE); }
    fread(out_template, 1024, 1, file);
    fclose(file);
}

void build_tokenizer(Tokenizer *t, char *checkpoint_path, int vocab_size, int enable_thinking) {
    char tokenizer_path[1024];

    strcpy(tokenizer_path, checkpoint_path);
    strcat(tokenizer_path, ".tokenizer");

    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char **)malloc(vocab_size * sizeof(char *));
    t->merge_scores = (float *)malloc(vocab_size * sizeof(float));

    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "Couldn't load tokenizer model %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    fread(&t->max_token_length, sizeof(int), 1, file);
    fread(&t->bos_token_id, sizeof(int), 1, file);
    fread(&t->eos_token_id, sizeof(int), 1, file);

    int len;

    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->merge_scores + i, sizeof(float), 1, file) != 1) {
            t->vocab[i] = (char *)malloc(1);
            t->vocab[i][0] = 0; // add the string terminating token
        } else {
            fread(&len, sizeof(int), 1, file);
            t->vocab[i] = (char *)malloc(len + 1);
            fread(t->vocab[i], 1, len, file);
            t->vocab[i][len] = 0; // add the string terminating token
        }
    }
    fclose(file);

    t->token_index_capacity = 1;
    while (t->token_index_capacity < vocab_size * 2)
        t->token_index_capacity *= 2;
    t->token_index = malloc(t->token_index_capacity * sizeof(int));
    for (int i = 0; i < t->token_index_capacity; i++)
        t->token_index[i] = -1;
    for (int id = 0; id < vocab_size; id++) {
        unsigned int slot = token_hash(t->vocab[id]) & (t->token_index_capacity - 1);
        while (t->token_index[slot] >= 0)
            slot = (slot + 1) & (t->token_index_capacity - 1);
        t->token_index[slot] = id;
    }

    load_prompt_template(checkpoint_path, t->prompt_template, 0, enable_thinking);
    load_prompt_template(checkpoint_path, t->system_prompt_template, 1, enable_thinking);
}

void free_tokenizer(Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->merge_scores);
    free(t->token_index);
}

char *decode(Tokenizer *t, int token) {
    return t->vocab[token];
}

int encode(Tokenizer *t, char *text, int *tokens, int token_capacity, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char *str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    char special_token[64 + 1];

    // start at 0 tokens
    *n_tokens = 0;

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != 0; c++) {
        int id, found_special_token = 0;

        // set the buffer to the current byte
        str_buffer[0] = *c;
        str_buffer[1] = 0;

        // special tokens begin with < and end with >. If we find a substring beginning with <
        // and ending with > and there's a token in the vocab for it, use that instead of parsing into
        // shorter tokens
        if (*c == '<') {
          int end_of_token_pos = -1;
          found_special_token = 0;
          for (int k = 0; *c != 0 && k < 64; k++) {
              if (c[k] == '>') {
                  end_of_token_pos = k;
                  break;
              }
          }

          if (end_of_token_pos != -1) {
              strncpy(special_token, c, end_of_token_pos + 1);
              special_token[end_of_token_pos + 1] = 0;

              id = token_lookup(t, special_token);
              if (id != -1) {
                  c += end_of_token_pos;
                  found_special_token = 1;
              }
          }
        }

        // not a special token, just look up the single character
        if (!found_special_token)
            id = token_lookup(t, str_buffer);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            if (*n_tokens >= token_capacity) {
                free(str_buffer);
                return 0;
            }
            tokens[(*n_tokens)++] = id;
        } else {
            printf("Warning: unknown character code point %d in input, skipping.\n", *str_buffer);
        }
    }

    // merge the best consecutive pair each iteration
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i = 0; i < (*n_tokens - 1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = token_lookup(t, str_buffer);

            if (id != -1 && t->merge_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->merge_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1)
            break; // we couldn't find any more pairs to merge, so we're done

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++)
            tokens[i] = tokens[i + 1];

        (*n_tokens)--; // token length decreased
    }

    free(str_buffer);
    return 1;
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

int sample_argmax(float *probabilities, int n) {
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

int sample_mult(float *probabilities, int n, float coin) {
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

int compare(const void *a, const void *b) {
    ProbIndex *a_ = (ProbIndex *) a;
    ProbIndex *b_ = (ProbIndex *) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin) {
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

void build_sampler(Sampler *sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler *sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler *sampler, float *logits) {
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

char *render_prompt(const char *template, const char *first, const char *second) {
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

    int replacement_count = second ? 2 : 1;
    if ((int)placeholders < replacement_count)
        return NULL;
    if (strlen(template) > SIZE_MAX - first_len - second_len - 1)
        return NULL;
    size_t capacity = strlen(template) + first_len + second_len + 1;
    char *out = malloc(capacity);
    if (!out)
        return NULL;
    if (second)
        snprintf(out, capacity, template, first, second);
    else
        snprintf(out, capacity, template, first);
    return out;
}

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

// ----------------------------------------------------------------------------
// chat loop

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
    build_tokenizer(&tokenizer, checkpoint_path, transformer.config.vocab_size, enable_thinking);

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
