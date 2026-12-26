/* Writes every generated token id and its full logits as raw bytes. compare_reference.sh
 * builds this once against librunq.a and once around an older, pre-library runq.c. */
#ifdef REFERENCE_SOURCE
#define main reference_main
#include REFERENCE_SOURCE
#undef main
#else
#include "../runq.h"
#include "fixture.h"
#include <stdlib.h>
#endif

static void dump(FILE *out, int token, const float *logits, int vocab) {
    fwrite(&token, sizeof(token), 1, out);
    fwrite(logits, sizeof(*logits), (size_t)vocab, out);
}

int main(int argc, char **argv) {
#ifndef REFERENCE_SOURCE
    if (argc == 4 && strcmp(argv[1], "--fixture") == 0)
        return fixture_write(argv[2], atoi(argv[3])) ? 0 : 1;
#endif
#ifdef REFERENCE_SOURCE
    /* token ids of standard input, for comparison with another tokenizer */
    if (argc == 4 && strcmp(argv[1], "--encode") == 0) {
        static char text[1 << 20];
        static int ids[(1 << 20) + 3];
        Tokenizer tokenizer;
        int count = 0;
        text[fread(text, 1, sizeof(text) - 1, stdin)] = '\0';
        build_tokenizer(&tokenizer, argv[2], atoi(argv[3]), 0);
        if (!encode(&tokenizer, text, ids, (int)strlen(text) + 3, &count))
            return 1;
        return fwrite(ids, sizeof(int), (size_t)count, stdout) != (size_t)count;
    }
#endif
    if (argc != 6) {
        fprintf(stderr, "usage: %s CHECKPOINT CONTEXT PROMPT MAX_NEW OUTPUT\n", argv[0]);
        return 2;
    }
    int context = atoi(argv[2]), max_new = atoi(argv[4]), generated = 0;
    FILE *out = fopen(argv[5], "wb");
    if (!out)
        return 1;
#ifdef REFERENCE_SOURCE
    Transformer model;
    Tokenizer tokenizer;
    memset(&model, 0, sizeof(model));
    build_transformer(&model, argv[1], context);
    build_tokenizer(&tokenizer, argv[1], model.config.vocab_size, 0);
    int capacity = (int)strlen(argv[3]) + 3, count = 0, pos = 0;
    int *tokens = malloc((size_t)capacity * sizeof(int));
    if (!encode(&tokenizer, argv[3], tokens, capacity, &count))
        return 1;
    float *logits = NULL;
    for (; pos < count; pos++)
        logits = forward(&model, tokens[pos], pos, pos == count - 1);
    while (generated < max_new) {
        int token = sample_argmax(logits, model.config.vocab_size);
        if (token == (int)tokenizer.bos_token_id || token == (int)tokenizer.eos_token_id)
            break;
        dump(out, token, logits, model.config.vocab_size);
        if (++generated < max_new)
            logits = forward(&model, token, pos++, 1);
    }
#else
    rq_model *model;
    rq_session *session;
    rq_status status = rq_model_open(argv[1], context, 0, &model);
    if (status == RQ_OK)
        status = rq_session_create(model, 1, 0.0f, 1.0f, &session);
    if (status == RQ_OK)
        status = rq_session_start(session, argv[3], strlen(argv[3]), NULL, 0,
                                  RQ_PROMPT_RAW, (size_t)max_new);
    size_t length;
    while (status == RQ_OK)
        status = rq_session_prefill(session, 4, &length);
    if (status != RQ_DONE) {
        fprintf(stderr, "library run failed: %s\n", rq_status_message(status));
        return 1;
    }
    int token;
    const char *text;
    while (rq_session_next(session, &token, &text, &length) == RQ_OK) {
        const float *logits;
        size_t vocab;
        if (rq_session_logits(session, &logits, &vocab) != RQ_OK)
            return 1;
        dump(out, token, logits, (int)vocab);
        generated++;
    }
    rq_session_destroy(session);
    rq_model_close(model);
#endif
    fprintf(stderr, "%d tokens\n", generated);
    return fclose(out) != 0 || generated == 0;
}
