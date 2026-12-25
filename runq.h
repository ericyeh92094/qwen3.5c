#ifndef RUNQ_H
#define RUNQ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RQ_ABI_VERSION 1u

typedef struct rq_model rq_model;
typedef struct rq_session rq_session;

typedef enum rq_status {
    RQ_OK = 0,
    RQ_INVALID_ARGUMENT,
    RQ_IO_ERROR,
    RQ_FORMAT_ERROR,
    RQ_OUT_OF_MEMORY,
    RQ_OVERFLOW,
    RQ_BUSY,
    RQ_INVALID_STATE,
    RQ_CANCELLED,
    RQ_DONE
} rq_status;

typedef enum rq_prompt_format {
    RQ_PROMPT_RAW = 0,
    RQ_PROMPT_CHAT = 1
} rq_prompt_format;

rq_status rq_model_open(
    const char *checkpoint_path,
    int context_length,
    int enable_thinking,
    rq_model **out_model
);
/* Returns RQ_BUSY while any session still refers to the model. */
rq_status rq_model_close(rq_model *model);
int rq_model_context_length(const rq_model *model);

rq_status rq_session_create(
    rq_model *model,
    uint64_t seed,
    float temperature,
    float top_p,
    rq_session **out_session
);
rq_status rq_session_destroy(rq_session *session);
rq_status rq_session_reset(rq_session *session);
rq_status rq_session_start(
    rq_session *session,
    const char *prompt,
    size_t prompt_length,
    const char *system_prompt,
    size_t system_prompt_length,
    rq_prompt_format format,
    size_t max_new_tokens
);
/* Performs at most max_tokens of prefill work; RQ_DONE means prefill is complete. */
rq_status rq_session_prefill(
    rq_session *session,
    size_t max_tokens,
    size_t *processed_tokens
);
/* Returns one generated non-special token; token_text is borrowed until model close. */
rq_status rq_session_next(
    rq_session *session,
    int *token_id,
    const char **token_text,
    size_t *token_text_length
);
/* May be called from a cancellation thread while the session remains alive. */
rq_status rq_session_cancel(rq_session *session);

const char *rq_status_message(rq_status status);

#ifdef __cplusplus
}
#endif

#endif
