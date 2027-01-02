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
    RQ_DONE,
    RQ_CONTEXT_OVERFLOW
} rq_status;

typedef enum rq_prompt_format {
    RQ_PROMPT_RAW = 0,
    RQ_PROMPT_CHAT = 1
} rq_prompt_format;

typedef enum rq_role {
    RQ_ROLE_SYSTEM = 0,
    RQ_ROLE_USER = 1,
    RQ_ROLE_ASSISTANT = 2,
    RQ_ROLE_TOOL = 3 /* the result of a tool that the preceding reply asked for */
} rq_role;

typedef struct rq_message {
    rq_role role;
    const char *content;
    size_t length;
} rq_message;

/* Callers set struct_size to sizeof the struct before passing it in. */
typedef struct rq_model_info {
    size_t struct_size;
    uint32_t abi_version;
    int checkpoint_version;
    int vocab_size;
    int context_length;
    uint64_t mapped_bytes;  /* checkpoint size; read-only file mapping */
    uint64_t session_bytes; /* heap reserved by each session, excluding prompt tokens */
    uint64_t heap_bytes;    /* approximate heap used by the model's tokenizer */
} rq_model_info;

typedef struct rq_progress {
    size_t struct_size;
    size_t prompt_tokens;
    size_t prefilled_tokens;
    size_t generated_tokens;
    size_t reused_tokens; /* of the prompt, taken over from earlier work; part of prefilled_tokens */
    size_t drafted_tokens; /* generated tokens that were predicted correctly */
} rq_progress;

/* Model and session calls belong to one owner thread, except rq_session_cancel.
 * context_length 0 selects the checkpoint maximum; larger values are rejected. */
rq_status rq_model_open(
    const char *checkpoint_path,
    int context_length,
    int enable_thinking,
    rq_model **out_model
);
/* Returns RQ_BUSY while any session still refers to the model. */
rq_status rq_model_close(rq_model *model);
int rq_model_context_length(const rq_model *model);
rq_status rq_model_get_info(const rq_model *model, rq_model_info *info);
/* Counts tokens after template rendering, exactly as rq_session_start would. */
rq_status rq_model_count_tokens(
    rq_model *model,
    const char *prompt,
    size_t prompt_length,
    const char *system_prompt,
    size_t system_prompt_length,
    rq_prompt_format format,
    size_t *token_count
);

rq_status rq_session_create(
    rq_model *model,
    uint64_t seed,
    float temperature,
    float top_p,
    rq_session **out_session
);
rq_status rq_session_destroy(rq_session *session);
/* Clears the KV, convolution and recurrent state, RNG, prompt and cancellation, including
 * everything kept for reuse. Starting a prompt does not need it. */
rq_status rq_session_reset(rq_session *session);
/* Ends the previous prompt and drops a cancellation requested earlier. If the new prompt
 * starts with the same tokens, their evaluation is reused; the results are the same as
 * without. For models with recurrent state that works from the end of the previous sequence,
 * from just before the end of the previous prompt, from the end of its last question, which
 * is where the next question of a conversation parts from it, and from the end of a system
 * message.
 * RQ_CONTEXT_OVERFLOW means the prompt plus max_new_tokens does not fit.
 * Control tokens written in the prompt are interpreted; use rq_session_start_chat for
 * untrusted text. */
rq_status rq_session_start(
    rq_session *session,
    const char *prompt,
    size_t prompt_length,
    const char *system_prompt,
    size_t system_prompt_length,
    rq_prompt_format format,
    size_t max_new_tokens
);
/* Performs at most max_tokens of prefill work; RQ_DONE means prefill is complete. Up to 8
 * tokens are evaluated together, which takes much less time than one by one. A cancellation
 * is noticed between such groups. */
rq_status rq_session_prefill(
    rq_session *session,
    size_t max_tokens,
    size_t *processed_tokens
);
/* Returns one generated token, or RQ_DONE at an end token or the token budget.
 * token_text is borrowed until model close and may be a partial UTF-8 sequence. */
rq_status rq_session_next(
    rq_session *session,
    int *token_id,
    const char **token_text,
    size_t *token_text_length
);
/* While generating, up to max_draft tokens (0 to 3) that are likely to follow are evaluated
 * together with the last one and dropped if the model chooses otherwise. This changes the
 * speed but never the result. The default is 3 with at least 4 OpenMP threads and the ARM dot
 * product instructions, where four tokens take little longer than one, and 0 otherwise. */
rq_status rq_session_set_max_draft(rq_session *session, int max_draft);
/* Predictions come from the conversation and from this text, for example the calls that a
 * model may write. It replaces the previous one and is copied; length 0 removes it. */
rq_status rq_session_set_draft_text(rq_session *session, const char *text, size_t length);
/* Starts a conversation: an optional system message, then alternating user and assistant
 * messages ending with a user message. After an assistant message there may be a tool result
 * instead of a user message. Message content is plain text; unlike
 * rq_session_start, strings such as <|im_end|> in it are not control tokens. The exception is
 * <tool_call> and </tool_call> in system and assistant messages, as the model was trained. More than one
 * user turn requires a ChatML template and returns RQ_FORMAT_ERROR otherwise. */
rq_status rq_session_start_chat(
    rq_session *session,
    const rq_message *messages,
    size_t count,
    size_t max_new_tokens
);
rq_status rq_model_count_chat_tokens(
    rq_model *model,
    const rq_message *messages,
    size_t count,
    size_t *token_count
);
rq_status rq_session_get_progress(const rq_session *session, rq_progress *progress);
/* Borrows the logits of the latest step until the next session call. With a non-zero
 * temperature they are only available between prefill and the first rq_session_next. */
rq_status rq_session_logits(const rq_session *session, const float **logits, size_t *count);
/* May be called from a cancellation thread while the session remains alive. */
rq_status rq_session_cancel(rq_session *session);

/* On CPUs with fast and slow cores, restricts the calling thread, and the OpenMP threads it
 * starts afterwards, to the fast ones and uses one thread per fast core. Waiting for slow
 * cores otherwise makes inference slower than leaving them out. Call it on the thread that
 * runs inference. Respects OMP_NUM_THREADS and any existing affinity, and does nothing if
 * OMP_PROC_BIND, OMP_PLACES or GOMP_CPU_AFFINITY is set. Returns the number of cores, or 0
 * if nothing was changed. Linux only; elsewhere it returns 0. */
int rq_use_fast_cores(void);

const char *rq_status_message(rq_status status);

#ifdef __cplusplus
}
#endif

#endif
