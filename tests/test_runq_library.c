#include "../runq.h"
#include "fixture.h"

#include <stdlib.h>

#ifdef _WIN32
#include <process.h>
#define runq_getpid _getpid
#else
#include <unistd.h>
#define runq_getpid getpid
#endif

enum { MAX_STEPS = 24 };

typedef struct {
    int count;
    int tokens[MAX_STEPS];
    float logits[MAX_STEPS][FIXTURE_VOCAB];
} Trace;

static int failures;
static char path[128];

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        failures++; \
    } \
} while (0)

static const char prompt_a[] = "hello world";
static const char prompt_b[] = "a different, longer prompt";

static rq_status start(rq_session *session, const char *prompt) {
    return rq_session_start(session, prompt, strlen(prompt), NULL, 0, RQ_PROMPT_RAW, MAX_STEPS);
}

static int step(rq_session *session, Trace *trace) {
    const char *text;
    size_t length, count;
    const float *logits;
    int token;
    if (trace->count == MAX_STEPS || rq_session_next(session, &token, &text, &length) != RQ_OK)
        return 0;
    CHECK(rq_session_logits(session, &logits, &count) == RQ_OK && count == FIXTURE_VOCAB);
    if (logits)
        memcpy(trace->logits[trace->count], logits, sizeof(trace->logits[0]));
    trace->tokens[trace->count++] = token;
    return 1;
}

static void prefill(rq_session *session, size_t chunk) {
    size_t processed;
    rq_status status;
    while ((status = rq_session_prefill(session, chunk, &processed)) == RQ_OK)
        CHECK(processed == chunk);
    CHECK(status == RQ_DONE);
}

static void run(rq_session *session, const char *prompt, size_t chunk, Trace *trace) {
    memset(trace, 0, sizeof(*trace));
    CHECK(start(session, prompt) == RQ_OK);
    prefill(session, chunk);
    while (step(session, trace)) {}
}

static int same(const Trace *a, const Trace *b) {
    return a->count == b->count && memcmp(a->tokens, b->tokens, sizeof(a->tokens)) == 0 &&
        memcmp(a->logits, b->logits, sizeof(a->logits)) == 0;
}

static rq_message message(rq_role role, const char *content) {
    rq_message result = {role, content, strlen(content)};
    return result;
}

static void test_chat(rq_model *model, rq_session *session) {
    static Trace chat, raw;
    static const char turns[] =
        "<|im_start|>S\nbe<|im_end|>\n<|im_start|>U\nhe<|im_end|>\n"
        "<|im_start|>assistant\nll<|im_end|>\n<|im_start|>U\nz<|im_end|>\n<|im_start|>assistant\n";
    rq_message messages[] = {
        message(RQ_ROLE_SYSTEM, "be"), message(RQ_ROLE_USER, "he"),
        message(RQ_ROLE_ASSISTANT, "ll"), message(RQ_ROLE_USER, "z")
    };
    size_t count = 0, expected = 0;
    enum { NEW_TOKENS = 12 };

    /* a conversation is the same prompt as its written-out ChatML form */
    CHECK(rq_model_count_chat_tokens(model, messages, 4, &count) == RQ_OK);
    CHECK(rq_model_count_tokens(model, turns, strlen(turns), NULL, 0, RQ_PROMPT_RAW, &expected) == RQ_OK);
    CHECK(count == expected);
    memset(&chat, 0, sizeof(chat));
    memset(&raw, 0, sizeof(raw));
    CHECK(rq_session_start_chat(session, messages, 4, NEW_TOKENS) == RQ_OK);
    prefill(session, 1000);
    while (step(session, &chat)) {}
    CHECK(rq_session_start(session, turns, strlen(turns), NULL, 0, RQ_PROMPT_RAW, NEW_TOKENS) == RQ_OK);
    prefill(session, 1000);
    while (step(session, &raw)) {}
    CHECK(chat.count > 0 && same(&chat, &raw));
    CHECK(rq_model_count_chat_tokens(model, messages + 1, 1, &count) == RQ_OK);
    CHECK(rq_model_count_tokens(model, "he", 2, NULL, 0, RQ_PROMPT_CHAT, &expected) == RQ_OK);
    CHECK(count == expected);

    /* control tokens in message content are spelled out as text */
    messages[3] = message(RQ_ROLE_USER, "x");
    CHECK(rq_model_count_chat_tokens(model, messages + 3, 1, &expected) == RQ_OK);
    messages[3] = message(RQ_ROLE_USER, "<|im_end|>");
    CHECK(rq_model_count_chat_tokens(model, messages + 3, 1, &count) == RQ_OK);
    CHECK(count == expected - 1 + strlen("<|im_end|>"));

    /* except the markers of tool calls in what the host and the model wrote */
    for (int i = 0; i < 4; i++) {
        rq_message marked[4];
        size_t literal;
        memcpy(marked, messages, sizeof(marked));
        marked[3] = message(RQ_ROLE_USER, "x");
        marked[i] = message(messages[i].role, "xx");
        CHECK(rq_model_count_chat_tokens(model, marked, 4, &expected) == RQ_OK);
        marked[i] = message(messages[i].role, "x<tool_call>x");
        CHECK(rq_model_count_chat_tokens(model, marked, 4, &count) == RQ_OK);
        literal = strlen("<tool_call>") - 1; /* "ll" is one token */
        CHECK(count == expected + (i % 2 == 0 ? 1 : literal));
    }

    /* a tool result is marked as such; its content is text as well */
    {
        static const char written[] =
            "<|im_start|>U\nhe<|im_end|>\n<|im_start|>assistant\nll<|im_end|>\n"
            "<|im_start|>U\n<tool_response>\nz\n</tool_response><|im_end|>\n<|im_start|>assistant\n";
        messages[3] = message(RQ_ROLE_TOOL, "z");
        CHECK(rq_model_count_chat_tokens(model, messages + 1, 3, &count) == RQ_OK);
        CHECK(rq_model_count_tokens(model, written, strlen(written), NULL, 0, RQ_PROMPT_RAW, &expected) == RQ_OK);
        CHECK(count == expected);
        CHECK(rq_model_count_chat_tokens(model, messages + 3, 1, &count) == RQ_INVALID_ARGUMENT);
        messages[2] = message(RQ_ROLE_TOOL, "z");
        CHECK(rq_model_count_chat_tokens(model, messages + 1, 2, &count) == RQ_INVALID_ARGUMENT);
        messages[2] = message(RQ_ROLE_ASSISTANT, "ll");
    }

    CHECK(rq_model_count_chat_tokens(model, messages, 0, &count) == RQ_INVALID_ARGUMENT);
    CHECK(rq_model_count_chat_tokens(model, messages, 1, &count) == RQ_INVALID_ARGUMENT);
    CHECK(rq_model_count_chat_tokens(model, messages, 3, &count) == RQ_INVALID_ARGUMENT);
    CHECK(rq_model_count_chat_tokens(model, messages + 2, 2, &count) == RQ_INVALID_ARGUMENT);
    messages[3] = message(RQ_ROLE_USER, "z");
    CHECK(rq_session_start_chat(session, messages, 4, FIXTURE_SEQ - 1) == RQ_CONTEXT_OVERFLOW);
}

/* What the template puts before a reply is repeated for the replies since the last question,
 * so that a tool loop continues exactly the text the model has seen. */
static void test_reply_lead(void) {
    static const char written[] =
        "<|im_start|>U\nhe<|im_end|>\n<|im_start|>assistant\nll<|im_end|>\n"
        "<|im_start|>U\nx<|im_end|>\n<|im_start|>assistant\n<t>ll<|im_end|>\n"
        "<|im_start|>U\n<tool_response>\nz\n</tool_response><|im_end|>\n<|im_start|>assistant\n<t>";
    rq_message messages[5];
    rq_model *model = NULL;
    size_t count = 0, expected = 1;
    messages[0] = message(RQ_ROLE_USER, "he");
    messages[1] = message(RQ_ROLE_ASSISTANT, "ll");
    messages[2] = message(RQ_ROLE_USER, "x");
    messages[3] = message(RQ_ROLE_ASSISTANT, "ll");
    messages[4] = message(RQ_ROLE_TOOL, "z");
    CHECK(rq_model_open(path, 0, 1, &model) == RQ_OK);
    if (!model) return;
    CHECK(rq_model_count_chat_tokens(model, messages, 5, &count) == RQ_OK);
    CHECK(rq_model_count_tokens(model, written, strlen(written), NULL, 0, RQ_PROMPT_RAW, &expected) == RQ_OK);
    CHECK(count == expected);
    CHECK(rq_model_close(model) == RQ_OK);
}

static size_t reused(rq_session *session) {
    rq_progress progress = {sizeof(progress), 0, 0, 0, 0, 0};
    CHECK(rq_session_get_progress(session, &progress) == RQ_OK);
    return progress.reused_tokens;
}

/* Runs a conversation in a session with a past and in a cleared one. */
static size_t run_both(rq_session *session, rq_session *fresh, const rq_message *messages,
                       size_t count, size_t new_tokens, size_t chunk, Trace *trace) {
    static Trace expected;
    size_t taken;
    memset(trace, 0, sizeof(*trace));
    memset(&expected, 0, sizeof(expected));
    CHECK(rq_session_start_chat(session, messages, count, new_tokens) == RQ_OK);
    taken = reused(session);
    prefill(session, chunk);
    while (step(session, trace)) {}
    CHECK(rq_session_reset(fresh) == RQ_OK);
    CHECK(rq_session_start_chat(fresh, messages, count, new_tokens) == RQ_OK);
    CHECK(reused(fresh) == 0);
    prefill(fresh, 1);
    while (step(fresh, &expected)) {}
    CHECK(same(trace, &expected));
    return taken;
}

/* Continuing from earlier work must be invisible in the results. */
static void test_reuse(rq_model *model, rq_session *session, rq_session *fresh, int version) {
    static Trace trace;
    static const char *const contents[] = {"he", "hello", "x", "xy", "xyz", "lll", ""};
    const size_t system = 6; /* start, "S", newline, "q", end, newline */
    rq_message messages[4] = {
        message(RQ_ROLE_SYSTEM, "q"), message(RQ_ROLE_USER, "hello"),
        message(RQ_ROLE_ASSISTANT, "ll"), message(RQ_ROLE_TOOL, "x")
    };
    size_t length, processed, reuses = 0;
    unsigned random = 3;
    CHECK(rq_session_reset(session) == RQ_OK);
    CHECK(run_both(session, fresh, messages, 2, 4, 8, &trace) == 0);
    /* the same prompt again, another question, and an exchange that continues the first */
    CHECK(rq_model_count_chat_tokens(model, messages, 2, &length) == RQ_OK);
    CHECK(run_both(session, fresh, messages, 2, 4, 8, &trace) == length - 1);
    messages[1] = message(RQ_ROLE_USER, "other");
    CHECK(run_both(session, fresh, messages, 2, 4, 3, &trace) == (version == 1 ? system + 3 : system));
    CHECK(rq_model_count_chat_tokens(model, messages, 2, &length) == RQ_OK);
    CHECK(run_both(session, fresh, messages, 4, 4, 8, &trace) >= length - 1);

    /* a prompt abandoned half way leaves a usable start */
    messages[1] = message(RQ_ROLE_USER, "another one");
    CHECK(rq_session_start_chat(session, messages, 2, 4) == RQ_OK);
    CHECK(rq_session_prefill(session, 7, &processed) == RQ_OK && rq_session_cancel(session) == RQ_OK);
    CHECK(rq_session_prefill(session, 7, &processed) == RQ_CANCELLED);
    CHECK(run_both(session, fresh, messages, 2, 4, 8, &trace) == (version == 1 ? system + 3 : system) + 7);

    for (int round = 0; round < 60; round++) {
        size_t count;
        random = random * 1103515245u + 12345u;
        count = (random >> 16) % 3 == 0 ? 4 : 2;
        messages[0] = message(RQ_ROLE_SYSTEM, (random >> 18) % 4 == 0 ? "r" : "q");
        messages[1] = message(RQ_ROLE_USER, contents[(random >> 20) % 7]);
        messages[2] = message(RQ_ROLE_ASSISTANT, contents[(random >> 23) % 7]);
        messages[3] = message((random >> 26) % 2 ? RQ_ROLE_TOOL : RQ_ROLE_USER, contents[(random >> 27) % 7]);
        if (count == 4 && messages[3].role == RQ_ROLE_TOOL)
            messages[1].length = 0;
        reuses += run_both(session, fresh, messages + (round % 5 == 0), count - (round % 5 == 0), 3,
                           1 + round % 9, &trace) > 0;
    }
    CHECK(reuses > 20);
    CHECK(rq_session_reset(session) == RQ_OK);
}

/* Every question leaves the lead out of the replies before it, so that the conversation is no
 * longer what was evaluated. Only the turn before may be read again, however long it is. */
static void test_follow_up(int version) {
    static Trace trace;
    static const char reply_start[] = "<|im_start|>assistant\n<t>";
    enum { QUESTIONS = 3, WITH_TOOL = 1 };
    rq_message messages[2 * QUESTIONS + 3];
    rq_model *model = NULL;
    rq_session *session = NULL, *fresh = NULL;
    size_t tail = 0;
    CHECK(rq_model_open(path, 0, 1, &model) == RQ_OK);
    if (!model) return;
    CHECK(rq_session_create(model, 1, 0, 0.9f, &session) == RQ_OK);
    CHECK(rq_session_create(model, 1, 0, 0.9f, &fresh) == RQ_OK);
    CHECK(rq_model_count_tokens(model, reply_start, strlen(reply_start), NULL, 0, RQ_PROMPT_RAW, &tail) == RQ_OK);
    for (int with_system = 0; with_system < 2; with_system++) {
        size_t count = 0, end_of_question = 0, length = 0;
        CHECK(rq_session_reset(session) == RQ_OK);
        if (with_system) messages[count++] = message(RQ_ROLE_SYSTEM, "q");
        for (int question = 0; question < QUESTIONS; question++) {
            size_t taken;
            messages[count++] = message(RQ_ROLE_USER, question % 2 ? "xy" : "x");
            taken = run_both(session, fresh, messages, count, 2, 1 + (size_t)question, &trace);
            /* without recurrent state the header of the reply is still the same */
            CHECK(version == 1 || taken == end_of_question);
            CHECK(taken >= end_of_question);
            CHECK(rq_model_count_chat_tokens(model, messages, count, &length) == RQ_OK);
            end_of_question = length - tail;
            messages[count++] = message(RQ_ROLE_ASSISTANT, "ll");
            if (question != WITH_TOOL) continue;
            /* a tool loop goes on from its own last prompt, and keeps the way back */
            messages[count++] = message(RQ_ROLE_TOOL, "z");
            CHECK(run_both(session, fresh, messages, count, 2, 8, &trace) >= length - 1);
            messages[count++] = message(RQ_ROLE_ASSISTANT, "ll");
        }
    }
    CHECK(rq_session_destroy(session) == RQ_OK);
    CHECK(rq_session_destroy(fresh) == RQ_OK);
    CHECK(rq_model_close(model) == RQ_OK);
}

static size_t drafted(rq_session *session) {
    rq_progress progress = {sizeof(progress), 0, 0, 0, 0, 0};
    CHECK(rq_session_get_progress(session, &progress) == RQ_OK);
    return progress.drafted_tokens;
}

/* Predictions, right or wrong, change nothing but the number of evaluations. */
static void test_drafts(rq_model *model, int version) {
    static Trace expected, actual;
    static const char *const prompts[] = {"he", "hello", "xyxyxyxy", "zz"};
    size_t correct = 0;
    for (int variant = 0; variant < 24; variant++) {
        const char *prompt = prompts[variant % 4];
        float temperature = variant % 3 == 0 ? 0.0f : variant % 3 == 1 ? 0.3f : 1.0f;
        rq_session *plain = NULL, *drafting = NULL;
        char likely[MAX_STEPS * 16 + 1];
        size_t length = 0;
        CHECK(rq_session_create(model, 5 + variant, temperature, 0.9f, &plain) == RQ_OK);
        CHECK(rq_session_create(model, 5 + variant, temperature, 0.9f, &drafting) == RQ_OK);
        if (!plain || !drafting) return;
        CHECK(rq_session_set_max_draft(plain, 0) == RQ_OK);
        CHECK(rq_session_set_max_draft(drafting, 1 + variant % 3) == RQ_OK);
        /* the sampler leaves probabilities in the buffer, so only greedy logits are compared */
        for (int pass = 0; pass < 3; pass++) {
            Trace *trace = pass == 0 ? &expected : &actual;
            rq_session *session = pass == 0 ? plain : drafting;
            const char *text;
            size_t size;
            int token;
            memset(trace, 0, sizeof(*trace));
            if (pass == 2) {
                likely[length] = '\0';
                /* the reply itself, damaged in one place so that predictions also fail */
                if (length > 6) likely[length / 2] = 'q';
                CHECK(rq_session_set_draft_text(session, likely, length) == RQ_OK);
            }
            CHECK(start(session, prompt) == RQ_OK);
            prefill(session, 4);
            while (trace->count < MAX_STEPS &&
                   rq_session_next(session, &token, &text, &size) == RQ_OK) {
                const float *logits;
                size_t count;
                if (temperature == 0.0f && rq_session_logits(session, &logits, &count) == RQ_OK)
                    memcpy(trace->logits[trace->count], logits, sizeof(trace->logits[0]));
                trace->tokens[trace->count++] = token;
                if (pass == 0) {
                    memcpy(likely + length, text, strlen(text));
                    length += strlen(text);
                }
            }
            if (pass == 0) {
                CHECK(drafted(session) == 0 && trace->count > 0);
            } else {
                CHECK(same(trace, &expected));
                correct += drafted(session);
            }
        }

        /* stopping among predictions leaves the state of what was accepted */
        for (int stop = 1; stop < 8; stop++) {
            const char *text;
            size_t size;
            int token;
            char next[2] = {(char)('a' + stop), '\0'};
            CHECK(start(drafting, prompt) == RQ_OK);
            prefill(drafting, 4);
            for (int i = 0; i < stop; i++)
                (void)rq_session_next(drafting, &token, &text, &size);
            if (stop % 2) CHECK(rq_session_cancel(drafting) == RQ_OK);
            memset(&expected, 0, sizeof(expected));
            memset(&actual, 0, sizeof(actual));
            {
                /* continues the same text, so that everything so far is reused */
                rq_message messages[4];
                messages[0] = message(RQ_ROLE_SYSTEM, "q");
                messages[1] = message(RQ_ROLE_USER, prompt);
                messages[2] = message(RQ_ROLE_ASSISTANT, "ll");
                messages[3] = message(RQ_ROLE_USER, next);
                CHECK(rq_session_start_chat(drafting, messages, stop % 3 ? 2 : 4, 8) == RQ_OK);
                prefill(drafting, 4);
                CHECK(rq_session_reset(plain) == RQ_OK);
                CHECK(rq_session_start_chat(plain, messages, stop % 3 ? 2 : 4, 8) == RQ_OK);
                prefill(plain, 1);
            }
            while (temperature == 0.0f && step(drafting, &actual)) {}
            while (temperature == 0.0f && step(plain, &expected)) {}
            CHECK(same(&actual, &expected));
        }
        rq_session_destroy(plain);
        rq_session_destroy(drafting);
    }

    CHECK(correct > 100);

    /* replies that fill the context exactly */
    for (uint64_t seed = 0, full = 0; full < 8 && seed < 400;) {
        static int tokens[4][FIXTURE_SEQ];
        static char reply[FIXTURE_SEQ * 8];
        size_t counts[4] = {0}, length = 0, prompt_length;
        CHECK(rq_model_count_tokens(model, "xyxy", 4, NULL, 0, RQ_PROMPT_RAW, &prompt_length) == RQ_OK);
        for (int pass = 0; pass < 4; pass++) {
            rq_session *session = NULL;
            const char *text;
            size_t size;
            int token;
            if (pass == 0) seed++;
            CHECK(rq_session_create(model, seed, 1.0f, 1.0f, &session) == RQ_OK);
            if (!session) return;
            CHECK(rq_session_set_max_draft(session, pass) == RQ_OK);
            CHECK(rq_session_set_draft_text(session, reply, length) == RQ_OK);
            CHECK(rq_session_start(session, "xyxy", 4, NULL, 0, RQ_PROMPT_RAW,
                                   FIXTURE_SEQ - prompt_length) == RQ_OK);
            prefill(session, 4);
            while (rq_session_next(session, &token, &text, &size) == RQ_OK) {
                tokens[pass][counts[pass]++] = token;
                if (pass == 0) {
                    memcpy(reply + length, text, strlen(text));
                    length += strlen(text);
                }
            }
            if (pass == 0) { /* more to predict than there is room for */
                memcpy(reply + length, "abcdef", 6);
                length += 6;
            }
            correct += drafted(session);
            rq_session_destroy(session);
            if (counts[0] < FIXTURE_SEQ - prompt_length) break; /* it ended by itself */
            full += pass == 3;
        }
        for (int pass = 1; pass < 4 && counts[0] == FIXTURE_SEQ - prompt_length; pass++)
            CHECK(counts[pass] == counts[0] && memcmp(tokens[0], tokens[pass], sizeof(tokens[0])) == 0);
    }
    CHECK(correct > 1000);
}

static void test_draft_arguments(rq_session *session) {
    CHECK(rq_session_set_max_draft(NULL, 1) == RQ_INVALID_ARGUMENT);
    CHECK(rq_session_set_max_draft(session, 4) == RQ_INVALID_ARGUMENT);
    CHECK(rq_session_set_max_draft(session, -1) == RQ_INVALID_ARGUMENT);
    CHECK(rq_session_set_draft_text(session, NULL, 1) == RQ_INVALID_ARGUMENT);
    CHECK(rq_session_set_draft_text(session, "a\0b", 3) == RQ_INVALID_ARGUMENT);
    CHECK(rq_session_set_draft_text(session, NULL, 0) == RQ_OK);
}

static void test_inference(int version) {
    static Trace a, b, other;
    rq_model *model = NULL;
    rq_session *first = NULL, *second = NULL;
    rq_model_info info = {sizeof(info), 0, 0, 0, 0, 0, 0, 0};
    rq_progress progress = {sizeof(progress), 0, 0, 0, 0, 0};
    size_t processed, count;
    const float *logits;
    const char *text;
    int token;

    CHECK(fixture_write(path, version));
    CHECK(rq_model_open(path, 0, 0, &model) == RQ_OK);
    if (!model)
        return;
    CHECK(rq_model_get_info(model, &info) == RQ_OK);
    CHECK(info.checkpoint_version == version && info.vocab_size == FIXTURE_VOCAB);
    CHECK(info.context_length == FIXTURE_SEQ);
    CHECK(info.heap_bytes >= FIXTURE_VOCAB * 32);
    CHECK(info.session_bytes > 2 * sizeof(float) * FIXTURE_SEQ * FIXTURE_HEAD_DIM);
    CHECK(rq_session_create(model, 7, 0.0f, 1.0f, &first) == RQ_OK);
    CHECK(rq_session_create(model, 7, 0.0f, 1.0f, &second) == RQ_OK);
    if (!first || !second)
        return;
    CHECK(rq_model_close(model) == RQ_BUSY);
    CHECK(rq_session_prefill(first, 1, &processed) == RQ_INVALID_STATE);
    CHECK(rq_session_logits(first, &logits, &count) == RQ_INVALID_STATE);

    run(first, prompt_a, 1000, &a);
    run(second, prompt_b, 1000, &b);
    CHECK(a.count > 4 && b.count > 4);
    CHECK(!same(&a, &b));
    if (a.count == MAX_STEPS)
        CHECK(rq_session_next(first, &token, &text, &processed) == RQ_DONE);

    /* tokens evaluated in groups of any size give the same results as one by one */
    for (size_t chunk = 1; chunk <= 9; chunk++) {
        CHECK(rq_session_reset(first) == RQ_OK);
        run(first, prompt_b, chunk, &other);
        CHECK(same(&other, &b));
    }

    /* chunking must not change results, and dirty state must not leak into the next prompt */
    run(first, prompt_b, 1, &other);
    CHECK(same(&other, &b));
    run(first, prompt_a, 3, &other);
    CHECK(same(&other, &a));

    /* interleaved sessions behave like isolated ones */
    static Trace mixed_a, mixed_b;
    memset(&mixed_a, 0, sizeof(mixed_a));
    memset(&mixed_b, 0, sizeof(mixed_b));
    CHECK(start(first, prompt_a) == RQ_OK && start(second, prompt_b) == RQ_OK);
    rq_status status_a = RQ_OK, status_b = RQ_OK;
    while (status_a == RQ_OK || status_b == RQ_OK) {
        if (status_a == RQ_OK) status_a = rq_session_prefill(first, 2, &processed);
        if (status_b == RQ_OK) status_b = rq_session_prefill(second, 2, &processed);
    }
    int more_a = 1, more_b = 1;
    while (more_a || more_b) {
        more_a = more_a && step(first, &mixed_a);
        /* a redundant prefill call must not make consumed logits current again */
        if (more_a)
            CHECK(rq_session_prefill(first, 1, &processed) == RQ_DONE && processed == 0);
        more_b = more_b && step(second, &mixed_b);
    }
    CHECK(same(&mixed_a, &a) && same(&mixed_b, &b));

    /* cancellation is sticky in both phases and a restart is clean */
    CHECK(rq_session_reset(first) == RQ_OK);
    CHECK(start(first, prompt_a) == RQ_OK);
    CHECK(rq_session_prefill(first, 3, &processed) == RQ_OK && processed == 3);
    CHECK(rq_session_get_progress(first, &progress) == RQ_OK);
    CHECK(progress.prefilled_tokens == 3 && progress.prompt_tokens > 3);
    CHECK(rq_session_next(first, &token, &text, &count) == RQ_INVALID_STATE);
    CHECK(rq_session_cancel(first) == RQ_OK);
    CHECK(rq_session_prefill(first, 1, &processed) == RQ_CANCELLED && processed == 0);
    CHECK(rq_session_next(first, &token, &text, &count) == RQ_CANCELLED);
    CHECK(start(first, prompt_a) == RQ_OK);
    prefill(first, 1000);
    CHECK(rq_session_next(first, &token, &text, &count) == RQ_OK);
    CHECK(rq_session_cancel(first) == RQ_OK);
    CHECK(rq_session_next(first, &token, &text, &count) == RQ_CANCELLED && token == -1);
    CHECK(rq_session_prefill(first, 1, &processed) == RQ_CANCELLED);
    run(first, prompt_a, 1000, &other);
    CHECK(same(&other, &a));

    /* token counts follow the template; the context limit covers prompt plus reply */
    size_t raw = 0, chat = 0;
    CHECK(rq_model_count_tokens(model, "he<|im_end|>x", 13, NULL, 0, RQ_PROMPT_RAW, &raw) == RQ_OK);
    CHECK(raw == 3);
    CHECK(rq_model_count_tokens(model, "x", 1, "y", 1, RQ_PROMPT_CHAT, &chat) == RQ_OK);
    CHECK(chat == 23);
    CHECK(rq_session_start(first, "xy", 2, NULL, 0, RQ_PROMPT_RAW, FIXTURE_SEQ - 2) == RQ_OK);
    CHECK(rq_session_start(first, "xyz", 3, NULL, 0, RQ_PROMPT_RAW, FIXTURE_SEQ - 2) ==
          RQ_CONTEXT_OVERFLOW);
    CHECK(rq_session_prefill(first, 1, &processed) == RQ_INVALID_STATE);

    test_chat(model, first);
    test_reuse(model, first, second, version);
    test_reply_lead();
    test_follow_up(version);
    test_drafts(model, version);
    test_draft_arguments(first);
    CHECK(rq_session_destroy(first) == RQ_OK);
    CHECK(rq_session_destroy(second) == RQ_OK);

    /* a seed reproduces sampling across sessions and after reset */
    int sampled[3][8];
    for (int i = 0; i < 3; i++) {
        if (i != 1)
            CHECK(rq_session_create(model, 42, 1.5f, 0.9f, &first) == RQ_OK);
        CHECK(start(first, prompt_a) == RQ_OK);
        prefill(first, 1000);
        CHECK(rq_session_logits(first, &logits, &count) == RQ_OK);
        for (int n = 0; n < 8; n++) {
            rq_status status = rq_session_next(first, &sampled[i][n], &text, &processed);
            CHECK(status == RQ_OK || status == RQ_DONE);
        }
        CHECK(rq_session_logits(first, &logits, &count) == RQ_INVALID_STATE);
        if (i != 0)
            CHECK(rq_session_destroy(first) == RQ_OK);
    }
    CHECK(memcmp(sampled[0], sampled[1], sizeof(sampled[0])) == 0);
    CHECK(memcmp(sampled[0], sampled[2], sizeof(sampled[0])) == 0);
    CHECK(rq_model_close(model) == RQ_OK);

    CHECK(rq_model_open(path, FIXTURE_SEQ / 2, 0, &model) == RQ_OK);
    CHECK(rq_model_context_length(model) == FIXTURE_SEQ / 2);
    CHECK(rq_model_close(model) == RQ_OK);
    CHECK(rq_model_open(path, FIXTURE_SEQ + 1, 0, &model) == RQ_INVALID_ARGUMENT);
    CHECK(model == NULL);
    fixture_remove(path);
}

static void expect_open(rq_status expected) {
    rq_model *model = (rq_model *)(uintptr_t)1;
    CHECK(rq_model_open(path, 0, 0, &model) == expected);
    CHECK(model == NULL);
}

/* Rewrites a file with `drop` bytes removed from its end. */
static void truncate_file(const char *suffix, long drop) {
    char name[512];
    snprintf(name, sizeof(name), "%s%s", path, suffix);
    FILE *f = fopen(name, "rb");
    CHECK(f != NULL);
    if (!f)
        return;
    fseek(f, 0, SEEK_END);
    long size = ftell(f) - drop;
    rewind(f);
    char *data = malloc((size_t)size);
    int ok = data && fread(data, 1, (size_t)size, f) == (size_t)size;
    fclose(f);
    f = ok ? fopen(name, "wb") : NULL;
    ok = f && fwrite(data, 1, (size_t)size, f) == (size_t)size;
    if (f)
        fclose(f);
    free(data);
    CHECK(ok);
}

static void write_header_field(int index, int32_t value) {
    FILE *f = fopen(path, "r+b");
    CHECK(f != NULL);
    if (!f)
        return;
    fseek(f, index * 4L, SEEK_SET);
    fwrite(&value, sizeof(value), 1, f);
    fclose(f);
}

static void test_malformed_files(void) {
    char name[512];
    expect_open(RQ_IO_ERROR);

    /* index, value: magic, version, dim, group size, layer count, rope dim, full-layer mask */
    static const int32_t bad_fields[][2] = {
        {0, 0}, {1, 3}, {2, -1}, {2, 0x7ffffff0}, {11, 0}, {11, 7}, {4, 33}, {19, 0},
        {22, 0x2}, {22, 0xE}, {22, 0x18}
    };
    for (size_t i = 0; i < sizeof(bad_fields) / sizeof(bad_fields[0]); i++) {
        CHECK(fixture_write(path, 2));
        write_header_field(bad_fields[i][0], bad_fields[i][1]);
        expect_open(RQ_FORMAT_ERROR);
    }
    for (int version = 1; version <= 2; version++) {
        CHECK(fixture_write(path, version));
        truncate_file("", 1);
        expect_open(RQ_FORMAT_ERROR);
    }
    CHECK(fixture_write(path, 2));
    truncate_file(".tokenizer", 1);
    expect_open(RQ_FORMAT_ERROR);
    CHECK(fixture_write(path, 2));
    /* ends exactly at a record boundary, but before the declared end token */
    truncate_file(".tokenizer", (8 + 12) + (8 + 2) + (8 + 5) + (8 + 10));
    expect_open(RQ_FORMAT_ERROR);
    CHECK(fixture_write(path, 2));
    snprintf(name, sizeof(name), "%s.template", path);
    remove(name);
    expect_open(RQ_IO_ERROR);
    fixture_remove(path);
}

/* A header that names an ordinary character as BOS, as older exports do for models without
 * one, must not end replies there. */
static void test_missing_bos(void) {
    static Trace expected, actual;
    char name[512];
    for (int pass = 0; pass < 2; pass++) {
        rq_model *model = NULL;
        rq_session *session = NULL;
        CHECK(fixture_write(path, 2));
        if (pass == 1) {
            uint32_t bos = 256;
            for (int i = 1; i < expected.count && bos == 256; i++)
                if (expected.tokens[i] < 256)
                    bos = (uint32_t)expected.tokens[i];
            snprintf(name, sizeof(name), "%s.tokenizer", path);
            FILE *f = fopen(name, "r+b");
            CHECK(f != NULL && bos < 256);
            if (!f)
                return;
            fseek(f, 4, SEEK_SET);
            fwrite(&bos, sizeof(bos), 1, f);
            fclose(f);
        }
        CHECK(rq_model_open(path, 0, 0, &model) == RQ_OK);
        CHECK(rq_session_create(model, 1, 0.0f, 1.0f, &session) == RQ_OK);
        run(session, prompt_a, 1000, pass == 0 ? &expected : &actual);
        rq_session_destroy(session);
        rq_model_close(model);
    }
    CHECK(expected.count > 3 && same(&actual, &expected));
    fixture_remove(path);
}

static void test_arguments(void) {
    rq_model *model = (rq_model *)(uintptr_t)1;
    rq_session *session = (rq_session *)(uintptr_t)1;
    CHECK(rq_model_open(NULL, 0, 0, &model) == RQ_INVALID_ARGUMENT && model == NULL);
    CHECK(rq_model_open("missing.bin", 0, 0, NULL) == RQ_INVALID_ARGUMENT);
    CHECK(rq_model_close(NULL) == RQ_INVALID_ARGUMENT);
    CHECK(rq_session_create(NULL, 1, 0.0f, 1.0f, &session) == RQ_INVALID_ARGUMENT);
    CHECK(session == NULL);
}

int main(void) {
    snprintf(path, sizeof(path), "runq-fixture-%ld.bin", (long)runq_getpid());
    test_arguments();
    test_inference(1);
    test_inference(2);
    test_missing_bos();
    test_malformed_files();
    fixture_remove(path);
    if (failures) {
        fprintf(stderr, "%d runq library checks failed\n", failures);
        return 1;
    }
    puts("runq library API tests passed");
    return 0;
}
