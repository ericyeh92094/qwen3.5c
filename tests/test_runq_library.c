#include "../runq.h"

#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <process.h>
#define runq_getpid _getpid
#else
#include <unistd.h>
#define runq_getpid getpid
#endif

static int check(int condition, const char *name) {
    if (condition)
        return 1;
    fprintf(stderr, "runq library test failed: %s\n", name);
    return 0;
}

int main(void) {
    rq_model *model = (rq_model *)(uintptr_t)1;
    if (!check(rq_model_open(NULL, 0, 0, &model) == RQ_INVALID_ARGUMENT,
               "null checkpoint is rejected") ||
        !check(model == NULL, "failed model open clears output") ||
        !check(rq_model_open("missing-runq-checkpoint.bin", 0, 0, NULL) ==
                   RQ_INVALID_ARGUMENT,
               "null model output is rejected") ||
        !check(rq_model_context_length(NULL) == 0, "null model context is safe") ||
        !check(rq_model_close(NULL) == RQ_INVALID_ARGUMENT, "null model close is rejected"))
        return 1;

    rq_session *session = (rq_session *)(uintptr_t)1;
    if (!check(rq_session_create(NULL, 1, 0.0f, 1.0f, &session) ==
                   RQ_INVALID_ARGUMENT,
               "null model session is rejected") ||
        !check(session == NULL, "failed session create clears output"))
        return 1;

    char path[128];
    snprintf(path, sizeof(path), "runq-truncated-%ld.tmp", (long)runq_getpid());
    FILE *file = fopen(path, "wbx");
    if (!file) {
        fprintf(stderr, "could not create temporary checkpoint fixture\n");
        return 1;
    }
    const unsigned char short_header[] = {0x31, 0x63};
    int fixture_ok = fwrite(short_header, 1, sizeof(short_header), file) == sizeof(short_header);
    fixture_ok = fclose(file) == 0 && fixture_ok;
    model = (rq_model *)(uintptr_t)1;
    rq_status status = fixture_ok
        ? rq_model_open(path, 0, 0, &model)
        : RQ_IO_ERROR;
    int removed = remove(path) == 0;
    if (!check(fixture_ok, "temporary checkpoint was written") ||
        !check(status == RQ_FORMAT_ERROR, "truncated checkpoint is rejected") ||
        !check(model == NULL, "truncated checkpoint leaves no model") ||
        !check(removed, "temporary checkpoint is removed"))
        return 1;

    file = fopen(path, "wb");
    if (!file) {
        fprintf(stderr, "could not create invalid-header checkpoint fixture\n");
        return 1;
    }
    unsigned char invalid_header[256] = {0};
    fixture_ok = fwrite(invalid_header, 1, sizeof(invalid_header), file) ==
                 sizeof(invalid_header);
    fixture_ok = fclose(file) == 0 && fixture_ok;
    model = (rq_model *)(uintptr_t)1;
    status = fixture_ok ? rq_model_open(path, 0, 0, &model) : RQ_IO_ERROR;
    removed = remove(path) == 0;
    if (!check(fixture_ok, "invalid checkpoint header was written") ||
        !check(status == RQ_FORMAT_ERROR, "invalid checkpoint header is rejected") ||
        !check(model == NULL, "invalid checkpoint header leaves no model") ||
        !check(removed, "invalid-header checkpoint is removed"))
        return 1;

    puts("runq library API tests passed");
    return 0;
}
