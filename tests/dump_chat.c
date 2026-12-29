/* Writes the token ids of a conversation as int32: CHECKPOINT ROLE TEXT [ROLE TEXT]... */
#include "../runq.c"

int main(int argc, char **argv) {
    static const char *const roles[] = {"system", "user", "assistant", "tool"};
    rq_message messages[32];
    rq_model *model;
    int count = (argc - 2) / 2, *tokens;
    size_t token_count;
    Branches branches;
    if (argc < 4 || argc % 2 != 0 || count > 32 || rq_model_open(argv[1], 64, 0, &model) != RQ_OK)
        return 1;
    for (int i = 0; i < count; i++) {
        int role = 0;
        while (role < 4 && strcmp(argv[2 + 2 * i], roles[role]) != 0)
            role++;
        messages[i] = (rq_message){(rq_role)role, argv[3 + 2 * i], strlen(argv[3 + 2 * i])};
    }
    if (encode_chat(model, messages, (size_t)count, &tokens, &token_count, &branches) != RQ_OK)
        return 1;
    fwrite(tokens, sizeof(int), token_count, stdout);
    free(tokens);
    rq_model_close(model);
    return 0;
}
