#include <runq.h>

int main(void) {
    rq_model *model;
    return rq_model_open("missing.bin", 0, 0, &model) == RQ_IO_ERROR && !model ? 0 : 1;
}
