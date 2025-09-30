#include "unity.h"
#include "parse_model.h"

extern struct model_t *model;

void setUp(void)
{
    model = read_onnx_model("test_model.onnx");
}

void tearDown(void)
{
    if (model)
    {
        free_model(model);
        model = NULL;
    }
}

extern void test_read_onnx_model(void);
extern void test_read_tensor(void);

int main(void)
{
    UNITY_BEGIN();

    /* parser tests */
    RUN_TEST(test_read_onnx_model);
    RUN_TEST(test_read_tensor);

    return UNITY_END();
}