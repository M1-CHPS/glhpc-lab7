#include <unity.h>
#include "parse_model.h"

struct model_t *model;

void test_read_onnx_model(void)
{
    TEST_ASSERT_EQUAL(15, get_number_nodes(model));
    TEST_ASSERT_EQUAL_STRING("/Flatten", get_node_name(model, 0));
    TEST_ASSERT_EQUAL_STRING("/l1/Gemm", get_node_name(model, 1));
    TEST_ASSERT_EQUAL(get_number_inputs(model, 0), 1);
    TEST_ASSERT_EQUAL_STRING("onnx::Flatten_0", get_input_name(model, 0, 0));
    TEST_ASSERT_EQUAL_STRING("/Flatten_output_0", get_output_name(model, 0));
    TEST_ASSERT_EQUAL_STRING("Flatten", get_op_type(model, 0));
    TEST_ASSERT_EQUAL_STRING("Gemm", get_op_type(model, 1));
    TEST_ASSERT_EQUAL_STRING("/Flatten_output_0", get_input_name(model, 1, 0));
    TEST_ASSERT_EQUAL_STRING("l1.weight", get_input_name(model, 1, 1));
    TEST_ASSERT_EQUAL_STRING("l1.bias", get_input_name(model, 1, 2));
    TEST_ASSERT_EQUAL_STRING("/l1/Gemm_output_0", get_output_name(model, 1));
}

void test_read_tensor(void)
{
    struct matrix_t *m = get_weight_matrix(model, "l1.weight");
    TEST_ASSERT_NOT_NULL(m);
    TEST_ASSERT_EQUAL(784, m->N);
    TEST_ASSERT_EQUAL(512, m->M);
    free_matrix(m);
}
