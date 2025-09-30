#include <stdio.h>
#include <stdlib.h>
#include "parse_model.h"

void main(int argc, char *argv[])
{
    if (argc < 2)
    {
        fprintf(stderr, "Usage: %s <onnx_model_file>\n", argv[0]);
        return;
    }
    struct model_t *model = read_onnx_model(argv[1]);
    struct matrix_t *graph_input = read_mnist_input("image_0.ubyte");

    // IMPLEMENT INFERENCE

    free_matrix(graph_input);
    free_model(model);
}