#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <onnx-ml.pb-c.h>
#include "parse_model.h"

#define MNIST_IMAGE_SIZE 28
#define MNIST_IMAGE_PIXELS (MNIST_IMAGE_SIZE * MNIST_IMAGE_SIZE)

struct model_t
{
    Onnx__ModelProto *m;
};

/**
 * @brief Allocate memory and exit if allocation fails.
 *
 * @param size Size of memory to allocate in bytes.
 * @return void* Pointer to allocated memory.
 */
static void *nofail_malloc(size_t size)
{
    void *ptr = malloc(size);
    if (!ptr)
    {
        fprintf(stderr, "Memory allocation failed for size %zu\n", size);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

/**
 * @brief Get the i-th node from the model's graph.
 * This function is used internally to access nodes safely. Onnx__NodeProto is not exposed in the header.
 *
 * @param model Pointer to the model structure.
 * @param i Index of the node to retrieve.
 * @return Pointer to the Onnx__NodeProto structure representing the node.
 */
static Onnx__NodeProto *get_node(struct model_t *model, size_t i)
{
    if (i >= model->m->graph->n_node)
    {
        fprintf(stderr, "Node index %zu out of bounds for model with %zu nodes.\n", i, model->m->graph->n_node);
        return NULL;
    }
    return model->m->graph->node[i];
}

char *get_graph_input_name(struct model_t *model)
{
    if (model->m->graph->n_input == 0)
    {
        fprintf(stderr, "No inputs found in the model graph.\n");
        return NULL;
    }
    return model->m->graph->input[0]->name;
}

char *get_graph_output_name(struct model_t *model)
{
    if (model->m->graph->n_output == 0)
    {
        fprintf(stderr, "No outputs found in the model graph.\n");
        return NULL;
    }
    return model->m->graph->output[0]->name;
}

char *get_output_name(struct model_t *model, size_t i)
{
    return get_node(model, i)->output[0];
}

char *get_op_type(struct model_t *model, size_t i)
{
    return get_node(model, i)->op_type;
}

size_t get_number_nodes(struct model_t *model)
{
    return model->m->graph->n_node;
}

char *get_node_name(struct model_t *model, size_t i)
{
    return get_node(model, i)->name;
}

size_t get_number_inputs(struct model_t *model, size_t i)
{
    return get_node(model, i)->n_input;
}

char *get_input_name(struct model_t *model, size_t i, size_t j)
{
    Onnx__NodeProto *node = get_node(model, i);
    if (j >= node->n_input)
    {
        fprintf(stderr, "Input index %zu out of bounds for node '%s' with %zu inputs.\n", j, node->name, node->n_input);
        return NULL;
    }
    return node->input[j];
}

struct matrix_t *get_weight_matrix(struct model_t *model, char *name)
{
    Onnx__TensorProto *weights = NULL;
    Onnx__GraphProto *graph = model->m->graph;
    for (size_t j = 0; j < graph->n_initializer; j++)
    {
        Onnx__TensorProto *tensor = graph->initializer[j];
        if (strcmp(tensor->name, name) == 0)
        {
            weights = tensor;
            break;
        }
    }

    if (!weights)
    {
        return NULL;
    }

    struct matrix_t *m = nofail_malloc(sizeof(struct matrix_t));
    m->weights = true;

    // Check dimensions
    assert(weights->n_dims == 2 || weights->n_dims == 1);
    if (weights->n_dims == 1)
    {
        m->N = 1;
        m->M = weights->dims[0];
    }
    else
    {
        m->N = weights->dims[1];
        m->M = weights->dims[0];
    }
    m->data = nofail_malloc(m->N * m->M * sizeof(float));
    assert(weights->raw_data.len == m->N * m->M * sizeof(float));

    // Copy the data from the ONNX tensor to the matrix structure, transposing the matrix as
    // ONNX weights are stored in column-major order
    for (size_t i = 0; i < m->N; i++)
        for (size_t j = 0; j < m->M; j++)
            m->data[i * m->M + j] = ((float *)weights->raw_data.data)[j * m->N + i]; // transpose

    return m;
}

void free_matrix(struct matrix_t *m)
{
    if (m)
    {
        free(m->data);
        free(m);
    }
}

struct model_t *read_onnx_model(const char *filename)
{
    // Open the file
    FILE *file = fopen(filename, "rb");
    if (!file)
    {
        fprintf(stderr, "Failed to open file: %s\n", filename);
        return NULL;
    }

    // Get file size
    fseek(file, 0, SEEK_END);
    size_t file_size = ftell(file);
    fseek(file, 0, SEEK_SET);

    // Allocate buffer for file contents
    if (file_size <= 0)
    {
        fprintf(stderr, "Invalid file size: %ld\n", file_size);
        fclose(file);
        return NULL;
    }
    unsigned char *buffer = nofail_malloc(file_size);

    // Read file contents into buffer
    size_t bytes_read = fread(buffer, 1, file_size, file);
    fclose(file);

    if (bytes_read != file_size)
    {
        fprintf(stderr, "Failed to read entire file: %s\n", filename);
        free(buffer);
        return NULL;
    }

    // Now unpack the model from the buffer
    // Passing NULL as the allocator uses the default Protobuf-C allocator.
    Onnx__ModelProto *model = onnx__model_proto__unpack(NULL, file_size, buffer);

    // Free the buffer as it's no longer needed after unpacking
    free(buffer);

    struct model_t *model_struct = nofail_malloc(sizeof(struct model_t));
    model_struct->m = model;
    return model_struct;
    return NULL;
}

struct matrix_t *read_mnist_input(char *filename)
{
    /* Read MNIST ubyte data */
    FILE *fp = fopen(filename, "rb");
    if (fp == NULL)
    {
        fprintf(stderr, "Error opening file %s\n", filename);
        return NULL;
    }
    struct matrix_t *m = nofail_malloc(sizeof(struct matrix_t));
    m->weights = false;
    m->M = 1;
    m->N = MNIST_IMAGE_PIXELS;
    m->data = nofail_malloc(m->N * m->M * sizeof(float));

    unsigned char buf[MNIST_IMAGE_PIXELS];
    if (fread(buf, sizeof(char), m->N * m->M, fp) != m->N * m->M)
    {
        fprintf(stderr, "Error reading file %s\n", filename);
        free(m->data);
        free(m);
        fclose(fp);
        return NULL;
    }

    for (size_t i = 0; i < m->N; i++)
        m->data[i] = (float)(buf[i]) / 255.0;

    fclose(fp);
    return m;
}

void free_model(struct model_t *model)
{
    if (model)
    {
        onnx__model_proto__free_unpacked(model->m, NULL);
        free(model);
    }
}