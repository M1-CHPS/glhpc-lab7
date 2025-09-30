#ifndef __PARSE_MODEL_H__
#define __PARSE_MODEL_H__

#include <stdbool.h>

/**
 * @brief Structure representing a matrix, either weights or input data.
 */
struct matrix_t
{
    bool weights;
    size_t M;
    size_t N;
    float *data;
};

/**
 * @brief Opaque structure representing an ONNX model.
 */
struct model_t;

/**
 * @brief Read an MNIST input image from a file.
 *
 * @param filename Path to the MNIST image file.
 * @return struct matrix_t* Pointer to the loaded image matrix, or NULL on failure.
 * @note The caller is responsible for freeing the returned struct using free_matrix().
 */
struct matrix_t *read_mnist_input(char *filename);

/**
 * @brief Free the memory allocated for a matrix.
 */
void free_matrix(struct matrix_t *m);

/**
 * @brief Read an ONNX model from a file.
 *
 * @param filename Path to the ONNX model file.
 * @return struct model_t* Pointer to the loaded model, or NULL on failure.
 * @note The caller is responsible for freeing the returned struct using free_model().
 */
struct model_t *read_onnx_model(const char *filename);

/**
 * @brief Free the memory allocated for an ONNX model.
 */
void free_model(struct model_t *model);

/**
 * @brief Get the weight matrix object named `name` from the model initializers.
 */
struct matrix_t *get_weight_matrix(struct model_t *model, char *name);

/**
 * @brief Get the graph input name object
 */
char *get_graph_input_name(struct model_t *model);

/**
 * @brief Get the graph output name object
 */
char *get_graph_output_name(struct model_t *model);

/**
 * @brief Get the number nodes object in the model graph.
 */
size_t get_number_nodes(struct model_t *model);

/**
 * @brief Get the name object of the node at position `node_pos`.
 */
char *get_node_name(struct model_t *model, size_t node_pos);

/**
 * @brief Get the operand type object of the node at position `node_pos`.
 * operands can be: Conv, Relu, Gemm, etc.
 */
char *get_op_type(struct model_t *model, size_t node_pos);

/**
 * @brief Get the output name object of the node at position `node_pos`.
 */
char *get_output_name(struct model_t *model, size_t node_pos);

/**
 * @brief Get the number inputs object of the node at position `node_pos`.
 */
size_t get_number_inputs(struct model_t *model, size_t node_pos);

/**
 * @brief Get the name object of the input at position `input_pos` for the node at position `node_pos`.
 */
char *get_input_name(struct model_t *model, size_t node_pos, size_t input_pos);

#endif