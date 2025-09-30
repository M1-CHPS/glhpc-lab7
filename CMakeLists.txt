cmake_minimum_required(VERSION 3.15)
project(sgemm VERSION 1.0.0 LANGUAGES C)
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/CMakeModules)


# Configure C standard
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Common compiler flags - defined once, used everywhere
set(COMMON_COMPILE_FLAGS
    $<$<CONFIG:Debug>:-Wall -Wextra -g>
    $<$<CONFIG:Release>:-Wall -Wextra -O3 -fopenmp -march=native -DNDEBUG>
)

# Build the library sgemm

# TODO: Build the sgemm library from previous lab 

# Run the CMakeLists.txt in the external/onnx subdirectory to build the onnx library
add_subdirectory(external/onnx)

# Build the CLI executable infer
add_executable(infer src/main.c src/parse_model.c)
target_link_libraries(infer PRIVATE m onnx) # Here you will add the sgemm library as a dependency
target_include_directories(infer PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_options(infer PRIVATE ${COMMON_COMPILE_FLAGS})

# Unit tests

# Fetch and build the Unity testing framework
include(FetchContent)
FetchContent_Declare(
    unity
    GIT_REPOSITORY  https://github.com/ThrowTheSwitch/Unity.git
    GIT_TAG         v2.6.1
    GIT_SHALLOW TRUE # Only download the specific tag, not full history
)

# Make Unity available but don't add to ALL target by default
# This is important to avoid installing unity dependencies which are only needed for testing
# but are not required in the release version of the project
FetchContent_GetProperties(unity)
if(NOT unity_POPULATED)
    FetchContent_Populate(unity)
    add_subdirectory(${unity_SOURCE_DIR} ${unity_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

# Build the test runner executable
add_executable(test_runner tests/test_runner.c tests/test_parse.c src/parse_model.c)

target_compile_options(test_runner PRIVATE ${COMMON_COMPILE_FLAGS})
target_include_directories(test_runner PRIVATE ${PROJECT_SOURCE_DIR}/src ${unity_SOURCE_DIR}/src)
target_link_libraries(test_runner PRIVATE unity onnx m) # Here you will add the sgemm library as a dependency

# Copy required test data files next to the test_runner executable so the tests can find them
add_custom_command(TARGET test_runner POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${PROJECT_SOURCE_DIR}/image-test-set/image_0.ubyte
        $<TARGET_FILE_DIR:test_runner>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${PROJECT_SOURCE_DIR}/models/mnist.onnx
        $<TARGET_FILE_DIR:test_runner>/test_model.onnx
    COMMENT "Copying test data files for test_runner"
)

# Add a custom target to run the tests
add_custom_target(test test_runner
    DEPENDS $<TARGET_FILE:test_runner>
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running unit tests..."
)
