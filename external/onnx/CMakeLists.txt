# Find Protobuf package
find_package(Protobuf REQUIRED)

# Find protobuf-c package
find_library(PROTOBUF_C_LIBRARY NAMES protobuf-c)
if(NOT PROTOBUF_C_LIBRARY)
    message(FATAL_ERROR "protobuf-c library not found, please install libprotobuf-c-dev")
endif()

add_library(onnx STATIC onnx-ml.pb-c.c)
set_target_properties(onnx PROPERTIES PUBLIC_HEADER onnx-ml.pb-c.h)
target_include_directories(onnx
    PRIVATE
        ${Protobuf_INCLUDE_DIRS}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )

target_link_libraries(onnx
    PUBLIC
    ${PROTOBUF_C_LIBRARY}
)