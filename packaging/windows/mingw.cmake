# ggml removes the "lib" prefix on Windows. Rust's GNU linker expects lib*.a.
if(MINGW AND PROJECT_NAME STREQUAL "ggml")
    cmake_language(DEFER CALL set_target_properties ggml ggml-base ggml-cpu PROPERTIES PREFIX "lib")
endif()
