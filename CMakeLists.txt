cmake_minimum_required(VERSION 3.20)
project(Sutra VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SUTRA_ENABLE_LLAMA "Build the llama.cpp inference backend" OFF)
option(SUTRA_BUILD_ROUTER "Build the TCP router (requires nlohmann_json)" OFF)

find_package(Threads REQUIRED)

# ============================================================
# Scheduler
# ============================================================

add_library(sutra_scheduler scheduler/scheduler.cpp)

target_include_directories(sutra_scheduler
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(sutra_scheduler
    PUBLIC Threads::Threads
)

if(MSVC)
    target_compile_options(sutra_scheduler PRIVATE /W4)
else()
    target_compile_options(sutra_scheduler PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ============================================================
# Worker Core
# ============================================================

add_library(sutra_worker_core worker/worker.cpp)

target_include_directories(sutra_worker_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(sutra_worker_core
    PUBLIC Threads::Threads
)

add_executable(sutra_scheduler_demo examples/scheduler_demo.cpp)

target_link_libraries(sutra_scheduler_demo
    PRIVATE sutra_scheduler
)

# ============================================================
# Llama.cpp Inference Backend
# ============================================================

if(SUTRA_ENABLE_LLAMA)

    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/llama.cpp/CMakeLists.txt")
        message(FATAL_ERROR
            "Initialize llama.cpp first: git submodule update --init --recursive"
        )
    endif()

    option(GGML_CUDA "Enable CUDA in llama.cpp" OFF)

    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)

    add_subdirectory(external/llama.cpp external/llama-build)

    add_library(sutra_llama inference/llama_engine.cpp)

    target_include_directories(sutra_llama
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(sutra_llama
        PUBLIC llama Threads::Threads
    )

    add_executable(sutra_worker worker/worker_main.cpp)

    target_link_libraries(sutra_worker
        PRIVATE sutra_worker_core sutra_llama
    )

    add_executable(sutra_benchmark
        benchmark/benchmark_client.cpp
        benchmark/benchmark_runner.cpp
        benchmark/workload_generator.cpp
        monitoring/gpu_monitor.cpp
    )

    target_link_libraries(sutra_benchmark
        PRIVATE sutra_worker_core sutra_llama
    )

endif()

# ============================================================
# TCP Router and Distributed Worker Runtime
# ============================================================

if(SUTRA_BUILD_ROUTER)

    find_package(nlohmann_json 3.11 QUIET)

    if(NOT nlohmann_json_FOUND)

        include(FetchContent)

        FetchContent_Declare(
            nlohmann_json
            GIT_REPOSITORY https://github.com/nlohmann/json.git
            GIT_TAG v3.11.3
            GIT_SHALLOW TRUE
        )

        FetchContent_MakeAvailable(nlohmann_json)

    endif()

    # --------------------------------------------------------
    # Distributed Worker Transport
    # --------------------------------------------------------

    add_library(sutra_worker_transport
        router/worker_server.cpp
    )

    target_include_directories(sutra_worker_transport
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(sutra_worker_transport
        PUBLIC
        sutra_scheduler
        nlohmann_json::nlohmann_json
        Threads::Threads
    )

    # --------------------------------------------------------
    # TCP Router / Coordinator
    # --------------------------------------------------------

    add_executable(sutra_router
        router/router_demo.cpp
    )

    target_link_libraries(sutra_router
        PRIVATE
        sutra_scheduler
        sutra_worker_core
        sutra_worker_transport
        nlohmann_json::nlohmann_json
        Threads::Threads
    )

    # --------------------------------------------------------
    # Standalone Distributed Worker
    # --------------------------------------------------------

    add_executable(sutra_remote_worker
        worker/remote_worker.cpp
    )

    target_include_directories(sutra_remote_worker
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(sutra_remote_worker
        PRIVATE
        sutra_worker_core
        nlohmann_json::nlohmann_json
        Threads::Threads
    )

    # --------------------------------------------------------
    # Windows Socket Support
    # --------------------------------------------------------

    if(WIN32)

        target_link_libraries(sutra_router
            PRIVATE ws2_32
        )

        target_link_libraries(sutra_worker_transport
            PUBLIC ws2_32
        )

        target_link_libraries(sutra_remote_worker
            PRIVATE ws2_32
        )

    endif()

    # --------------------------------------------------------
    # Optional Real Inference Backend
    # --------------------------------------------------------

    if(SUTRA_ENABLE_LLAMA)

        target_compile_definitions(sutra_router
            PRIVATE SUTRA_ENABLE_LLAMA=1
        )

        target_link_libraries(sutra_router
            PRIVATE sutra_llama
        )

        target_compile_definitions(sutra_remote_worker
            PRIVATE SUTRA_ENABLE_LLAMA=1
        )

        target_link_libraries(sutra_remote_worker
            PRIVATE sutra_llama
        )

    endif()

endif()

# ============================================================
# Testing
# ============================================================

include(CTest)

if(BUILD_TESTING)

    # Scheduler unit tests

    add_executable(sutra_scheduler_tests
        tests/test_scheduler.cpp
    )

    target_link_libraries(sutra_scheduler_tests
        PRIVATE sutra_scheduler
    )

    add_test(
        NAME scheduler
        COMMAND sutra_scheduler_tests
    )

    set_tests_properties(scheduler
        PROPERTIES TIMEOUT 30
    )

    # Worker unit tests

    add_executable(sutra_worker_tests
        tests/test_worker.cpp
    )

    target_link_libraries(sutra_worker_tests
        PRIVATE sutra_worker_core
    )

    add_test(
        NAME worker
        COMMAND sutra_worker_tests
    )

    # Real-model batching tests: built with llama.cpp, run when a model exists.

    if(SUTRA_ENABLE_LLAMA)

        add_executable(sutra_llama_batching_tests
            tests/test_llama_batching.cpp
        )

        target_link_libraries(sutra_llama_batching_tests
            PRIVATE sutra_worker_core sutra_llama
        )

        set(SUTRA_TEST_MODEL
            "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
            CACHE FILEPATH "GGUF model used by the llama batching test")
        set(SUTRA_TEST_GPU_LAYERS "0"
            CACHE STRING "GPU layers used by the llama batching test")

        if(EXISTS "${SUTRA_TEST_MODEL}")
            add_test(
                NAME llama_batching
                COMMAND sutra_llama_batching_tests
                "${SUTRA_TEST_MODEL}" "${SUTRA_TEST_GPU_LAYERS}"
            )
            set_tests_properties(llama_batching
                PROPERTIES TIMEOUT 600
            )
        else()
            message(STATUS "llama_batching test skipped: no model at ${SUTRA_TEST_MODEL}")
        endif()

    endif()

    # TCP and distributed worker integration tests

    if(SUTRA_BUILD_ROUTER)

        find_package(Python3 COMPONENTS Interpreter REQUIRED)

        add_test(
            NAME router_integration
            COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_router_integration.py"
            $<TARGET_FILE:sutra_router>
        )

        set_tests_properties(router_integration
            PROPERTIES TIMEOUT 60
        )

        add_test(
            NAME distributed_workers
            COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_distributed_workers.py"
            $<TARGET_FILE:sutra_router>
            $<TARGET_FILE:sutra_remote_worker>
        )

        set_tests_properties(distributed_workers
            PROPERTIES TIMEOUT 60
        )

        add_test(
            NAME router_flags
            COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_router_flags.py"
            $<TARGET_FILE:sutra_router>
            $<TARGET_FILE:sutra_remote_worker>
        )

        set_tests_properties(router_flags
            PROPERTIES TIMEOUT 180
        )

        # Mock batch modes always; real llama workers too when available.
        set(SUTRA_BATCH_MODE_MODEL "")
        if(SUTRA_ENABLE_LLAMA AND EXISTS "${SUTRA_TEST_MODEL}")
            set(SUTRA_BATCH_MODE_MODEL "${SUTRA_TEST_MODEL}")
        endif()

        add_test(
            NAME batch_modes
            COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_batch_modes.py"
            $<TARGET_FILE:sutra_router>
            $<TARGET_FILE:sutra_remote_worker>
            ${SUTRA_BATCH_MODE_MODEL}
        )

        set_tests_properties(batch_modes
            PROPERTIES TIMEOUT 600
        )

    endif()

endif()