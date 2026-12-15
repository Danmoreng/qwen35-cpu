cmake_minimum_required(VERSION 3.24)
project(qwen35_cpu VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
include(FetchContent)
FetchContent_Declare(utf8proc
  URL https://codeload.github.com/JuliaStrings/utf8proc/tar.gz/refs/tags/v2.10.0
  URL_HASH SHA256=6f4f1b639daa6dca9f80bc5db1233e9cbaa31a67790887106160b33ef743f136
  SOURCE_SUBDIR unused)
FetchContent_MakeAvailable(utf8proc)
add_library(qwen35_utf8proc STATIC ${utf8proc_SOURCE_DIR}/utf8proc.c)
target_include_directories(qwen35_utf8proc PUBLIC ${utf8proc_SOURCE_DIR})
target_compile_definitions(qwen35_utf8proc PUBLIC UTF8PROC_STATIC PRIVATE UTF8PROC_EXPORTS)
include(CheckCXXCompilerFlag)
add_library(qwen35x_core
  src/cpu/activation.cpp
  src/cpu/delta_net.cpp
  src/cpu/executor.cpp
  src/cpu/full_attention.cpp
  src/cpu/full_attention_tiled.cpp
  src/cpu/q4_dot4.cpp
  src/cpu/k_quant.cpp
  src/weights/gguf.cpp
  src/cpu/q4_0.cpp
  src/cpu/q4_h128.cpp
  src/cpu/q4_quantizer.cpp
  src/cpu/q4_g16.cpp
  src/cpu/q8_0.cpp
  src/compiler/profile_loader.cpp
  src/runtime/cpu_runtime.cpp
  src/tokenizer/tokenizer.cpp
  src/weights/q4_h128_artifact.cpp
  src/weights/safetensors.cpp
)
target_link_libraries(qwen35x_core PRIVATE qwen35_utf8proc)
set(QWEN35X_Q8_0_HAS_AVX2_TU OFF)
set(QWEN35X_Q8_0_HAS_AVX_VNNI_TU OFF)
set(QWEN35X_Q8_0_HAS_AVX512_TU OFF)
set(QWEN35X_Q8_0_HAS_AVX512_VNNI_TU OFF)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" QWEN35X_SYSTEM_PROCESSOR_LOWER)
# Keep qwen35x_core on the portable compiler baseline. Only the isolated
# translation unit below may contain AVX2/FMA/F16C instructions.
if (QWEN35X_SYSTEM_PROCESSOR_LOWER MATCHES "^(x86_64|amd64|i[3-6]86)$" OR
    CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
  # clang-cl accepts the individual ISA flags below. /arch:AVX2 and
  # /arch:AVX512 alone do not enable Clang's VNNI intrinsics.
  if (MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(QWEN35X_Q8_0_HAS_AVX2_TU ON)
    set_source_files_properties(
      src/cpu/bf16_avx2.cpp src/cpu/q4_g16_avx2.cpp src/cpu/k_quant_avx2.cpp src/cpu/activation_avx2.cpp src/cpu/q4_0_avx2.cpp src/cpu/q4_dot4_avx2.cpp src/cpu/q4_h128_avx2.cpp src/cpu/q8_0_avx2.cpp src/cpu/delta_net_avx2.cpp src/cpu/full_attention_avx2.cpp src/cpu/full_attention_tiled_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # The AVX-VNNI intrinsic spellings used by the isolated backend are
    # available in the VS 2022 toolset. Older MSVCs keep the AVX2 backend.
    if (MSVC_VERSION GREATER_EQUAL 1930)
      set(QWEN35X_Q8_0_HAS_AVX_VNNI_TU ON)
      set(QWEN35X_Q8_0_HAS_AVX512_TU ON)
      set(QWEN35X_Q8_0_HAS_AVX512_VNNI_TU ON)
      set_source_files_properties(
        src/cpu/q4_0_vnni.cpp src/cpu/q4_dot4_vex.cpp src/cpu/q8_0_vnni.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties(
        src/cpu/activation_avx512.cpp src/cpu/delta_net_avx512.cpp src/cpu/q4_h128_avx512.cpp src/cpu/full_attention_avx512.cpp src/cpu/full_attention_tiled_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
      set_source_files_properties(
        src/cpu/q4_g16_evex.cpp src/cpu/q4_0_avx512_vnni.cpp src/cpu/q4_0_evex_vnni.cpp src/cpu/q4_dot4_evex.cpp src/cpu/q4_dot4_prefill_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif ()
  elseif (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    set(QWEN35X_Q8_0_HAS_AVX2_TU ON)
    set_source_files_properties(
      src/cpu/bf16_avx2.cpp src/cpu/q4_g16_avx2.cpp src/cpu/k_quant_avx2.cpp src/cpu/activation_avx2.cpp src/cpu/q4_0_avx2.cpp src/cpu/q4_dot4_avx2.cpp src/cpu/q4_h128_avx2.cpp src/cpu/q8_0_avx2.cpp src/cpu/delta_net_avx2.cpp src/cpu/full_attention_avx2.cpp src/cpu/full_attention_tiled_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mtune=skylake")
    check_cxx_compiler_flag("-mavxvnni" QWEN35X_COMPILER_HAS_MAVXVNNI)
    if (QWEN35X_COMPILER_HAS_MAVXVNNI)
      set(QWEN35X_Q8_0_HAS_AVX_VNNI_TU ON)
      set_source_files_properties(
        src/cpu/q4_0_vnni.cpp src/cpu/q4_dot4_vex.cpp src/cpu/q8_0_vnni.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mavxvnni;-mfma;-mf16c")
    endif ()
    check_cxx_compiler_flag("-mavx512f" QWEN35X_COMPILER_HAS_MAVX512F)
    if (QWEN35X_COMPILER_HAS_MAVX512F)
      set(QWEN35X_Q8_0_HAS_AVX512_TU ON)
      set_source_files_properties(
        src/cpu/activation_avx512.cpp src/cpu/delta_net_avx512.cpp src/cpu/q4_h128_avx512.cpp src/cpu/full_attention_avx512.cpp src/cpu/full_attention_tiled_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx2;-mf16c;-mfma")
      check_cxx_compiler_flag("-mavx512vnni" QWEN35X_COMPILER_HAS_MAVX512VNNI)
      check_cxx_compiler_flag("-mavx512vl" QWEN35X_COMPILER_HAS_MAVX512VL)
      if (QWEN35X_COMPILER_HAS_MAVX512VNNI AND QWEN35X_COMPILER_HAS_MAVX512VL)
        set(QWEN35X_Q8_0_HAS_AVX512_VNNI_TU ON)
        set_source_files_properties(
          src/cpu/q4_g16_evex.cpp src/cpu/q4_0_avx512_vnni.cpp src/cpu/q4_0_evex_vnni.cpp src/cpu/q4_dot4_evex.cpp src/cpu/q4_dot4_prefill_avx512.cpp
          PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512vl;-mavx512vnni;-mfma;-mf16c")
      endif ()
    endif ()
  endif ()
endif ()

if (QWEN35X_Q8_0_HAS_AVX2_TU)
  target_sources(
    qwen35x_core PRIVATE
    src/cpu/bf16_avx2.cpp src/cpu/q4_g16_avx2.cpp src/cpu/k_quant_avx2.cpp src/cpu/activation_avx2.cpp src/cpu/q4_0_avx2.cpp src/cpu/q4_dot4_avx2.cpp src/cpu/q4_h128_avx2.cpp src/cpu/q8_0_avx2.cpp src/cpu/delta_net_avx2.cpp src/cpu/full_attention_avx2.cpp src/cpu/full_attention_tiled_avx2.cpp)
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX2_TU=1)
else ()
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX2_TU=0)
endif ()

if (QWEN35X_Q8_0_HAS_AVX_VNNI_TU)
  target_sources(qwen35x_core PRIVATE src/cpu/q4_0_vnni.cpp src/cpu/q4_dot4_vex.cpp src/cpu/q8_0_vnni.cpp)
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX_VNNI_TU=1)
else ()
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX_VNNI_TU=0)
endif ()

if (QWEN35X_Q8_0_HAS_AVX512_TU)
  target_sources(qwen35x_core PRIVATE src/cpu/activation_avx512.cpp src/cpu/delta_net_avx512.cpp src/cpu/q4_h128_avx512.cpp src/cpu/full_attention_avx512.cpp src/cpu/full_attention_tiled_avx512.cpp)
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX512_TU=1)
else ()
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX512_TU=0)
endif ()

if (QWEN35X_Q8_0_HAS_AVX512_VNNI_TU)
  target_sources(qwen35x_core PRIVATE src/cpu/q4_g16_evex.cpp src/cpu/q4_0_avx512_vnni.cpp src/cpu/q4_0_evex_vnni.cpp src/cpu/q4_dot4_evex.cpp src/cpu/q4_dot4_prefill_avx512.cpp)
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX512_VNNI_TU=1)
else ()
  target_compile_definitions(qwen35x_core PRIVATE QWEN35X_Q8_0_HAS_AVX512_VNNI_TU=0)
endif ()

target_include_directories(qwen35x_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(qwen35x_core PRIVATE Threads::Threads)

option(QWEN35_BUILD_WASM "Build the local browser decision engine" ${EMSCRIPTEN})
option(QWEN35_WASM_SIMD "Use WebAssembly SIMD kernels" ON)
option(QWEN35_WASM_THREADS "Use WebAssembly pthread workers" OFF)
option(QWEN35_WASM_RELAXED_DOT "Use bounded integer relaxed SIMD dot products" OFF)
option(QWEN35_WASM_Q8_SIMD "Use exact WASM SIMD packed activation quantization" ON)
option(QWEN35_WASM_Q4_WORD_SHIFT "Use word shifts plus masks for Q4 high nibbles" OFF)
option(QWEN35_WASM_Q4_HALF_ROWS "Use four-row halves for the eight-token WASM kernel" OFF)
option(QWEN35_WASM_Q4_HALF_DOTS "Finish each four-row integer dot within a shared weight block" OFF)
option(QWEN35_WASM_RELAXED_FMA "Use runtime-guarded relaxed SIMD FMA" OFF)
if (QWEN35_BUILD_WASM)
  include(cmake/Wasm.cmake)
  if (EMSCRIPTEN)
    return()
  endif ()
endif ()

add_executable(qwen35_cpu src/main.cpp)
target_link_libraries(qwen35_cpu PRIVATE qwen35x_core)
if(MSVC)
  # Let the Windows runtime convert the Unicode command line to UTF-8 argv.
  target_sources(qwen35_cpu PRIVATE src/cli-utf8.manifest)
endif()
option(QWEN35_BUILD_SERVER "Build the native HTTP server" ON)
if (QWEN35_BUILD_SERVER)
  include(FetchContent)
  FetchContent_Declare(http_headers
    URL https://codeload.github.com/yhirose/cpp-httplib/tar.gz/refs/tags/v0.54.1
    URL_HASH SHA256=7310f5312e1423830d649b38ed028e9db86303a979ccbfdbd1c4b1574f422dfb
    SOURCE_SUBDIR unused)
  FetchContent_Declare(json_headers
    URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0
    URL_HASH SHA256=4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187
    SOURCE_SUBDIR unused)
  FetchContent_Declare(batch_sqlite
    URL https://www.sqlite.org/2026/sqlite-amalgamation-3510200.zip
    URL_HASH SHA256=6e2a845a493026bdbad0618b2b5a0cf48584faab47384480ed9f592d912f23ec
    SOURCE_SUBDIR unused)
  # Compile only the standalone Jinja interpreter for checkpoint prompt rendering.
  find_package(Git REQUIRED)
  FetchContent_Declare(chat_jinja
    URL https://codeload.github.com/ikawrakow/ik_llama.cpp/tar.gz/ecc288f7da01996cd5d2df66c85a741aeeff4731
    PATCH_COMMAND ${GIT_EXECUTABLE} apply --no-index --ignore-space-change
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/chat-jinja.patch"
    URL_HASH SHA256=9e7987c6e76cd53f5a2505d95eb2fd1d4f0ea352bd789ecbb617ecda907190f5
    SOURCE_SUBDIR unused)
  FetchContent_MakeAvailable(http_headers json_headers batch_sqlite chat_jinja)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS configs/chat/qwen35.jinja)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/configs/chat/qwen35.jinja" QWEN35_DEFAULT_TEMPLATE)
  configure_file(cmake/qwen35-template.h.in generated/qwen35-template.h @ONLY)
  set(jinja_dir "${chat_jinja_SOURCE_DIR}/common")
  add_library(qwen35_chat STATIC src/server_template.cpp
    ${jinja_dir}/unicode.cpp ${jinja_dir}/jinja/lexer.cpp ${jinja_dir}/jinja/parser.cpp
    ${jinja_dir}/jinja/runtime.cpp ${jinja_dir}/jinja/string.cpp ${jinja_dir}/jinja/value.cpp)
  target_include_directories(qwen35_chat PRIVATE src ${jinja_dir} ${CMAKE_CURRENT_BINARY_DIR}/generated
    ${json_headers_SOURCE_DIR}/single_include)
  if(MSVC)
    target_compile_options(qwen35_chat PRIVATE /utf-8 /bigobj)
  endif()
  install(FILES licenses/qwen-chat-template.txt DESTINATION licenses)
  install(FILES ${chat_jinja_SOURCE_DIR}/LICENSE DESTINATION licenses RENAME chat-jinja.txt)
  add_library(qwen35_batch_sqlite STATIC ${batch_sqlite_SOURCE_DIR}/sqlite3.c)
  target_include_directories(qwen35_batch_sqlite PUBLIC ${batch_sqlite_SOURCE_DIR})
  target_compile_definitions(qwen35_batch_sqlite PRIVATE SQLITE_OMIT_LOAD_EXTENSION SQLITE_DQS=0)

  add_executable(qwen35_cpu_server src/server.cpp)
  target_include_directories(qwen35_cpu_server PRIVATE
    ${http_headers_SOURCE_DIR} ${json_headers_SOURCE_DIR}/single_include)
  target_link_libraries(qwen35_cpu_server PRIVATE qwen35_chat qwen35x_core qwen35_batch_sqlite Threads::Threads)
  add_executable(qev_prompt_order EXCLUDE_FROM_ALL tools/qev_prompt_order.cpp)
  target_include_directories(qev_prompt_order PRIVATE src ${json_headers_SOURCE_DIR}/single_include)
  target_link_libraries(qev_prompt_order PRIVATE qwen35x_core)
  set(QWEN35_LLAMA_VISION_SOURCE_DIR "" CACHE PATH "Matching llama.cpp source directory for Qev vision")
  set(QWEN35_LLAMA_VISION_LIBRARY_DIR "" CACHE PATH "Matching llama.cpp library directory for Qev vision")
  option(QWEN35_LLAMA_VISION_EXPAND_Q8 "Enable Q8_0 weight expansion with the patched CPU vision library" OFF)
  option(QWEN35_BUILD_SERVER_VISION "Enable Qev image Decisions in the native HTTP server" OFF)
  if(QWEN35_BUILD_SERVER_VISION AND NOT QWEN35_LLAMA_VISION_EXPAND_Q8)
    message(FATAL_ERROR "The vision HTTP server requires QWEN35_LLAMA_VISION_EXPAND_Q8 and the patched CPU vision library")
  endif()
  if(QWEN35_LLAMA_VISION_EXPAND_Q8 AND NOT QWEN35_LLAMA_VISION_SOURCE_DIR)
    message(FATAL_ERROR "Set the matching patched llama.cpp paths to enable Qev Q8_0 weight expansion")
  endif()
  if(QWEN35_LLAMA_VISION_SOURCE_DIR OR QWEN35_LLAMA_VISION_LIBRARY_DIR)
    if(NOT QWEN35_LLAMA_VISION_SOURCE_DIR OR NOT QWEN35_LLAMA_VISION_LIBRARY_DIR)
      message(FATAL_ERROR "Set both llama.cpp directories to build qev-vision-probe")
    endif()
    find_library(QWEN35_VISION_MTMD mtmd PATHS "${QWEN35_LLAMA_VISION_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    find_library(QWEN35_VISION_GGML_BASE ggml-base PATHS "${QWEN35_LLAMA_VISION_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    add_library(qwen35_qev_vision STATIC EXCLUDE_FROM_ALL src/runtime/qev_vision_sidecar.cpp)
    target_include_directories(qwen35_qev_vision PUBLIC src/runtime PRIVATE
      "${QWEN35_LLAMA_VISION_SOURCE_DIR}/include" "${QWEN35_LLAMA_VISION_SOURCE_DIR}/ggml/include"
      "${QWEN35_LLAMA_VISION_SOURCE_DIR}/tools/mtmd" "${QWEN35_LLAMA_VISION_SOURCE_DIR}/vendor")
    target_link_libraries(qwen35_qev_vision PUBLIC qwen35x_core
      PRIVATE ${QWEN35_VISION_MTMD} ${QWEN35_VISION_GGML_BASE})
    if(QWEN35_LLAMA_VISION_EXPAND_Q8)
      target_compile_definitions(qwen35_qev_vision PRIVATE QWEN35_LLAMA_VISION_EXPAND_Q8=1)
    endif()
    if(QWEN35_BUILD_SERVER_VISION)
      target_compile_definitions(qwen35_cpu_server PRIVATE QWEN35_BUILD_SERVER_VISION=1)
      target_link_libraries(qwen35_cpu_server PRIVATE qwen35_qev_vision)
    endif()
    add_executable(qev-vision-probe EXCLUDE_FROM_ALL tools/qev-vision-probe.cpp)
    target_include_directories(qev-vision-probe PRIVATE src ${json_headers_SOURCE_DIR}/single_include)
    target_link_libraries(qev-vision-probe PRIVATE qwen35_qev_vision)
    if(WIN32)
      target_link_libraries(qev-vision-probe PRIVATE psapi)
    endif()
  endif()
  add_executable(systemone_protocol_test tests/systemone_protocol_test.cpp)
  target_include_directories(systemone_protocol_test PRIVATE src ${json_headers_SOURCE_DIR}/single_include)
  target_link_libraries(systemone_protocol_test PRIVATE qwen35x_core)
  add_executable(server_protocol_test tests/server_protocol_test.cpp)
  target_include_directories(server_protocol_test PRIVATE src ${json_headers_SOURCE_DIR}/single_include)
  target_link_libraries(server_protocol_test PRIVATE qwen35_chat qwen35x_core)
  add_executable(server_structured_test tests/server_structured_test.cpp)
  target_include_directories(server_structured_test PRIVATE src ${json_headers_SOURCE_DIR}/single_include)
  target_link_libraries(server_structured_test PRIVATE qwen35_chat qwen35x_core)
  if (WIN32)
    target_link_libraries(qwen35_cpu_server PRIVATE ws2_32 crypt32)
  elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT QWEN35_BUILD_SERVER_VISION)
    target_link_options(qwen35_cpu_server PRIVATE -static-libgcc -static-libstdc++)
  endif ()
  install(TARGETS qwen35_cpu_server RUNTIME DESTINATION .)
  install(FILES ${http_headers_SOURCE_DIR}/LICENSE DESTINATION licenses RENAME cpp-httplib.txt)
  install(FILES ${json_headers_SOURCE_DIR}/LICENSE.MIT DESTINATION licenses RENAME nlohmann-json.txt)
endif ()
install(TARGETS qwen35_cpu RUNTIME DESTINATION .)
install(FILES README.md LICENSE PROVENANCE.md DESTINATION .)
install(FILES licenses/ggml.txt DESTINATION licenses)
install(FILES licenses/decider-ai.txt DESTINATION licenses)
install(FILES licenses/padra.txt licenses/server-notice.txt DESTINATION licenses)
install(FILES ${utf8proc_SOURCE_DIR}/LICENSE.md DESTINATION licenses RENAME utf8proc.txt)
# Ship readable documentation; frozen benchmark evidence stays in the source tree.
install(DIRECTORY docs/ DESTINATION docs
  FILES_MATCHING PATTERN "*.md"
  PATTERN "results" EXCLUDE)
install(PROGRAMS scripts/download-model.sh DESTINATION .)
install(FILES scripts/download-model.ps1 DESTINATION .)
add_executable(qwen35_cpu_bench src/cpu_engine_bench_main.cpp)
target_link_libraries(qwen35_cpu_bench PRIVATE qwen35x_core)
add_executable(qwen35_cpu_pack src/q4_h128_convert_main.cpp)
target_link_libraries(qwen35_cpu_pack PRIVATE qwen35x_core)
enable_testing()
add_executable(sampling_candidates_test tests/sampling_candidates_test.cpp)
add_test(NAME sampling_candidates COMMAND sampling_candidates_test)
add_executable(tokenizer_cache_test tests/tokenizer_cache_test.cpp)
target_link_libraries(tokenizer_cache_test PRIVATE qwen35x_core)
add_test(NAME tokenizer_cache COMMAND tokenizer_cache_test)
add_executable(token_draft_test tests/token_draft_test.cpp)
target_link_libraries(token_draft_test PRIVATE qwen35x_core)
add_test(NAME token_draft COMMAND token_draft_test)
add_executable(cpu_draft_model_test tests/cpu_draft_model_test.cpp)
target_link_libraries(cpu_draft_model_test PRIVATE qwen35x_core)
add_executable(prefill_chunk_test tests/prefill_chunk_test.cpp)
add_test(NAME prefill_chunk COMMAND prefill_chunk_test)
add_executable(vision_runtime_test tests/vision_runtime_test.cpp)
target_link_libraries(vision_runtime_test PRIVATE qwen35x_core)
add_test(NAME vision_runtime COMMAND vision_runtime_test)
add_executable(cpu_prefill_chunk_model_test tests/cpu_prefill_chunk_model_test.cpp)
target_link_libraries(cpu_prefill_chunk_model_test PRIVATE qwen35x_core)
if(TARGET systemone_protocol_test)
  add_test(NAME systemone_protocol COMMAND systemone_protocol_test)
  add_test(NAME server_structured COMMAND server_structured_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ha-device-tools.json)
  add_test(NAME server_protocol COMMAND server_protocol_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/qwen-chat.json)
  add_executable(server_lan_test tests/server_lan_test.cpp)
  target_include_directories(server_lan_test PRIVATE src)
  if(WIN32)
    target_link_libraries(server_lan_test PRIVATE ws2_32)
  endif()
  add_test(NAME server_lan COMMAND server_lan_test)
  foreach(test IN ITEMS server_cpu_topology server_tuning_cache server_memory server_batch_tuning)
    add_executable(${test}_test tests/${test}_test.cpp)
    target_include_directories(${test}_test PRIVATE src ${json_headers_SOURCE_DIR}/single_include)
    target_link_libraries(${test}_test PRIVATE qwen35_chat qwen35x_core)
    add_test(NAME ${test} COMMAND ${test}_test)
  endforeach()
endif()
add_executable(full_attention_tiled_test tests/full_attention_tiled_test.cpp)
target_link_libraries(full_attention_tiled_test PRIVATE qwen35x_core)
add_test(NAME full_attention_tiled COMMAND full_attention_tiled_test)
add_executable(q4_dot4_test tests/q4_dot4_test.cpp)
target_link_libraries(q4_dot4_test PRIVATE qwen35x_core)
add_test(NAME q4_dot4 COMMAND q4_dot4_test)
add_executable(q4_0_test tests/q4_0_test.cpp)
target_link_libraries(q4_0_test PRIVATE qwen35x_core)
add_test(NAME q4_0 COMMAND q4_0_test)
add_executable(q4_h128_test tests/q4_h128_test.cpp)
target_link_libraries(q4_h128_test PRIVATE qwen35x_core)
add_test(NAME q4_h128 COMMAND q4_h128_test)
add_executable(q8_0_test tests/q8_0_test.cpp)
target_link_libraries(q8_0_test PRIVATE qwen35x_core)
add_test(NAME q8_0 COMMAND q8_0_test)
add_executable(q4_h128_artifact_test tests/q4_h128_artifact_test.cpp)
target_link_libraries(q4_h128_artifact_test PRIVATE qwen35x_core)
add_test(NAME q4_h128_artifact COMMAND q4_h128_artifact_test)
add_executable(delta_net_test tests/delta_net_test.cpp)
target_link_libraries(delta_net_test PRIVATE qwen35x_core)
add_test(NAME delta_net COMMAND delta_net_test)
add_executable(kv_pages_test tests/kv_pages_test.cpp)
target_link_libraries(kv_pages_test PRIVATE qwen35x_core)
add_test(NAME kv_pages COMMAND kv_pages_test)
add_executable(cpu_prefix_model_test tests/cpu_prefix_model_test.cpp)
target_link_libraries(cpu_prefix_model_test PRIVATE qwen35x_core)
add_executable(cpu_scheduler_model_test tests/cpu_scheduler_model_test.cpp)
target_link_libraries(cpu_scheduler_model_test PRIVATE qwen35x_core)
add_executable(cpu_batch_model_test tests/cpu_batch_model_test.cpp)
target_link_libraries(cpu_batch_model_test PRIVATE qwen35x_core)

add_executable(k_quant_test tests/k_quant_test.cpp)
target_link_libraries(k_quant_test PRIVATE qwen35x_core)
add_test(NAME k_quant COMMAND k_quant_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/k-quants)
add_executable(gguf_reader_test tests/gguf_reader_test.cpp)
target_link_libraries(gguf_reader_test PRIVATE qwen35x_core)
add_test(NAME gguf_reader COMMAND gguf_reader_test)

add_executable(q4_quantizer_test tests/q4_quantizer_test.cpp)
target_link_libraries(q4_quantizer_test PRIVATE qwen35x_core)
add_test(NAME q4_quantizer COMMAND q4_quantizer_test)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME finetune_template_assets COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/finetune_template_assets_test.py)
  add_test(NAME finetune_metrics COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/finetune_metrics_test.py)
  add_test(NAME when2call_scripts COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/when2call_test.py)
  add_test(NAME qev_release COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/qev_release_test.py)
  add_test(NAME when2call_comparison COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/when2call_comparison_test.py)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE QWEN35_NUMPY)
  if(QWEN35_NUMPY EQUAL 0)
    add_test(NAME evaluation_scripts COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/evaluation_test.py)
  endif()
endif()
add_executable(gguf_profile_test tests/gguf_profile_test.cpp)
target_link_libraries(gguf_profile_test PRIVATE qwen35x_core)
add_test(NAME gguf_profile COMMAND gguf_profile_test)
if(Python3_Interpreter_FOUND AND QWEN35_NUMPY EQUAL 0)
  add_test(NAME calibration_basis COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/calibration_test.py $<TARGET_FILE:q4_quantizer_test>)
endif()
# Optional local numerical diagnostics; not part of runtime packaging.
add_executable(q4_projection_probe EXCLUDE_FROM_ALL tools/projection_probe.cpp)
target_link_libraries(q4_projection_probe PRIVATE qwen35x_core)
add_executable(qwen35_mtp_probe EXCLUDE_FROM_ALL tools/mtp_reference_probe.cpp)
target_link_libraries(qwen35_mtp_probe PRIVATE qwen35x_core)
target_compile_definitions(qwen35_mtp_probe PRIVATE QWEN35X_Q8_0_HAS_AVX2_TU=$<BOOL:${QWEN35X_Q8_0_HAS_AVX2_TU}>)
add_executable(qev-native-study EXCLUDE_FROM_ALL tools/qev-native-study.cpp)
target_link_libraries(qev-native-study PRIVATE qwen35x_core)
add_executable(mixed_q8_runtime_test tests/mixed_q8_runtime_test.cpp)
target_link_libraries(mixed_q8_runtime_test PRIVATE qwen35x_core)
add_test(NAME mixed_q8_runtime COMMAND mixed_q8_runtime_test)

add_executable(qwen35_head_weight_screen tools/head_weight_screen.cpp)
target_link_libraries(qwen35_head_weight_screen PRIVATE qwen35x_core)

add_executable(head_runtime_test tests/head_runtime_test.cpp)
target_link_libraries(head_runtime_test PRIVATE qwen35x_core)
add_test(NAME head_runtime COMMAND head_runtime_test)
