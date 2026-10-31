add_executable(
  qnn_smolvla_runner
  ${CMAKE_CURRENT_LIST_DIR}/main.cpp
  ${CMAKE_CURRENT_LIST_DIR}/smolvla_runner.cpp
  ${CMAKE_CURRENT_LIST_DIR}/smolvla_runner.h
)

target_include_directories(
  qnn_smolvla_runner PUBLIC ${_common_include_directories}
)
target_include_directories(
  qnn_smolvla_runner PUBLIC ${EXECUTORCH_ROOT}/extension/llm/tokenizers/include
)
target_compile_options(qnn_smolvla_runner PUBLIC ${_common_compile_options})
target_link_libraries(
  qnn_smolvla_runner
  qnn_executorch_backend
  executorch_core
  extension_data_loader
  extension_module
  extension_llm_runner
  extension_tensor
  gflags
  quantized_ops_lib
  tokenizers::tokenizers
)
set_target_properties(
  qnn_smolvla_runner PROPERTIES LINK_FLAGS "-Wl,-rpath='$ORIGIN'"
)
