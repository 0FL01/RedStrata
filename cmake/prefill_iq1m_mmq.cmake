# Private IQ1_M instance of the audited GGML MMQ scheduler. Do not edit the donor:
# direct-role admission checks its fingerprints and stock types keep their original code.
function(strata_prefill_iq1m_mmq_source ggml result)
  set(_mmq "${ggml}/src/ggml-cuda")
  set(_out "${CMAKE_CURRENT_BINARY_DIR}/prefill-iq1m-mmq")
  # Both dependent headers include mmq.cuh back. Keep the cycle private.
  configure_file("${_mmq}/mmq-load-tiles.cuh" "${_out}/mmq-load-tiles.cuh" COPYONLY)
  configure_file("${_mmq}/mmq-vec-dot.cuh" "${_out}/mmq-vec-dot.cuh" COPYONLY)
  file(READ "${_mmq}/mmq.cuh" _text)
  string(REPLACE "static __host__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(const ggml_type type, const int J, const bool fallback, const int cc) {"
                 "#include \"mmq_iq1m_config.cuh\"\nstatic __host__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(const ggml_type type, const int J, const bool fallback, const int cc) {\n    if (type == GGML_TYPE_IQ1_M && cc == GGML_CUDA_CC_RDNA3 + 3) return strata_mmq_iq1m_config(J, fallback);"
                 _text "${_text}")
  string(REPLACE "static constexpr __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(ggml_type type, int J, bool fallback) {"
                 "static constexpr __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(ggml_type type, int J, bool fallback) {\n    if (type == GGML_TYPE_IQ1_M) return strata_mmq_iq1m_config(J, fallback);"
                 _text "${_text}")
  string(REPLACE "#include \"mmq-vec-dot.cuh\""
                 "#include \"mmq-vec-dot.cuh\"\n#include \"mmq_iq1m_load.cuh\""
                 _text "${_text}")
  set(_util [=[
    if constexpr (type == GGML_TYPE_IQ1_M) {
        return ggml_cuda_mmq_util_funcs(
            -1, strata_mmq_load_tiles_iq1m<type, J, fallback>,
            ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
            ggml_cuda_mmq_write_back_mma<type, J, fallback>);
    }
]=])
  string(REPLACE "static constexpr __device__ ggml_cuda_mmq_util_funcs ggml_cuda_mmq_get_util_funcs() {"
                 "static constexpr __device__ ggml_cuda_mmq_util_funcs ggml_cuda_mmq_get_util_funcs() {\n${_util}"
                 _text "${_text}")
  string(REPLACE "mul_mat_q" "strata_iq1m_mul_mat_q" _text "${_text}")
  file(CONFIGURE OUTPUT "${_out}/mmq.cuh" CONTENT "${_text}" @ONLY)
  set(_src "${_out}/mmq-iq1m.hip")
  file(CONFIGURE OUTPUT "${_src}" CONTENT "#include \"mmq.cuh\"\nDECL_MMQ_CASE(GGML_TYPE_IQ1_M);\n" @ONLY)
  set(${result} "${_src}" PARENT_SCOPE)
endfunction()
