# Isolated alternate IQ3_S instance; the caller must verify the audited GGML MMQ fingerprint.
function(strata_rdna2_iq3s_perm_source ggml result)
  set(_mmq "${ggml}/src/ggml-cuda")
  set(_out "${CMAKE_CURRENT_BINARY_DIR}/rdna2-iq3s-perm")
  file(MAKE_DIRECTORY "${_out}")
  # The load and dot headers include mmq.cuh back. Keep the cycle private.
  configure_file("${_mmq}/mmq-vec-dot.cuh" "${_out}/mmq-vec-dot.cuh" COPYONLY)
  file(READ "${_mmq}/mmq.cuh" _mmq_text)
  string(REPLACE "mul_mat_q" "strata_iq3s_perm_mul_mat_q" _mmq_text "${_mmq_text}")
  file(CONFIGURE OUTPUT "${_out}/mmq.cuh" CONTENT "${_mmq_text}" @ONLY)

  file(READ "${_mmq}/mmq-load-tiles.cuh" _loaders)
  string(FIND "${_loaders}" "void ggml_cuda_mmq_load_tiles_iq3_s(" _begin)
  string(FIND "${_loaders}" "void ggml_cuda_mmq_load_tiles_iq4_xs(" _end)
  if(_begin LESS 0 OR _end LESS_EQUAL _begin)
    message(FATAL_ERROR "Could not isolate the pinned IQ3_S loader")
  endif()
  string(SUBSTRING "${_loaders}" 0 ${_begin} _head)
  math(EXPR _len "${_end} - ${_begin}")
  string(SUBSTRING "${_loaders}" ${_begin} ${_len} _body)
  string(SUBSTRING "${_loaders}" ${_end} -1 _tail)
  set(_stock [=[            const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);

            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);]=])
  set(_perm [=[#if defined(RDNA2)
            const uint2 sel = make_uint2(
                strata_iq3s_selector((uint32_t(signs_packed_32) >> (l*8)) & 15u),
                strata_iq3s_selector((uint32_t(signs_packed_32) >> (l*8 + 4)) & 15u));
            const int grid_l = strata_iq3s_signed(grid_pos.x, sel.x);
            const int grid_h = strata_iq3s_signed(grid_pos.y, sel.y);
#else
]=])
  string(REPLACE "${_stock}" "${_perm}${_stock}\n#endif" _patched "${_body}")
  if(_patched STREQUAL _body)
    message(FATAL_ERROR "Could not substitute the pinned IQ3_S sign expansion")
  endif()
  set(_helpers [=[
#if defined(RDNA2)
static __device__ __forceinline__ uint32_t strata_iq3s_selector(uint32_t nibble) {
    // Select positive byte i or its negative at i+4 in v_perm_b32.
    return ((nibble * 0x00810204u) & 0x04040404u) | 0x03020100u;
}
static __device__ __forceinline__ int strata_iq3s_signed(uint32_t grid, uint32_t selector) {
    // Every codebook byte is in [1, 15]. The bias of 1 in the next byte
    // cancels the borrow, giving four independent byte negations.
    const uint32_t neg = 0x01010100u - grid;
    return __builtin_amdgcn_perm(neg, grid, selector);
}
#endif
]=])
  string(FIND "${_head}" "\ntemplate <ggml_type" _insert)
  string(SUBSTRING "${_head}" 0 ${_insert} _preamble)
  string(SUBSTRING "${_head}" ${_insert} -1 _other_loaders)
  file(CONFIGURE OUTPUT "${_out}/mmq-load-tiles.cuh"
       CONTENT "${_preamble}${_helpers}${_other_loaders}${_patched}${_tail}" @ONLY)
  set(_source "${_out}/mmq-iq3s-perm.hip")
  file(CONFIGURE OUTPUT "${_source}" CONTENT "#include \"mmq.cuh\"\nDECL_MMQ_CASE(GGML_TYPE_IQ3_S);\n" @ONLY)
  set(${result} "${_source}" PARENT_SCOPE)
endfunction()
