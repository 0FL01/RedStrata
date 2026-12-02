# Reuse the pinned ggml MMQ tiles and instantiate the five IQ2/IQ3 loaders with
# packed negation under separate symbols. Do not write to the ggml checkout or
# replace the stock instances (also used by STRATA_GGML_DIR builds).
function(strata_poly_mmq_iq_sign_sources mmq result)
  set(${result} "" PARENT_SCOPE)
  set(_files "${mmq}/mmq.cuh" "${mmq}/mmq-load-tiles.cuh" "${mmq}/mmq-vec-dot.cuh"
             "${mmq}/vecdotq.cuh" "${mmq}/../ggml-common.h")
  foreach(_file IN LISTS _files)
    if(NOT EXISTS "${_file}")
      message(STATUS "strata-poly: no packed-sign MMQ for this ggml layout")
      return()
    endif()
  endforeach()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_files})
  # 3cf03257: require the verified nonzero codebooks, unpack_ksigns bit layout,
  # and launcher signature even with independently patched STRATA_GGML_DIRs.
  file(SHA256 "${mmq}/../ggml-common.h" _book_hash)
  file(SHA256 "${mmq}/mmq-load-tiles.cuh" _loader_hash)
  file(SHA256 "${mmq}/vecdotq.cuh" _sign_hash)
  file(SHA256 "${mmq}/mmq.cuh" _abi_hash)
  if(NOT _book_hash STREQUAL "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c" OR
     NOT _loader_hash STREQUAL "f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c" OR
     NOT _sign_hash STREQUAL "a7fd4281ad9f0a6d9373c776325411d2522e0b62ffae2c16e91e667a1af251fe" OR
     NOT _abi_hash STREQUAL "50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b")
    message(STATUS "strata-poly: no packed-sign MMQ for unqualified ggml codebooks, loaders, or launcher")
    return()
  endif()
  file(READ "${mmq}/mmq-load-tiles.cuh" _loaders)
  set(_kinds iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s)
  foreach(_type IN LISTS _kinds)
    string(FIND "${_loaders}" "void ggml_cuda_mmq_load_tiles_${_type}(" _start)
    if(_start EQUAL -1)
      message(STATUS "strata-poly: no packed-sign MMQ for ggml's ${_type} loader")
      return()
    endif()
    string(SUBSTRING "${_loaders}" ${_start} -1 _tail)
    string(FIND "${_tail}" "\ntemplate <ggml_type" _end)
    string(SUBSTRING "${_tail}" 0 ${_end} _loader)
    set(_patched "${_loader}")
    if(_type STREQUAL "iq2_s" OR _type STREQUAL "iq3_s")
      set(_bits "signs_packed_8[l]")
    else()
      set(_bits "signs")
    endif()
    foreach(_half RANGE 0 1)
      set(_dot "__vsub4\\((grid_pos(\\.[xy]|\\[[01]\\])) \\^ signs${_half}, signs${_half}\\)")
      set(_mask "\n[ \t]*const int signs${_half} = __vcmpne4[^\n]*")
      if(NOT _patched MATCHES "${_dot}" OR NOT _patched MATCHES "${_mask}")
        message(STATUS "strata-poly: no packed-sign MMQ for ggml's ${_type} sign code")
        return()
      endif()
      math(EXPR _shift "4 * ${_half}")
      string(REGEX REPLACE "${_dot}" "poly_iq_packed_negate(\\1, ${_bits} >> ${_shift})" _patched "${_patched}")
      string(REGEX REPLACE "${_mask}" "" _patched "${_patched}")
    endforeach()
    string(REPLACE "${_loader}" "${_patched}" _loaders "${_loaders}")
  endforeach()
  # Include after the original dependencies and before the loader declarations.
  string(FIND "${_loaders}" "\ntemplate <ggml_type" _insert)
  if(_insert EQUAL -1)
    return()
  endif()
  string(SUBSTRING "${_loaders}" 0 ${_insert} _preamble)
  string(SUBSTRING "${_loaders}" ${_insert} -1 _body)
  set(_helper [=[

static __device__ __forceinline__ int poly_iq_packed_negate(int grid, uint32_t bits) {
    // Codebook bytes in these five formats are strictly positive. A selected
    // complemented byte is never 0xff, so packed +1 cannot carry between bytes.
    const uint32_t one = ((bits & 15u) * 0x00204081u) & 0x01010101u;
    return (uint32_t(grid) ^ (one * 255u)) + one;
}
]=])
  set(_out "${CMAKE_CURRENT_BINARY_DIR}/poly-mmq-iq-signs")
  file(MAKE_DIRECTORY "${_out}")
  file(CONFIGURE OUTPUT "${_out}/mmq-load-tiles.cuh" CONTENT "${_preamble}${_helper}${_body}" @ONLY)
  # Both dependent headers include mmq.cuh back. Keep those includes inside
  # this overlay, and rename all matmul entry points to avoid ODR conflicts.
  file(READ "${mmq}/mmq.cuh" _mmq)
  string(REPLACE "mul_mat_q" "poly_iq_packed_mul_mat_q" _mmq "${_mmq}")
  file(CONFIGURE OUTPUT "${_out}/mmq.cuh" CONTENT "${_mmq}" @ONLY)
  configure_file("${mmq}/mmq-vec-dot.cuh" "${_out}/mmq-vec-dot.cuh" COPYONLY)
  set(_sources "")
  foreach(_type IN LISTS _kinds)
    string(TOUPPER "${_type}" _quant)
    set(_source "${_out}/mmq-iq-signs-${_type}.hip")
    file(CONFIGURE OUTPUT "${_source}" CONTENT "#include \"mmq.cuh\"\nDECL_MMQ_CASE(GGML_TYPE_${_quant});\n" @ONLY)
    list(APPEND _sources "${_source}")
  endforeach()
  set(${result} "${_sources}" PARENT_SCOPE)
endfunction()
