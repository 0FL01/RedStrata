# Match the audited stock HIP MMQ sources from 3cf03257, not a version label or Git checkout.
# Direct roles depend on the exact-end weight reads, J-wide ID reads, no stream-K,
# quantizer/host ABI and the four linked instantiations. Otherwise leave ordinary staging alone.
function(strata_phoenix_role_mmq_donor ggml result)
  set(${result} OFF PARENT_SCOPE)
  set(_files
    CMakeLists.txt
    src/CMakeLists.txt
    include/ggml.h
    include/ggml-alloc.h
    include/ggml-backend.h
    include/ggml-cpu.h
    include/ggml-cuda.h
    include/gguf.h
    src/ggml.c
    src/ggml-common.h
    src/ggml-impl.h
    src/ggml-quants.h
    src/ggml-threading.h
    src/ggml-cuda/common.cuh
    src/ggml-cuda/mma.cuh
    src/ggml-cuda/mmq.cuh
    src/ggml-cuda/mmq-load-tiles.cuh
    src/ggml-cuda/mmq-vec-dot.cuh
    src/ggml-cuda/quantize.cu
    src/ggml-cuda/quantize.cuh
    src/ggml-cuda/vecdotq.cuh
    src/ggml-cuda/vendors/hip.h
    src/ggml-cuda/mmq-config-ampere.cuh
    src/ggml-cuda/mmq-config-blackwell.cuh
    src/ggml-cuda/mmq-config-cdna.cuh
    src/ggml-cuda/mmq-config-gcn.cuh
    src/ggml-cuda/mmq-config-pascal-dp4a.cuh
    src/ggml-cuda/mmq-config-pascal-older.cuh
    src/ggml-cuda/mmq-config-rdna2.cuh
    src/ggml-cuda/mmq-config-rdna3.cuh
    src/ggml-cuda/mmq-config-rdna3-5.cuh
    src/ggml-cuda/mmq-config-rdna4.cuh
    src/ggml-cuda/template-instances/mmq-instance-iq3_xxs.cu
    src/ggml-cuda/template-instances/mmq-instance-iq3_s.cu
    src/ggml-cuda/template-instances/mmq-instance-iq4_xs.cu
    src/ggml-cuda/template-instances/mmq-instance-q4_k.cu)
  set(_manifest "")
  foreach(_name IN LISTS _files)
    set(_path "${ggml}/${_name}")
    # Use the same spelling as poly_mmq_iq_signs.cmake; Ninja rejects duplicate
    # configure inputs with distinct spellings that normalize to the same path.
    if(_name STREQUAL "src/ggml-common.h")
      set(_path "${ggml}/src/ggml-cuda/../ggml-common.h")
    endif()
    if(NOT EXISTS "${_path}" OR IS_DIRECTORY "${_path}")
      message(STATUS "Strata: Phoenix mapped-role MMQ off: missing audited GGML source ${_name}")
      return()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
    file(SHA256 "${_path}" _sha256)
    string(APPEND _manifest "${_name}:${_sha256}\n")
  endforeach()
  string(SHA256 _fingerprint "${_manifest}")
  if(NOT _fingerprint STREQUAL "de900310e61e665658b02889e0ef9c788233a3b9e15184a0bba74b69dea14695")
    message(STATUS "Strata: Phoenix mapped-role MMQ off: GGML source fingerprint is not qualified (${_fingerprint})")
    return()
  endif()
  set(${result} ON PARENT_SCOPE)
  message(STATUS "Strata: Phoenix mapped-role MMQ enabled (qualified GGML sources)")
endfunction()
