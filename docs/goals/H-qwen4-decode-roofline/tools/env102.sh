# ROCm 10.2 (stable whl-next, gfx1031) only: no 7.13 directory on any path
S=$HOME/.local/share/strata-sdk/rocm102-gfx1031/.venv/lib/python3.13/site-packages
export SDK102=$S/_rocm_sdk_devel
export LD_LIBRARY_PATH=$S/_rocm_sdk_devel/lib
unset ROCM_PATH HIP_PATH HSA_OVERRIDE_GFX_VERSION
export STRATA_IQ_MT_MIN=1 OPENBLAS_NUM_THREADS=8 STRATA_SCORES_THREAD=1 STRATA_MMQ_KQ=1 STRATA_DENSE_MMQ=1
