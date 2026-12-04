#!/usr/bin/env bash
# Usage: sdkrun.sh SDK(713|102) command [args...]. Runs with exactly one SDK on the library path
# (overrides the 7.13 LD_LIBRARY_PATH exported by paths.sh/guard). The 713 dirs equal production lib_dirs.
set -euo pipefail
sdk=$1; shift
sp=$HOME/ai/agent-frameworks/RedStrata/.venv-rocm$sdk/lib/python3.13/site-packages
case $sdk in
  713) export LD_LIBRARY_PATH=$sp/_rocm_sdk_libraries_gfx110X_all/lib:$sp/_rocm_sdk_devel/lib ;;
  102) export LD_LIBRARY_PATH=$sp/_rocm_sdk_devel/lib ;;
  *) echo "unknown sdk $sdk" >&2; exit 2 ;;
esac
unset ROCM_PATH HIP_PATH HSA_OVERRIDE_GFX_VERSION
exec "$@"
