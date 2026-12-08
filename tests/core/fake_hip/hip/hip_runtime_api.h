#pragma once

// Test-only declarations for the registration owner's host state machine. No GPU runtime is linked.
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorUnknown = 1 };
constexpr unsigned hipHostRegisterReadOnly = 1u;
constexpr unsigned hipHostRegisterMapped = 2u;
hipError_t hipHostRegister(void*, size_t, unsigned);
hipError_t hipHostUnregister(void*);
hipError_t hipHostGetDevicePointer(void**, void*, unsigned);
hipError_t hipGetLastError();
const char* hipGetErrorString(hipError_t);
