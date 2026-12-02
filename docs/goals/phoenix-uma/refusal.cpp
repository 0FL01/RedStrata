// Private test worker only. Build: c++ -shared -fPIC refusal.cpp -ldl -o refusal.so
// Simulate best-effort HIP registration / device-address refusals and count actual releases.
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

namespace {
std::atomic<unsigned> attempts{}, lookups{}, accepted{}, released{}, denied{}, unmapped{};
bool enabled() {
    const char* path = std::getenv("PHOENIX_REFUSE_FILE");
    return path && access(path, F_OK) == 0;
}
template<class T> T next(const char* name) {
    T fn = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    if (!fn) std::abort();
    return fn;
}
}

extern "C" int hipHostRegister(void* ptr, size_t n, unsigned flags) {
    static const auto real = next<decltype(&hipHostRegister)>("hipHostRegister");
    if (++attempts % 5 == 0 && enabled()) { ++denied; return 1; }
    const int err = real(ptr, n, flags);
    if (!err) ++accepted;
    return err;
}
extern "C" int hipHostGetDevicePointer(void** out, void* ptr, unsigned flags) {
    static const auto real = next<decltype(&hipHostGetDevicePointer)>("hipHostGetDevicePointer");
    if (++lookups % 7 == 0 && enabled()) { ++unmapped; *out = nullptr; return 1; }
    return real(out, ptr, flags);
}
extern "C" int hipHostUnregister(void* ptr) {
    static const auto real = next<decltype(&hipHostUnregister)>("hipHostUnregister");
    const int err = real(ptr);
    if (!err) ++released;
    return err;
}
__attribute__((destructor)) static void receipt() {
    std::fprintf(stderr, "test-registry accepted=%u released=%u refused=%u no_address=%u\n",
                 accepted.load(), released.load(), denied.load(), unmapped.load());
}
