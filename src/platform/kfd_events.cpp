// src/platform/kfd_events.cpp - the KFD SMI listener behind include/strata/platform/kfd_events.hpp.
#include "strata/platform/kfd_events.hpp"

#include <atomic>
#include <cstring>
#include <string>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/kfd_ioctl.h>)
#include <linux/kfd_ioctl.h>
#if defined(AMDKFD_IOC_SMI_EVENTS)   // Linux 5.11+; the queue events (9, 10) came later and are just never sent before
#define STRATA_HAVE_KFD_SMI 1
#endif
#endif
#endif

#if defined(STRATA_HAVE_KFD_SMI)
#include <cerrno>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <linux/kfd_ioctl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#endif

namespace strata::platform::kfd {
namespace {
std::atomic<bool> g_listening{false};
std::mutex g_start_mu;
}  // namespace

bool listening() { return g_listening.load(std::memory_order_acquire); }

#if defined(STRATA_HAVE_KFD_SMI)
int64_t now_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_BOOTTIME, &ts) != 0) return 0;
    return (int64_t) ts.tv_sec * 1000000000 + ts.tv_nsec;
}

namespace {
// the KFD node of the GPU at domain:bus:device (its gpu_id; 0: none). location_id is the PCI bus/device/function.
uint32_t gpu_id_for(int domain, int bus, int device) {
    const std::string root = "/sys/class/kfd/kfd/topology/nodes/";
    DIR* d = opendir(root.c_str());
    if (d == nullptr) return 0;
    uint32_t found = 0;
    while (dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string node = root + e->d_name;
        uint32_t gpu_id = 0;
        std::ifstream(node + "/gpu_id") >> gpu_id;
        if (gpu_id == 0) continue;   // a CPU node
        std::ifstream props(node + "/properties");
        std::string key;
        long long value = 0;
        long long location = -1, dom = 0;
        while (props >> key >> value) {
            if (key == "location_id") location = value;
            else if (key == "domain") dom = value;
        }
        if (location >= 0 && dom == domain && (location >> 8) == bus && ((location >> 3) & 31) == device) {
            found = gpu_id;
            break;
        }
    }
    closedir(d);
    return found;
}

void listen_loop(int fd) {
    pollfd p{fd, POLLIN, 0};
    char buf[4097];
    std::string pending;
    while (poll(&p, 1, -1) > 0 && (p.revents & POLLIN)) {
        const ssize_t got = read(fd, buf, sizeof(buf) - 1);
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            break;
        }
        pending.append(buf, (size_t) got);
        size_t at = 0;
        for (size_t nl; (nl = pending.find('\n', at)) != std::string::npos; at = nl + 1)
            tracker().feed(pending.substr(at, nl - at).c_str());
        pending.erase(0, at);
    }
    close(fd);
    g_listening.store(false, std::memory_order_release);
}
}  // namespace

bool start(int pci_domain, int pci_bus, int pci_device, char* why, size_t why_len) {
    std::lock_guard<std::mutex> g(g_start_mu);
    if (listening()) return true;
    auto fail = [&](const char* what) {
        if (why != nullptr && why_len > 0) std::snprintf(why, why_len, "%s", what);
        return false;
    };
    const uint32_t gpu_id = gpu_id_for(pci_domain, pci_bus, pci_device);
    if (gpu_id == 0) return fail("no KFD node for this GPU's PCI address");
    const int dev = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (dev < 0) return fail("cannot open /dev/kfd");
    kfd_ioctl_smi_events_args a{};
    a.gpuid = gpu_id;
    const int r = ioctl(dev, AMDKFD_IOC_SMI_EVENTS, &a);
    close(dev);
    if (r < 0) return fail("the kernel refused the SMI event stream");
    // KFD_SMI_EVENT_QUEUE_EVICTION = 9, KFD_SMI_EVENT_QUEUE_RESTORE = 10 (by number: older headers lack the names)
    const uint64_t mask = (1ull << (9 - 1)) | (1ull << (10 - 1));
    if (write((int) a.anon_fd, &mask, sizeof mask) != (ssize_t) sizeof mask) {
        close((int) a.anon_fd);
        return fail("the SMI event stream refused the event mask");
    }
    tracker().set_pid((long) getpid());
    try {
        std::thread(listen_loop, (int) a.anon_fd).detach();
    } catch (...) {
        close((int) a.anon_fd);
        return fail("no thread for the SMI event stream");
    }
    g_listening.store(true, std::memory_order_release);
    return true;
}
#else
int64_t now_ns() { return 0; }
bool start(int, int, int, char* why, size_t why_len) {
    if (why != nullptr && why_len > 0) std::snprintf(why, why_len, "not a Linux build with the KFD headers");
    return false;
}
#endif

}  // namespace strata::platform::kfd
