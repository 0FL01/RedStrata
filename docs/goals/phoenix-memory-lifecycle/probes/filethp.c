// Can this host back a read-only GGUF file mapping with huge pages (no copy)? filethp GGUF OFFSET MIB
// mmap PROT_READ MAP_SHARED (as the engine) and MAP_PRIVATE, madvise(MADV_HUGEPAGE), MADV_COLLAPSE, then report the
// mapping's FilePmdMapped / AnonHugePages / Rss from /proc/self/smaps and the call results.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
static void report(const char* tag, void* p, size_t n) {
  FILE* f = fopen("/proc/self/smaps", "r"); char line[512]; int in = 0; long rss = 0, pmd = 0, anon = 0;
  while (fgets(line, sizeof line, f)) {
    unsigned long lo, hi; long v;
    if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' ')) { in = lo < (uintptr_t) p + n && hi > (uintptr_t) p; continue; }
    if (!in) continue;
    if (sscanf(line, "Rss: %ld kB", &v) == 1) rss += v;
    if (sscanf(line, "FilePmdMapped: %ld kB", &v) == 1) pmd += v;
    if (sscanf(line, "AnonHugePages: %ld kB", &v) == 1) anon += v;
  }
  fclose(f);
  printf("%-34s Rss %ld kB FilePmdMapped %ld kB AnonHugePages %ld kB\n", tag, rss, pmd, anon);
}
int main(int argc, char** argv) {
  const char* path = argv[1]; off_t off = strtoll(argv[2], 0, 10) & ~((off_t) (2 << 20) - 1); size_t n = (size_t) atoi(argv[3]) << 20;
  int fd = open(path, O_RDONLY);
  for (int priv = 0; priv < 2; ++priv) {
    // 2 MiB-aligned virtual address so a PMD can map it
    char* hint = mmap(0, n + (2 << 20), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char* at = (char*) (((uintptr_t) hint + (2 << 20) - 1) & ~((uintptr_t) (2 << 20) - 1));
    munmap(hint, n + (2 << 20));
    char* p = mmap(at, n, PROT_READ, (priv ? MAP_PRIVATE : MAP_SHARED) | MAP_FIXED_NOREPLACE, fd, off);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }
    const char* kind = priv ? "MAP_PRIVATE" : "MAP_SHARED";
    volatile unsigned s = 0; for (size_t i = 0; i < n; i += 4096) s += (unsigned char) p[i];
    char t[64]; snprintf(t, sizeof t, "%s touched", kind); report(t, p, n);
    int r1 = madvise(p, n, MADV_HUGEPAGE); int e1 = errno;
    int r2 = madvise(p, n, MADV_COLLAPSE); int e2 = errno;
    printf("  MADV_HUGEPAGE %d (%s), MADV_COLLAPSE %d (%s)\n", r1, r1 ? strerror(e1) : "ok", r2, r2 ? strerror(e2) : "ok");
    snprintf(t, sizeof t, "%s after collapse", kind); report(t, p, n);
    munmap(p, n);
  }
  return 0;
}
