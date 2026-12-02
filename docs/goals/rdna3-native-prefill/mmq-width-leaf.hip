// Replay real GGUF products under measured routing skew, changing only the
// stock gfx1103 WMMA tile-width hint. No prototype kernel or weight conversion.
#include <hip/hip_runtime.h>
#include "mmq.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

using strata::poly::Mmq;
void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template<class T> T* device(size_t n) { T* p; ck(hipMalloc(&p, n*sizeof(T))); return p; }
template<class T> void upload(T* p, const std::vector<T>& v) {
    ck(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
}
struct Shape { int capture, type, N, K, E, total, most, hint, tier; std::vector<int> counts; };

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: mmq-width-leaf model.gguf routing.log train|holdout");
    const bool holdout = std::string(argv[3]) == "holdout";
    std::map<std::tuple<int, int, int, int>, std::vector<Shape>> cohorts;
    std::ifstream in(argv[2]);
    std::string line;
    int capture = 0;
    while (std::getline(in, line)) {
        if (!line.starts_with("RECON_MMQ ")) continue;
        std::istringstream row(line);
        std::string tag;
        int routed;
        Shape s{};
        s.capture = ++capture;
        row >> tag >> s.type >> s.N >> s.K >> s.E >> s.total >> s.most >> s.hint >> routed;
        if (!routed || (s.type != 42 && (s.type < 16 || s.type > 22)) || s.K > 2304 || s.N != 2304) continue;
        int n;
        while (row >> n) s.counts.push_back(n);
        if (int(s.counts.size()) != s.E || *std::max_element(s.counts.begin(), s.counts.end()) != s.most) return 2;
        s.tier = s.E < 64 ? 3 : s.most <= 32 ? 0 : s.most <= 128 ? 1 : 2;
        cohorts[{s.type,s.K,s.N,s.tier}].push_back(s);
    }
    if (cohorts.empty()) return 2;
    const strata::GgufFile model(argv[1]);
    hipStream_t stream;
    hipEvent_t a, b;
    ck(hipStreamCreate(&stream)); ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
    Mmq mm;
    using Key = std::tuple<int, int, int>;
    Key loaded{-1, 0, 0};
    uint8_t* w = nullptr;
    size_t expert_bytes = 0;
    for (auto& [k, all] : cohorts) {
        auto [type, K, N, tier] = k;
        if (all.size() < 3) continue;
        std::sort(all.begin(), all.end(), [](const Shape& a, const Shape& b) {
            return std::accumulate(a.counts.begin(),a.counts.end(),0) < std::accumulate(b.counts.begin(),b.counts.end(),0);
        });
        if (loaded != Key{type,K,N}) {
            if (w) ck(hipFree(w));
            auto tensor = std::find_if(model.tensors().begin(), model.tensors().end(), [&](const auto& t) {
                return t.type == uint32_t(type) && t.shape.size() == 3 && t.shape[0] == uint64_t(K) &&
                       t.shape[1] == uint64_t(N) && t.shape[2] == 128;
            });
            if (tensor == model.tensors().end()) return 3;
            size_t bytes = strata::tensor_payload_bytes(*tensor);
            expert_bytes = bytes / 128;
            w = device<uint8_t>(bytes + 4096);
            ck(hipMemcpy(w, model.tensor_data(*tensor), bytes, hipMemcpyHostToDevice));
            ck(hipMemset(w+bytes, 0, 4096));
            loaded = {type,K,N};
            std::printf("weights=%s type=%d K=%d N=%d bytes=%zu\n", tensor->name.c_str(), type, K, N, bytes);
        }
        size_t first = all.size()/(holdout ? 4 : 3), second = all.size()/2;
        if (holdout) second = std::min(all.size()-1, 3*all.size()/4);
        for (size_t sample : {first, second}) {
            const auto& s = all[sample];
            std::vector<int> bounds(s.E+1, 0), ids(s.total+128, 0);
            std::partial_sum(s.counts.begin(), s.counts.end(), bounds.begin()+1);
            for (int i = 0; i < s.total; ++i) ids[i] = s.total - 1 - i;
            auto* db = device<int>(bounds.size()); upload(db,bounds);
            auto* di = device<int>(ids.size()); upload(di,ids);
            const size_t xsize = size_t(s.total)*K, ysize = size_t(s.total)*N;
            std::vector<float> x(xsize);
            std::mt19937 rng(117);
            for (auto& v : x) v = int(rng() & 65535)/32768.f-1.f;
            auto* sx = device<float>(xsize); upload(sx,x);
            auto* q = device<uint8_t>(Mmq::q8_bytes(s.total,K));
            auto* y = device<float>(ysize);
            Mmq::quantize(sx,nullptr,q,type,K,K,s.total,stream);
            ck(hipStreamSynchronize(stream)); ck(hipFree(sx));
            // Repeat in a varied order: it is easy to mistake a ramping APU for a better tile.
            std::vector<int> hints{16,32,48,64,96,128};
            std::shuffle(hints.begin(), hints.end(), rng);
            hints.insert(hints.begin(), 0);
            hints.push_back(0);
            std::vector<float> ref(size_t(bounds.back())*N), read(ref.size());
            ck(hipMemset(y, 0, ysize*4));
            for (size_t j = 0; j < hints.size(); ++j) {
                const int hint = hints[j] == 0 ? s.hint : hints[j];
                const auto run = [&] { mm.mul(w,type,N,K,expert_bytes,s.E,q,db,di,s.total,s.most,y,N,stream,hint); };
                run(); run(); ck(hipStreamSynchronize(stream));
                float seq[5];
                for (auto& t : seq) {
                    ck(hipEventRecord(a,stream)); run(); ck(hipEventRecord(b,stream)); ck(hipEventSynchronize(b));
                    ck(hipEventElapsedTime(&t,a,b));
                }
                std::sort(seq,seq+5);
                auto& dest = j == 0 ? ref : read;
                ck(hipMemcpy(dest.data(), y + (size_t(s.total) - bounds.back())*N, dest.size()*4, hipMemcpyDeviceToHost));
                const bool parity = std::memcmp(ref.data(),dest.data(),ref.size()*4) == 0;
                std::printf("capture=%d type=%d K=%d tier=%d experts=%d rows=%d max=%d hint=%d control=%d ms=%.5f parity=%d\n",
                            s.capture,type,K,tier,s.E,bounds.back(),s.most,hint,hints[j]==0,seq[2],parity);
                std::fflush(stdout);
                if (!parity) return 4;
            }
            ck(hipFree(y)); ck(hipFree(q)); ck(hipFree(di)); ck(hipFree(db));
            if (first == second) break;
        }
    }
    if (w) ck(hipFree(w));
    ck(hipEventDestroy(a)); ck(hipEventDestroy(b)); ck(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
