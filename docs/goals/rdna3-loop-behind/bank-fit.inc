// Included only in the private Inkling TU. The protocol thread owns one cold
// request at a time; the fit is never part of a session or persisted to disk.
#include "bank-fit.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string_view>

namespace strata::poly {
namespace {

constexpr int kBankFitWidth = 2304;
using BankClock = std::chrono::steady_clock;

struct BankRequest {
    BankRequest(int first, int end, bool ridge) : first(first), end(end), next(first), ridge(ridge) {
        fit.reset(end - first, ridge);
    }

    bank_fit::Fit fit{kBankFitWidth};
    int first, end, next;
    bool ridge, fitted = false;
    int reads = 0, rows = 0, uploads = 0;
    double capture_ms = 0, fit_ms = 0, read_ms = 0, predict_ms = 0, upload_ms = 0;
};

thread_local std::unique_ptr<BankRequest> bank_request;

double bank_ms(BankClock::time_point from) {
    return std::chrono::duration<double, std::milli>(BankClock::now() - from).count();
}

}  // namespace

void lb_bank_fit_begin(const int32_t* ids, int count) {
    bank_request.reset();
    const char* setting = std::getenv("LB_BANK_FIT");
    const std::string_view mode = setting ? setting : "0";
    if (mode == "0") return;
    const char* fold = std::getenv("LB_FOLD");
    const char* depth = std::getenv("LB_PROBE_DEPTH");
    if ((mode != "ridge" && mode != "mean") || !fold || std::string_view(fold) != "5")
        throw std::invalid_argument("LB_BANK_FIT requires ridge or mean and LB_FOLD=5");
    if (depth && std::string_view(depth) != "3")
        throw std::invalid_argument("bank-fit requires native three-pass prefill");
    const int end = bank_fit::source_end(ids, count);
    if (!end) throw std::invalid_argument("bank-fit needs prompt rows before the first assistant/tool opener");
    bank_request = std::make_unique<BankRequest>(std::max(0, end - bank_fit::kMaxRows), end, mode == "ridge");
}

void lb_bank_fit_end() {
    if (!bank_request) return;
    const auto& b = *bank_request;
    std::fprintf(stderr, "LB bank-fit %s samples=%d start=%d end=%d batches=%d rows=%d uploads=%d "
                         "capture_ms=%.3f fit_ms=%.3f query_ms=%.3f predict_ms=%.3f upload_ms=%.3f\n",
                 b.ridge ? "ridge" : "mean", b.next - b.first, b.first, b.end, b.reads, b.rows, b.uploads,
                 b.capture_ms, b.fit_ms, b.read_ms, b.predict_ms, b.upload_ms);
    bank_request.reset();
}

}  // namespace strata::poly
