"""Add the bank-fit hooks to the generated fold Inkling and cold main sources."""

import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'bank-fit expected one source anchor: {old}')
    return text.replace(old, new)


CAPTURE = '''
            if (bank_request && !serial_decode_ && visit_ == kStart + 2 * kCore) {
                auto& b = *bank_request;
                const int start = std::max(int(pos_), b.first);
                const int end = std::min(int(pos_) + n, b.end);
                if (start < end) {
                    if (start != b.next) throw std::logic_error("bank-fit prompt capture is discontinuous");
                    const auto t = BankClock::now();
                    const float* inputs[] = {prelude_, bank0_, bank1_};
                    for (int plane = b.ridge ? 0 : 1; plane < 3; ++plane)
                        ck(cudaMemcpyAsync(b.fit.samples(plane, start - b.first),
                                           inputs[plane] + (start - pos_) * kWidth,
                                           size_t(end - start) * kWidth * sizeof(float),
                                           cudaMemcpyDeviceToHost, cs(st_)), "bank-fit prompt capture");
                    ck(cudaStreamSynchronize(cs(st_)), "bank-fit prompt fence");
                    b.capture_ms += bank_ms(t);
                    b.next = end;
                    ++b.reads;
                    if (end == b.end) {
                        const auto fit_start = BankClock::now();
                        b.fit.fit();
                        b.fit_ms = bank_ms(fit_start);
                        b.fitted = true;
                    }
                }
            }
'''


APPLY = '''else if (bank_request) {
            auto& b = *bank_request;
            if (!b.fitted || b.next != b.end) throw std::logic_error("bank-fit prompt is incomplete");
            if (b.ridge || b.rows == 0) {
                if (b.ridge) {
                    const auto t = BankClock::now();
                    ck(cudaMemcpyAsync(b.fit.query(), r_, kWidth * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
                       "bank-fit live prelude");
                    ck(cudaStreamSynchronize(cs(st_)), "bank-fit query fence");
                    b.read_ms += bank_ms(t);
                }
                const auto predict_start = BankClock::now();
                b.fit.predict();
                b.predict_ms += bank_ms(predict_start);
                const auto upload_start = BankClock::now();
                ck(cudaMemcpyAsync(bank0_, b.fit.bank(0), kWidth * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "bank-fit bank0");
                ck(cudaMemcpyAsync(bank1_, b.fit.bank(1), kWidth * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "bank-fit bank1");
                ck(cudaStreamSynchronize(cs(st_)), "bank-fit upload fence");
                b.upload_ms += bank_ms(upload_start);
                ++b.uploads;
            }
            ++b.rows;
        } '''


def inkling_overlay(text):
    """Apply after build.py has inserted fold.inc into run_visits."""
    header = '#include "inkling2.hpp"'
    path = json.dumps(str(HERE / 'bank-fit.inc'))
    text = replace_one(text, header, header + '\n#include ' + path)
    reset_bank = '            axpy(r_, 1.f, bank1_, n * kWidth, false, st_);\n'
    text = replace_one(text, reset_bank, reset_bank + CAPTURE)
    zero = 'else { zero_vram(bank0_, kWidth*sizeof(float)); zero_vram(bank1_, kWidth*sizeof(float)); }'
    text = replace_one(text, zero, APPLY + zero)
    runner = 'void Inkling2::run_visits(int n) {\n'
    return replace_one(text, runner, runner + '''    static_assert(kWidth == kBankFitWidth);
    if (bank_request && (!has_swa_delta() || max_window() != 1 || opt_.expert_swaps ||
                         uses_dflash2() || exact_window_ || windowed_ || !images_.empty()))
        throw std::logic_error("bank-fit requires cold single-sequence dense Q8 W1");
''')


def cold_overlay(text):
    """Apply after build.py added the cold protocol guards and reset."""
    includes = '#include "engine.hpp"'
    text = replace_one(text, includes, includes + '''
namespace strata::poly {
void lb_bank_fit_begin(const int32_t* ids, int count);
void lb_bank_fit_end();
}''')
    start = '            ss.kept.drop(); engine.reset();\n'
    text = replace_one(text, start, start + '            strata::poly::lb_bank_fit_begin(ids.data(), int(ids.size()));\n')
    end = '            if (r.gave_way >= 0) {'
    return replace_one(text, end, '            strata::poly::lb_bank_fit_end();\n' + end)


if __name__ == '__main__':
    inkling, cold, output = (Path(arg) for arg in sys.argv[1:])
    output.mkdir()
    (output / inkling.name).write_text(inkling_overlay(inkling.read_text()))
    (output / cold.name).write_text(cold_overlay(cold.read_text()))
