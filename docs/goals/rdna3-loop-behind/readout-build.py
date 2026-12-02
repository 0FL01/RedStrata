"""Relink private readout probe ELFs from the existing gfx1103 Ninja build."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one readout source anchor: {old!r}')
    return text.replace(old, new)


def inkling_overlay(text):
    include = '#include "runtime.hpp"'
    text = replace(text, include, include + '\n#include ' + json.dumps(str(HERE / 'readout-probe.inc')))
    at = 'void Inkling2::run_visits(int n) {\n'
    text = replace(text, at, at + '''    static_assert(kWidth == readout::width);
    auto& ro = readout::probe;
    static thread_local bool checked_readout = false;
    if (!checked_readout) {
        cudaDeviceProp property{};
        ck(cudaGetDeviceProperties(&property, device_), "readout device");
        const char* frozen = std::getenv("STRATA_FREEZE_EXPERTS");
        const bool same_device = kernels::gfx_arch_is(property.gcnArchName, "gfx1103") && property.warpSize == 32;
        if (!same_device || !has_swa_delta() || !fused(1) || opt_.kv_grow || max_window() != 1 ||
            opt_.expert_swaps || dflash2_ || exact_window_ || prefetch_k_ || cold_skip_.on ||
            !frozen || std::string_view(frozen) != "1")
            throw std::logic_error("readout requires frozen gfx1103 dense Q8 W1, no draft/prefetch/skip");
        uint64_t placement = readout::hash_basis;
        for (const auto& layer : layers_) for (size_t j = 0; j < layer.slot.size(); ++j) {
            const uint8_t where = layer.slot[j] ? 1 : (!layer.uma_gu.empty() && layer.uma_gu[j] ? 2 : 0);
            placement = readout::hash_bytes(&where, 1, placement);
        }
        std::fprintf(stderr, "READOUT placement=%016llx\\n", (unsigned long long) placement);
        checked_readout = true;
    }
    if (!ro.pending.empty()) {
        const size_t bytes = ro.pending.size() * sizeof(float);
        const size_t sketch_bytes = ro.mode == readout::Mode::ridge ? ro.rank * sizeof(float) : 0;
        ro.params = static_cast<float*>(dmalloc(bytes + sketch_bytes, "readout model"));
        ck(cudaMemcpyAsync(ro.params, ro.pending.data(), bytes, cudaMemcpyHostToDevice, cs(st_)), "readout weights");
        ck(cudaStreamSynchronize(cs(st_)), "readout weights fence");
        std::vector<float>().swap(ro.pending);
    }
''')
    loop = '    for (visit_ = 0; visit_ < kVisits; ++visit_) {\n'
    return replace(text, loop, loop + '''        if (visit_ == kStart + kCore) {
            if (depth_n_ != 3) throw std::logic_error("readout expects the full pass-1 depth stack");
            if (ro.tape) readout::capture(0, pos_, n, depth_[2], r_, st_);
            if (serial_decode_ && ro.mode != readout::Mode::stock) {
                if (n != 1) throw std::logic_error("readout application requires W1");
                readout::apply(depth_[2], r_, st_);
                visit_ = kCoda;
            }
        } else if (ro.tape && visit_ == kCoda) {
            if (depth_n_ != 3) throw std::logic_error("readout expects the full pass-3 depth stack");
            readout::capture(1, pos_, n, depth_[2], r_, st_);
        }
''')


def main_overlay(text):
    header = '#include "engine.hpp"'
    text = replace(text, header, header + '''
namespace strata::poly::readout {
void configure(const char*, const char*, const char*, const std::string&);
}''')
    marker = '    std::unique_ptr<Engine> loaded;\n    try {\n'
    text = replace(text, marker, marker + '''        if (!want_serve || want_disk_sessions || o.batch || o.window != 1 || o.draft ||
            lookup || o.lookup_epoch || o.kv_grow ||
            cache.park_auto || cache.o.park_mib || cache.o.checkpoints || cache.hot.value_or(false) ||
            o.expert_swaps || !o.dflash2_model.empty())
            throw std::invalid_argument("private readout requires cold text GEN, --kv-whole, --prompt-cache 0");
        strata::poly::readout::configure(std::getenv("RO_MODE"), std::getenv("RO_PARAMS"),
                                         std::getenv("RO_BLOCKS"), o.model);
''')
    marker = '        if (line == "QUIT") break;\n        if (line.empty()) continue;'
    text = replace(text, marker, marker + '''
        if (line.rfind("GEN ", 0) != 0) {
            std::puts("ERR private readout accepts only text GEN or QUIT");
            std::fflush(stdout);
            continue;
        }''')
    marker = '            from_slot(ids);\n'
    text = replace(text, marker, '''            if (!file.empty() || std::any_of(ids.begin(), ids.end(), [](int32_t id) { return id < 0; }))
                throw std::invalid_argument("readout requires plain text IDs");
            ss.kept.drop(); engine.reset();
''' + marker)
    marker = '            if (failed) return 1;   // step() said ERR: the slots\' sequences are in no known state'
    return replace(text, marker, '''            std::fprintf(stderr, "fatal readout: %s\\n", e.what());
            return 1;''')


def build(ninja, out):
    out.mkdir()
    commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=ninja, text=True).splitlines()
    link, = (s for s in commands if ' -o strata-poly ' in s)

    def obj(name, label, overlay=None, replacement=None):
        original = f'CMakeFiles/strata-poly.dir/src/poly/{name}.o'
        argv, = (shlex.split(s) for s in commands if ' -c ' in s and f'-o {original} ' in s)
        oldsource = Path(argv[argv.index('-c') + 1])
        if not oldsource.is_absolute():
            oldsource = ninja / oldsource
        source = replacement or out / (label + oldsource.suffix)
        if overlay:
            source.write_text(overlay(oldsource.read_text()))
        target = out / (label + '.o')
        argv[argv.index('-c') + 1] = str(source)
        argv += ['-I', str(oldsource.parent), '-I', str(HERE)]
        for flag, value in [('-o', str(target)), ('-MT', str(target)), ('-MF', str(target) + '.d')]:
            argv[argv.index(flag) + 1] = value
        subprocess.run(argv, cwd=ninja, check=True)
        return original, shlex.quote(str(target))

    inkling = obj('inkling2.cu', 'readout-inkling', inkling_overlay)
    for name, main in [('readout-extract', obj('main.cpp', 'extract-main', replacement=HERE / 'readout-extract.cpp')),
                       ('cold-worker', obj('main.cpp', 'readout-main', main_overlay))]:
        dest = shlex.quote(str(out / name))
        command = replace(link, ' -o strata-poly ', f' -o {dest} ')
        command = command.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d', f'--dependency-file={dest}.d')
        for old, new in (inkling, main):
            command = replace(command, ' ' + old + ' ', ' ' + new + ' ')
        subprocess.run(command, cwd=ninja, shell=True, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ninja_dir', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    build(a.ninja_dir.resolve(), a.out.resolve())
