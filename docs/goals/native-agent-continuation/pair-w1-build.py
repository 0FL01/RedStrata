#!/usr/bin/env python3
"""Relink a private Phoenix worker from a completed gfx1103 CMake/Ninja build.

Run the resulting strata-poly with STRATA_PHOENIX_PAIR_W1=0 or =1 inside
guard.sh. Pass the combined build used for both legs as BUILD; OUT is new.
"""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess


ENTRY = '''void iq_mmvq_slots(int t, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    slots_of(t, slots, count, n_in, n_out, stream);
}'''

PILOT = '''#if defined(__HIP_PLATFORM_AMD__)
namespace {
bool try_pair_w1(int t, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    if (n_in != 2304 || n_out != 2304 || count < 1 || count > 8) return false;
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_PHOENIX_PAIR_W1");
        if (!v || v[0] != '1' || v[1] != '\\0') return false;
        int device = 0;
        cudaDeviceProp p{};
        return cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&p, device) == cudaSuccess &&
               p.warpSize == 32 && gfx_arch_is(p.gcnArchName, "gfx1103");
    }();
    if (!enabled) return false;
    // The slot API has no request width. Admit only the one-activation shape.
    for (int i = 1; i < count; ++i)
        if (slots.x[i] != slots.x[0]) return false;

    const auto launch = [&]<int Type>() {
        SlotGroups groups;
        groups.count = count;
        groups.largest = 1;
        for (int i = 0; i < count; ++i) {
            groups.slot[i] = static_cast<uint8_t>(i);
            groups.start[i + 1] = static_cast<uint8_t>(i + 1);
        }
        const dim3 grid(1152 / 4, count), block(32, 4);
        const size_t rb = iq_row_bytes(Type, 2304);
        const auto st = static_cast<cudaStream_t>(stream);
        // Match slots_of: IQ1_S always uses the ordinary reduction and keeps ds.y.
        if constexpr (Type == 19) {
            iq_paired_gate_slots<Type, 1, false><<<grid, block, 0, st>>>(slots, groups, rb);
        } else if (iq_packed_slots_enabled()) {
            iq_paired_gate_slots<Type, 1, true><<<grid, block, 0, st>>>(slots, groups, rb);
        } else {
            iq_paired_gate_slots<Type, 1, false><<<grid, block, 0, st>>>(slots, groups, rb);
        }
        check("Inkling paired W1 slots");
        return true;
    };
    switch (t) {
        case 16: return launch.template operator()<16>();
        case 17: return launch.template operator()<17>();
        case 18: return launch.template operator()<18>();
        case 19: return launch.template operator()<19>();
        case 21: return launch.template operator()<21>();
        case 22: return launch.template operator()<22>();
        default: return false;
    }
}
}  // namespace
#endif

''' + ENTRY.replace('    slots_of(', '''#if defined(__HIP_PLATFORM_AMD__)
    if (try_pair_w1(t, slots, count, n_in, n_out, stream)) return;
#endif
    slots_of(''')


def command_steps(build):
    output = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True)
    for line in output.splitlines():
        for step in line.split(' && '):
            yield shlex.split(step)


def operand(command, flag):
    return command[command.index(flag) + 1] if flag in command else ''


def run(command, cwd):
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--leaf', type=Path, help='build the real-weight parity leaf with the same private archive')
    args = parser.parse_args()
    build, out = args.build.resolve(), args.out.resolve()
    if out.is_relative_to(build):
        parser.error('OUT must be outside BUILD')

    steps = list(command_steps(build))
    compile_cmd, = (c for c in steps if Path(operand(c, '-c')).name == 'iq_kernels.cu')
    link_cmd, = (c for c in steps if Path(operand(c, '-o')).name == 'strata-poly')
    if not all('--offload-arch=gfx1103' in cmd for cmd in (compile_cmd, link_cmd)):
        parser.error('BUILD does not compile and link a gfx1103 worker')
    old_member = operand(compile_cmd, '-o')
    archive_arg, = (arg for arg in link_cmd if Path(arg).name == 'libstrata_kernels.a')
    archiver, = (c[0] for c in steps if len(c) > 3 and c[2] == archive_arg and old_member in c[3:])
    archive = build / archive_arg
    with archive.open('rb') as binary:
        if binary.read(8) != b'!<arch>\n':
            parser.error('the existing kernels archive must be non-thin')
    member = Path(old_member).name
    members = subprocess.check_output([archiver, 't', str(archive)], text=True).splitlines()
    if members.count(member) != 1:
        parser.error(f'the existing archive must contain exactly one {member}')

    original = build / operand(compile_cmd, '-c')
    code = original.read_text()
    if code.count(ENTRY) != 1 or 'iq_paired_gate_slots(MmvqSlots ' not in code or 'bool iq_packed_slots_enabled()' not in code:
        parser.error('BUILD source lacks the expected paired gate/up kernel or stock slot entry point')
    os.umask(0o077)
    out.mkdir()
    source, obj = out / original.name, out / member
    source.write_text(code.replace(ENTRY, PILOT))
    for flag, path in (('-c', source), ('-o', obj), ('-MF', out / 'iq_kernels.d'), ('-MT', obj)):
        if flag in compile_cmd:
            compile_cmd[compile_cmd.index(flag) + 1] = str(path)
    compile_cmd.extend(('-iquote', str(original.parent)))
    run(compile_cmd, build)

    private_archive = out / archive.name
    shutil.copyfile(archive, private_archive)
    run([archiver, 'rs', str(private_archive), str(obj)], out)
    link_cmd[link_cmd.index(archive_arg)] = str(private_archive)
    link_cmd[link_cmd.index('-o') + 1] = str(out / 'strata-poly')
    for i, arg in enumerate(link_cmd):
        if arg.startswith('--dependency-file='):
            link_cmd[i] = f'--dependency-file={out / "link.d"}'
    run(link_cmd, build)
    if args.leaf:
        main, = (c for c in steps if operand(c, '-c').endswith('/src/poly/main.cpp'))
        leaf = out / 'leaf.o'
        for flag, path in (('-c', args.leaf.resolve(strict=True)), ('-o', leaf), ('-MT', leaf), ('-MF', out / 'leaf.d')):
            if flag in main:
                main[main.index(flag) + 1] = str(path)
        run(main, build)
        link_cmd = [a for a in link_cmd if not a.startswith('CMakeFiles/strata-poly.dir/')]
        link_cmd[link_cmd.index('-o') + 1] = str(out / 'leaf')
        run([link_cmd[0], str(leaf), *link_cmd[1:]], build)


if __name__ == '__main__':
    main()
