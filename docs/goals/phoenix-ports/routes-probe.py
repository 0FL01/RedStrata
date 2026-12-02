"""Build and summarize a private W1 routing probe for the disk-43 continuation."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import runpy


def build(qualifier_path, build_path, output):
    qualifier = runpy.run_path(str(qualifier_path.resolve()))
    replace = qualifier['replace']

    def engine_overlay(source):
        text = qualifier['engine_overlay'](source)
        marker = '        if (pool_) pool_take(L, il, host, n_host);'
        text = replace(text, marker, '''        if (serial_decode_ && !block_pass_ && !exact_window_ && n == 1 && pos_ >= 65536 &&
            spec_fast::anchor.phase == spec_fast::Phase::Idle) {
            if (opt_.skip_weight || opt_.tail_skip || cold_skip_.on)
                throw std::logic_error("route capture requires all selected experts");
            const int visit = moe_visit();
            if (visit == 0) {
                uint64_t hash = 14695981039346656037ull;
                int resident = 0, uma = 0, host = 0;
                for (const auto& layer : layers_) for (size_t e = 0; e < layer.slot.size(); ++e) {
                    const int where = layer.slot[e] ? 1 : (!layer.uma_gu.empty() && layer.uma_gu[e] ? 2 : 0);
                    resident += where == 1;
                    uma += where == 2;
                    host += where == 0;
                    hash = (hash ^ where) * 1099511628211ull;
                }
                std::fprintf(stderr, "ROUTES_MAP %lld %016llx %d %d %d\\n", (long long) pos_,
                             (unsigned long long) hash, resident, uma, host);
            }
            std::fprintf(stderr, "ROUTES_W1 %lld %d %d", (long long) pos_, visit, il);
            for (int i = 0; i < n_cached; ++i)
                std::fprintf(stderr, " %c%d", L.slot[cached[i].e] ? 'R' : 'U', cached[i].e);
            for (int i = 0; i < n_host; ++i) std::fprintf(stderr, " C%d", host_e[i]);
            std::fputc('\\n', stderr);
        }
''' + marker)
        marker = '    if (private_window && width < 2) ++profile_qual::declines.backing;'
        text = replace(text, marker, '''    if (private_window && width < 2) {
        ++profile_qual::declines.backing;
        std::fprintf(stderr, "ROUTES_DECLINE %lld backing %d %lld %lld\\n", (long long) pos_, most,
                     (long long) kv_rows_, (long long) opt_.max_context);
    }''')
        marker = '                    if (private_window) ++profile_qual::declines.experts;'
        return replace(text, marker, '''                    if (private_window) {
                        ++profile_qual::declines.experts;
                        std::fprintf(stderr, "ROUTES_DECLINE %lld experts %td %zu\\n", (long long) pos_,
                                     &l - layers_.data(), e);
                    }''')

    relink = qualifier['BASE']['build']
    relink.__globals__.update(inkling_overlay=qualifier['inkling_overlay'], engine_overlay=engine_overlay,
                              main_overlay=qualifier['main_overlay'])
    relink(build_path.resolve(), output.resolve())
    (output / 'spec-fast-worker').rename(output / 'routes-worker')


def report(stderr, wire):
    first, emitted, visits, picks = 65536, 32, 48, 8
    positions = range(first, first + emitted - 1)
    per_pos = defaultdict(list)
    placement = {}
    declines = defaultdict(list)
    allocation = []
    turn = []
    for line in stderr.read_text().splitlines():
        tag, *fields = line.split() or ['']
        if tag == 'PROFILE_QUAL' and fields and fields[0].startswith('allocated='):
            allocation.append(dict(field.split('=', 1) for field in fields))
        elif tag == 'PROFILE_QUAL' and fields and fields[0] == 'turn':
            turn.append(dict(field.split('=', 1) for field in fields[1:]))
        elif tag == 'ROUTES_W1':
            pos, visit, layer = map(int, fields[:3])
            routes = fields[3:]
            core_visits = (visit - 6) % 12 + 6
            physical = visit if visit < 6 else core_visits if visit < 42 else visit - 24
            if (physical != layer or len(routes) != picks or len({int(r[1:]) for r in routes}) != picks or
                    any(r[0] not in 'RUC' or not 0 <= int(r[1:]) < 128 for r in routes)):
                raise ValueError(f'bad route record: {line}')
            per_pos[pos].append((visit, routes))
        elif tag == 'ROUTES_MAP':
            pos = int(fields[0])
            resident, uma, cpu = map(int, fields[2:])
            if pos in placement or min(resident, uma, cpu) < 0 or resident + uma + cpu != 3072:
                raise ValueError(f'bad placement record: {line}')
            placement[pos] = dict(fingerprint=fields[1], resident=resident, uma=uma, cpu_only=cpu)
        elif tag == 'ROUTES_DECLINE':
            declines[int(fields[0])].append(fields[1])

    saved = []
    restored = []
    ids = []
    done = []
    for line in wire.read_text().splitlines():
        tag, *fields = line.split() or ['']
        if tag in ('ERR', 'SERR', 'FATAL'):
            raise ValueError(line)
        if tag == 'RESTORED':
            restored.append(int(fields[0]))
        if tag == 'SAVED':
            saved.append(tuple(map(int, fields[:2])))
        if tag == 'T':
            ids.append(int(fields[0]))
        if tag == 'DONE':
            done.append(fields)
    if (restored != [63488] or saved.count((63488, 1198335496)) != 1 or len(ids) != emitted or
            len(done) != 1 or done[0][:2] != [str(emitted), str(first)] or
            done[0][4:8] != ['length', '0', '0', '63488'] or done[0][13] != '2048'):
        raise ValueError('expected disk-43 RESTORE, re-SAVE, and one 32-ID W1 GEN with 2048 fresh rows')
    if set(per_pos) != set(positions) or set(placement) != set(positions):
        raise ValueError('expected exactly 31 instrumented W1 decode positions')
    expected_allocation = dict(allocated='1', window='4', context='67584', kv_grow_requested='1')
    if (len(allocation) != 1 or not expected_allocation.items() <= allocation[0].items() or
            len(turn) != 1 or turn[0]['greedy'] != '1'):
        raise ValueError('expected the allocation-matched, growing-KV qualifier and one greedy turn')

    slots = Counter()
    host_by_visit = Counter()
    host_by_position = Counter()
    host_histogram = Counter()
    declined_with_cpu = 0
    for pos in positions:
        if [visit for visit, _ in per_pos[pos]] != list(range(visits)):
            raise ValueError(f'missing or duplicate visits at {pos}')
        for visit, routes in per_pos[pos]:
            backend = Counter(r[0] for r in routes)
            slots.update(backend)
            host_histogram[backend['C']] += 1
            host_by_visit[visit] += backend['C']
            host_by_position[pos] += backend['C']
        declined_with_cpu += 'experts' in declines[pos] and bool(host_by_position[pos])

    check_counts = Counter(reason for reasons in declines.values() for reason in reasons)
    if (check_counts['experts'] != int(turn[0]['expert_access']) or
            check_counts['backing'] != int(turn[0]['backing_or_context'])):
        raise ValueError('instrumented decline counts differ from the qualifier turn summary')
    width_declines = dict(experts=check_counts['experts'], backing=check_counts['backing'],
                          geometry=int(turn[0]['geometry']))
    expert_declined_positions = [pos for pos in positions if 'experts' in declines[pos]]
    canonical = ','.join(map(str, ids)) + '\n'
    return dict(emitted=emitted, ids_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                w1_positions=len(positions), visits=len(positions) * visits, routes=sum(slots.values()),
                resident_routes=slots['R'], umamap_routes=slots['U'], cpu_only_routes=slots['C'],
                positions_with_cpu=sum(bool(n) for n in host_by_position.values()),
                cpu_routes_per_visit_histogram=dict(sorted(host_histogram.items())),
                cpu_routes_by_visit=dict(sorted(host_by_visit.items())), cpu_routes_by_position=dict(host_by_position),
                width_declines=width_declines, expert_declined_positions=len(expert_declined_positions),
                expert_declined_positions_with_cpu=declined_with_cpu,
                expert_declined_positions_without_cpu=len(expert_declined_positions) - declined_with_cpu,
                placement_by_position=placement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    build_parser = commands.add_parser('build')
    for name in ('qualifier', 'build', 'output'):
        build_parser.add_argument(name, type=Path)
    report_parser = commands.add_parser('report')
    for name in ('stderr', 'wire'):
        report_parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.operation == 'build':
        build(args.qualifier, args.build, args.output)
    else:
        print(json.dumps(report(args.stderr, args.wire), indent=2))


if __name__ == '__main__':
    main()
