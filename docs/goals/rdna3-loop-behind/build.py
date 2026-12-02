"""Relink private diagnostic ELFs, without modifying a release tree or its objects."""
import shlex
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
build, out = (Path(s).resolve() for s in sys.argv[1:3])
diagonal = sys.argv[3:] == ['diagonal']
cross = sys.argv[3:] == ['cross']
fast = sys.argv[3:] == ['fast-drain']
replay = sys.argv[3:] == ['replay'] or fast
bank = sys.argv[3:] == ['bank']
vfit = sys.argv[3:] == ['vfit']
fold = sys.argv[3:] == ['fold'] or replay or bank or vfit
recycle = sys.argv[3:] == ['recycle']
spec = sys.argv[3:] == ['spec'] or recycle
if bank:
    import runpy
    fit = runpy.run_path(str(here / 'bank-fit.py'))
if fast:
    import runpy
    drain_fast = runpy.run_path(str(here / 'drain-fast.py'))
out.mkdir()
commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True).splitlines()
link, = (s for s in commands if ' -o strata-poly ' in s)


def compile_obj(filename, make_source):
    obj = f'CMakeFiles/strata-poly.dir/src/poly/{filename}.o'
    cmd, = (shlex.split(s) for s in commands if ' -c ' in s and f'-o {obj} ' in s)
    source = Path(cmd[cmd.index('-c') + 1])
    target = out / (filename + '.o')
    cmd[cmd.index('-c') + 1] = str(make_source(source))
    cmd += ['-I', str(source.parent)]
    for flag, path in [('-o', target), ('-MT', target), ('-MF', str(target) + '.d')]:
        cmd[cmd.index(flag) + 1] = str(path)
    subprocess.run(cmd, cwd=build, check=True)
    return obj, shlex.quote(str(target))


def overlay(src):
    text = src.read_text()
    anchor = '        if (visit_ == kStart) axpy('
    assert text.count(anchor) == 1
    begin = '''        if (visit_ == kStart + probe_depth * kCore && probe_depth < 3) visit_ = kCoda;
'''
    text = text.replace(anchor, begin + anchor)
    if fold:
        # Always complete the real prompt; preserve pass 3 and coda as the last
        # trained path. This tests where intermediate banks pay for themselves.
        text = text.replace(anchor, (here / 'fold.inc').read_text() + '\n' + anchor)
        if vfit:
            marker='    attention(b, n);'
            assert text.count(marker)==1
            text = text.replace('void Inkling2::run_visits(int n) {', (here/'vfit.inc').read_text()+'\nvoid Inkling2::run_visits(int n) {')
            # Use canonical post-convolution, normalized V as fit target. Own K,
            # conv and current V, but P3 SWA history. Publish prediction AFTER read.
            text = text.replace(marker, '''    if (pos_==0 && !serial_decode_ && local(visit_)) {
        if (visit_==6) { vf_count=0; while(vf_count<n && vf_count<48 && tok_[vf_count]!=200001 && tok_[vf_count]!=200003) ++vf_count; }
        if ((visit_>=6 && visit_<18) || (visit_>=30 && visit_<42)) vf_observe(v_,il-6,visit_>=30,st_);
    }
''' + marker + '''
    if (serial_decode_ && visit_>=6 && visit_<18 && local(visit_) && vf_mode==2) {
        auto& dst=caches_[visit_]; const auto at=pos_%swa_plan_.ring_rows;
        vf_write<<<32,32,0,cs(st_)>>>(v_, vf_params+2*(il-6)*1024, (int8_t*)dst.planes[2].data + at*1024,
            (__half*)dst.planes[3].data+at*32);
    }''')
            leaf='        layer(physical(visit_), n);\n    }\n    // Free after the last ordered reader'
            assert text.count(leaf)==1
            text=text.replace(leaf, '''        if (serial_decode_ && visit_ == 18) visit_ = 42;
        if (serial_decode_ && visit_ >= 6 && visit_ < 18 && local(visit_) && vf_mode) {
            auto& cache=caches_[visit_]; const auto saved=cache.planes;
            for(int j=2;j<4;++j) cache.planes[j]=caches_[visit_+24].planes[j];
            layer(physical(visit_), n); cache.planes=saved;
        } else layer(physical(visit_), n);
    }
    // Free after the last ordered reader''')
            # Move the jump before the pass restart, not after it.
            text=text.replace('        if (serial_decode_ && visit_ == 18) visit_ = 42;\n','').replace(anchor, '        if (serial_decode_ && visit_ == 18) visit_ = 42;\n'+anchor)
        old = 'const bool swa = local(visit_), loop = messages();'
        assert text.count(old) == 1
        text = text.replace(old, '''static const int fold_mode = std::atoi(std::getenv("LB_FOLD") ?: "0");
    const bool swa = local(visit_), loop = messages() && !(serial_decode_ && fold_mode == 6);''')
        anchor = 'void Inkling2::run_visits(int n) {'
        text = text.replace(anchor, '''static __global__ void lb_conv_shift(float* dst, const float* src, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) { dst[3*c] = dst[3*c+1]; dst[3*c+1] = dst[3*c+2]; dst[3*c+2] = src[3*c+2]; }
}
''' + anchor + '''
    static const float lb_margin = std::atof(std::getenv("LB_MARGIN") ?: "3");
    static bool lb_light=false, lb_emitting=false;
    static int lb_decoded=0, lb_cheap=0;
    bool lb_second_done=false;
    if (!serial_decode_) {
        if (lb_decoded) std::fprintf(stderr,"fold dynamic cheap=%d total=%d\\n",lb_cheap,lb_decoded);
        lb_light=lb_emitting=false; lb_decoded=lb_cheap=0;
    }
''')
    if cross:
        anchor = '            axpy(prelude_, 1.f, r_, n * kWidth, false, st_);'
        assert text.count(anchor) == 1
        text = text.replace(anchor, '''            if (const char* s = std::getenv("LB_ZERO_BANKS"); s && std::atoi(s) == 1+(visit_-kStart)/kCore) {
                ck(cudaMemsetAsync(bank0_, 0, n*kWidth*sizeof(float), cs(st_)), "ablate bank0");
                ck(cudaMemsetAsync(bank1_, 0, n*kWidth*sizeof(float), cs(st_)), "ablate bank1");
            }
''' + anchor)
        old = 'const bool swa = local(visit_), loop = messages();'
        assert text.count(old) == 1
        # Preserve the three controlled streams on SWA. Bypass only the learned
        # control in heads() and the unfused/FFN fallbacks, not the norm/query choice.
        text = text.replace(old, old + '''
    const char* skip = std::getenv("LB_NO_CONTROLLER");
    const bool controlled = loop && !(skip && std::atoi(skip) == 1+(visit_-kStart)/kCore);''')
        text = text.replace('heads(b, il, swa, loop, n, norm)', 'heads(b, il, swa, controlled, n, norm)').replace('if (loop) control(b, il,', 'if (controlled) control(b, il,')
    if diagonal:
        split = '    lin(b.o, att_, ao_, n, fused(n) ? attq_ : nullptr);   // attend_decode() quantized it'
        assert text.count(split) == 1
        finish = text.split(split,1)[1].split('\n}',1)[0]
        after_qkv = '    lin(b.sink, xq, sink_, n);' + text.split('    lin(b.sink, xq, sink_, n);',1)[1].split(split,1)[0]
        diagonal_code = (here / 'diagonal.inc').read_text().replace('/* LB_FINISH_HEAD */', finish).replace('/* LB_ATTENTION */', after_qkv)
        text = text.replace(split, '    if (lb_pause) return;\n' + split)
        text = text.replace('void Inkling2::run_visits(int n) {', '''static thread_local bool lb_pause;
static thread_local int lb_pack_row=-1;
struct LBPackRows { const unsigned* src[6]; unsigned* dst[6]; };
static __global__ void lb_pack_kernel(LBPackRows p, int dense, int quant) {
    int j=blockIdx.x*blockDim.x+threadIdx.x, i=blockIdx.y;
    if(j<(i<3?dense:quant)) p.dst[i][j]=p.src[i][j];
}
void Inkling2::run_visits(int n) {''')
        start = '    if (fused(n) && (n == 1 || (exact_window_ && rdna3_exact_multi_)))'
        assert text.count(start)==1
        text = text.replace(start, '''    if (lb_pack_row>=0) {
        const void* src[]={shared,streams==1?shared:kq,streams==1?shared:vq};
        const float* raw[]={xq,xk,xv}; size_t bytes=kernels::native_q8_1_bytes(kWidth);
        static const bool pack_together=std::atoi(std::getenv("LB_PACK_TOGETHER") ?: "0");
        LBPackRows p{};
        for(int i=0;i<3;++i) {
            if(!src[i]) throw std::logic_error("packed QKV requires fused Q8 inputs");
            p.src[i]=reinterpret_cast<const unsigned*>(raw[i]); p.src[i+3]=static_cast<const unsigned*>(src[i]);
            p.dst[i]=reinterpret_cast<unsigned*>(input_[i]+(4+lb_pack_row)*kWidth);
            p.dst[i+3]=reinterpret_cast<unsigned*>((uint8_t*)s3q8_+(4+i*4+lb_pack_row)*bytes);
            if(!pack_together) {
                ck(cudaMemcpyAsync(p.dst[i],p.src[i],kWidth*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"LB dense rows");
                ck(cudaMemcpyAsync(p.dst[i+3],p.src[i+3],bytes,cudaMemcpyDeviceToDevice,cs(st_)),"LB quant rows");
            }
        }
        if(pack_together) lb_pack_kernel<<<dim3((kWidth+127)/128,6),128,0,cs(st_)>>>(p,kWidth,bytes/4);
        return;
    }
''' + start)
        text = text.replace(anchor, diagonal_code + '\n' + anchor)
    loop = '    for (visit_ = 0; visit_ < kVisits; ++visit_) {'
    assert text.count(loop) == 1
    text = text.replace(loop, '''    const char* setting = std::getenv("LB_PROBE_DEPTH");
    const int probe_depth = setting ? std::atoi(setting) : 3;
    if (probe_depth < 1 || probe_depth > 3 || draft_ || dflash2_ || exact_window_)
        throw std::logic_error("private depth probe: use W1, no draft");
''' + loop)
    if spec:
        # No DFlash2 artifact: allocate the existing target window only. Keep
        # verified_width()'s full placement/KV checks and exact projections.
        text = text.replace('draft_ || dflash2_ || exact_window_)\n        throw std::logic_error("private depth',
                            'draft_ || dflash2_ || (exact_window_ && probe_depth != 3))\n        throw std::logic_error("private depth')
        start = text.index('    if (uses_lookup_epoch()) {'); end = text.index('    if (drafter) {', start)
        text = text[:start] + '''    if (uses_lookup_epoch()) {
        if (!rdna3_exact_multi_ || !q8() || !decode_ || v4_ || k256_ || drafter || opt_.expert_swaps ||
            !std::getenv("STRATA_FREEZE_EXPERTS") || window != 4 || device != 0)
            throw std::logic_error("private verifier requires frozen RDNA3 W4");
        opt_.window = 4;
    }
''' + text[end:]
        if recycle:
            old = '        if (visit_ == kStart + probe_depth * kCore && probe_depth < 3) visit_ = kCoda;'
            assert text.count(old)==1
            text = text.replace(old, (here / 'recycle.inc').read_text() + '\n' + old)
    if diagonal:
        text = text.replace(loop, '''    static int lb_fill = 0;
    static int64_t lb_next = -1;
    static int32_t lb_ids[3];
    static const int lb_width = std::atoi(std::getenv("LB_WIDTH") ?: "0");
    static const int lb_planes = std::atoi(std::getenv("LB_PLANES") ?: "0");
    static const int lb_group = std::atoi(std::getenv("LB_GROUP") ?: "0");
    if (!serial_decode_) lb_fill = 0;
    if (lb_width && (lb_width < 1 || lb_width > 3 || lb_planes < 0 || lb_planes > 3 || probe_depth != 3))
        throw std::logic_error("invalid LB pilot configuration");
''' + loop)
    text = text.replace(loop, '''    static bool layout_logged = false;
    if (!layout_logged) {
        uint64_t hash = 14695981039346656037ull;
        for (const auto& layer : layers_) for (size_t j=0; j<layer.slot.size(); ++j) {
            const int where = layer.slot[j] ? 1 : (!layer.uma_gu.empty() && layer.uma_gu[j] ? 2 : 0);
            hash = (hash ^ where) * 1099511628211ull;
        }
        std::fprintf(stderr,"LB placement=%016llx\\n",(unsigned long long)hash); layout_logged = true;
    }
''' + loop)
    anchor = '    for (int i = 0; i < n_used_; ++i) w[i] *= expert_scale_ / (sum + 1.e-20f);'
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + '''
    if (serial_decode_ && std::getenv("LB_TRACE_ROUTE")) {
        std::fprintf(stderr, "ROUTE %lld %d", (long long) pos_, visit_);
        for (int j = 0; j < n_used_; ++j) std::fprintf(stderr, " %d", ids[j]);
        std::fputc('\\n', stderr);
    }''')
    dest = out / src.name
    dest.write_text(fit['inkling_overlay'](text) if bank else drain_fast['inkling_overlay'](text) if fast else text)
    return dest


ink, repl = compile_obj('inkling2.cu', overlay)
main, probe = compile_obj('main.cpp', lambda _: here / 'paired.cpp')
targets = [('stock-probe', {main: probe}), ('paired', {ink: repl, main: probe}), ('depth-worker', {ink: repl})]
if cross:
    _, crossmain = compile_obj('main.cpp', lambda _: here / 'crossover.cpp')
    targets = [('cross', {main: crossmain, ink: repl})]
if spec:
    _, s = compile_obj('main.cpp', lambda _: here / 'spec.cpp')
    targets = [('spec', {main: s, ink: repl})]
if diagonal or fold:
    def cold(src):
        text = src.read_text()
        anchor = '            from_slot(ids);'
        assert text.count(anchor) == 1
        dest = out / 'cold.cpp'
        flags = '    std::unique_ptr<Engine> loaded;'
        fail = '            if (failed) return 1;'
        assert text.count(flags) == text.count(fail) == 1
        if replay:
            # Private canonical-drain oracle. Hot/disk snapshots are made only
            # from native state. Prices the rewind and complete prompt-style replay.
            text = text.replace(flags, '''    if (!want_serve || o.batch || o.window!=1 || o.draft || lookup || o.expert_swaps || !o.dflash2_model.empty())
        return 2;
''' + flags)
            marker = '        if (max_new > 0) {\n            engine.begin_decode_turn();'
            assert text.count(marker) == 1
            text = text.replace(marker, '''        const bool drain = std::atoi(std::getenv("LB_FOLD") ?: "0") != 0 && max_new>1;
        if (drain && (!engine.has_swa_delta() || pictures_any || !std::getenv("STRATA_FREEZE_EXPERTS")))
            throw std::runtime_error("private drain requires frozen dense single-card text W1");
        std::vector<uint8_t> boundary;
        if (drain) { boundary.resize(engine.state_bytes()); engine.save_state(boundary.data()); }
''' + marker)
            old = '''                if (use.t == 1) {
                    engine.eval_decode(t);
                    kept.read(&t, 1);
                    kept.on_decode_commit();'''
            assert text.count(old)==1
            text = text.replace(old, '''                if (use.t == 1) {
                    engine.eval_decode(t);
                    if (!drain) { kept.read(&t, 1); kept.on_decode_commit(); }''')
            marker = '        r.decode_ms = ms_since(t0);'
            assert text.count(marker)==1
            text = text.replace(marker, '''        if (drain && engine.pos() != n) {
            const auto dt=Clock::now(); const int64_t tip=engine.pos();
            if (tip!=n+r.produced-1 || int64_t(kept.seq().size())!=n) throw std::logic_error("unexpected private frontier");
            engine.load_state(boundary.data(),n);
            for(int64_t at=n; at<tip;) {
                const int m=int(std::min<int64_t>({256,engine.max_read(),tip-at}));
                if (!engine.read(history.data()+at,m)) throw std::logic_error("drain cancelled");
                kept.read(history.data()+at,m); at+=m; kept.on_decode_commit();
            }
            engine.end_read(); std::fprintf(stderr,"DRAIN rows=%lld ms=%.2f\\n", (long long)(tip-n),ms_since(dt));
        }
''' + marker)
            text = text.replace(fail, '''            std::fprintf(stderr,"fatal private replay: %s\\n", e.what()); return 1;
''' + fail)
            dest.write_text(drain_fast['replay_overlay'](text) if fast else text)
            return dest
        text = text.replace(flags, '''    if (!want_serve || want_disk_sessions || o.batch || o.window != 1 || o.draft || lookup || cache.park_auto ||
        cache.o.park_mib || cache.o.checkpoints || cache.hot.value_or(false) || o.expert_swaps || !o.dflash2_model.empty()) {
        std::fputs("private probe requires cold text GEN only, no snapshots/parking/draft/lookup\\n",stderr); return 2;
    }
''' + flags).replace(fail, '''            std::fprintf(stderr,"fatal cold probe: %s\\n", e.what()); return 1;
''' + fail)
        text = text.replace(anchor, '''            if (!file.empty() || (std::getenv("LB_WIDTH") && (max_new > 1023 || (int64_t)ids.size() + max_new > 1023)))
                throw std::logic_error("short cold text requests only");
            ss.kept.drop(); engine.reset();
''' + anchor)
        dest.write_text(fit['cold_overlay'](text) if bank else text)
        return dest
    _, coldmain = compile_obj('main.cpp', cold)
    targets = [('replay-worker' if replay else 'cold-worker', {main: coldmain, ink: repl})]
    if diagonal:
        def ragged(src):
            s = src.read_text()
            old = 'if (ragged && exact_window_ && n > 1 &&'
            assert s.count(old) == 1
            # Only serial_decode_ issues mixed visits to moe() in this private
            # worker. Keep the prefill and W1 dispatch unmodified.
            dest = out / 'grouped-engine.cpp'
            dest.write_text(s.replace(old, 'if (ragged && (exact_window_ || serial_decode_) && n > 1 &&'))
            return dest
        eng, rag = compile_obj('engine.cpp', ragged)
        targets[0][1][eng] = rag
for name, changed in targets:
    line = link.replace(' -o strata-poly ', f' -o {shlex.quote(str(out/name))} ')
    line = line.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d', f'--dependency-file={shlex.quote(str(out/name))}.d')
    for old, new in changed.items():
        assert line.count(' ' + old + ' ') == 1
        line = line.replace(' ' + old + ' ', ' ' + new + ' ')
    subprocess.run(line, cwd=build, shell=True, check=True)
