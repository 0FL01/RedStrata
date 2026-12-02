// Matched-input, one-predictor interventions. All neighboring rows remain native.
#include "engine.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace strata::poly;
using Bytes = std::vector<uint8_t>;
struct History { Bytes conv, swa, global; int pos; };
History take(Engine& e) {
    int p = int(e.pos());
    if (p <= 0 || p >= e.swa_ring_rows() || !e.has_swa_delta() || e.swa_row_bytes() != 40*2176 ||
        e.row_bytes() != 8*2176 || e.conv_state_bytes() != 48*3*(2*1024+2*2304)*sizeof(float))
        throw std::runtime_error("unexpected single-card Q8 layout");
    History v{Bytes(e.conv_state_bytes()), Bytes(p*e.swa_row_bytes()), Bytes(p*e.row_bytes()), p};
    e.save_conv_state(v.conv.data()); e.save_rows(0,p,v.global.data()); e.save_swa_rows(0,p,v.swa.data());
    return v;
}
void restore(Engine& e, const History& v) {
    e.load_rows(v.global.data(),0,v.pos,0,v.pos);
    e.load_swa_rows(v.swa.data(),0,v.pos,0,v.pos,v.pos); e.load_conv_state(v.conv.data(),v.pos);
}
// K/V are each two planes: 1024 Q8 codes and 32 half scales. Copy whole heads,
// not the same fraction of the joined code/scale blob.
void kv(History& dst, int dv, const History& src, int sv, int side, int head=-1) {
    bool global = dv%6==5;
    if (global != (sv%6==5) || dst.pos!=src.pos) throw std::logic_error("incompatible visits");
    auto& d=global?dst.global:dst.swa; auto& s=global?src.global:src.swa;
    const int p=dst.pos, di=global?dv/6:dv-dv/6, si=global?sv/6:sv-sv/6;
    for (int plane=0;plane<2;++plane) {
        int stride=plane?64:1024, off=(side*1088 + (plane?1024:0))*p;
        for (int t=0;t<p;++t) {
            int begin=(head<0?0:head*stride/8)+off+t*stride;
            std::copy_n(s.data()+si*2176*p+begin, head<0?stride:stride/8,d.data()+di*2176*p+begin);
        }
    }
}
std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream in(path); std::vector<int32_t> v;
    for (int32_t id; in>>id;) v.push_back(id);
    if (!in.eof() || v.empty()) throw std::runtime_error("missing ID tape " + path);
    return v;
}
int main(int argc,char** argv) {
    if (argc!=5) throw std::runtime_error("cross MODEL inputs stock-continuations OUT");
    Options o; o.model=argv[1]; o.window=1; o.draft=false; o.max_context=2048; o.prompt_batch=256;
    o.threads=8; o.expert_swaps=0; o.vram_reserve_mib=3474; o.cpu_share=0; o.kv_grow=false; o.kv_format=KvFmt::kQ8_0;
    auto e=Engine::open(o);
    for (int c=0;c<3;++c) {
        auto prompt=read_ids(std::string(argv[2])+"/"+std::to_string(c)+".ids");
        auto seq=read_ids(std::string(argv[3])+"/case"+std::to_string(c)+".ids");
        for (int row : {3,12,24,36}) {
            if (seq.size()<=size_t(row)) throw std::runtime_error("short oracle trajectory");
            const auto prefix=[&](int depth) {
                e->reset(); setenv("LB_PROBE_DEPTH",std::to_string(depth).c_str(),1);
                if (!e->read(prompt.data(),prompt.size()-1)) throw std::runtime_error("prompt cancelled");
                e->end_read(); e->eval(&prompt.back(),1,true);
                for(int i=1;i<row;++i) e->eval_decode(seq[i-1]);
                return take(*e);
            };
            History own=prefix(1), stock=prefix(3);
            const std::string base=std::string(argv[4])+"/c"+std::to_string(c)+"-r"+std::to_string(row);
            const auto eval=[&](std::string label,const History& img,int depth) {
                restore(*e,img); setenv("LB_PROBE_DEPTH",std::to_string(depth).c_str(),1);
                e->eval_decode(seq[row-1]);
                if (label=="stock" && most_likely(e->logits(),e->n_vocab())!=seq[row]) throw std::logic_error("lost oracle");
                if (!std::ofstream(base+"-"+label+".f32",std::ios::binary).write((const char*)e->logits(),e->n_vocab()*sizeof(float)))
                    throw std::runtime_error("write failed");
            };
            eval("stock",stock,3); eval("early",stock,1); eval("own",own,1);
            for (int mask=1;mask<=7;++mask) {
                History edit=stock;
                for (int v=42;v<48;++v) {
                    for(int s=0;s<2;++s) if (mask&(1<<s)) kv(edit,v,own,v,s);
                    if(mask&4) { size_t n=edit.conv.size()/48; std::copy_n(own.conv.data()+n*v,n,edit.conv.data()+n*v); }
                }
                eval("coda"+std::to_string(mask),edit,1);
            }
            for(int s=0;s<2;++s) for(int part : {-2,-1,0,1,2,3,4,5,6,7}) {
                // -2: global only, -1: SWA only, 0..7: one KV head across all core layers.
                History edit=stock;
                for(int v=6;v<18;++v) if(part>=0 || ((v%6==5)==(part==-2))) kv(edit,v,stock,v+24,s,part);
                eval("core"+std::to_string(s)+"h"+std::to_string(part),edit,1);
            }
            for (const char* knob : {"LB_ZERO_BANKS", "LB_NO_CONTROLLER"}) for(int pass : {2,3}) {
                setenv(knob,std::to_string(pass).c_str(),1); eval(std::string(knob)+std::to_string(pass),stock,3); unsetenv(knob);
            }
        }
    }
}
