// Pay for real P1 proposals and verify on the same target/placement. No drafter
// weights, no wrap, and no proposed token emitted until the native Wn confirms it.
#include "engine.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace strata::poly;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
int main(int argc,char** argv) {
    if(argc!=4) throw std::runtime_error("spec MODEL inputs OUT");
    Options o; o.model=argv[1]; o.window=4; o.lookup_epoch=true; o.draft=false; o.max_context=2048; o.prompt_batch=256;
    const bool long_run=std::getenv("LB_SPEC_LONG");
    if(long_run) { o.max_context=8704; o.prompt_batch=2048; }
    o.threads=8; o.expert_swaps=0; o.vram_reserve_mib=3474; o.cpu_share=0; o.kv_grow=false; o.kv_format=KvFmt::kQ8_0;
    auto e=Engine::open(o);
    if(!e->has_swa_delta() || e->max_window()!=4) throw std::runtime_error("wrong geometry");
    std::vector<uint8_t> conv(e->conv_state_bytes());
    for(int c=0;c<(long_run?2:3);++c) {
        std::vector<int32_t> ids, control;
        std::vector<float> oracle;
        std::vector<uint8_t> native_state;
        std::ifstream in(std::string(argv[2])+"/"+std::to_string(long_run?(4096<<c):c)+".ids");
        for(int32_t id;in>>id;) ids.push_back(id);
        if(!in.eof() || ids.size()<2 || ids.size()+68>=size_t(e->max_context()) ||
           (ids.size()+68>=size_t(e->swa_ring_rows()) && e->swa_ring_rows()<1023+4)) throw std::runtime_error("invalid tape or short verifier ring");
        for(int width:{1,2,4}) {
            if(width==4 && std::getenv("LB_RECYCLE")) continue;
            setenv("LB_PROBE_DEPTH","3",1); e->reset();
            for(size_t at=0; at<ids.size()-1;) {
                const int n=std::min<size_t>(e->max_read(),ids.size()-1-at);
                if(!e->read(ids.data()+at,n)) throw std::runtime_error("prefill cancelled");
                at+=n;
            }
            e->end_read(); e->eval(&ids.back(),1,true);
            const auto argmax=[&](const float* p){return most_likely(p,e->n_vocab());};
            std::vector<int32_t> gen{argmax(e->logits())}; int rounds=0, offered=0, accepted=0, widened=0;
            const auto check_logits=[&](const float* p, size_t index) {
                if (!std::getenv("LB_CHECK_STATE")) return;
                if(width==1) oracle.insert(oracle.end(),p,p+e->n_vocab());
                else if(index>=control.size() || std::memcmp(p,oracle.data()+index*e->n_vocab(),e->n_vocab()*sizeof(float)))
                    throw std::runtime_error("full target logits differ at row "+std::to_string(index));
            };
            check_logits(e->logits(),0);
            double proposal=0, verify=0, rollback=0;
            auto start=Clock::now();
            while(gen.back()!=200006 && gen.size()<64) {
                int m=std::min(width,64-int(gen.size()));
                if(m==1) { e->eval_decode(gen.back()); check_logits(e->logits(),gen.size()); gen.push_back(argmax(e->logits())); continue; }
                if(e->verified_width(m)<m) throw std::runtime_error("refusing a fallback verifier");
                const int64_t pos=e->pos(); std::array<int32_t,4> w{gen.back()};
                auto t=Clock::now(); e->save_conv_state(conv.data()); rollback+=ms(t);
                t=Clock::now(); setenv("LB_PROBE_DEPTH","1",1);
                for(int j=1;j<m;++j) { e->eval_decode(w[j-1]); w[j]=argmax(e->logits()); }
                if(m==2 && std::getenv("LB_FREE_EXTEND")) {
                    std::vector<int32_t> h(ids); h.insert(h.end(),gen.begin(),gen.end()); h.push_back(w[1]);
                    const int end=int(h.size())-1, cap=std::min(4,64-int(gen.size()));
                    for(int len=std::min(16,end);len>=3 && m==2;--len) {
                        for(int at=end-len-1;at>=0;--at) if(std::equal(h.begin()+at,h.begin()+at+len,h.end()-len)) {
                            for(int j=at+len;j<end && m<cap;++j) w[m++]=h[j];
                            break;
                        }
                    }
                    if(m>2) ++widened;
                    if(e->verified_width(m)<m) throw std::logic_error("wider window not eligible");
                }
                proposal+=ms(t); t=Clock::now();
                e->load_conv_state(conv.data(),pos); setenv("LB_PROBE_DEPTH","3",1); rollback+=ms(t);
                t=Clock::now(); e->verified_window(w.data(),m); ++rounds; offered+=m-1;
                int kept=1;
                for(int j=0;j<m;++j) {
                    check_logits(e->logits_of(j),gen.size()); int32_t pick=argmax(e->logits_of(j)); gen.push_back(pick);
                    if(pick==200006 || j+1==m || pick!=w[j+1]) break;
                    if(!e->verify_next(kept)) throw std::runtime_error("placement changed");
                    ++kept; ++accepted;
                }
                e->keep(kept); verify+=ms(t);
            }
            const double wall=ms(start);
            if(std::getenv("LB_CHECK_STATE")) {
                std::vector<uint8_t> image(e->state_bytes()+e->row_bytes()*e->pos());
                e->save_state(image.data()); e->save_rows(0,e->pos(),image.data()+e->state_bytes());
                if(width==1) native_state=std::move(image);
                else if(image!=native_state) throw std::logic_error("committed conv/SWA/global state differs");
            }
            if(width==1) control=gen;
            if(gen!=control) throw std::runtime_error("canonical greedy IDs differ at "+std::to_string(std::mismatch(gen.begin(),gen.end(),control.begin(),control.end()).first-gen.begin()));
            std::ofstream out(std::string(argv[3])+"/c"+std::to_string(c)+"w"+std::to_string(width)+".ids");
            for(auto id:gen) out<<id<<'\n';
            std::cout<<"SPEC case="<<c<<" width="<<width<<" rows="<<gen.size()-1<<" rounds="<<rounds<<" accepted="<<accepted
                     <<" offered="<<offered<<" widened="<<widened<<" elapsed_ms="<<wall<<" proposal_ms="<<proposal<<" verify_ms="<<verify<<" rewind_ms="<<rollback<<std::endl;
        }
    }
}
