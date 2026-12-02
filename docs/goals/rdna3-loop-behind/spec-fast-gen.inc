                if (sf_mode != sf::Mode::Stock && (sf_mode == sf::Mode::All || sf_inside_tool) &&
                    max_new - r.produced >= 2 && engine.pos() + 2 <= engine.swa_ring_rows() &&
                    engine.verified_width(2) == 2 && !stop.load()) {
                    const int64_t at = engine.pos();
                    sf::PaidRound paid(at, t);
                    const auto proposed_at = Clock::now();
                    engine.eval_decode(t);
                    if (engine.pos() != at) throw std::logic_error("spec-fast proposal published an anchor");
                    const auto proposal = sf::top2(engine.logits(), engine.n_vocab());
                    sf_paid_ms += ms_since(proposed_at);
                    ++sf_paid;
                    const auto done_at = Clock::now();
                    // A guessed EOS cannot save a feed. Cancellation also takes the native
                    // suffix to settle the private anchor without opening another window.
                    if (proposal.token < 0 || proposal.margin < sf_margin || is_eos(proposal.token) || stop.load()) {
                        paid.resume_or_verify(sf::Phase::Resume);
                        engine.eval_decode(t);
                        if (engine.pos() != at + 1) throw std::logic_error("spec-fast W1 did not commit one row");
                        paid.committed();
                        kept.read(&t, 1);
                        kept.on_decode_commit();
                        t = pick(engine.logits());
                        ++sf_resume;
                        ++df_serial;
                        sf_resume_ms += ms_since(done_at);
                        continue;
                    }
                    w[0] = t;
                    w[1] = proposal.token;
                    int rows=2;
                    if (std::getenv("LB_FREE_EXTEND")) {
                        const int limit=engine.verified_width(int(std::min<int64_t>(4,max_new-r.produced)));
                        const int end=int(history.size()); history.push_back(w[1]);
                        for(int len=std::min(16,end);len>=3 && rows==2 && limit>2;--len) {
                            for(int i=end-len-1;i>=std::max(0,end-8192);--i) {
                                if(!std::equal(history.begin()+i,history.begin()+i+len,history.end()-len)) continue;
                                for(int j=i+len;j<end && rows<limit;++j) w[rows++]=history[j];
                                break;
                            }
                        }
                        history.pop_back();
                    }
                    sf::anchor.rows=rows;
                    paid.resume_or_verify(sf::Phase::Verify);
                    engine.verified_window(w, rows);
                    t = pick(engine.logits_of(0));
                    int fed = 1;
                    bool more = true;
                    int right=0;
                    while(fed<rows && t==w[fed]) {
                        if (!engine.verify_next(fed)) throw std::logic_error("spec-fast placement changed during window");
                        ++right;
                        more = show(t);
                        if(!more) break;
                        t=pick(engine.logits_of(fed++));
                    }
                    engine.keep(fed);
                    if (engine.pos() != at + fed) throw std::logic_error("spec-fast W2 committed the wrong frontier");
                    paid.committed();
                    kept.read(w, fed);
                    kept.on_decode_commit();
                    r.guessed+=rows-1;
                    r.guessed_right += right;
                    ++sf_w2;
                    sf_w2_ms += ms_since(done_at);
                    if (!more) break;
                    continue;
                }
