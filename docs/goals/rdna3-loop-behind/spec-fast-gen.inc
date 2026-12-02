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
                    paid.resume_or_verify(sf::Phase::Verify);
                    engine.verified_window(w, 2);
                    t = pick(engine.logits_of(0));
                    int fed = 1;
                    bool more = true;
                    const bool match = t == w[1];
                    if (match) {
                        if (!engine.verify_next(1)) throw std::logic_error("spec-fast placement changed during W2");
                        more = show(t);
                        if (more) {
                            fed = 2;
                            t = pick(engine.logits_of(1));
                        }
                    }
                    engine.keep(fed);
                    if (engine.pos() != at + fed) throw std::logic_error("spec-fast W2 committed the wrong frontier");
                    paid.committed();
                    kept.read(w, fed);
                    kept.on_decode_commit();
                    ++r.guessed;
                    r.guessed_right += match;
                    ++sf_w2;
                    sf_w2_ms += ms_since(done_at);
                    if (!more) break;
                    continue;
                }
