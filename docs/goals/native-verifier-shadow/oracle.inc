        // Lab only: force a recorded continuation. The target picks are measured, never
        // used to manufacture acceptance. Charge even rows after a rejected proposal.
        if (const char* path = std::getenv("LAB_WINDOWS")) {
            std::ifstream in(path);
            std::vector<int32_t> tape;
            const char* ids = std::getenv("LAB_IDS");
            if (!in || !ids || !parse_ids(ids, tape) || (int64_t)tape.size() != max_new || max_new < 2 || s.temperature != 0.f)
                throw std::runtime_error("invalid greedy oracle tape");
            engine.begin_decode_turn();
            const auto start_pos = engine.pos();
            show(tape.front());
            const bool serial = std::getenv("LAB_SERIAL") != nullptr;
            const bool score = std::getenv("LAB_SCORE") != nullptr;
            std::ofstream full;
            if (const char* file = std::getenv("LAB_LOGITS")) {
                full.open(file, std::ios::binary);
                if (!full) throw std::runtime_error("could not open oracle logits file");
            }
            const auto start = Clock::now();
            int width, prefix, at = 0;
            while (in >> width >> prefix) {
                int32_t x[8];
                if (width < 1 || width > 8 || prefix < 1 || prefix > width || at + prefix >= max_new)
                    throw std::runtime_error("invalid oracle window");
                for (int j=0; j<width; ++j)
                    if (!(in >> x[j]) || x[j] < 0 || x[j] >= engine.n_vocab() || (j < prefix && x[j] != tape[at+j]))
                        throw std::runtime_error("bad input ID or prefix");
                const auto before = engine.stats();
                const auto tick = Clock::now();
                const auto check = [&](const float* logits, int row) {
                    const int id = pick(logits), label = tape[at+row+1];
                    if (score) {
                        const float mx = logits[id]; double z = 0.;
                        for (int j=0; j<engine.n_vocab(); ++j) z += std::exp(double(logits[j]-mx));
                        std::fprintf(stderr,"LAB_NLL %d %.7f\n",at+row+1,std::log(z)+mx-logits[label]);
                    }
                    if (full.is_open()) {
                        full.write(reinterpret_cast<const char*>(logits), sizeof(float)*engine.n_vocab());
                        if (!full) throw std::runtime_error("could not write oracle logits");
                    }
                    std::fprintf(stderr,"LAB_PICK %d %d\n",at+row+1,id);
                };
                if (serial || width == 1) {
                    for (int j=0;j<prefix;++j) { engine.eval_decode(x[j]); check(engine.logits(),j); }
                } else {
                    engine.verified_window(x,width);
                    for (int j=0;j<prefix;++j) check(engine.logits_of(j),j);
                }
                const double target = ms_since(tick);
                const auto commit = Clock::now();
                if (!serial && width > 1) engine.keep(prefix);
                kept.read(x,prefix); kept.on_decode_commit();
                const auto after = engine.stats();
                std::fprintf(stderr,"LAB_COST %d %d %d %.5f %.5f %.5f %.5f %lld %lld\n", at,width,prefix,target,
                    ms_since(commit),after.cpu_ms-before.cpu_ms,after.route_wait_ms-before.route_wait_ms,
                    (long long)(after.tail_experts-before.tail_experts),(long long)(after.swapped_experts-before.swapped_experts));
                for (int j=0;j<prefix;++j) show(tape[++at]);
            }
            if (at+1 != max_new || at != engine.pos()-start_pos) throw std::runtime_error("incomplete round schedule");
            r.decode_ms = ms_since(start);
            return r;
        }
