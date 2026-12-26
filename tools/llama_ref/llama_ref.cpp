// Independent reference for the redforge-tensor Qwen2 runner, built against a pinned llama.cpp.
//
// Reads `idx <TAB> prompt text <TAB> space-separated token ids` lines, evaluates each token
// sequence in one batch with logits for every position, and writes:
//   tok <TAB> idx <TAB> same(0|1) <TAB> llama.cpp ids for the prompt text
//   pos <TAB> idx <TAB> position <TAB> argmax <TAB> -log p(next token)
// Only counts, ids and numbers are written; no paths or environment values.
//
// Decode benchmark: `llama_ref --bench model.gguf "prompt text" n_new [nommap]` prefills the
// prompt in one batch, then decodes n_new greedy tokens one at a time with 4 threads, and
// prints `bench <TAB> tok/s <TAB> peak RSS KiB <TAB> generated ids`. tok/s counts the prompt
// tokens plus n_new over the whole time, the same way the Rust runner's benchmark counts them.
#include "llama.h"

#include <sys/resource.h>

#include <chrono>

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int bench(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s --bench model.gguf text n_new [nommap]\n", argv[0]);
        return 2;
    }
    const std::string text = argv[3];
    const int n_new = std::atoi(argv[4]);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = (argc > 5 && std::string(argv[5]) == "nommap") ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_MMAP;
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model || n_new < 1) {
        fprintf(stderr, "could not load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tok(text.size() + 8);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tok.data(), (int32_t) tok.size(), false, false);
    if (n < 1) {
        fprintf(stderr, "empty prompt\n");
        return 1;
    }
    tok.resize(n);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (n + n_new + 8);
    cp.n_batch = (uint32_t) (n + 8);
    cp.n_ubatch = (uint32_t) (n + 8);
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!ctx || !batch) {
        fprintf(stderr, "could not create the context\n");
        return 1;
    }
    auto argmax_last = [&](int32_t i) {
        const float * l = llama_get_logits_ith(ctx, i);
        int32_t best = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (l[v] > l[best]) {
                best = v;
            }
        }
        return (llama_token) best;
    };
    std::vector<llama_token> out;
    const auto t0 = std::chrono::steady_clock::now();
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; ++i) {
        const int32_t at = llama_batch_ext_add_token(batch, 0, tok[i]);
        const llama_pos pos = (llama_pos) i;
        llama_batch_ext_set_pos(batch, at, &pos);
        if (i + 1 == n) {
            llama_batch_ext_set_output_logits(batch, at, true);
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    llama_token next = argmax_last(-1);
    out.push_back(next);
    for (int step = 1; step < n_new; ++step) {
        llama_batch_ext_clear(batch);
        const int32_t at = llama_batch_ext_add_token(batch, 0, next);
        const llama_pos pos = (llama_pos) (n + step - 1);
        llama_batch_ext_set_pos(batch, at, &pos);
        llama_batch_ext_set_output_logits(batch, at, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        next = argmax_last(-1);
        out.push_back(next);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("bench\t%.3f\t%ld\t", (double) (n + n_new) / secs, (long) ru.ru_maxrss);
    for (size_t i = 0; i < out.size(); ++i) {
        printf(i ? " %d" : "%d", out[i]);
    }
    printf("\n");
    const bool failed = fflush(stdout) != 0 || ferror(stdout);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return failed ? 1 : 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        llama_log_set(quiet_log, nullptr);
        llama_backend_init();
        const int rc = bench(argc, argv);
        llama_backend_free();
        return rc;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: %s model.gguf sequences.tsv out.tsv\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "could not load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::ifstream in(argv[2]);
    std::vector<int> idxs;
    std::vector<std::string> texts;
    std::vector<std::vector<llama_token>> seqs;
    size_t longest = 0;
    for (std::string line; std::getline(in, line);) {
        std::stringstream ss(line);
        std::string idx, text, ids;
        if (!std::getline(ss, idx, '\t') || !std::getline(ss, text, '\t') || !std::getline(ss, ids)) {
            continue;
        }
        std::vector<llama_token> seq;
        std::stringstream is(ids);
        for (long t; is >> t;) {
            if (t < 0 || t >= n_vocab) {
                fprintf(stderr, "token out of range\n");
                return 1;
            }
            seq.push_back((llama_token) t);
        }
        if (seq.size() < 2) {
            continue;
        }
        longest = seq.size() > longest ? seq.size() : longest;
        idxs.push_back(std::atoi(idx.c_str()));
        texts.push_back(text);
        seqs.push_back(seq);
    }
    if (seqs.empty()) {
        fprintf(stderr, "no sequences\n");
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (longest + 16);
    cp.n_batch = (uint32_t) longest;
    cp.n_ubatch = (uint32_t) longest;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "could not create the context\n");
        return 1;
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    FILE * out = fopen(argv[3], "w");
    if (!out) {
        fprintf(stderr, "could not open the output file\n");
        return 1;
    }

    for (size_t s = 0; s < seqs.size(); ++s) {
        const std::string & text = texts[s];
        std::vector<llama_token> tok(text.size() + 8);
        int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tok.data(), (int32_t) tok.size(), false, false);
        if (n < 0) {
            n = 0;
        }
        tok.resize(n);
        const std::vector<llama_token> & seq = seqs[s];
        bool same = tok.size() <= seq.size();
        for (size_t i = 0; same && i < tok.size(); ++i) {
            same = tok[i] == seq[i];
        }
        fprintf(out, "tok\t%d\t%d\t", idxs[s], same ? 1 : 0);
        for (size_t i = 0; i < tok.size(); ++i) {
            fprintf(out, i ? " %d" : "%d", tok[i]);
        }
        fprintf(out, "\n");

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        for (size_t i = 0; i < seq.size(); ++i) {
            const int32_t at = llama_batch_ext_add_token(batch, 0, seq[i]);
            const llama_pos pos = (llama_pos) i;
            if (at < 0 || !llama_batch_ext_set_pos(batch, at, &pos)) {
                fprintf(stderr, "could not fill the batch\n");
                return 1;
            }
            if (i + 1 < seq.size()) {
                llama_batch_ext_set_output_logits(batch, at, true);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        for (size_t i = 0; i + 1 < seq.size(); ++i) {
            const float * l = llama_get_logits_ith(ctx, (int32_t) i);
            if (!l) {
                fprintf(stderr, "no logits\n");
                return 1;
            }
            int32_t best = 0;
            float mx = l[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (l[v] > mx) {
                    mx = l[v];
                    best = v;
                }
            }
            double sum = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                sum += std::exp((double) l[v] - (double) mx);
            }
            const double nll = std::log(sum) + (double) mx - (double) l[seq[i + 1]];
            fprintf(out, "pos\t%d\t%zu\t%d\t%.9f\n", idxs[s], i, best, nll);
        }
    }

    const bool write_failed = ferror(out) != 0;
    const bool failed = fclose(out) != 0 || write_failed;
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return failed ? 1 : 0;
}
