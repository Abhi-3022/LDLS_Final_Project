// Part A sampler for the Final Project (CPU, llama.cpp).
//
// A1 (shared-prefix reuse), as in the project brief:
//   1. prefill the shared prefix (system prompt + schema) ONCE into sequence 0 and keep it resident
//   2. prefill the task-specific tokens into sequence 1
//   3. copy sequence 1 to sequences 2..G with llama_memory_seq_cp
//   4. decode all G sequences in ONE batch per step
//   5. the prefix stays resident across tasks
//
// Sampling settings define mu (the behaviour policy):
//   temperature 1.0, top_k = 0, top_p = 1.0, min_p = 0.0, no repetition penalty,
//   G = 8 completions per task, at most 384 new tokens.
// A token is drawn from softmax(logits / T) over the FULL vocabulary and its log-probability
//   log softmax(logits / T)[y_t]
// is stored with it.  The terminating end-of-turn token is part of the sampled sequence, so it is
// stored too (token_ids / behavior_logprobs end with it when finish_reason == "stop").
//
// Modes
//   --mode a1       the project sampler (default)
//   --mode a1prune  A1 + A2 option (b), structure-aware pruning: after the prefix is shared into a task's sequence,
//                   the token spans of the schema tables the task does not need (evict_spans in the prompts file,
//                   chosen from the question text only) are removed from that sequence with llama_memory_seq_rm.
//                   Positions are NOT renumbered, and the kept tokens' K/V were computed with the full schema in
//                   view, so the pruned prompt is "the full prompt with those spans hidden from the task tokens".
//   --mode naive    baseline: G independent runs, no sharing (cache cleared, full prompt prefilled, one
//                   sequence decoded alone, G times per task)
//   --rescore FILE  teacher-forced rescoring of stored completions (check C1)
//
// Input  (--prompts): JSONL, one object per task: {"task_id": "...", "prompt": "<rendered chat text>"}
// Output (--out):     JSONL, one object per task (see write_row)

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using json = nlohmann::json;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static double peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double) pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return -1.0;
#else
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double) ru.ru_maxrss / 1024.0;   // KiB on Linux
#endif
}

struct Args {
    std::string model, prompts, out, mode = "a1", rescore, stats, lora;
    bool greedy = false;
    int  G = 8, max_new = 384, threads = 6, n_ctx = 8192, n_batch = 2048, n_ubatch = 512;
    int  limit = -1, round = 0, rescore_n = 20;
    std::string rescore_mode = "batch";   // batch: whole sequence in one pass; step: prompt, then one token at a time
    uint64_t seed = 1234;
    float temperature = 1.0f;
};

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::runtime_error("missing value for " + k); }
            return argv[++i];
        };
        if      (k == "--model")     a.model = next();
        else if (k == "--prompts")   a.prompts = next();
        else if (k == "--out")       a.out = next();
        else if (k == "--stats")     a.stats = next();
        else if (k == "--mode")      a.mode = next();
        else if (k == "--rescore")   a.rescore = next();
        else if (k == "--rescore-n") a.rescore_n = std::stoi(next());
        else if (k == "--rescore-mode") a.rescore_mode = next();
        else if (k == "--G")         a.G = std::stoi(next());
        else if (k == "--max-new")   a.max_new = std::stoi(next());
        else if (k == "--threads")   a.threads = std::stoi(next());
        else if (k == "--n-ctx")     a.n_ctx = std::stoi(next());
        else if (k == "--limit")     a.limit = std::stoi(next());
        else if (k == "--round")     a.round = std::stoi(next());
        else if (k == "--seed")      a.seed = std::stoull(next());
        else if (k == "--temperature") a.temperature = std::stof(next());
        else if (k == "--lora")      a.lora = next();
        else if (k == "--greedy")    a.greedy = true;
        else throw std::runtime_error("unknown argument " + k);
    }
    if (a.model.empty() || a.prompts.empty()) {
        throw std::runtime_error("usage: a1_sampler --model M.gguf --prompts P.jsonl [--out O.jsonl] [--mode a1|a1prune|naive] "
                                 "[--rescore ROLLOUTS.jsonl] [--G 8] [--max-new 384] [--threads 6] [--seed N] [--round R] [--limit N]");
    }
    return a;
}

static std::vector<json> read_jsonl(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { throw std::runtime_error("cannot open " + path); }
    std::vector<json> rows;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (!line.empty()) { rows.push_back(json::parse(line)); }
    }
    return rows;
}

static std::string basename_of(const std::string & p) {
    const size_t i = p.find_last_of("/\\");
    return i == std::string::npos ? p : p.substr(i + 1);
}

// ---------------------------------------------------------------------------------------------
// Engine: thin wrapper over llama.h
// ---------------------------------------------------------------------------------------------
struct Engine {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    llama_batch         batch {};
    int n_vocab = 0, n_batch = 0;
    size_t kv_bytes_per_cell = 0;
    double decode_ms = 0.0;      // time inside llama_decode
    long long tokens_decoded = 0;

    Engine(const Args & a, int n_seq_max) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) { fputs(text, stderr); }
        }, nullptr);
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;                                   // CPU only
        model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) { throw std::runtime_error("failed to load model " + a.model); }
        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = a.n_ctx;  cp.n_batch = a.n_batch;  cp.n_ubatch = a.n_ubatch;
        cp.n_seq_max = n_seq_max;
        cp.n_threads = a.threads;  cp.n_threads_batch = a.threads;
        cp.kv_unified = true;                                  // required: shared prefix cells are held by several sequences
        cp.no_perf = true;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) { throw std::runtime_error("failed to create context"); }
        mem = llama_get_memory(ctx);
        n_batch = a.n_batch;
        if (!a.lora.empty()) {                                 // trained LoRA adapter (GGUF) on top of the Q4_K_M base
            llama_adapter_lora * ad = llama_adapter_lora_init(model, a.lora.c_str());
            if (!ad) { throw std::runtime_error("failed to load LoRA adapter " + a.lora); }
            float scale = 1.0f;
            if (llama_set_adapters_lora(ctx, &ad, 1, &scale) != 0) { throw std::runtime_error("failed to apply LoRA adapter"); }
        }
        // K and V, every layer, F16 cache: n_layer * 2 * n_head_kv * head_dim * 2 bytes
        const int head_dim = llama_model_n_embd(model) / llama_model_n_head(model);
        kv_bytes_per_cell = (size_t) llama_model_n_layer(model) * 2 * llama_model_n_head_kv(model) * head_dim * 2;
        batch = llama_batch_init(a.n_batch, 0, n_seq_max);
    }
    ~Engine() {
        llama_batch_free(batch);
        if (ctx) { llama_free(ctx); }
        if (model) { llama_model_free(model); }
        llama_backend_free();
    }

    std::vector<llama_token> tokenize(const std::string & text) const {
        // parse_special = true: the rendered chat text contains <|begin_of_text|>, <|start_header_id|>, ...
        // add_special = false: the template already supplies the BOS token (one BOS, as in HF).
        std::vector<llama_token> out(text.size() + 16);
        int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, true);
        if (n < 0) {
            out.resize(-n);
            n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, true);
        }
        out.resize(n);
        return out;
    }

    std::string detok(const std::vector<llama_token> & toks) const {
        std::string s;
        char buf[512];
        for (auto t : toks) {
            if (llama_vocab_is_eog(vocab, t)) { continue; }
            int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
            if (n > 0) { s.append(buf, n); }
        }
        return s;
    }

    void batch_reset() { batch.n_tokens = 0; }
    void batch_add(llama_token t, llama_pos pos, llama_seq_id seq, bool want_logits) {
        const int i = batch.n_tokens++;
        batch.token[i] = t;  batch.pos[i] = pos;
        batch.n_seq_id[i] = 1;  batch.seq_id[i][0] = seq;
        batch.logits[i] = want_logits ? 1 : 0;
    }
    void run() {
        const double t0 = now_ms();
        const int rc = llama_decode(ctx, batch);
        if (rc != 0) { throw std::runtime_error("llama_decode failed, code " + std::to_string(rc)); }
        llama_synchronize(ctx);
        decode_ms += now_ms() - t0;
        tokens_decoded += batch.n_tokens;
    }

    // Decode tokens[from, to) into `seq` at positions pos0.., logits only for the last token. Returns batch index of it.
    void prefill(const std::vector<llama_token> & toks, size_t from, size_t to, llama_seq_id seq, bool last_logits) {
        for (size_t off = from; off < to; off += n_batch) {
            const size_t end = std::min(to, off + (size_t) n_batch);
            batch_reset();
            for (size_t i = off; i < end; ++i) {
                batch_add(toks[i], (llama_pos) i, seq, last_logits && i + 1 == to);
            }
            run();
        }
    }

    void seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) { llama_memory_seq_cp(mem, src, dst, p0, p1); }
    void seq_rm(llama_seq_id s) { llama_memory_seq_rm(mem, s, 0, -1); }
    void seq_rm_span(llama_seq_id s, llama_pos p0, llama_pos p1) {
        if (!llama_memory_seq_rm(mem, s, p0, p1)) { throw std::runtime_error("llama_memory_seq_rm failed"); }
    }
    void clear() { llama_memory_clear(mem, true); }
    const float * logits_at(int i) const { return llama_get_logits_ith(ctx, i); }
};

// ---------------------------------------------------------------------------------------------
// sampling: log softmax(l / T)[y] over the full vocabulary, draw from the same distribution
// ---------------------------------------------------------------------------------------------
static uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Sampler {
    float T;
    bool greedy = false;
    std::vector<double> p;
    explicit Sampler(float temperature, bool g = false) : T(temperature), greedy(g) {}

    // log softmax(logits / T)[tok], computed in double.
    double logprob_of(const float * logits, int n, llama_token tok) {
        double mx = -1e300;
        for (int i = 0; i < n; ++i) { mx = std::max(mx, (double) logits[i] / T); }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { sum += std::exp((double) logits[i] / T - mx); }
        return (double) logits[tok] / T - (mx + std::log(sum));
    }

    // draw one token; returns it and its log-probability
    llama_token draw(const float * logits, int n, std::mt19937_64 & rng, double & lp) {
        if (greedy) {                                         // evaluation / C5 only: argmax, ties to the lowest id
            int best = 0;
            for (int i = 1; i < n; ++i) { if (logits[i] > logits[best]) { best = i; } }
            lp = logprob_of(logits, n, best);
            return best;
        }
        p.resize(n);
        double mx = -1e300;
        for (int i = 0; i < n; ++i) { mx = std::max(mx, (double) logits[i] / T); }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { p[i] = std::exp((double) logits[i] / T - mx); sum += p[i]; }
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
        double cum = 0.0;
        int tok = n - 1;
        for (int i = 0; i < n; ++i) {
            cum += p[i];
            if (cum >= u) { tok = i; break; }
        }
        lp = (double) logits[tok] / T - (mx + std::log(sum));
        return tok;
    }
};

struct Rollout {
    std::vector<llama_token> toks;
    std::vector<double> lps;
    bool done = false;
    bool stopped = false;     // ended with an end-of-generation token
    llama_pos pos = 0;
    int batch_idx = -1;
    std::mt19937_64 rng;
};

struct TaskResult {
    std::vector<Rollout> r;
    long long prefill_tokens = 0;     // tokens passed through llama_decode for the prompt, this task
    long long decode_tokens = 0;      // tokens passed through llama_decode while generating, this task
    double t_prefill_ms = 0, t_decode_ms = 0;
    int prompt_tokens = 0;
};

static std::mt19937_64 make_rng(uint64_t seed, size_t task_idx, int j) {
    return std::mt19937_64(splitmix(seed ^ splitmix(task_idx * 1315423911ULL + (uint64_t) j + 1)));
}

// generate until every rollout is done, one batched decode per step.  `first_logits` = logits for the first token.
// Sequences are seq_base .. seq_base+G-1; positions start at Lp.
static void generate_batched(Engine & e, Sampler & S, TaskResult & res, const float * first_logits, int G,
                             llama_seq_id seq_base, llama_pos Lp, int max_new) {
    const double t0 = now_ms();
    const long long tok0 = e.tokens_decoded;
    std::vector<float> first(first_logits, first_logits + e.n_vocab);       // copy: the logits buffer is overwritten by the next decode
    for (int j = 0; j < G; ++j) {
        Rollout & r = res.r[j];
        r.pos = Lp;
        double lp;
        llama_token t = S.draw(first.data(), e.n_vocab, r.rng, lp);
        r.toks.push_back(t);  r.lps.push_back(lp);
        if (llama_vocab_is_eog(e.vocab, t)) { r.done = r.stopped = true; }
        else if ((int) r.toks.size() >= max_new) { r.done = true; }
    }
    for (;;) {
        e.batch_reset();
        for (int j = 0; j < G; ++j) {
            Rollout & r = res.r[j];
            r.batch_idx = -1;
            if (r.done) { continue; }
            r.batch_idx = e.batch.n_tokens;
            e.batch_add(r.toks.back(), r.pos++, seq_base + j, true);
        }
        if (e.batch.n_tokens == 0) { break; }
        e.run();
        for (int j = 0; j < G; ++j) {
            Rollout & r = res.r[j];
            if (r.batch_idx < 0) { continue; }
            double lp;
            llama_token t = S.draw(e.logits_at(r.batch_idx), e.n_vocab, r.rng, lp);
            r.toks.push_back(t);  r.lps.push_back(lp);
            if (llama_vocab_is_eog(e.vocab, t)) { r.done = r.stopped = true; }
            else if ((int) r.toks.size() >= max_new) { r.done = true; }
        }
    }
    res.decode_tokens += e.tokens_decoded - tok0;
    res.t_decode_ms += now_ms() - t0;
}

static std::vector<std::pair<int,int>> spans_of(const json & task) {
    std::vector<std::pair<int,int>> sp;
    if (task.contains("evict_spans")) {
        for (auto & x : task["evict_spans"]) { sp.push_back({x[0].get<int>(), x[1].get<int>()}); }
    }
    return sp;
}

static int evicted_count(const std::vector<std::pair<int,int>> & sp) {
    int n = 0;
    for (auto & x : sp) { n += x.second - x.first; }
    return n;
}

static void write_row(std::ofstream & out, const Args & a, const json & task, const TaskResult & res, const Engine & e,
                      int prefix_len, bool shared) {
    json row;
    row["task_id"] = task["task_id"];
    row["model"] = basename_of(a.model);
    row["temperature"] = a.temperature;
    row["max_tokens"] = a.max_new;
    json comps = json::array(), ids = json::array(), lps = json::array(), fin = json::array();
    for (const Rollout & r : res.r) {
        comps.push_back(e.detok(r.toks));
        ids.push_back(r.toks);
        json l = json::array();
        for (double v : r.lps) { l.push_back((double) (float) v); }
        lps.push_back(l);
        fin.push_back(r.stopped ? "stop" : "length");
    }
    row["completions"] = comps;
    row["token_ids"] = ids;
    row["behavior_logprobs"] = lps;
    row["rewards"] = nullptr;                    // filled in by sampler/score_rollouts.py with the Lec27 verifier
    row["finish_reasons"] = fin;
    row["prompt_tokens"] = res.prompt_tokens;
    if (a.mode == "a1prune") {
        row["tables_kept"] = task["tables_kept"];
        row["evicted_spans"] = task["evict_spans"];      // token index ranges of the prompt hidden from the task tokens
        row["attended_prompt_tokens"] = res.prompt_tokens - evicted_count(spans_of(task));
    } else {
        row["attended_prompt_tokens"] = res.prompt_tokens;
    }
    row["sampler"] = {
        {"model_file", basename_of(a.model)}, {"quantization", "Q4_K_M"}, {"mode", a.mode},
        {"temperature", a.temperature}, {"top_k", 0}, {"top_p", 1.0}, {"min_p", 0.0}, {"repetition_penalty", 1.0},
        {"G", a.G}, {"max_new_tokens", a.max_new}, {"round", a.round}, {"seed", a.seed},
        {"shared_prefix_tokens", shared ? prefix_len : 0}, {"eos_token_included", true},
        {"threads", a.threads}, {"n_ctx", a.n_ctx},
        {"lora", a.lora.empty() ? json(nullptr) : json(basename_of(a.lora))}, {"greedy", a.greedy},
    };
    row["timing"] = {
        {"prefill_tokens", res.prefill_tokens}, {"decode_tokens", res.decode_tokens},
        {"t_prefill_ms", res.t_prefill_ms}, {"t_decode_ms", res.t_decode_ms},
    };
    out << row.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    out.flush();
}

// ---------------------------------------------------------------------------------------------
// C1: teacher-forced rescoring of stored completions
// ---------------------------------------------------------------------------------------------
static int rescore(const Args & a) {
    Engine e(a, 2);
    Sampler S(a.temperature);
    auto prompts = read_jsonl(a.prompts);
    std::map<std::string, std::string> prompt_of;
    for (auto & p : prompts) { prompt_of[p["task_id"].get<std::string>()] = p["prompt"].get<std::string>(); }
    auto rows = read_jsonl(a.rescore);

    double max_diff = 0.0, sum_diff = 0.0;
    long long n_tok = 0, n_bad = 0;
    int done = 0;
    for (auto & row : rows) {
        const std::string tid = row["task_id"].get<std::string>();
        if (!prompt_of.count(tid)) { continue; }
        auto ptoks = e.tokenize(prompt_of[tid]);
        for (size_t ci = 0; ci < row["token_ids"].size(); ++ci) {
            if (done >= a.rescore_n) { break; }
            auto ids = row["token_ids"][ci].get<std::vector<llama_token>>();
            auto ref = row["behavior_logprobs"][ci].get<std::vector<double>>();
            std::vector<llama_token> all = ptoks;
            all.insert(all.end(), ids.begin(), ids.end());
            if ((int) all.size() > a.n_batch) { continue; }
            e.clear();
            std::vector<double> lps(ids.size());
            if (a.rescore_mode == "batch") {
                e.batch_reset();
                // logits needed at positions Lp-1 .. Lp+n-2 (they predict tokens Lp .. Lp+n-1)
                for (size_t i = 0; i < all.size(); ++i) {
                    e.batch_add(all[i], (llama_pos) i, 0, i + 1 >= ptoks.size() && i + 1 < all.size());
                }
                e.run();
                for (size_t j = 0; j < ids.size(); ++j) {
                    lps[j] = S.logprob_of(e.logits_at((int) (ptoks.size() + j) - 1), e.n_vocab, ids[j]);
                }
            } else {
                e.prefill(ptoks, 0, ptoks.size(), 0, true);
                std::vector<float> lg(e.logits_at(e.batch.n_tokens - 1), e.logits_at(e.batch.n_tokens - 1) + e.n_vocab);
                for (size_t j = 0; j < ids.size(); ++j) {
                    lps[j] = S.logprob_of(lg.data(), e.n_vocab, ids[j]);
                    if (j + 1 == ids.size()) { break; }
                    e.batch_reset();
                    e.batch_add(ids[j], (llama_pos) (ptoks.size() + j), 0, true);
                    e.run();
                    std::memcpy(lg.data(), e.logits_at(0), sizeof(float) * e.n_vocab);
                }
            }
            double row_max = 0.0;
            for (size_t j = 0; j < ids.size(); ++j) {
                const double lp = lps[j];
                const double d = std::fabs(lp - ref[j]);
                row_max = std::max(row_max, d);
                max_diff = std::max(max_diff, d);
                sum_diff += d;
                ++n_tok;
                if (d > 1e-3) { ++n_bad; }
            }
            printf("  %-8s #%zu tokens %4zu   max |diff| %.3e\n", tid.c_str(), ci, ids.size(), row_max);
            ++done;
        }
        if (done >= a.rescore_n) { break; }
    }
    printf("rescored %d completions, %lld tokens: max |diff| = %.3e, mean |diff| = %.3e, tokens above 1e-3: %lld\n",
           done, n_tok, max_diff, n_tok ? sum_diff / n_tok : 0.0, n_bad);
    return max_diff <= 1e-3 ? 0 : 2;
}


// ---------------------------------------------------------------------------------------------
// C1, same settings: teacher-forced replay with the SAME computation as sampling.
// For each stored row: shared prefix into seq 0, task tokens into seq 1, seq_cp to the G sequences,
// then the G stored completions are fed back one batched step at a time (forced, not sampled).
// ---------------------------------------------------------------------------------------------
static int rescore_replay(const Args & a) {
    double sum_lp = 0.0;
    auto rows = read_jsonl(a.rescore);
    int G = 1;
    for (auto & row : rows) { G = std::max(G, (int) row["token_ids"].size()); }
    Engine e(a, G + 1);
    Sampler S(a.temperature);
    std::map<std::string, std::string> prompt_of;
    for (auto & p : read_jsonl(a.prompts)) { prompt_of[p["task_id"].get<std::string>()] = p["prompt"].get<std::string>(); }

    double max_diff = 0.0, sum_diff = 0.0;
    long long n_tok = 0, n_bad = 0;
    int done = 0;
    for (auto & row : rows) {
        if (done >= a.rescore_n) { break; }
        const std::string tid = row["task_id"].get<std::string>();
        if (!prompt_of.count(tid)) { continue; }
        const auto pt = e.tokenize(prompt_of[tid]);
        const std::string mode = row["sampler"]["mode"].get<std::string>();
        const size_t L = row["sampler"]["shared_prefix_tokens"].get<size_t>();
        const int g = (int) row["token_ids"].size();
        std::vector<std::vector<llama_token>> ids(g);
        std::vector<std::vector<double>> ref(g), got(g);
        for (int j = 0; j < g; ++j) {
            ids[j] = row["token_ids"][j].get<std::vector<llama_token>>();
            ref[j] = row["behavior_logprobs"][j].get<std::vector<double>>();
        }
        const llama_pos Lp = (llama_pos) pt.size();
        auto forced_steps = [&](const std::vector<float> & first, llama_seq_id base, const std::vector<int> & js) {
            for (int j : js) { if (!ids[j].empty()) { got[j].push_back(S.logprob_of(first.data(), e.n_vocab, ids[j][0])); } }
            for (size_t step = 0;; ++step) {
                e.batch_reset();
                std::vector<int> idx(g, -1);
                for (int j : js) {
                    if (step + 1 >= ids[j].size()) { continue; }          // its last token is never decoded
                    idx[j] = e.batch.n_tokens;
                    e.batch_add(ids[j][step], Lp + (llama_pos) step, base + (js.size() > 1 ? j : 0), true);
                }
                if (e.batch.n_tokens == 0) { break; }
                e.run();
                for (int j : js) {
                    if (idx[j] >= 0) { got[j].push_back(S.logprob_of(e.logits_at(idx[j]), e.n_vocab, ids[j][step + 1])); }
                }
            }
        };
        e.clear();
        if (mode == "a1" || mode == "a1prune") {
            if (L > 0) { e.prefill(pt, 0, L, 0, false); e.seq_cp(0, 1, 0, (llama_pos) L); }
            if (mode == "a1prune") {
                for (auto & x : row["evicted_spans"]) { e.seq_rm_span(1, x[0].get<int>(), x[1].get<int>()); }
            }
            e.prefill(pt, L, pt.size(), 1, true);
            const int last = e.batch.n_tokens - 1;
            std::vector<float> first(e.logits_at(last), e.logits_at(last) + e.n_vocab);
            for (int j = 1; j < g; ++j) { e.seq_cp(1, 1 + j, 0, -1); }
            std::vector<int> js(g);
            for (int j = 0; j < g; ++j) { js[j] = j; }
            forced_steps(first, 1, js);
        } else {                                            // naive: each completion alone, from an empty cache
            for (int j = 0; j < g; ++j) {
                e.clear();
                e.prefill(pt, 0, pt.size(), 0, true);
                const int last = e.batch.n_tokens - 1;
                std::vector<float> first(e.logits_at(last), e.logits_at(last) + e.n_vocab);
                forced_steps(first, 0, {j});
            }
        }
        for (int j = 0; j < g && done < a.rescore_n; ++j, ++done) {
            double row_max = 0.0;
            for (size_t t = 0; t < ids[j].size(); ++t) {
                sum_lp += got[j][t];
                const double d = std::fabs(got[j][t] - ref[j][t]);
                row_max = std::max(row_max, d);
                max_diff = std::max(max_diff, d);
                sum_diff += d;
                ++n_tok;
                if (d > 1e-3) { ++n_bad; }
            }
            printf("  %-8s #%d tokens %4zu   max |diff| %.3e\n", tid.c_str(), j, ids[j].size(), row_max);
        }
    }
    printf("replayed %d completions, %lld tokens: max |diff| = %.3e, mean |diff| = %.3e, tokens above 1e-3: %lld\n",
           done, n_tok, max_diff, n_tok ? sum_diff / n_tok : 0.0, n_bad);
    printf("perplexity of the stored completions under this model%s: %.4f  (mean log-prob %.5f over %lld tokens)\n",
           a.lora.empty() ? "" : " (with LoRA)", std::exp(-sum_lp / std::max(1LL, n_tok)), sum_lp / std::max(1LL, n_tok), n_tok);
    printf("C1 %s (tolerance 1e-3 per token; only meaningful when this model%s sampled the file)\n",
           max_diff <= 1e-3 ? "PASS" : "FAIL", a.lora.empty() ? "" : " + adapter");
    return max_diff <= 1e-3 ? 0 : 2;
}

// ---------------------------------------------------------------------------------------------
int main(int argc, char ** argv) {
    try {
        Args a = parse_args(argc, argv);
        if (!a.rescore.empty()) { return a.rescore_mode == "replay" ? rescore_replay(a) : rescore(a); }
        if (a.out.empty()) { throw std::runtime_error("--out is required when sampling"); }
        if (a.mode != "a1" && a.mode != "naive" && a.mode != "a1prune") { throw std::runtime_error("--mode must be a1, a1prune or naive"); }
        const bool shared_mode = a.mode != "naive";

        auto tasks = read_jsonl(a.prompts);
        if (a.limit > 0 && (int) tasks.size() > a.limit) { tasks.resize(a.limit); }

        Engine e(a, a.G + 1);
        Sampler S(a.temperature, a.greedy);
        std::vector<std::vector<llama_token>> toks;
        for (auto & t : tasks) {
            toks.push_back(e.tokenize(t["prompt"].get<std::string>()));
            if (t.contains("prompt_token_ids") && toks.back() != t["prompt_token_ids"].get<std::vector<llama_token>>()) {
                throw std::runtime_error("llama.cpp tokenization differs from prompt_token_ids for " + t["task_id"].get<std::string>());
            }
            if (a.mode == "a1prune" && !t.contains("evict_spans")) {
                throw std::runtime_error("a1prune needs evict_spans in the prompts file (sampler/make_prompts.py)");
            }
        }

        // longest common token prefix of all prompts: the shared prefix (system prompt + schema)
        size_t L = toks[0].size(), min_len = toks[0].size();
        for (size_t i = 1; i < toks.size(); ++i) {
            size_t k = 0;
            while (k < L && k < toks[i].size() && toks[i][k] == toks[0][k]) { ++k; }
            L = k;
            min_len = std::min(min_len, toks[i].size());
        }
        L = std::min(L, min_len - 1);                      // at least one task-specific token must remain
        if (a.mode == "naive") { L = 0; }
        fprintf(stderr, "mode %s: %zu tasks, G = %d, shared prefix = %zu tokens\n", a.mode.c_str(), tasks.size(), a.G, L);

        std::ofstream out(a.out, std::ios::binary);
        if (!out) { throw std::runtime_error("cannot write " + a.out); }

        const double t_start = now_ms();
        double t_prefix_ms = 0;
        long long prefix_tokens_once = 0;
        long long total_prefill = 0, total_decode = 0, total_completion_tokens = 0;
        double total_prefill_ms = 0, total_decode_ms = 0;

        if (a.mode == "a1prune") {                         // every evicted span must lie inside the shared prefix
            for (auto & t : tasks) {
                for (auto & x : spans_of(t)) {
                    if ((size_t) x.second > L) { throw std::runtime_error("evict span outside the shared prefix"); }
                }
            }
        }
        double attended_sum = 0;
        if (shared_mode && L > 0) {                     // 1. shared prefix, once
            const double t0 = now_ms();
            e.prefill(toks[0], 0, L, 0, false);
            t_prefix_ms = now_ms() - t0;
            prefix_tokens_once = (long long) L;
        }

        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            TaskResult res;
            res.prompt_tokens = (int) toks[ti].size();
            res.r.resize(a.G);
            for (int j = 0; j < a.G; ++j) { res.r[j].rng = make_rng(a.seed, ti, j); }
            const auto & pt = toks[ti];
            const llama_pos Lp = (llama_pos) pt.size();

            if (shared_mode) {
                double t0 = now_ms();
                long long d0 = e.tokens_decoded;
                e.seq_cp(0, 1, 0, (llama_pos) L);                       // prefix cells shared into sequence 1
                if (a.mode == "a1prune") {                              // A2 (b): evict the tables this task does not need
                    for (auto & x : spans_of(tasks[ti])) { e.seq_rm_span(1, x.first, x.second); }
                }
                e.prefill(pt, L, pt.size(), 1, true);                    // 2. task-specific tokens
                const int last = e.batch.n_tokens - 1;                   //    (batch of the final chunk)
                std::vector<float> logits(e.logits_at(last), e.logits_at(last) + e.n_vocab);
                for (int j = 1; j < a.G; ++j) { e.seq_cp(1, 1 + j, 0, -1); }   // 3. copy to the other G-1 sequences
                res.prefill_tokens = e.tokens_decoded - d0;
                res.t_prefill_ms = now_ms() - t0;
                generate_batched(e, S, res, logits.data(), a.G, 1, Lp, a.max_new);   // 4. one batch per step
                for (int j = 0; j < a.G; ++j) { e.seq_rm(1 + j); }       // prefix stays resident in sequence 0
            } else {
                // naive baseline: G independent runs, nothing shared, one sequence decoded alone
                for (int j = 0; j < a.G; ++j) {
                    e.clear();
                    double t0 = now_ms();
                    long long d0 = e.tokens_decoded;
                    e.prefill(pt, 0, pt.size(), 0, true);
                    const int last = e.batch.n_tokens - 1;
                    std::vector<float> logits(e.logits_at(last), e.logits_at(last) + e.n_vocab);
                    res.prefill_tokens += e.tokens_decoded - d0;
                    res.t_prefill_ms += now_ms() - t0;
                    TaskResult one;
                    one.r.resize(1);
                    one.r[0].rng = make_rng(a.seed, ti, j);
                    generate_batched(e, S, one, logits.data(), 1, 0, Lp, a.max_new);
                    res.r[j] = std::move(one.r[0]);
                    res.decode_tokens += one.decode_tokens;
                    res.t_decode_ms += one.t_decode_ms;
                }
            }
            long long ntok_task = 0;
            for (auto & r : res.r) { ntok_task += (long long) r.toks.size(); }
            total_completion_tokens += ntok_task;
            total_prefill += res.prefill_tokens;  total_decode += res.decode_tokens;
            total_prefill_ms += res.t_prefill_ms;  total_decode_ms += res.t_decode_ms;
            attended_sum += res.prompt_tokens - (a.mode == "a1prune" ? evicted_count(spans_of(tasks[ti])) : 0);
            write_row(out, a, tasks[ti], res, e, (int) L, shared_mode);
            fprintf(stderr, "  [%zu/%zu] %s  prompt %d tok, completions %lld tok, %.1f s so far\n", ti + 1, tasks.size(),
                    tasks[ti]["task_id"].get<std::string>().c_str(), res.prompt_tokens, ntok_task, (now_ms() - t_start) / 1000.0);
        }

        // measurements for the report: rollouts per hour, prefill tokens per task, decode tokens/s, peak RSS
        const double wall_s = (now_ms() - t_start) / 1000.0;
        const double n_rollouts = (double) tasks.size() * a.G;
        json st;
        st["mode"] = a.mode;
        st["tasks"] = tasks.size();
        st["G"] = a.G;
        st["threads"] = a.threads;
        st["shared_prefix_tokens"] = (long long) L;
        st["wall_s"] = wall_s;
        st["rollouts_per_hour"] = n_rollouts / wall_s * 3600.0;
        st["prefill_tokens_per_task"] = (double) (total_prefill + prefix_tokens_once) / (double) tasks.size();
        st["prefill_tokens_per_task_excl_one_time_prefix"] = (double) total_prefill / (double) tasks.size();
        st["one_time_prefix_tokens"] = prefix_tokens_once;
        st["one_time_prefix_ms"] = t_prefix_ms;
        st["completion_tokens"] = total_completion_tokens;
        st["decode_tokens_per_s"] = total_decode_ms > 0 ? (double) total_completion_tokens / (total_decode_ms / 1000.0) : 0.0;
        st["prefill_tokens_per_s"] = total_prefill_ms > 0 ? (double) total_prefill / (total_prefill_ms / 1000.0) : 0.0;
        st["peak_rss_mb"] = peak_rss_mb();
        st["mean_attended_prompt_tokens_per_seq"] = attended_sum / (double) tasks.size();
        st["kv_bytes_per_cell"] = e.kv_bytes_per_cell;
        st["mean_attended_prompt_kv_mib_per_seq"] = attended_sum / (double) tasks.size() * e.kv_bytes_per_cell / (1024.0 * 1024.0);
        fprintf(stderr, "stats: %s\n", st.dump().c_str());
        if (!a.stats.empty()) {
            std::ofstream sf(a.stats, std::ios::binary);
            sf << st.dump(2) << "\n";
        }
        return 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
