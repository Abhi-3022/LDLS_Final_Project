// rl_sampler: domain-aware CPU sampler for off-policy RL (Final Project, Part A).
//
// Derived from the Project 0 driver (itself based on llama.cpp examples/batched): the shared
// part of the prompt is prefilled ONCE into a resident sequence and copied to the sequences
// that need it with llama_memory_seq_cp, instead of being recomputed.
//
// Tokenisation is NOT done here.  The jobs file carries prompt token ids produced by the HF
// tokenizer + chat template (rl/prompts.py), so the behaviour policy mu (this program) and the
// trained policy pi_theta (PyTorch) condition on exactly the same token sequence.
//
// The sampling chain is implemented by hand so that mu is known exactly:
//     temperature T (1.0 for all rollouts), top_k = 0, top_p = 1.0, min_p = 0.0, no penalties
//     => mu(y_t | x, y_<t) = softmax(logits / T)[y_t]
// and we store log mu(y_t) for every sampled token (behavior_logprobs).
//
// Modes
//   shared   (A1)  prefix resident in seq 0, optional group prefix (A2 pruned schemas) in seq 1,
//                  per task: seq_cp -> prefill task suffix -> seq_cp to G sequences ->
//                  decode B tasks x G sequences in one batch.
//   naive          baseline: G independent runs per task, full prompt prefilled every time,
//                  one sequence decoded at a time, no sharing.
//   rescore  (C1)  teacher-forced log-probs of given completions (prompt+completion in one pass).
//   greedy   (C5)  argmax decoding, G = 1.
//   replay   (C1)  the shared-mode schedule with the stored tokens forced instead of sampled: the
//                  same batches, positions and KV layout, so log mu is recomputed under the exact
//                  conditions the tokens were drawn in (llama.cpp CPU kernels are not batch-invariant).
//
// Input  (--jobs, JSONL):  {"id": str, "prompt_ids": [int], "group": str?, "group_prefix_len": int?,
//                           "token_ids": [int]? (rescore only)}
// Output (--out,  JSONL):  sample/greedy: {"id", "token_ids": [[..]xG], "behavior_logprobs": [[..]xG],
//                                          "finish_reason": [..], "n_prompt": int}
//                          rescore:       {"id", "logprobs": [..]}
// Stats  (--stats, JSON):  timings, token counts, KV cells, rollouts/hour, full sampler config.

#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using json = nlohmann::json;
using clk  = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// ----------------------------------------------------------------------------------------------
// arguments
// ----------------------------------------------------------------------------------------------
struct Args {
    std::string model, lora, jobs, out, stats, mode = "shared";
    int    G = 8, max_new = 384, threads = 8, tasks_per_batch = 4, n_ctx = 0, n_batch = 2048, n_ubatch = 512;
    double temp = 1.0, lora_scale = 1.0;
    uint64_t seed = 1234;
    int    limit = -1;      // process only the first N jobs
    bool   flash_attn = true;
    bool   repack = true;      // llama.cpp CPU_REPACK / extra buffer types for weights
};

static void usage() {
    fprintf(stderr,
        "usage: rl-sampler -m model.gguf --jobs jobs.jsonl --out out.jsonl [--stats s.json]\n"
        "        [--mode shared|naive|rescore|greedy] [-G 8] [--max-new 384] [--temp 1.0] [--seed N]\n"
        "        [-t threads] [--tasks-per-batch B] [--n-ctx N] [--lora adapter.gguf] [--lora-scale 1]\n"
        "        [--limit N] [--no-fa] [--no-repack]\n");
}

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); throw std::runtime_error("missing value for " + k); }
            return argv[++i];
        };
        if      (k == "-m" || k == "--model")   a.model = next();
        else if (k == "--lora")                 a.lora = next();
        else if (k == "--lora-scale")           a.lora_scale = std::stod(next());
        else if (k == "--jobs")                 a.jobs = next();
        else if (k == "--out")                  a.out = next();
        else if (k == "--stats")                a.stats = next();
        else if (k == "--mode")                 a.mode = next();
        else if (k == "-G")                     a.G = std::stoi(next());
        else if (k == "--max-new")              a.max_new = std::stoi(next());
        else if (k == "--temp")                 a.temp = std::stod(next());
        else if (k == "--seed")                 a.seed = std::stoull(next());
        else if (k == "-t" || k == "--threads") a.threads = std::stoi(next());
        else if (k == "--tasks-per-batch")      a.tasks_per_batch = std::stoi(next());
        else if (k == "--n-ctx")                a.n_ctx = std::stoi(next());
        else if (k == "--n-batch")              a.n_batch = std::stoi(next());
        else if (k == "--limit")                a.limit = std::stoi(next());
        else if (k == "--no-fa")                a.flash_attn = false;
        else if (k == "--no-repack")            a.repack = false;
        else { usage(); throw std::runtime_error("unknown argument " + k); }
    }
    if (a.model.empty() || a.jobs.empty() || a.out.empty()) { usage(); throw std::runtime_error("missing -m/--jobs/--out"); }
    if (a.mode == "greedy") a.G = 1;
    if (a.temp <= 0) throw std::runtime_error("--temp must be > 0 (use --mode greedy for argmax)");
    return a;
}

// ----------------------------------------------------------------------------------------------
// jobs
// ----------------------------------------------------------------------------------------------
struct Job {
    std::string id, group;
    std::vector<llama_token> prompt, completion;   // completion: rescore only
    std::vector<std::vector<llama_token>> forced;  // replay: G stored completions to teacher-force
    std::string text;                              // tokenize mode
    int group_prefix_len = 0;
};

static std::vector<Job> read_jobs(const std::string & path, int limit) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        json j = json::parse(line);
        Job job;
        job.id     = j.at("id").get<std::string>();
        if (j.contains("prompt_ids")) job.prompt = j["prompt_ids"].get<std::vector<llama_token>>();
        if (j.contains("text"))       job.text   = j["text"].get<std::string>();
        job.group  = j.value("group", std::string("all"));
        job.group_prefix_len = j.value("group_prefix_len", 0);
        if (j.contains("token_ids")) job.completion = j["token_ids"].get<std::vector<llama_token>>();
        if (j.contains("forced"))    job.forced = j["forced"].get<std::vector<std::vector<llama_token>>>();
        jobs.push_back(std::move(job));
        if (limit > 0 && (int) jobs.size() >= limit) break;
    }
    return jobs;
}

// ----------------------------------------------------------------------------------------------
// batch helpers (no dependency on llama.cpp's common library)
// ----------------------------------------------------------------------------------------------
static void batch_clear(llama_batch & b) { b.n_tokens = 0; }

static void batch_add(llama_batch & b, llama_token t, llama_pos p, llama_seq_id s, bool logits) {
    b.token[b.n_tokens]     = t;
    b.pos[b.n_tokens]       = p;
    b.n_seq_id[b.n_tokens]  = 1;
    b.seq_id[b.n_tokens][0] = s;
    b.logits[b.n_tokens]    = logits;
    b.n_tokens++;
}

// ----------------------------------------------------------------------------------------------
// the sampling chain: softmax(logits / T), sampled with a per-(task, g) RNG stream
// ----------------------------------------------------------------------------------------------
struct Dist {
    // log-sum-exp of logits/T, in double precision
    static double lse(const float * l, int n, double T) {
        float mx = l[0];
        for (int i = 1; i < n; i++) mx = std::max(mx, l[i]);
        const double invT = 1.0 / T;
        double s = 0.0;
        for (int i = 0; i < n; i++) s += std::exp((double(l[i]) - mx) * invT);
        return double(mx) * invT + std::log(s);
    }
    static double logprob(const float * l, int n, double T, int y) {
        return double(l[y]) / T - lse(l, n, T);
    }
    // inverse-CDF sample; returns token and its log-probability
    static std::pair<int, double> sample(const float * l, int n, double T, std::mt19937_64 & rng) {
        const double L = lse(l, n, T);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        const double u = U(rng);
        double c = 0.0;
        int y = n - 1;
        for (int i = 0; i < n; i++) {
            c += std::exp(double(l[i]) / T - L);
            if (u < c) { y = i; break; }
        }
        return {y, double(l[y]) / T - L};
    }
    static std::pair<int, double> argmax(const float * l, int n, double T) {
        int y = int(std::max_element(l, l + n) - l);
        return {y, logprob(l, n, T, y)};
    }
};

// stable 64-bit mix (splitmix64) so every (seed, task, g) stream is independent of batching
static uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static uint64_t hash_str(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

// ----------------------------------------------------------------------------------------------
// statistics
// ----------------------------------------------------------------------------------------------
struct Stats {
    double prefill_ms = 0, decode_ms = 0, sample_ms = 0, wall_ms = 0;
    long   prefill_tokens = 0, decode_tokens = 0, generated_tokens = 0, completions = 0, tasks = 0;
    long   prompt_tokens_logical = 0;    // sum over tasks of the full prompt length (what a naive run prefills once per completion)
    long   kv_cells_peak = 0;            // max number of distinct KV cells in use (unified cache)
    long   seq_cp_calls = 0;
    double seq_cp_ms = 0;
};

// ----------------------------------------------------------------------------------------------
// engine
// ----------------------------------------------------------------------------------------------
struct Engine {
    Args a;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t mem = nullptr;
    llama_adapter_lora * adapter = nullptr;
    int n_vocab = 0;
    int n_seq_max = 0;
    Stats st;

    void init(int n_ctx, int n_seq) {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = a.repack;   // repacked GEMM kernels are not batch-invariant (see C1)
        model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) throw std::runtime_error("failed to load " + a.model);
        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);

        auto cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = a.n_batch;
        cp.n_ubatch        = a.n_ubatch;
        cp.n_seq_max       = n_seq;
        cp.n_threads       = a.threads;
        cp.n_threads_batch = a.threads;
        cp.kv_unified      = true;    // copied prefix cells are shared, not duplicated
        cp.no_perf         = false;
        cp.flash_attn_type = a.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("failed to create context");
        mem = llama_get_memory(ctx);
        n_seq_max = n_seq;

        if (!a.lora.empty()) {
            adapter = llama_adapter_lora_init(model, a.lora.c_str());
            if (!adapter) throw std::runtime_error("failed to load LoRA " + a.lora);
            float scale = float(a.lora_scale);
            llama_set_adapters_lora(ctx, &adapter, 1, &scale);
        }
    }

    // decode a batch, timing it into the prefill or decode bucket
    void decode(llama_batch & b, bool is_prefill) {
        auto t0 = clk::now();
        int rc = llama_decode(ctx, b);
        if (rc != 0) throw std::runtime_error("llama_decode failed rc=" + std::to_string(rc) +
                                              " (n_tokens=" + std::to_string(b.n_tokens) + "; KV cache full? raise --n-ctx)");
        llama_synchronize(ctx);
        double dt = ms_since(t0);
        if (is_prefill) { st.prefill_ms += dt; st.prefill_tokens += b.n_tokens; }
        else            { st.decode_ms  += dt; st.decode_tokens  += b.n_tokens; }
    }

    // prefill tokens[p0, p1) of `toks` into `seq` at positions p0.., logits only on the last token if asked
    void prefill(const std::vector<llama_token> & toks, int p0, int p1, llama_seq_id seq, bool last_logits) {
        llama_batch b = llama_batch_init(a.n_batch, 0, 1);
        for (int s = p0; s < p1; s += a.n_batch) {
            int e = std::min(p1, s + a.n_batch);
            batch_clear(b);
            for (int p = s; p < e; p++) batch_add(b, toks[p], p, seq, last_logits && p == p1 - 1);
            decode(b, true);
        }
        llama_batch_free(b);
    }

    void seq_cp(llama_seq_id src, llama_seq_id dst) {
        auto t0 = clk::now();
        llama_memory_seq_cp(mem, src, dst, -1, -1);
        st.seq_cp_ms += ms_since(t0);
        st.seq_cp_calls++;
    }

    long kv_cells_in_use(const std::vector<llama_seq_id> & seqs, long shared) {
        // distinct cells = shared prefix + per-sequence private cells; tracked analytically by callers
        (void) seqs;
        return shared;
    }
};

// one active sequence during decoding
struct Slot {
    int job;          // index into the batch's job list
    int g;            // completion index 0..G-1
    llama_seq_id seq;
    llama_pos pos;    // position of the next token to feed
    bool done = false;
    std::string finish = "length";
    std::vector<llama_token> toks;
    std::vector<double> lps;
    std::mt19937_64 rng;
    int logit_idx = -1;   // index of this slot's logits in the last batch
    const std::vector<llama_token> * forced = nullptr;   // replay mode: feed these tokens instead of sampling
};

static void write_sample_row(std::ofstream & out, const Job & job, const std::vector<Slot *> & slots) {
    json r;
    r["id"] = job.id;
    r["n_prompt"] = job.prompt.size();
    json ti = json::array(), lp = json::array(), fr = json::array();
    for (auto * s : slots) {
        ti.push_back(s->toks);
        lp.push_back(s->lps);
        fr.push_back(s->finish);
    }
    r["token_ids"] = ti;
    r["behavior_logprobs"] = lp;
    r["finish_reason"] = fr;
    out << r.dump() << "\n";
    out.flush();
}

// Sample one token for every slot whose logits are in the last batch (parallel over slots).
static void sample_slots(Engine & E, std::vector<Slot *> & active, bool greedy) {
    auto t0 = clk::now();
    const int n = int(active.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(E.a.threads)
    for (int i = 0; i < n; i++) {
        Slot * s = active[i];
        const float * l = llama_get_logits_ith(E.ctx, s->logit_idx);
        std::pair<int, double> yl;
        if (s->forced) {
            const int y = (*s->forced)[s->toks.size()];
            yl = {y, Dist::logprob(l, E.n_vocab, E.a.temp, y)};
        } else {
            yl = greedy ? Dist::argmax(l, E.n_vocab, E.a.temp) : Dist::sample(l, E.n_vocab, E.a.temp, s->rng);
        }
        s->toks.push_back(yl.first);
        s->lps.push_back(yl.second);
    }
    E.st.sample_ms += ms_since(t0);
    for (auto * s : active) {
        if (s->forced && s->toks.size() >= s->forced->size()) {
            s->done = true; s->finish = llama_vocab_is_eog(E.vocab, s->toks.back()) ? "stop" : "length";
        }
        else if (llama_vocab_is_eog(E.vocab, s->toks.back())) { s->done = true; s->finish = "stop"; }
        else if ((int) s->toks.size() >= E.a.max_new)    { s->done = true; s->finish = "length"; }
    }
}

// decode all slots until each is done; slots already hold their first sampled token
static void decode_loop(Engine & E, std::vector<Slot> & slots, bool greedy, long shared_cells) {
    llama_batch b = llama_batch_init(std::max<int>(slots.size(), 1), 0, 1);
    long private_cells = 0;
    for (;;) {
        std::vector<Slot *> active;
        batch_clear(b);
        for (auto & s : slots) {
            if (s.done) continue;
            s.logit_idx = b.n_tokens;
            batch_add(b, s.toks.back(), s.pos, s.seq, true);
            s.pos++;
            active.push_back(&s);
        }
        if (active.empty()) break;
        private_cells += b.n_tokens;
        E.st.kv_cells_peak = std::max(E.st.kv_cells_peak, shared_cells + private_cells);
        E.decode(b, false);
        sample_slots(E, active, greedy);
    }
    llama_batch_free(b);
}

static std::mt19937_64 make_rng(uint64_t seed, const std::string & id, int g) {
    return std::mt19937_64(mix(seed ^ mix(hash_str(id)) ^ mix(0x51ed270b0ull + g)));
}

// longest common prefix of the jobs' shared regions
static int common_prefix(const std::vector<Job> & jobs) {
    if (jobs.empty()) return 0;
    size_t L = jobs[0].prompt.size() - 1;   // never share the last prompt token: we need its logits per task
    for (auto & j : jobs) {
        L = std::min(L, j.prompt.size() - 1);
        size_t k = 0;
        while (k < L && j.prompt[k] == jobs[0].prompt[k]) k++;
        L = k;
    }
    return int(L);
}

// ----------------------------------------------------------------------------------------------
// mode: shared (A1, and A1 + A2 when jobs carry group prefixes)
// ----------------------------------------------------------------------------------------------
static void run_shared(Engine & E, std::vector<Job> & jobs, std::ofstream & out, json & extra) {
    const Args & a = E.a;
    const bool greedy = a.mode == "greedy";
    // order jobs by group so each group prefix is prefilled once (stable: keeps file order inside a group)
    std::stable_sort(jobs.begin(), jobs.end(), [](const Job & x, const Job & y) { return x.group < y.group; });

    const int P0 = common_prefix(jobs);           // global prefix, resident in seq 0 for the whole run
    extra["global_prefix_tokens"] = P0;
    E.prefill(jobs[0].prompt, 0, P0, 0, false);
    E.st.kv_cells_peak = P0;

    const llama_seq_id SEQ_GROUP = 1, SEQ_FIRST = 2;
    std::string cur_group = "\x01";
    int cur_group_len = P0;
    long n_group_prefills = 0, group_prefill_tokens = 0;

    size_t i = 0;
    while (i < jobs.size()) {
        // a batch = up to B consecutive jobs of the same group
        std::vector<int> idx;
        const std::string grp = jobs[i].group;
        while (i < jobs.size() && (int) idx.size() < a.tasks_per_batch && jobs[i].group == grp) idx.push_back(int(i++));

        // level-2 prefix: the group's shared part (pruned schema) beyond the global prefix
        llama_seq_id src = 0;
        int Pg = P0;
        int gl = jobs[idx[0]].group_prefix_len;
        if (gl > P0) {
            if (grp != cur_group) {
                llama_memory_seq_rm(E.mem, SEQ_GROUP, -1, -1);
                E.seq_cp(0, SEQ_GROUP);
                E.prefill(jobs[idx[0]].prompt, P0, gl, SEQ_GROUP, false);
                cur_group = grp; cur_group_len = gl;
                n_group_prefills++; group_prefill_tokens += gl - P0;
            }
            src = SEQ_GROUP; Pg = cur_group_len;
        }
        const long shared_cells = Pg + (src == SEQ_GROUP ? 0 : 0);

        // 1) copy prefix -> first sequence of each task, 2) prefill every task suffix in ONE batch
        std::vector<llama_seq_id> first(idx.size());
        int n_suffix = 0;
        for (size_t t = 0; t < idx.size(); t++) {
            first[t] = SEQ_FIRST + llama_seq_id(t * a.G);
            E.seq_cp(src, first[t]);
            n_suffix += int(jobs[idx[t]].prompt.size()) - Pg;
        }
        llama_batch b = llama_batch_init(std::max(n_suffix, 1), 0, 1);
        std::vector<int> last_idx(idx.size());
        for (size_t t = 0; t < idx.size(); t++) {
            const auto & p = jobs[idx[t]].prompt;
            for (int q = Pg; q < (int) p.size(); q++) {
                if (q == (int) p.size() - 1) last_idx[t] = b.n_tokens;
                batch_add(b, p[q], q, first[t], q == (int) p.size() - 1);
            }
        }
        E.decode(b, true);
        llama_batch_free(b);

        // 3) copy each task's full prompt KV to its other G-1 sequences; 4) first token for all G from the same logits
        std::vector<Slot> slots;
        slots.reserve(idx.size() * a.G);
        for (size_t t = 0; t < idx.size(); t++) {
            const Job & job = jobs[idx[t]];
            for (int g = 0; g < a.G; g++) {
                Slot s;
                s.job = int(t); s.g = g; s.seq = first[t] + g;
                s.pos = llama_pos(job.prompt.size());
                s.rng = make_rng(a.seed, job.id, g);
                s.logit_idx = last_idx[t];
                if (!job.forced.empty()) s.forced = &job.forced.at(g);
                if (g > 0) E.seq_cp(first[t], s.seq);
                slots.push_back(std::move(s));
            }
        }
        std::vector<Slot *> all;
        for (auto & s : slots) all.push_back(&s);
        long task_cells = 0;
        for (size_t t = 0; t < idx.size(); t++) task_cells += long(jobs[idx[t]].prompt.size()) - Pg;
        sample_slots(E, all, greedy);
        decode_loop(E, slots, greedy, P0 + (Pg - P0) + task_cells);

        // write and free the task sequences
        for (size_t t = 0; t < idx.size(); t++) {
            std::vector<Slot *> mine;
            for (auto & s : slots) if (s.job == (int) t) mine.push_back(&s);
            write_sample_row(out, jobs[idx[t]], mine);
            for (auto * s : mine) {
                E.st.generated_tokens += long(s->toks.size());
                E.st.completions++;
                llama_memory_seq_rm(E.mem, s->seq, -1, -1);
            }
            E.st.tasks++;
            E.st.prompt_tokens_logical += long(jobs[idx[t]].prompt.size());
        }
        (void) shared_cells;
        fprintf(stderr, "\r[shared] tasks %ld/%zu  completions %ld", E.st.tasks, jobs.size(), E.st.completions);
    }
    fprintf(stderr, "\n");
    extra["group_prefills"] = n_group_prefills;
    extra["group_prefill_tokens"] = group_prefill_tokens;
}

// ----------------------------------------------------------------------------------------------
// mode: naive (G independent runs per task, nothing shared, one sequence at a time)
// ----------------------------------------------------------------------------------------------
static void run_naive(Engine & E, std::vector<Job> & jobs, std::ofstream & out) {
    const Args & a = E.a;
    for (auto & job : jobs) {
        std::vector<Slot> done;
        for (int g = 0; g < a.G; g++) {
            llama_memory_clear(E.mem, true);
            E.prefill(job.prompt, 0, int(job.prompt.size()), 0, true);
            std::vector<Slot> one(1);
            Slot & s = one[0];
            s.job = 0; s.g = g; s.seq = 0; s.pos = llama_pos(job.prompt.size());
            s.rng = make_rng(a.seed, job.id, g);
            s.logit_idx = -1;   // last output of the prefill batch
            std::vector<Slot *> act{&s};
            sample_slots(E, act, false);
            decode_loop(E, one, false, long(job.prompt.size()));
            E.st.generated_tokens += long(s.toks.size());
            E.st.completions++;
            done.push_back(std::move(s));
        }
        std::vector<Slot *> ptrs;
        for (auto & s : done) ptrs.push_back(&s);
        write_sample_row(out, job, ptrs);
        E.st.tasks++;
        E.st.prompt_tokens_logical += long(job.prompt.size());
        fprintf(stderr, "\r[naive] tasks %ld/%zu", E.st.tasks, jobs.size());
    }
    fprintf(stderr, "\n");
}

// ----------------------------------------------------------------------------------------------
// mode: rescore (C1): teacher-forced log mu of stored completions, prompt + completion in one pass
// ----------------------------------------------------------------------------------------------
// rescore-step: the same, but the completion is fed one token per llama_decode (the sampler's path)
static void run_rescore_step(Engine & E, std::vector<Job> & jobs, std::ofstream & out) {
    for (auto & job : jobs) {
        llama_memory_clear(E.mem, true);
        E.prefill(job.prompt, 0, int(job.prompt.size()), 0, true);
        std::vector<double> lps;
        llama_batch b = llama_batch_init(1, 0, 1);
        const int P = int(job.prompt.size());
        for (size_t t = 0; t < job.completion.size(); t++) {
            const float * l = llama_get_logits_ith(E.ctx, -1);
            lps.push_back(Dist::logprob(l, E.n_vocab, E.a.temp, job.completion[t]));
            if (t + 1 == job.completion.size()) break;
            batch_clear(b);
            batch_add(b, job.completion[t], P + int(t), 0, true);
            E.decode(b, false);
        }
        llama_batch_free(b);
        json r;
        r["id"] = job.id;
        r["logprobs"] = lps;
        out << r.dump() << "\n";
        E.st.tasks++;
    }
}

// tokenize (day-1 check): llama.cpp's own tokenisation of a text (special tokens parsed, no BOS added)
static void run_tokenize(Engine & E, std::vector<Job> & jobs, std::ofstream & out) {
    for (auto & job : jobs) {
        std::vector<llama_token> ids(job.text.size() + 16);
        int n = llama_tokenize(E.vocab, job.text.c_str(), int(job.text.size()), ids.data(), int(ids.size()), false, true);
        if (n < 0) { ids.resize(-n); n = llama_tokenize(E.vocab, job.text.c_str(), int(job.text.size()), ids.data(), int(ids.size()), false, true); }
        ids.resize(std::max(n, 0));
        json r;
        r["id"] = job.id;
        r["ids"] = ids;
        out << r.dump() << "\n";
        E.st.tasks++;
    }
    const char * tmpl = llama_model_chat_template(E.model, nullptr);
    json r;
    r["id"] = "__chat_template__";
    r["chat_template"] = tmpl ? std::string(tmpl) : std::string();
    out << r.dump() << "\n";
}

static void run_rescore(Engine & E, std::vector<Job> & jobs, std::ofstream & out) {
    if (E.a.mode == "rescore-step") { run_rescore_step(E, jobs, out); return; }
    for (auto & job : jobs) {
        llama_memory_clear(E.mem, true);
        std::vector<llama_token> all = job.prompt;
        all.insert(all.end(), job.completion.begin(), job.completion.end());
        const int P = int(job.prompt.size()), N = int(all.size());
        // logits needed at positions P-1 .. N-2 (they predict completion tokens P .. N-1)
        std::vector<double> lps;
        llama_batch b = llama_batch_init(E.a.n_batch, 0, 1);
        for (int s = 0; s < N - 1; s += E.a.n_batch) {
            int e = std::min(N - 1, s + E.a.n_batch);
            batch_clear(b);
            for (int p = s; p < e; p++) batch_add(b, all[p], p, 0, p >= P - 1);
            E.decode(b, true);
            int k = 0;
            for (int p = s; p < e; p++) {
                if (p < P - 1) continue;
                const float * l = llama_get_logits_ith(E.ctx, (p - s));
                (void) k;
                lps.push_back(Dist::logprob(l, E.n_vocab, E.a.temp, all[p + 1]));
            }
        }
        llama_batch_free(b);
        json r;
        r["id"] = job.id;
        r["logprobs"] = lps;
        out << r.dump() << "\n";
        E.st.tasks++;
    }
}

int main(int argc, char ** argv) {
    try {
        Args a = parse_args(argc, argv);
        auto jobs = read_jobs(a.jobs, a.limit);
        if (jobs.empty()) throw std::runtime_error("no jobs in " + a.jobs);

        size_t max_prompt = 0, max_total = 0;
        for (auto & j : jobs) {
            max_prompt = std::max(max_prompt, j.prompt.size());
            max_total  = std::max(max_total, j.prompt.size() + j.completion.size());
        }
        int n_seq = 1, n_ctx = a.n_ctx;
        if (a.mode == "shared" || a.mode == "greedy" || a.mode == "replay") {
            n_seq = 2 + a.tasks_per_batch * a.G;
            if (n_ctx == 0) n_ctx = int(max_prompt * 2 + size_t(a.tasks_per_batch) * (max_prompt + size_t(a.G) * a.max_new) + 256);
        } else if (a.mode == "naive") {
            if (n_ctx == 0) n_ctx = int(max_prompt + a.max_new + 64);
        } else if (a.mode == "rescore" || a.mode == "rescore-step") {
            if (n_ctx == 0) n_ctx = int(max_total + 64);
        } else if (a.mode == "tokenize") {
            if (n_ctx == 0) n_ctx = 512;
        } else {
            throw std::runtime_error("unknown --mode " + a.mode);
        }

        Engine E;
        E.a = a;
        E.init(n_ctx, n_seq);

        std::ofstream out(a.out);
        if (!out) throw std::runtime_error("cannot write " + a.out);
        json extra = json::object();
        auto t0 = clk::now();
        if (a.mode == "shared" || a.mode == "greedy" || a.mode == "replay") run_shared(E, jobs, out, extra);
        else if (a.mode == "naive")                   run_naive(E, jobs, out);
        else if (a.mode == "tokenize")                run_tokenize(E, jobs, out);
        else                                          run_rescore(E, jobs, out);
        E.st.wall_ms = ms_since(t0);

        if (!a.stats.empty()) {
            const int n_layer = llama_model_n_layer(E.model), n_head = llama_model_n_head(E.model);
            const int n_head_kv = llama_model_n_head_kv(E.model), n_embd = llama_model_n_embd(E.model);
            const long kv_bytes_per_cell = 2L * n_layer * n_head_kv * (n_embd / n_head) * 2;   // K+V, f16
            char desc[256];
            llama_model_desc(E.model, desc, sizeof(desc));
            json s;
            s["sampler"] = {
                {"model_file", a.model}, {"model_desc", desc}, {"lora", a.lora}, {"lora_scale", a.lora_scale},
                {"mode", a.mode}, {"temperature", a.temp}, {"top_k", 0}, {"top_p", 1.0}, {"min_p", 0.0},
                {"repeat_penalty", 1.0}, {"G", a.G}, {"max_new_tokens", a.max_new}, {"seed", a.seed},
                {"chain", a.mode == "greedy" ? "argmax" : "softmax(logits/T) -> inverse-CDF sample (hand-written, no llama_sampler)"},
                {"threads", a.threads}, {"tasks_per_batch", a.tasks_per_batch}, {"n_ctx", n_ctx},
                {"n_batch", a.n_batch}, {"n_ubatch", a.n_ubatch}, {"kv_unified", true}, {"flash_attn", a.flash_attn},
                {"type_kv", "f16"}, {"repack", a.repack}};
            s["tasks"] = E.st.tasks;
            s["completions"] = E.st.completions;
            s["wall_s"] = E.st.wall_ms / 1000.0;
            s["prefill_tokens"] = E.st.prefill_tokens;
            s["prefill_s"] = E.st.prefill_ms / 1000.0;
            s["prefill_tok_per_s"] = E.st.prefill_ms > 0 ? E.st.prefill_tokens / (E.st.prefill_ms / 1000.0) : 0.0;
            s["prefill_tokens_per_task"] = E.st.tasks ? double(E.st.prefill_tokens) / E.st.tasks : 0.0;
            s["prompt_tokens_per_task"] = E.st.tasks ? double(E.st.prompt_tokens_logical) / E.st.tasks : 0.0;
            s["decode_tokens"] = E.st.decode_tokens;
            s["decode_s"] = E.st.decode_ms / 1000.0;
            s["decode_tok_per_s"] = E.st.decode_ms > 0 ? E.st.decode_tokens / (E.st.decode_ms / 1000.0) : 0.0;
            s["generated_tokens"] = E.st.generated_tokens;
            s["sample_s"] = E.st.sample_ms / 1000.0;
            s["seq_cp_calls"] = E.st.seq_cp_calls;
            s["seq_cp_ms"] = E.st.seq_cp_ms;
            s["rollouts_per_hour"] = E.st.wall_ms > 0 ? E.st.completions / (E.st.wall_ms / 3.6e6) : 0.0;
            s["kv_cells_peak"] = E.st.kv_cells_peak;
            s["kv_bytes_per_cell"] = kv_bytes_per_cell;
            s["kv_mib_peak"] = double(E.st.kv_cells_peak * kv_bytes_per_cell) / (1024.0 * 1024.0);
            s["extra"] = extra;
            std::ofstream sf(a.stats);
            sf << s.dump(2) << "\n";
        }
        fprintf(stderr, "[rl-sampler] %s: tasks=%ld completions=%ld wall=%.1fs prefill=%ld tok decode=%ld tok (%.1f tok/s)\n",
                a.mode.c_str(), E.st.tasks, E.st.completions, E.st.wall_ms / 1000.0, E.st.prefill_tokens,
                E.st.decode_tokens, E.st.decode_ms > 0 ? E.st.decode_tokens / (E.st.decode_ms / 1000.0) : 0.0);

        if (E.adapter) llama_adapter_lora_free(E.adapter);
        llama_free(E.ctx);
        llama_model_free(E.model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
