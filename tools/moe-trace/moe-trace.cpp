// moe-trace: runs chat prompts through llama.cpp and records, for every token
// and layer, which experts the router picked and their mixing weights.
//
// It reads the router's own tensors (ffn_moe_topk-<layer>, ffn_moe_weights_softmax-<layer>)
// through the scheduler's eval callback, so the engine is not modified and the
// router's choices are exactly what the model used. Traces are kept in memory
// and written once per prompt (no per-token disk I/O).
//
// Usage: moe-trace --prompts p.jsonl --out DIR [--no-trace] [--save-text] [--resume] <llama.cpp args>
//   --resume skips prompts that already have DIR/<id>.json.
//   p.jsonl lines: {"id": "...", "family": "...", "lang": "...", "text": "..."}
//   per prompt: DIR/<id>.ids.npy  uint8 [tokens, layers, k]  expert ids
//               DIR/<id>.w.npy    float32 [tokens, layers, k] mixing weights
//               DIR/<id>.json     token counts, timings, prompt/output hashes
//   rows 0..n_prompt-1 are prefill, the rest are generated tokens.
//   id 254 = llama.cpp skipped that layer's experts for that token (the last
//   layer during prefill runs only for the prompt's final token); 255 = missing.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static const uint8_t MISSING = 0xFF; // no record: a tracing bug
static const uint8_t SKIPPED = 0xFE; // llama.cpp did not run this layer's experts for this token

struct trace_state {
    bool enabled = false;
    int  n_layer = 0;
    int  k       = 0;            // experts used per token, learned from the first tensor
    int  base    = 0;            // row of the first token in the current llama_decode
    std::vector<int> filled_ids; // per layer: rows written since `base`
    std::vector<int> filled_w;
    std::vector<uint8_t> ids;    // [row][layer][k]
    std::vector<float>   w;
    int  rows    = 0;
    bool bad     = false;
    std::string err;
    std::vector<uint8_t> scratch;

    void reset() {
        ids.clear(); w.clear(); rows = 0; base = 0; bad = false; err.clear();
        filled_ids.clear();
        start_decode(0);
    }
    // Rows a layer never reported in the last llama_decode were skipped by llama.cpp
    // (last layer, prefill tokens that produce no output).
    void close_decode() {
        if (filled_ids.empty() || k == 0) return;
        const int end = base + filled_ids[0];
        for (int il = 1; il < n_layer; il++)
            for (int r = base + filled_ids[il]; r < end; r++)
                for (int j = 0; j < k; j++) ids[((size_t) r * n_layer + il) * k + j] = SKIPPED;
    }
    void start_decode(int row0) {
        close_decode();
        base = row0;
        filled_ids.assign(n_layer, 0);
        filled_w.assign(n_layer, 0);
    }
    void grow(int need_rows) {
        if (need_rows <= rows) return;
        rows = need_rows;
        ids.resize((size_t) rows * n_layer * k, MISSING);
        w.resize((size_t) rows * n_layer * k, 0.0f);
    }
};

static int layer_of(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) return -1;
    return atoi(name + n);
}

// Copies a [k per token, n tokens] tensor (possibly a strided view, possibly on the GPU) out.
// Calls fn(token, j, pointer to element).
static bool read_tk(ggml_tensor * t, trace_state & st, int & k, int & n,
                    const std::function<void(int, int, const uint8_t *)> & fn) {
    size_t es, ts;
    if (t->ne[0] == 1) { k = (int) t->ne[1]; n = (int) t->ne[2]; es = t->nb[1]; ts = t->nb[2]; }
    else               { k = (int) t->ne[0]; n = (int) t->ne[1]; es = t->nb[0]; ts = t->nb[1]; }
    const size_t bytes = ggml_nbytes(t);
    st.scratch.resize(bytes);
    ggml_backend_tensor_get(t, st.scratch.data(), 0, bytes);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < k; j++)
            fn(i, j, st.scratch.data() + i * ts + j * es);
    return true;
}

static bool trace_cb(ggml_tensor * t, bool ask, void * ud) {
    auto & st = *(trace_state *) ud;
    const int l_ids = layer_of(t->name, "ffn_moe_topk-");
    const int l_w   = layer_of(t->name, "ffn_moe_weights_softmax-");
    if (ask) return l_ids >= 0 || l_w >= 0;
    if (l_ids < 0 && l_w < 0) return true;
    const int il = l_ids >= 0 ? l_ids : l_w;
    if (il >= st.n_layer) { st.bad = true; st.err = "layer out of range"; return true; }

    int k = 0, n = 0;
    if (l_ids >= 0) {
        if (t->type != GGML_TYPE_I32) { st.bad = true; st.err = "topk not i32"; return true; }
        // learn k before growing
        k = (int) (t->ne[0] == 1 ? t->ne[1] : t->ne[0]);
        if (st.k == 0) st.k = k;
        if (k != st.k) { st.bad = true; st.err = "k changed"; return true; }
        n = (int) (t->ne[0] == 1 ? t->ne[2] : t->ne[1]);
        int row0 = st.base + st.filled_ids[il];
        if (il > 0 && n < st.filled_ids[0] - st.filled_ids[il]) {
            // llama.cpp runs the last layer's FFN only for tokens that produce output
            // (the prompt's last token): the rest never touch these experts.
            const int end = st.base + st.filled_ids[0];
            for (int r = row0; r < end - n; r++)
                for (int j = 0; j < st.k; j++) st.ids[((size_t) r * st.n_layer + il) * st.k + j] = SKIPPED;
            st.filled_w[il] += (end - n) - row0;
            row0 = end - n;
            st.filled_ids[il] = st.filled_ids[0] - n;
        }
        st.grow(row0 + n);
        read_tk(t, st, k, n, [&](int i, int j, const uint8_t * p) {
            int32_t v; memcpy(&v, p, 4);
            if (v < 0 || v >= SKIPPED) { st.bad = true; st.err = "expert id out of range"; }
            st.ids[((size_t)(row0 + i) * st.n_layer + il) * st.k + j] = (uint8_t) v;
        });
        st.filled_ids[il] += n;
    } else {
        if (t->type != GGML_TYPE_F32) { st.bad = true; st.err = "weights not f32"; return true; }
        if (st.k == 0) return true; // ids not seen yet; cannot place
        n = (int) (t->ne[0] == 1 ? t->ne[2] : t->ne[1]);
        const int row0 = st.base + st.filled_w[il];
        st.grow(row0 + n);
        read_tk(t, st, k, n, [&](int i, int j, const uint8_t * p) {
            float v; memcpy(&v, p, 4);
            st.w[((size_t)(row0 + i) * st.n_layer + il) * st.k + j] = v;
        });
        st.filled_w[il] += n;
    }
    return true;
}

static void write_npy(const std::string & path, const void * data, size_t bytes,
                      const char * descr, const std::vector<size_t> & shape) {
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) h += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
    h += "), }";
    const size_t pre = 10;
    while ((pre + h.size() + 1) % 64) h += ' ';
    h += '\n';
    std::ofstream f(path, std::ios::binary);
    const char magic[] = "\x93NUMPY\x01\x00";
    f.write(magic, 8);
    const uint16_t hl = (uint16_t) h.size();
    f.write((const char *) &hl, 2);
    f.write(h.data(), h.size());
    f.write((const char *) data, bytes);
}

static std::string fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    char b[17]; snprintf(b, sizeof b, "%016llx", (unsigned long long) h);
    return b;
}

int main(int argc, char ** argv) {
    std::string prompts_path, out_dir;
    bool trace = true, save_text = false, resume = false;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if      (a == "--prompts"   && i + 1 < argc) prompts_path = argv[++i];
        else if (a == "--out"       && i + 1 < argc) out_dir      = argv[++i];
        else if (a == "--no-trace")  trace     = false;
        else if (a == "--save-text") save_text = true;
        else if (a == "--resume")    resume    = true;
        else rest.push_back(argv[i]);
    }
    if (prompts_path.empty() || out_dir.empty()) {
        fprintf(stderr, "usage: %s --prompts p.jsonl --out DIR [--no-trace] [--save-text] <llama.cpp args>\n", argv[0]);
        return 1;
    }

    common_params params;
    common_init();
    // MOE_TRACE_GGML_LOG=1: every ggml log line, debug included, straight to stderr
    // (for GGML_SCHED_DEBUG's split listing, which llama.cpp's logger filters out)
    const bool raw_log = getenv("MOE_TRACE_GGML_LOG") != nullptr;
    auto raw_cb = [](enum ggml_log_level, const char * text, void *) { fputs(text, stderr); };
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.warmup = false;

    trace_state st;
    st.enabled = trace;
    if (trace) { params.cb_eval = trace_cb; params.cb_eval_user_data = &st; }

    llama_backend_init();
    if (raw_log) { llama_log_set(raw_cb, nullptr); ggml_log_set(raw_cb, nullptr); }
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) { fprintf(stderr, "failed to load\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    st.n_layer = llama_model_n_layer(model);

    auto tmpls = common_chat_templates_init(model, "");

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    std::filesystem::create_directories(out_dir);
    std::ifstream pf(prompts_path);
    std::string line;
    int n_done = 0;
    json summary = json::array();
    while (std::getline(pf, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        json p = json::parse(line);
        const std::string id = p["id"];
        if (resume && std::filesystem::exists(out_dir + "/" + id + ".json")) continue;

        common_chat_templates_inputs in;
        common_chat_msg msg; msg.role = "user"; msg.content = p["text"];
        in.messages = { msg };
        in.add_generation_prompt = true;
        in.use_jinja = true;
        const std::string prompt = common_chat_templates_apply(tmpls.get(), in).prompt.str();
        std::vector<llama_token> toks = common_tokenize(ctx, prompt, false, true);
        const int n_prompt = (int) toks.size();
        if (n_prompt + params.n_predict > (int) llama_n_ctx(ctx)) {
            fprintf(stderr, "%s: prompt %d + n_predict %d exceeds context, skipped\n", id.c_str(), n_prompt, params.n_predict);
            continue;
        }

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(smpl);
        st.reset();

        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        const int n_batch = (int) llama_n_batch(ctx);
        for (int i = 0; i < n_prompt; i += n_batch) {
            const int n = std::min(n_batch, n_prompt - i);
            st.start_decode(i);
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n))) { fprintf(stderr, "%s: prefill failed\n", id.c_str()); return 1; }
        }
        auto t1 = clk::now();

        std::string out;
        int n_gen = 0; bool eog = false;
        for (; n_gen < params.n_predict; n_gen++) {
            llama_token tok = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, tok)) { eog = true; break; }
            out += common_token_to_piece(ctx, tok);
            st.start_decode(n_prompt + n_gen);
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) { fprintf(stderr, "%s: decode failed\n", id.c_str()); return 1; }
        }
        auto t2 = clk::now();
        st.close_decode();

        const double ms_pre = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_gen = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const int rows = n_prompt + n_gen;

        json r = {
            {"id", id}, {"family", p.value("family", "")}, {"lang", p.value("lang", "")},
            {"n_prompt", n_prompt}, {"n_gen", n_gen}, {"eog", eog},
            {"ms_prefill", ms_pre}, {"ms_gen", ms_gen},
            {"prefill_tps", n_prompt / (ms_pre / 1000.0)},
            {"gen_tps", n_gen > 0 ? n_gen / (ms_gen / 1000.0) : 0.0},
            {"prompt_hash", fnv1a(prompt)}, {"output_hash", fnv1a(out)},
            {"traced", trace},
        };
        if (trace) {
            int missing = 0, skipped = 0;
            for (size_t i = 0; i < st.ids.size(); i++) { missing += st.ids[i] == MISSING; skipped += st.ids[i] == SKIPPED; }
            r["n_layer"] = st.n_layer; r["k"] = st.k; r["trace_rows"] = st.rows;
            r["missing_ids"] = missing; r["skipped_ids"] = skipped;
            r["trace_ok"] = !st.bad && st.rows == rows && missing == 0;
            if (st.bad) r["trace_error"] = st.err;
            if (st.rows > 0) {
                const std::vector<size_t> shape = { (size_t) st.rows, (size_t) st.n_layer, (size_t) st.k };
                write_npy(out_dir + "/" + id + ".ids.npy", st.ids.data(), st.ids.size(), "|u1", shape);
                write_npy(out_dir + "/" + id + ".w.npy", st.w.data(), st.w.size() * 4, "<f4", shape);
            }
        }
        if (save_text) r["output"] = out;
        std::ofstream(out_dir + "/" + id + ".json") << r.dump(2) << "\n";
        r.erase("output");
        summary.push_back(r);
        fprintf(stderr, "[%d] %s: prompt %d, gen %d%s, %.1f t/s gen, %.0f t/s prefill%s\n",
                ++n_done, id.c_str(), n_prompt, n_gen, eog ? "" : " (cap)",
                (double) r["gen_tps"], (double) r["prefill_tps"],
                trace ? (r["trace_ok"] ? ", trace ok" : ", TRACE BAD") : "");
    }
    std::ofstream(out_dir + "/summary.json") << summary.dump(2) << "\n";
    llama_sampler_free(smpl);
    llama_backend_free();
    return 0;
}
