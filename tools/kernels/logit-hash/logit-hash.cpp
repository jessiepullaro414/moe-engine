// Greedy generation with a hash of the full logits row of every sampled position, to compare two builds bit for bit.
//   logit-hash --prompts p.jsonl --out DIR <llama.cpp args, e.g. -m M -ngl 99 -fa on -n 512>
// For each prompt (chat template applied, as moe-trace does): DIR/<id>.json with the generated token ids, one FNV-1a
// 64-bit hash per sampled position over the raw bytes of its n_vocab float logits (the first one is the prompt's last
// position), and a hash of all of them. No sampler state but greedy, so equal logits give equal tokens.
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static uint64_t fnv1a(const void * data, size_t n, uint64_t h = 1469598103934665603ULL) {
    const unsigned char * p = (const unsigned char *) data;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static std::string hex(uint64_t h) {
    char b[17];
    snprintf(b, sizeof(b), "%016llx", (unsigned long long) h);
    return b;
}

int main(int argc, char ** argv) {
    std::string prompts_path, out_dir;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if      (a == "--prompts" && i + 1 < argc) prompts_path = argv[++i];
        else if (a == "--out"     && i + 1 < argc) out_dir      = argv[++i];
        else rest.push_back(argv[i]);
    }
    if (prompts_path.empty() || out_dir.empty()) {
        fprintf(stderr, "usage: %s --prompts p.jsonl --out DIR <llama.cpp args>\n", argv[0]);
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) { fprintf(stderr, "failed to load\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    auto tmpls = common_chat_templates_init(model, "");

    std::filesystem::create_directories(out_dir);
    std::ifstream pf(prompts_path);
    std::string line;
    json summary = json::array();
    while (std::getline(pf, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        json p = json::parse(line);
        const std::string id = p["id"];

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

        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        const int n_batch = (int) llama_n_batch(ctx);
        for (int i = 0; i < n_prompt; i += n_batch) {
            const int n = std::min(n_batch, n_prompt - i);
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n))) { fprintf(stderr, "%s: prefill failed\n", id.c_str()); return 1; }
        }
        auto t1 = clk::now();

        std::vector<llama_token> gen;
        json step_hashes = json::array();
        uint64_t all = 1469598103934665603ULL;
        bool eog = false;
        for (int n_gen = 0; n_gen < params.n_predict; n_gen++) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            const uint64_t h = fnv1a(logits, sizeof(float)*n_vocab);
            all = fnv1a(&h, sizeof(h), all);
            step_hashes.push_back(hex(h));
            // greedy: the first largest logit
            llama_token tok = 0;
            for (int v = 1; v < n_vocab; v++) {
                if (logits[v] > logits[tok]) tok = v;
            }
            gen.push_back(tok);
            if (llama_vocab_is_eog(vocab, tok)) { eog = true; break; }
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) { fprintf(stderr, "%s: decode failed\n", id.c_str()); return 1; }
        }
        auto t2 = clk::now();

        const double ms_gen = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double ms_pre = std::chrono::duration<double, std::milli>(t1 - t0).count();
        uint64_t th = fnv1a(gen.data(), gen.size()*sizeof(llama_token));
        json r = {
            {"id", id}, {"n_prompt", n_prompt}, {"n_gen", (int) gen.size()}, {"eog", eog},
            {"ms_prefill", ms_pre}, {"ms_gen", ms_gen},
            {"gen_tps", gen.size() > 1 ? (gen.size() - 1) / (ms_gen / 1000.0) : 0.0},
            {"tokens_hash", hex(th)}, {"logits_hash", hex(all)},
            {"tokens", gen}, {"step_logit_hashes", step_hashes},
        };
        std::ofstream(out_dir + "/" + id + ".json") << r.dump(1) << "\n";
        fprintf(stderr, "%s: prompt %d, gen %d%s, %.2f t/s, tokens %s, logits %s\n", id.c_str(), n_prompt, (int) gen.size(),
                eog ? " (eog)" : "", (double) r["gen_tps"], hex(th).c_str(), hex(all).c_str());
        r.erase("tokens"); r.erase("step_logit_hashes");
        summary.push_back(r);
    }
    std::ofstream(out_dir + "/summary.json") << summary.dump(2) << "\n";
    llama_backend_free();
    return 0;
}
