// Does rolling a draft back leave the model as if the wrong tokens had never been there? Walks the same text with
// drafts of 8 tokens, of which 0 to 8 are right, and rolls the wrong ones back. Batches of different sizes round
// differently, so the question is whether the rolled back walk is further from decoding one token at a time than the
// same drafts are in a context without rollback that only ever sees the right tokens, which is what the server's
// checkpoints amount to. Needs the build with the rollback patch and the GPU; built and run by rollback-check.sh.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

enum { PLAIN, ROLL, RIGHT_ONLY, LEAVE };   // LEAVE: the wrong tokens stay in, to show what a broken rollback would look like
static const int n_prompt = 700, n_walk = 240, n_draft = 8;
static llama_context * ctx; static int n_vocab; static std::vector<llama_token> text; static int from;
typedef std::vector<float> rows;

static void add(llama_batch & b, llama_token t, int pos, bool logits) {
    const int i = b.n_tokens++; b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = logits;
}
static void decode(llama_batch & b) { if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); exit(1); } }

// one row of logits for each token of the walk
static rows walk(int mode, int seed) {
    std::mt19937 rng(seed); auto mem = llama_get_memory(ctx); llama_memory_clear(mem, true);
    rows out((size_t) n_walk * n_vocab); const llama_token * tx = text.data() + from;
    llama_batch b = llama_batch_init(1024, 0, 1);
    for (int i = 0; i < n_prompt; i++) add(b, tx[i], i, i == n_prompt - 1);
    decode(b);
    int shift = 0;                                 // LEAVE: positions taken by wrong tokens
    for (int at = 0, round = 0; at < n_walk; round++) {
        const bool draft = mode != PLAIN && round % 3 == 0 && at + n_draft + 1 <= n_walk;
        const int  right = draft ? (round / 3) % (n_draft + 1) : 0;
        const int  n     = draft && mode != RIGHT_ONLY ? 1 + n_draft : 1 + right;
        b.n_tokens = 0;
        for (int i = 0; i < n; i++) {
            llama_token t = tx[n_prompt + at + i];
            if (i > right) { llama_token w; do w = rng() % 100000; while (w == t); t = w; }
            add(b, t, n_prompt + shift + at + i, true);
        }
        decode(b);
        for (int i = 0; i <= right; i++) memcpy(&out[(size_t) (at + i) * n_vocab], llama_get_logits_ith(ctx, i), n_vocab * sizeof(float));
        at += 1 + right;
        if (mode == LEAVE) shift += n - 1 - right;
        else if (n > 1 + right && !llama_memory_seq_rm(mem, 0, n_prompt + at, -1)) { printf("rollback refused at %d\n", at); exit(1); }
    }
    llama_batch_free(b); return out;
}

struct tally { const char * name; int same = 0, top = 0, n = 0, first = -1; std::vector<double> kl; };
static void compare(tally & t, const rows & a, const rows & b) {
    for (int r = 0; r < n_walk; r++, t.n++) {
        const float * x = &a[(size_t) r * n_vocab], * y = &b[(size_t) r * n_vocab];
        const bool eq = !memcmp(x, y, n_vocab * sizeof(float)); t.same += eq; if (!eq && t.first < 0) t.first = r;
        const int tx = std::max_element(x, x + n_vocab) - x, ty = std::max_element(y, y + n_vocab) - y;
        double sx = 0, sy = 0, k = 0;
        for (int i = 0; i < n_vocab; i++) { sx += std::exp((double) x[i] - x[tx]); sy += std::exp((double) y[i] - y[ty]); }
        for (int i = 0; i < n_vocab; i++) { double p = std::exp((double) x[i] - x[tx]) / sx;
            if (p > 0) k += p * (std::log(p) - ((double) y[i] - y[ty] - std::log(sy))); }
        t.top += tx == ty; t.kl.push_back(k);
    }
}
static void show(tally & t) {
    std::sort(t.kl.begin(), t.kl.end()); double sum = 0; for (double k : t.kl) sum += k;
    printf("%-58s %4d/%d identical, first difference at row %3d, same first choice %4d/%d, KL mean %.1e median %.1e 99%% %.1e worst %.1e\n", t.name, t.same, t.n, t.first,
           t.top, t.n, sum / t.n, t.kl[t.n / 2], t.kl[t.n * 99 / 100], t.kl.back());
}

int main(int argc, char ** argv) {
    common_params params; common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    auto mp = common_model_params_to_llama(params); auto cp = common_context_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mp); if (!model) return 1;
    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int texts = 4;
    std::vector<rows> plain(texts), right(texts);
    tally t[] = {{"no rollback: one at a time, twice"}, {"no rollback: one at a time / drafts, right tokens only"}, {"one at a time: without rollback / with it, unused"},
                 {"one at a time / drafts rolled back"}, {"rolled back: wrong tokens A / wrong tokens B"}, {"right tokens only / drafts rolled back"}, {"one at a time / wrong tokens left in"}};
    for (uint32_t rs : {0, n_draft}) {
        cp.n_rs_seq = rs; ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
        printf("rollback of up to %u tokens\n", llama_n_rs_seq(ctx)); fflush(stdout);
        if (text.empty()) text = common_tokenize(ctx, params.prompt, true);
        if ((int) text.size() < texts * 4000) { printf("text too short\n"); return 1; }
        for (int i = 0; i < texts; i++) {
            from = i * 4000;
            if (!rs) {
                plain[i] = walk(PLAIN, 0); right[i] = walk(RIGHT_ONLY, 0);
                if (!i) compare(t[0], plain[i], walk(PLAIN, 0));
                compare(t[1], plain[i], right[i]);
            } else {
                compare(t[2], plain[i], walk(PLAIN, 0));
                rows a = walk(ROLL, 1);
                compare(t[3], plain[i], a); compare(t[4], a, walk(ROLL, 2)); compare(t[5], right[i], a);
                compare(t[6], plain[i], walk(LEAVE, 1));
            }
        }
        llama_free(ctx);
    }
    for (auto & x : t) show(x);
}
