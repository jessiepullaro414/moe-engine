# Phase 19: how close is the 4-bit file outside code?

2026-12-04. Task 8 of [next-work.md](next-work.md). [Phase 13](phase13-how-close-is-q4.md) measured our
UD-IQ4_XS file against the original weights (the UD-Q8_K_XL file) on code only, and found a mean KL
divergence of 0.0039 against a rounding-noise control of 0.0025. The open question was whether other
kinds of text look the same, since unsloth's own figure on their text (0.0109) is higher than ours. We
ran the same comparison on English prose, French prose, German, Python and a chat transcript. The
service was not changed; it was stopped for the runs and started again after.

**Result:** no text type is clearly worse than code. On every text the 4-bit file adds about 0.001 of KL
divergence on top of the control (0.0009 to 0.0019, against 0.0014 on code), and its top-token agreement
is within 0.1 to 0.6 points of the control's. German is the highest in absolute terms (0.0057) and the
largest gap over its control (0.0019); chat is the least precise measurement.

## How it was run

[`tools/linuxpc/kld-variants.sh`](../tools/linuxpc/kld-variants.sh) as in phase 13: `llama-perplexity`,
8 chunks of 1,024 tokens, the second half of each chunk scored (about 4,000 scored tokens a text), all on
the CPU (`-ngl 0`, 8 threads), KL divergence of the next-token distributions against UD-Q8_K_XL. The
control is the reference itself at `-ub 256` instead of 512 (the arithmetic-order noise floor); the
IQ4_XS run uses `-ub 512` like the reference. The script now takes `TEXT=` (a file to score; default
unchanged, the code text of phase 13), `TAG=` (names the logs, so texts do not overwrite each other),
`BIN=` and `CHUNKS=`. Each text took about 14 minutes (reference 250 s, control 460 s, IQ4_XS 160-200 s)
with the service stopped.

The texts were built from files already on the laptop, nothing downloaded. They are not in this repo
(the licences are free-software ones, but the point is only that they can be rebuilt); each is longer
than the 8,192 tokens that are used, and only the first 8 chunks count.

| Text | What it is | Size on disk | Licence of the source |
|---|---|---:|---|
| English prose | the BRLTTY reference manual (English, version 6.7) from its Introduction on, table of contents skipped, the indentation of the text rendering removed | 80,050 B | GPL |
| French prose | the same manual in its French translation, same cut | 102,541 B | GPL |
| German | the start of seven German man pages (`xz`, `dpkg`, `ps`, `dpkg-source`, `man`, `apt.conf`, `sources.list`), rendered with `man` and `col`, 100 columns | 121,877 B | free-software packages of the distribution |
| Python | `argparse.py` followed by `subprocess.py` from the Python 3.14 standard library, cut at 90,000 bytes | 90,000 B | PSF |
| Chat | 51 question and answer pairs from two FAQs on the disk (the xz FAQ, 18; the dnsmasq FAQ, 33), in the model's own chat template (below) | 42,267 B | public domain (xz), GPL (dnsmasq) |

Notes on each:

- **English and French are the same manual**, so the pair says something about language and little about
  content. It is a software manual, not literary prose; no literary text was on the disk. A model of this
  kind has very likely seen the manual (its perplexity is low, 2.3 and 2.9), so what we measure is
  closeness to the original on text the original knows well, as with the code in phase 13.
- **German** is man-page text: option lists and short descriptions, with the page headers.
- **Python:** phase 13's text turned out to be C++ only. `llama-context.cpp` alone is 187 KB, far more than
  the 8,192 tokens used, so the Python file in its `cat` never reached the model. Python is therefore new
  here, not a repeat.
- **Chat:** every question is a user turn and every answer a model turn, with the system line the template
  puts first (`Thinking effort level: 0.9`), written with the markers from the model's own template
  (`<|message_user|><|content_text|>…<|end_message|>`, `<|message_model|>…<|content_model_end_sampling|>`).
  The questions and answers are **human-written FAQ text, not model output**; no generated text was used
  anywhere. They are FAQ answers, not a natural conversation, and the model turns carry no thinking
  block. `llama-perplexity` tokenizes its input as plain text, so the markers would have been read as
  ordinary characters. The chat run uses a build whose `perplexity.cpp` has `parse_special` switched on in
  the two places that tokenize the input ([`perplexity-parse-special.patch`](../tools/linuxpc/perplexity-parse-special.patch),
  built in a separate tree, CPU path only so the kernels do not matter). Our first chat run missed one
  of the two places and scored the markers as plain text; its numbers are given below as an aside, and
  the table has the corrected run.

## Results

Mean KLD against UD-Q8_K_XL, with its standard error as the tool prints it, top-token agreement, and the
99.9th percentile of KLD. "Gap" is the file's mean KLD minus the control's.

| Text | Reference perplexity | Control: reference at another batch size | **UD-IQ4_XS** | Gap over control |
|---|---:|---|---|---:|
| Code (C++, phase 13) | 1.7912 | 0.002456 ± 0.000140, 98.73 ± 0.18%, p99.9 0.105 | **0.003877 ± 0.000250**, 98.63 ± 0.18%, p99.9 0.144 | 0.0014 |
| English prose | 2.3148 | 0.001792 ± 0.000089, 98.70 ± 0.18%, p99.9 0.085 | **0.002679 ± 0.000155**, 98.36 ± 0.20%, p99.9 0.093 | 0.0009 |
| French prose | 2.8666 | 0.002433 ± 0.000136, 98.46 ± 0.19%, p99.9 0.128 | **0.003547 ± 0.000187**, 98.21 ± 0.21%, p99.9 0.119 | 0.0011 |
| German (man pages) | 3.4184 | 0.003870 ± 0.000202, 97.75 ± 0.23%, p99.9 0.113 | **0.005728 ± 0.000307**, 97.48 ± 0.25%, p99.9 0.188 | 0.0019 |
| Python | 1.8068 | 0.002734 ± 0.000126, 98.97 ± 0.16%, p99.9 0.083 | **0.003753 ± 0.000201**, 98.70 ± 0.18%, p99.9 0.187 | 0.0010 |
| Chat (FAQ in the template) | 7.2575 | 0.006429 ± 0.000834, 97.38 ± 0.25%, p99.9 0.818 | **0.007692 ± 0.000829**, 96.82 ± 0.27%, p99.9 0.895 | 0.0013 |

(All measured, one run each; the code row is phase 13's.) The perplexity of the IQ4_XS file is within
0.6% of the reference's on every text (for example German 3.423 against 3.418, Python 1.810 against
1.807); the chat run's file perplexity is 7.216 against 7.258, a little lower.

Aside, the first chat run with the markers read as plain text: perplexity 3.87, control 0.002962 ±
0.000126, IQ4_XS 0.004088 ± 0.000179, top token 97.90% and 97.70%. With the markers as real special
tokens the text is much harder for the model (7.26) and the noise floor is more than twice as high.

## What it says

- The 4-bit file adds a small amount on top of the rounding noise on every text we tried: 0.0009 to
  0.0019 of mean KLD, with standard errors of 0.0001 to 0.0003 on the single figures (0.0008 on chat).
  Code (0.0014) sits in the middle of that range. Read as a ratio to the control it is 1.2 to 1.6 times
  everywhere: 1.50 English, 1.46 French, 1.48 German, 1.37 Python, 1.20 chat, 1.58 code. So the file does
  not get relatively worse on any of these kinds of text.
- **German is the highest** in absolute terms and has the largest gap (0.0019), but its control is also
  the highest of the prose texts (0.0039), and its ratio is the same as English. It is a text where the
  model is less certain (perplexity 3.4), and both the file and the noise are larger there. We would not
  call it worse than code, and a single run of 8 chunks cannot separate 0.0019 from 0.0014.
- **Chat** is the least precise: the top-token agreement of the control is 97.4% and the 99.9th percentile
  of KLD is 0.8, a few positions dominate. 42 KB of FAQ is also only just enough for 8 chunks. The gap
  (0.0013) is the same as elsewhere but its error bar is large (0.0008 on each mean).
- Top-token agreement of the file is 0.1 to 0.6 points under the control's on every text, the same as on
  code (0.1). Phase 13's rule of thumb holds outside code: against the original weights the file differs
  by about as much as the rounding noise of the original run does.
- **unsloth's 0.0109** (on their own text) is not reached on any text here, so what their number measures
  is not these kinds of text; it may be the text, the length of context, or their setup. We did not try
  to reproduce it.

## What wasn't measured

- Texts that the model has certainly not seen: everything here is public software documentation and code
  (see the perplexities), so a measurement on fresh, private or literary text is still open.
- Languages other than English, French and German (Japanese, Russian and Chinese man pages are on the
  disk, a few hundred KB of compressed pages in each language; not run), and any text beyond about 8,000 tokens a run, or contexts
  longer than 1,024 tokens. Each figure is one run of 8 chunks; there is no repeat with other chunks.
- A natural multi-turn conversation, a conversation with thinking blocks or tool calls, and a model-written
  answer (deliberately not used: model text would be biased towards the file under test).
- The GPU path: all runs are on the CPU, as in phase 13, since the reference does not fit on the card.
- The reasons for the pattern (why German has the largest gap, whether the 20 untouched NVFP4 layers are
  quiet and layers 20-23 carry all of it): not looked at. Phase 13's candidate with layers 20-23 at 8 bits
  was not re-run here.
