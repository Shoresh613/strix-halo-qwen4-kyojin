# Qwen4-35B-A3B on Strix Halo: from 23 to 67 tok/s, and up to 107 on code

I installed Qwen4-35B-A3B in [Kyojin](https://github.com/Yamz-Labs/kyojin) on my AMD Ryzen AI Max+ 395, expecting the small model to fly. It crawled along at **22.8 tok/s**, while the much bigger Qwen3.8 Flash-Next did **40.5** on the same machine.

The model wasn't the problem. Kyojin's fast GPU code is hand-written for Flash-Next's exact dimensions, and Qwen4 has different ones, so almost everything quietly took the slow path. This page is about finding those paths, one by one.

![Generation speed after each step](assets/timeline.svg)

**Full disclosure:** Couldn't have done this without OpenAI Codex and Claude.

## TL;DR

1. **Same three prompts: 22.8 → 67.1 tok/s.** That is 2.9 times faster. One of the steps is the board's performance mode, the rest is software.
2. **Coding is faster still.** New code, code edits and tool-call JSON run at **98–107 tok/s** in performance mode. I didn't run those tasks at the start, so don't read it as "23 to 107".
3. **One thing dominated.** Getting the 8-bit attention layers off the slow path took the benchmark from 26.7 to 46.6 tok/s.
4. **Reading got faster too:** a 31K-token prompt went from about 1,400 to 1,940 tok/s in quiet mode.
5. **Newest addition:** a smaller draft head for MTP made generation 9 % faster in quiet mode, and took the benchmark from 58.7 to 67.1 tok/s in performance mode.
6. **Check your power mode.** It gave 13–25 % on generation for no code at all. It also took the GPU to 101 °C.

## The rig

| | |
|---|---|
| Machine | AMD Ryzen AI Max+ 395, Radeon 8060S iGPU (gfx1151), 128 GB unified memory |
| OS | Ubuntu 26.04, kernel 7.0, ROCm 7.16 |
| Engine | Kyojin 1.9.3 (EXL3) |
| Model | [turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4.17bpw_h5_ng8), 4.17 bpw, revision `daa9b5f`, 41 GB |
| Settings | MTP on, 8-bit KV cache, n-gram table streamed from disk |

## How it went

Each row includes the ones above it. Speeds are tok/s for three prompts of 512 tokens, thinking off, temperature 0.

| Step | Swedish prose | Python LRU cache | Garden plan | Weighted |
|---|---:|---:|---:|---:|
| It loads | 20.4 | 29.9 | 20.4 | **22.8** |
| Fused MoE kernel | 23.1 | 36.2 | 23.8 | **26.6** |
| Dense K8 attention | 44.7 | 55.0 | 42.0 | **46.6** |
| Merged projections, PLE kernel, better row split | 46.9 | 65.2 | 43.6 | **50.3** |
| Board in performance mode | 54.7 | 76.6 | 50.7 | **58.7** |
| Two-stage draft head | 62.1 | 86.8 | 58.6 | **67.1** |

The last row is four runs, the others are single runs. I also didn't read the board's power mode during the first four steps, but the GPU drew the same ~56 W as it does in `quiet`.

### 1. Make it load

Qwen4 has the same module tree as Flash-Next with other sizes. Two things were missing in the engine: the architecture name, and support for n-gram rows of 128 values instead of 160. The pack's token embedding is also stored in a compressed format that Kyojin couldn't read, so it was decoded once to an ordinary file.

### 2. The obvious suspect: the experts

All 40 MoE layers ran on the generic path, because this pack mixes 4-bit routed experts with 8-bit shared ones and nobody had built that combination. Adding it gave 22.8 → 26.6. Nice, but clearly not the main problem.

### 3. The actual culprit: attention

Qwen4's attention projections are 8-bit in this pack. Kyojin has a direct path for that, but it is off by default and only accepted Flash-Next's shapes. Everything else first reconstructs the weights, then multiplies. Adding five shapes to a list and setting `EXL3_DENSE_K8=1` gave 26.7 → 46.6 tok/s.

### 4. The smaller stuff

- The n-gram (PLE) kernel was compiled for hidden size 2560 only. Now it is built for 2048 as well.
- Attention projections that share an input run in one launch.
- For steps of 5–8 rows, `EXL3_GEMV_R_WIDE8=0` was about 5 % faster than the server's default.

After this, a model step was about 30 ms of GPU time, spread evenly over the layers. No big villain left.

### 5. The power switch

Changing the operating system's power profile did nothing measurable. Changing the **board's** mode did:

| Task, tok/s | Before | Board in performance mode |
|---|---:|---:|
| Edit existing code | 81 | **92** |
| Tool-call JSON | 77 | **91** |
| New TypeScript module | 79 | **95** |
| Code with 25K context | 55 | **69** |

Means of four runs. The best single run was 96.2 tok/s. GPU power went from about 56 W to 100 W when writing, and 140 W when reading. Three long prompts in a row gave 97, 99 and 101 °C. I haven't tested sustained load. Unless I say otherwise, the measurements below are from `quiet`.

### 6. Long context

I was sure generation slowed down with long context. It doesn't, at least not up to 65K: the same question ran at the same speed with 1K, 25K and 65K tokens in front of it. My earlier comparison had used different tasks for short and long context, and the task was the difference.

What does grow is reading time. Two more hand-written kernels, for attention and for the mixer between layers, were locked to Flash-Next's dimensions. With them built for Qwen4, 65K tokens took 33 seconds instead of 45.

### 7. A cheaper way to guess

MTP has to pick a token for every guess, and Qwen4 read its whole 248,320-row output head to do it. Flash-Next comes with a smaller two-stage head that first makes a shortlist and then computes exact scores for the best few. Kyojin already had both the code and a tool for building one, so Qwen4 only needed its own file.

I collected about 8,900 real draft inputs from Qwen4 and built it. One guess now takes **0.48 ms instead of 1.59 ms**. I had guessed "a few percent" overall. It was 9:

| Task, one agent in quiet mode | Full head | Two-stage head | Gain |
|---|---:|---:|---:|
| Edit existing code | 87 | **92** | 6 % |
| Tool-call JSON | 80 | **87** | 8 % |
| New TypeScript module | 71 | **76** | 7 % |
| Python LRU cache | 65 | **73** | 12 % |
| Garden plan | 56 | **61** | 8 % |
| Swedish prose | 45 | **52** | 15 % |
| Short Swedish answer | 51 | **54** | 6 % |
| **All together** | **61.8** | **67.6** | **9 %** |

Three rounds each, 256 tokens per task, all other changes in place. The Swedish prose gain is probably a bit flattering, because the very first run with the full head was unusually slow.

The small head picked the same token as the full one in 99.65 % of 2,835 held-out cases, and the main model still checks every guess. Four of the seven answers were identical. The other three were worded differently, probably from small rounding differences.

With four agents at once it made no difference: still about 96 tok/s in total.

Then I switched the board back to performance mode and reran the tasks from step 5, four times:

| Task, tok/s, performance mode | Full head | Two-stage head |
|---|---:|---:|
| Edit existing code | 92 | **100** |
| Tool-call JSON | 91 | **99** |
| New TypeScript module | 95 | **106** |
| Code with 25K context | 69 | **73** |

The best single run was 107.2 tok/s. The two columns were measured a few hours apart, so trust the quiet-mode comparison more for the exact gain. The GPU drew 90 W on average and stayed at 74 °C or below, but these runs hardly read any new text, and long reading is what made it hot earlier.

## Which change did what

To check the story, I turned off one change at a time in the same build. This was before the two-stage draft head. Quiet mode, mean of two rounds, with Kyojin's own `tools/bench.py` prompts, so don't compare these numbers with the table above.

| Build | Prose | Chat | Code | Read 31K tokens |
|---|---:|---:|---:|---:|
| Loading support only | 30.2 | 34.1 | 32.7 | 1,403 |
| **All changes** | **62.4** | **65.2** | **66.7** | **1,944** |
| without dense K8 attention | 33.7 | 37.1 | 38.6 | 1,929 |
| without fused MoE | 51.4 | 56.9 | 56.6 | 1,944 |
| without prefill attention kernel | 61.9 | 64.1 | 67.4 | 1,489 |
| without prefill mixer kernel | 59.4 | 65.1 | 66.7 | 1,831 |
| without PLE kernel | 61.8 | 65.0 | 65.9 | 1,852 |
| without `os.environ` cache | 61.7 | 64.2 | 65.6 | 1,913 |

Differences of a few percent in the generation columns are noise.

## Why code is faster than prose

MTP guesses several tokens ahead and the model checks them in one go. In my tests a step produced about four tokens for a code edit but only about two for prose. The same machine, model and settings can therefore honestly be reported as 59 or 107 tok/s. Always ask what was generated.

## Several agents at once

Quiet mode, short context, total across agents:

| Agents | Total tok/s | Per agent |
|---:|---:|---:|
| 1 | 69 | 69 |
| 2 | 83 | 41–48 |
| 4 | 96 | 25–26 |

Performance mode should raise these too, but I have only measured several agents in quiet mode.

## What didn't help

- **Guessing deeper with MTP.** Seven settings and a table-based rule, no gain.
- **Caching environment variable reads.** Looked promising, then vanished in the ablation. Left out of the patches.
- **The operating system's power profile.** Balanced and performance were equal.

## Did it break anything?

- **Not bit-identical.** The attention and MoE kernels round slightly differently from the slow path, so the wording of an answer can change. The largest relative error against reference was about 6e-4 for attention projections and 5e-4 for MoE output.
- **Perplexity** for the new prefill attention kernel: 2.5286 before and 2.5279 after, over 85 windows of 8K tokens. I have **not** run that comparison for dense K8 or the fused MoE.
- **Flash-Next still works.** Seven answers, including one about an image, were word for word the same with and without the changes.
- **Long context:** Qwen4 found three out of three facts hidden in 108K tokens.

None of this says whether answers are *good*. For that, see my [local coding agents](https://github.com/Shoresh613/strix-halo-local-agents) tests, which ran Qwen4 on another engine.

## Try it

The patches are against Kyojin commit [`116a883`](https://github.com/Yamz-Labs/kyojin/commit/116a883). They are experimental and have only been tested on one machine.

```bash
git clone https://github.com/Yamz-Labs/kyojin && cd kyojin
git checkout 116a883
git apply --3way /path/to/strix-halo-qwen4-kyojin/patches/*.patch
```

Build Kyojin **after** patching, following its own instructions, since two of the patches change compiled code. Then decode the token embedding. It takes about 30 seconds on the CPU and adds a 2 GB file to the model directory:

```bash
python /path/to/strix-halo-qwen4-kyojin/scripts/expand_token_embedding.py /path/to/Qwen4-35B-A3B-exl3
```

Start the server with these two switches:

```bash
EXL3_DENSE_K8=1 EXL3_GEMV_R_WIDE8=0 python tools/qwen/serve.py --model /path/to/Qwen4-35B-A3B-exl3 --model-id Qwen4-35B-A3B-EXL3 --port 8002 -c 65536 --cache-bits 8
```

I run it with a copy of the model's chat template where the `{% generation %}` and `{% endgeneration %}` markers are removed, because Kyojin's renderer didn't accept them. Pass yours with `--chat-template`.

Then measure:

```bash
python /path/to/strix-halo-qwen4-kyojin/scripts/bench.py
```

### Optional: the two-stage draft head

This is the 9 % from step 7. Run it in the patched Kyojin checkout, with the server stopped:

```bash
R=/path/to/strix-halo-qwen4-kyojin M=/path/to/Qwen4-35B-A3B-exl3
python $R/scripts/capture_draft_inputs.py $M draft-capture
python tools/qwen/draft2s_pack.py draft-capture/W.npy draft-capture $M/draft2s.st
```

The capture took four minutes and needs 2 GB of disk for a temporary file. The result is 278 MB. The server picks up `draft2s.st` by itself at the next start; rename the file to turn it off.

### The patches

| Patch | What it does |
|---|---|
| `01-load` | Architecture name, 128-wide n-gram rows. The others need it to be useful. |
| `02-dense-k8` | Direct 8-bit attention projections |
| `03-moe-k4k8` | Fused MoE with 4-bit routed and 8-bit shared experts |
| `04-prefill-attn` | Prefill attention for 16 query heads |
| `05-prefill-mixer` | Prefill mixer for hidden size 2048 |
| `06-ple-width` | PLE kernel for hidden size 2048 |

I've asked the Kyojin maintainers whether they want this upstream: [issue #258](https://github.com/Yamz-Labs/kyojin/issues/258). If it lands there, use their version instead.

## What's left

Several agents at once in performance mode, and perplexity for dense K8 and the fused MoE. As for speed, I don't know of any more easy wins.

## Files

- `data/` has the measurements behind the tables
- `scripts/bench.py` is the three-prompt benchmark, `scripts/plot_timeline.py` draws the chart, and the other two prepare the model
- `patches/` is derived from Kyojin, which is MIT licensed; see `patches/LICENSE`

Thanks to turboderp for ExLlamaV3 and the quantized model, and to Yamz-Labs for Kyojin. The fast kernels were already there. They just needed to hear about another model.
