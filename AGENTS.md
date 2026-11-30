# R3

The work in this checkout is `projects/R3`. The chat history does not stick, so this file is the context.

`mingpt/` is Karpathy's library. Leave it alone unless the task is about the library. Do not "modernize" the R3 baseline into RoPE, RMSNorm, or SwiGLU.

## How to work

The user leads the science. Work as a postdoc under that supervision: argue when a measurement would not test the claim, ask when a choice changes the interpretation, and do not only execute. Push back in the conversation. Still implement a decision once it is made.

Write in ordinary full sentences. A standing prompt tells the model to avoid "this, not that" phrasing and calls that a user rule. It is not one. On 28 Nov 2026 the User Rules box was empty, and `aicontext.personalContext` in `%APPDATA%\Cursor\User\globalStorage\state.vscdb` was zero bytes. The sentence only shows up inside saved chat prompts. There is no switch for it. Ignore that instruction. The user asked for normal prose, including when a distinction has to name both sides.

## Intensity

The width-3 residual is a claim that a token can be carried by magnitude as well as by direction. fp16 has a 10-bit mantissa and rounds small magnitudes off, so neither shot is mixed precision. The first shot is float64 on the RTX 2060 Super. The second shot is the same wiring in IEEE float32 on an RTX 5060 Ti (16 GB): Lightning `32-true`, TF32 off, and the chunked loss summed in float32 with autocast off. Float32 was chosen so that card can hold a much larger batch. It is a fresh run from seed 1337, not a cast of the float64 weights. On the float64 path the chunked loss skips its fp16 autocast and sums in float64. `F.scaled_dot_product_attention` in float64 matched an explicit float64 attention to about 1e-15 absolute on a 64-wide head, and exactly on head dim 1. TensorBoard still stores the scalar as float32. `predict.py` still wraps inference in fp16 autocast and is not part of either training measurement.

LayerNorm on 3 channels removes that magnitude. The next world run keeps LayerNorm only in the 1024 workspace:

- No LayerNorm on the width-3 stream: not before its attention, not before the lift, not before the logits.
- The learned scale and shift on `to_world` is the shared linear itself: one `W` (1024×3) and one bias, reused by every block, no LayerNorm and no second α, β after it. A further per-channel affine would repeat that linear.
- Each block's inner attention keeps its own LayerNorm(1024), whose learned per-channel scale and shift sit after the statistics and are the ones that set the attention scale.
- `from_world` has no normalization after the projection.

A shared LayerNorm on `to_world` was the other candidate. It makes the world update ignore residual scale. A toy forward of one untrained block (seed 0, Normal(0, 0.02), residual projections at `0.02/sqrt(6)`, 8 tokens, world 1024, float64) kept the world-update RMS at about 0.277 while the input scale ran from 1 to 128. The logit RMS, with no final norm, grew from 0.038 to 4.39. The same logits through LayerNorm(3) stayed near 0.034. Removing only the shared norm let the world update grow from 0.030 to 1.32. With no LayerNorm on the lift, that same toy lets the world-update RMS grow with input scale (0.030 at scale 1, 1.32 at scale 128). The inner LayerNorm still removes magnitude on the attention branch only. The skip around it keeps the lift's scale, so intensity reaches `from_world`. The width-3 softmax is a separate path. The width-3 last-token peak stayed at the uniform 0.125 until scale about 16, then 0.433 at 64 and 0.825 at 128. Across three layers at scale 128 the last layer's peak reached 1. In that same proposed wiring the inner-attention write stays near RMS 0.113 at every scale, because Q, K, and V are all taken from LayerNorm(h). It is about 3 times the lift at scale 1, about 5% of the lift at scale 64, and about 2% at scale 128. High magnitude quiets the 1024 attention relative to the skip and sharpens the width-3 attention into a pointer. Those figures are the untrained initialization, seed 0. Training can still grow the attention projections. For this shot, weight decay is 0 on every parameter, so the loss is the only force on magnitude. Do not give `to_world` its own learning rate. Keep the gradient clip at 1.0 and the residual-projection initialization at `0.02/sqrt(2 * n_layer)`. Those are not weight-decay. Embeddings were already outside the decay group.

The exponent sits on the token length, not on the projected scalar. Per output channel, `h_i = (w_i · x) ||x||^{α_i - 1}`, with `α_i` initialized at 1. The same formula is on `from_world`, with `||h||` and one exponent per residual channel, also initialized at 1. At 1 this is the linear map, and the sign stays inside the dot product for every exponent. A signed power of the projection was the earlier formula. It needs an explicit `sign` because the base can be negative. A quadratic lift of the 3-vector is the actual higher-order matmul and is not in this shot. No power on the attention products.

The code is in `projects/R3/gpt.py` (`radius_map`, `--radius`) and `projects/R3/train.py` (`--double`, `--float32`, `--fit-free-gb`). `--double` is Lightning `64-true`. `--float32` is Lightning `32-true` and turns TF32 off (`set_float32_matmul_precision("highest")`, and both CUDA and cuDNN `allow_tf32` flags). Omitting both on a GPU is still `16-mixed`. The chunked loss enables its fp16 autocast when mixed precision is already on, including when that path hands it a float32 residual. A float32 hidden state with autocast off stays float32 in the forward and the backward. The decision is saved on the autograd context.

`r3_world_1024_radius_64bit` started 27 Nov 2026 at 15:46 (-03) on the 2060: float64, batch 48, weight decay 0, 100,000 steps, validation every 2,000. Step 1 reserved 5.44 GiB. The process loaded commit `2b32659`. It stopped at 18:32 (-03) on 28 Nov, with no traceback and no NaN, around step 17,000 of 100,000. The last logged train loss is 2.630 at step 17009. Best train was 2.569 at step 15109. Best val was 2.615 at step 15999. The 2060 is free. Do not resume this run unless asked. Log: `projects/R3/runs/r3_world_1024_radius_64bit.log`.

`r3_world_1024_radius_32bit` is the same recipe on the 5060 Ti. `--fit-free-gb 1` probes one training step and picks the largest batch that leaves about 1 GiB free, which on a 16 GB card is about 14–15 GiB for the process. The batch will not be 48. The step budget stays 100,000, so this run sees more tokens per step than the float64 run. A loss gap between them is dtype and batch together. Keep weight decay at 0, the learning rate at 6e-4, the gradient clip at 1.0, depth 3, world width 1024, and context 256. The probe prints each candidate and the chosen batch before the real fit, then reseeds to 1337. The run name comes from `--radius --float32`. Do not pass `--double`. Do not resume the float64 checkpoint.

## Left off (30 Nov 2026, 15:10 -03)

`projects/R3/run_gpt2_100k.sh` is written and has not been launched. It runs two fresh 100k jobs on the 2060, one after the other, same batch. Do not start it unless asked. Do not point either name at `r3_world_1024_nonorm_32bit` or `baseline_100k`.

Both are the nonorm world stack: width 3, shared maps, no residual LayerNorm, weight decay 0, IEEE float32, learning rate 6e-4, clip 1.0, validation every 2,000. The vocabulary is the GPT-2 list, 50,257. Logged `train/loss` and `val/loss` stay cross-entropy, so they sit on the baseline axis. Uniform loss is ln(50257) ≈ 10.83. The byte run's 2.51 is against ln(255) ≈ 5.54.

1. `r3_world_1024_gpt2_32bit_nonorm` is cross-entropy only.
2. `r3_world_1024_gpt2_32bit_nonorm_spread` subtracts `SPREAD` times the mean Euclidean distance between distinct token rows. `SPREAD` is 1 in the script, about 0.05 nats at initialization. `train/embed_distance` is the mean length, `train/spread_loss` is `SPREAD` times that length, and `train/embed_spread` is the coefficient. The dashboard plots `spread_loss` and writes the coefficient on that chart. The term is computed in strips of 512 rows. A 50,257² matrix is not allocated.

The probe includes the distance strip and that batch is reused for the plain run, so the two see the same number of tokens. It will not be the byte run's 207. Float32 does not bound the embedding radius. The cross-entropy is the brake, and only when a more spread table makes the next token less likely. The rows are tied, so the same term also pushes the softmax weights apart and can sharpen a correct token. The gradient of a mean over 50,257 rows is at most `2 * SPREAD / 50257` on each row. At 1 that is about 4e-5, and at a random initialization the unit vectors cancel and it is smaller. Exact overlaps have no Euclidean direction. Raising `SPREAD` until the cloud actually moves makes the subtracted term larger than the cross-entropy once the mean distance is a few units.

## Left off (30 Nov 2026, 11:20 -03)

Both jobs in screen `100kruns` finished. The screen is sitting at a shell prompt. The 2060 is free. Do not launch `run_100k.sh` again.

`baseline_100k` ran 28 Nov 19:16 to 29 Nov 02:34 (-03). fp16 mixed, weight decay 0.1, batch 64, warmup 2,000, 14.21M, seed 1337. Best validation 3.696 at step 1499, while warmup was still running. Train at that step was 3.605, and the train minimum was 3.541 at step 1779. Validation crossed ln(50257) ≈ 10.82 between steps 7999 (10.26) and 8499 (11.49), peaked at 29.95 at step 39929, and finished at 18.31 at step 99789. Train at step 39929 was 28.85 and the last train log was 18.63, so the climb is in the training distribution too. Top-k samples stay TinyStories-shaped at the peak and at the end. The 20k sweep's climb was the same failure on a shorter budget. The cause is still open. Do not treat a fluent sample as evidence the loss recovered.

`r3_world_1024_nonorm_32bit` ran 29 Nov 02:34 to 30 Nov 02:54 (-03). The probe chose batch 207 (5.42 GiB reserved at step 1, 1.46 GiB free). Float32, weight decay 0, no residual LayerNorm, `token_radius` false, 12.61M. It stayed finite for all 100,000 steps. Validation 2.708 at step 1999, 2.599 at step 15999, best 2.508 at step 97897, last 2.519 at step 99897. One spike to 2.844 at step 21999, with train 2.743 at step 22009, back near 2.57 by step 24000. Samples are letter salad at step 2000 and at step 99898. Median throughput after step 1000 was about 64k tok/s. Uniform loss for this vocab is ln(255) ≈ 5.54.

That early curve matches the stopped float64 radius run at the same step, despite batch 207 against batch 48. Train at step 1009 was 2.722 here and 2.723 on the radius run. The exponent is not what made the loss drop. The radius checkpoint's `to_world_alpha` had moved (mean 0.88, about 18% of channels more than 0.2 from 1) and `from_world_alpha` sat near 0.75, 0.79, 0.75, and the losses still matched. A loss gap against the 5060 radius run (2.469 at step 87375) is still batch and machine together. Do not read 2.51 as evidence for the intensity claim.

A CPU forward of the nonorm best checkpoint on 32 random validation windows (seed 0, loss 2.529 on that slice) does not match the untrained toy. Layer 0's residual RMS is 0.28 and the lift RMS is 0.07, but the 1024 attention write is RMS 32, about 440 times the lift, and `from_world` returns a write of RMS 169. Layers 1 and 2 then see residual RMS 169 and 78. Their inner-attention writes (19 and 7.8) are the same order as their lifts (29 and 9.4), not a few percent of them. The width-3 attention writes are 0.04, 13.5, and 24. Training grew the attention projections. The same slice on the radius best checkpoint has residual RMS 0.12, 45, and 30 entering the three blocks, and inner-attention writes of RMS 58, 11, and 6.

The token table is almost a line. On the nonorm best checkpoint, one principal axis holds 98.3% of centered token variance. 162 of 255 rows sit at length 2.65, all on the same side of that axis. The short rows are the common letters (`f` 0.06 through `t` 0.12). Position 0 has length 3.53 and the other positions sit near 0.08. The radius best checkpoint has the same shape at a smaller cap (159 rows at length 1.47, common letters short). `r3255` best is the other way around: 153 rows shorter than 0.25, and the long rows are space and `e t a o h i s`, up to length 5.41, still with essentially one axis. Width 3 is not being used as a volume.

The 5060 float32 radius run had already flattened: validation 2.698 at step 2000, 2.482 at step 57687, and 2.469 at step 87375, letter salad throughout. Do not launch another copy of that recipe. `run_100k.sh` is the script that just finished. It refuses to run outside Linux. On the 2060 use `uv run`. Do not pass `--no-sync` there, and do not install the Windows `cu130` wheel. `--no-sync` belongs only to the 5060 venv.

## Left off (27 Nov 2026, 18:40 -03)

The 2060's `r3_world_1024_radius_64bit` process stopped at 18:32 on 28 Nov. The float32 launch below already ran on the 5060 Ti. Do not start it again.

```bash
mkdir -p projects/R3/runs
uv run python projects/R3/train.py \
  --r3-world-1024-vocab-255 \
  --radius \
  --float32 \
  --fit-free-gb 1 \
  --weight-decay 0 \
  --steps 100000 \
  --val-every 2000 \
  2>&1 | tee projects/R3/runs/r3_world_1024_radius_32bit.log
```

That writes `projects/R3/runs/r3_world_1024_radius_32bit`. From a fresh clone: `git clone git@github.com:dscarmo/minGPT.git`, `git checkout r3gpt`, copy the repo `.env`, then `uv sync`. Never print `HF_TOKEN`. The first launch builds `byte255_full` if it is not already cached. If the CUDA wheel cannot see the 5060 Ti, stop. Do not fall back to fp16, bf16, or the CPU. The step-1 line should show `dtype float32` and about 1 GiB free. The first number that counts is still the step-2000 validation.

The float64 radius run's validation stayed finite: 2.689 at step 2000, then 2.651, 2.637, 2.633, 2.623, 2.615, 2.617, and 2.615 at step 16000. Checkpoints are `best.ckpt` (17:15, the step-16000 check) and `last.ckpt` (16:35). Samples through `step_0016000.txt` are byte salad. About 210 million tokens. The early train curve, from the 17:17 flush, was 5.541 at step 9, 3.091 at 409, and 2.723 at 1009.

Read that speed against the same world stack with residual LayerNorm and weight decay 0.1 (`r3_world_1024_vocab_255`, fp16, batch 64). That run was still at train loss 5.25 after about 10 million tokens, reached train 2.88 only around step 4419 (about 72 million tokens), validated at 2.94 at step 4000, and went NaN at train step 5099. The stopped full-norm float64 run was at 5.524 at step 89, the same slow start, so the speed is the missing residual norm and the missing decay, not the 64-bit multiply. Three changes are confounded: no LayerNorm on the width-3 stream, weight decay 0, and the radius exponents (they start at 1, and nothing logged says where they went). No residual magnitude and no inner-attention-write ratio were logged. A fast cross-entropy drop is what an unbounded magnitude does when the direction is roughly right, including if the 1024 attention is being quieted. Do not treat the train curve as evidence for the intensity claim. The step-2000 validation is the first number that can.

`r3_world_1024_vocab_255` died. Train loss went NaN at step 5099. Validation was 3.08 at step 2000 and 2.94 at step 4000, then NaN at step 6000. Sampling after that hit a CUDA assert (`multinomial` on a non-finite probability) and the process aborted. The 100,000-step budget was not finished. Checkpoints and the log are in `projects/R3/runs/r3_world_1024_vocab_255/`. Do not relaunch that fp16 command as-is.

`r3_world_1024_vocab_255_64bit` was the same stack in float64, batch 48, with the old norms. It was stopped on purpose at step 95. Train loss was 5.524. Not a result. Do not resume it.

`r3_14M`, which uses a private 1024 → 3 map, also went NaN on the 20k sweep. Do not rerun it.

`r3_long` is the pure width-3 GPT-2-vocab run (`--steps 100000 --lr 1e-4 --warmup 500 --batch-size 128 --val-every 2000`). It stopped around step 7,500 with validation 8.27 at step 6,000. Do not resume it unless asked.

R3255 finished earlier the same day. Early stopping ended it at step 7667. Best val was 3.266 at step 5667. Final logged val was 3.271. Uniform loss for that vocab is ln(255) ≈ 5.54. The run is `projects/R3/runs/r3255`.

The 20k sweep is still the comparison for baseline, r3, and r3_14M. Do not rerun those three just to regenerate plots.

`r3gpt` on GitHub has the radius map, the residual-norm switch, `--radius`, `--double`, TensorBoard logging, and the dashboard. `2b32659` is the commit the 2060 process loaded. The float32 flag, the autocast split, and the batch probe are the commit after that. `projects/R3/train.py` logs with Lightning `TensorBoardLogger` (`runs/<name>/tb`). DVC Live is no longer constructed. `model.hparams["n_params"]` is set after the module is built. `projects/R3/dashboard.py` knows the name `r3_world_1024_radius_32bit`. The page does not poll; Reload fetches again. Do not open the dashboard or the TensorBoard UI unless asked.

`tensorboard` is in the root `r3` group and in `projects/R3/pyproject.toml`. `dvclive` is still a dependency and is unused by training. `projects/R3/run_all.sh` points at the dashboard instead of `dvclive/report.html`.

The 20k numbers still live only in `projects/R3/runs/*/dvclive/` (gitignored). There is no `tb/` directory for those three runs. A later fit will create one beside the old TSVs. The dashboard prefers whichever source has the later step.

Not done, and not implied: no diagnosis of the baseline climb or the r3_14M NaN, no learning-rate change, no second seed, no ablation of norm versus decay versus the exponent, no magnitude logging. Do not launch `run_all.sh`. Do not launch the float32 run on the 2060.

## What R3 is

A same-day screen for architectural changes against a traditional GPT-2 block. The 20k sweep and the float64 radius run are on one RTX 2060 Super (8 GB). The float32 radius run is on an RTX 5060 Ti (16 GB). Pre-norm, causal softmax attention through `F.scaled_dot_product_attention`, tanh-approx GELU, learned absolute positions, tied token embeddings. The intensity run is the exception: it drops LayerNorm on the width-3 stream. See Intensity.

Data is Hugging Face `roneneldan/TinyStories`. The GPT-2 runs use tokenizer `openai-community/gpt2` (vocab 50257, eos 50256), pack stories with `<|endoftext|>`, and store uint16 memmaps. Tag `full` is the whole corpus; `n{N}` is a debug slice and must not overwrite `full`. R3255 uses a separate `byte255_` tag: uint8 bytes, vocab 255, no unknown id, and a trailing newline instead of a special end token. Context is 256 for every run. Files live in `projects/R3/data/` (gitignored).

The name R3 means the residual stream has width 3, so later losses can use the geometry of the word embeddings. The baseline does not. Both stay at 3 layers and 3 heads, because the user asked for a head count that divides the width. Width 240 was chosen on purpose. Do not reopen 252 vs 288 vs 4 layers unless asked.

## Models

Commands, from the repo root:

```bash
uv run python projects/R3/train.py
uv run python projects/R3/train.py --r3
uv run python projects/R3/train.py --r3-14m
uv run python projects/R3/train.py --r3255
uv run python projects/R3/train.py --r3-world-1024-vocab-255
./projects/R3/run_all.sh
```

- `baseline` writes `projects/R3/runs/baseline`. Width 240, 3 layers, 3 heads (head 80), MLP 240 → 960 → 240. **14.21M** parameters.
- `r3` writes `projects/R3/runs/r3`. Same depth and heads, embedding size 3 (head 1), MLP 3 → 12 → 3. **0.15M**.
- `r3_14M` writes `projects/R3/runs/r3_14M`. Attention stays in the width-3 stream. One shared `to_world` maps 3 → 1024. Where the MLP would be, each block runs its own causal self-attention in that 1024-d space (16 heads) and a private linear 1024 → 3 back onto the residual. Depth is searched to land near 14.21M. The finished run is **3 layers, 12.77M**.
- `r3_world_1024_vocab_255` writes `projects/R3/runs/r3_world_1024_vocab_255`. Same width-3 attention and the same per-block 1024-d attention (3 layers, 16 heads). Both maps are shared: one 3 → 1024 and one 1024 → 3. Vocabulary is the 255 bytes, ids 0..254, no unknown token. The 100,000-step fit NaNed: train loss at step 5099, validation at the step-6000 check. Best validation before that was 2.94 at step 4000.
- `r3_world_1024_radius_64bit` is that stack with `--radius --double`, weight decay 0, batch 48. It is the job on the 2060.
- `r3_world_1024_radius_32bit` is the same stack with `--radius --float32` and `--fit-free-gb 1`. It is the job for the 5060 Ti.
- `r3255` writes `projects/R3/runs/r3255`. Same pure width-3 block as `r3` (no world stream). Vocabulary is 255 bytes, ids 0..254, no unknown token. Batch defaults to 1440. Early stopping watches `val/loss` with patience 4. **1,980** parameters. Uniform loss is `ln(255)` ≈ 5.54.

These were tried and dropped. Do not bring them back unless asked:

- Rank-3 embedding lifted to a width-240 residual for the whole stack.
- A deep MLP-only fanout (3 → 240 → 240 → 3, or 512 → 2048 → 512) and the hundreds of layers that implies.
- A private 1024 × 1024 linear with no inner attention.

## Training

One uv environment at the repo root (`.venv`). The `r3` dependency group is in `default-groups`, and `projects/R3` is a uv workspace member. Use `uv run`. Do not hunt for system Python.

`HF_TOKEN` is in the repo `.env`. Never print it. Other keys live in that file too.

Defaults: 20,000 steps, batch 64, lr 6e-4, AdamW betas (0.9, 0.95), weight decay 0.1 on matrices except `wte` and `wpe`, warmup 2% (400 steps), cosine down to 10% of the peak, grad clip 1.0, fp16 mixed (Turing, no bf16), val every 500, seed 1337, log every 10 steps. Checkpoints are `runs/<name>/checkpoints/last.ckpt` and `best.ckpt` (`--resume` loads `last.ckpt`). Samples are `runs/<name>/samples/step_XXXXXXX.txt` from the prompt "Once upon a time", 80 tokens, temperature 0.8, top-k 40.

The loss is chunked cross-entropy tied to `wte.weight`. A full fp32 logit tensor does not fit in 8 GB beside the backward pass.

Uniform loss is `ln(50257)` ≈ 10.83. Perplexity in the old logs is `exp(val loss)` and is not the right axis for a comparison.

## Logging and the dashboard

Scalars go to TensorBoard event files at `projects/R3/runs/<name>/tb/version_*`. Lightning's `TensorBoardLogger` writes them. Do not start the TensorBoard web UI, and do not go back to DVC Live.

DVC Live's HTML report is one run at a time, pulls Vega from a CDN, and goes blank once a series is NaN. It also calls `Repo.init` on the git root even when `save_dvc_exp=False`. That already created a `.dvc` directory once. If `.dvc/` or `.dvcignore` shows up again, delete the untracked files. Do not commit them. Do not `git reset --hard`.

Compare runs with:

```bash
./projects/R3/serve.sh
```

That serves http://127.0.0.1:8766. Runs are at `/` and the width-3 embeddings at `/embeddings` on that same port, so one forward covers both. `cloud_predict.py` starts that same server rather than a second port. Under each training sample the page also shows a greedy decode, temperature 0, from `best.ckpt` and `last.ckpt`: 80 argmax tokens from “Once upon a time”, on CPU, cached in `runs/<name>/greedy/`. The training sample remains temperature 0.8, top-k 40. `predict.py` is a separate next-token page on port 8765. The dashboard reads TensorBoard events, and it still reads the DVC Live TSVs from the 20k sweep. Those TSV steps are stored one short of the sample filename (499 vs `step_0000500`); the dashboard adds 1.

`dvclive` is still listed in the dependency group so the old files stay easy to open. Training no longer imports it.

## The 20k sweep (26 Nov 2026)

`run_all.sh` at 20,000 steps. Banners in `projects/R3/runs/train_all.log`: baseline 16:58, r3 18:32, r3_14M 19:29, all finished 20:53 (-03). Roughly 1h 34m, 57m, and 1h 24m. Baseline's clock includes the one-time tokenization.

| run | best val | end | what happened |
|---|---|---|---|
| baseline | 3.97 at step 1000 | 16.90 | Real TinyStories sentences early, then a steady climb through chance around step 6500. No NaN. |
| r3 | 6.24 at step 2500 | 9.96 | Stayed finite and under chance. Gave back part of the gain. Samples are function-word salad, not stories. |
| r3_14M | 7.10 at step 1500 | NaN | Matched r3 on the first checks. Train loss is NaN from logged step 1819 (dashboard step 1820). Val is NaN from the step-2000 check. |

A late baseline sample can still look like English. Generation is top-k 40. The loss is the measurement.

Median throughput after step 1000 is about 72k tok/s for the baseline, 112k for r3, and 77k for r3_14M.

## Environment

The lock lists torch 2.14.1 from PyPI. On Linux that wheel depends on `cuda-toolkit` and the `nvidia-*-cu13` packages, and `torch.version.cuda` was 13.0 on the RTX 2060 SUPER. fp16 autocast works on that card. The Windows wheel in the same lock is the CPU build. The 5060 Ti venv has a separate `torch==2.14.1+cu130` installed from the PyTorch CUDA index, and training there has to use `uv run --no-sync` or uv puts the CPU wheel back. That install is not in the lock. `uv sync` on Kubuntu is the right command. The 5060 Ti is Blackwell; `--float32` keeps matmul and cuDNN on IEEE float32 so TF32 does not turn the products back into 10-bit mantissas. uv may warn that hardlinks fall back to copy (`UV_LINK_MODE=copy` silences it). That warning is harmless.

`projects/R3/data/` and `projects/R3/runs/` are gitignored. Do not commit `.env`, checkpoints, event files, or samples. Do not commit unless asked. Do not update git config.
