# qwen4-on-ssd

Run **Qwen4-35B-A3B** on an Apple Silicon Mac in **about 6.5 GB of memory**, at 20 to 25 tokens a second.

[한국어](README.ko.md) · [Model on Hugging Face](https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-on-ssd)

In 4 bits the model is 31 GB, too big for the memory of most Macs. But for each token it uses only 8 of the 256
experts in every layer. This engine leaves the experts on the SSD and keeps only those used last in memory.

## Try it

You need a Mac with Apple Silicon, 16 GB of memory, 32 GB of free disk space and [uv](https://docs.astral.sh/uv/).

```bash
uvx --from git+https://github.com/sciencemj/qwen4-on-ssd qwen4-on-ssd
```

The first start downloads the model (31 GB, into `~/.cache/huggingface`). After that it is ready in a few seconds.

```bash
qwen4-on-ssd "Why is the sky blue?"     # one question
qwen4-on-ssd --think off                # answer at once: off, low (default), high, xhigh
qwen4-on-ssd --model ~/models/qwen4     # a folder you downloaded yourself
```

From Python (`uv add git+https://github.com/sciencemj/qwen4-on-ssd`):

```python
from mlx_lm.utils import load_tokenizer
from qwen4_on_ssd import Engine

folder = "..."  # the downloaded model
engine, tokenizer = Engine(folder), load_tokenizer(folder)
question = [{"role": "user", "content": "Hello!"}]
ids = tokenizer.apply_chat_template(question, add_generation_prompt=True)
for token in engine.stream(ids):  # the likeliest words; `pick=` takes a sampler of mlx-lm
    print(tokenizer.decode([token]), end="", flush=True)
engine.close()
```

## How fast

Measured on one Mac: M5, 16 GB, on power, MLX 0.32.5. Other chips and slower SSDs were not tried yet.

| | speed | most memory |
|---|---|---|
| short questions (chat, code, tool calls), 60 tokens | 24.0 / 22.8 / 20.8 tokens/s | 6.5 GB |
| after a prompt of 2,600 tokens (read in 6.5 s) | 17 tokens/s | 7.2 GB |
| after a prompt of 16,000 tokens (read in 36 s) | 18 tokens/s | 7.6 GB |

The two long prompts were measured while the screen kept the GPU busy, which costs about a sixth of the speed.

To measure your own Mac, clone this repository and run:

```bash
export QWEN4_MODEL=<folder of the model>
uv run tools/bench.py 60     # speed
uv run tools/check.py        # are the answers still those of the reference?
```

Results from other Macs are welcome as an issue.

## How it works

The GPU has to stop at each of the 40 layers to say which experts it needs. These things keep that short:

- **A pool of 4.5 GB** holds the 2,543 experts used last, out of 10,240. Most of what a token needs is there.
- **Guessing one layer ahead.** While a layer runs, the choice of the next one is guessed and read. About half of the
  missing experts are already on their way when they are asked for.
- **No idle GPU.** While the SSD works, the GPU does everything that does not need the experts.
- **Straight into the GPU's memory.** Each expert is one piece in the file, and is read past the system's cache right
  into its place in the pool.
- **A steady clock.** macOS slows the GPU down in the tiny gaps between two layers. A helper thread keeps it busy with
  a very small task. That makes answers about a fifth faster and takes about twice the energy, so it rests on battery.
  `Engine(folder, fast_gpu=False)` turns it off.

The SSD is only read, never written to.

The answers are those of the 4-bit model: with the same order of operations, all 108 checked steps were equal to Apple's
mlx-lm to the last bit. The engine normally joins some multiplications to be faster, which changes the rounding a little.

## What it cannot do yet

- Pictures, and drafting several words at once (MTP). The weights for both are in the model repository already.
- More than one conversation at a time, and there is no server.
- Prompts above 16,000 tokens were not tried. Memory grows with the length.

## Thanks

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) for the model, and
  [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) for its 4-bit conversion
- Apple's [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm)
- [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer), which gave the idea to stream experts from the SSD

The code is under the [MIT licence](LICENSE); the model is under Apache 2.0. This is not an official Qwen project.
