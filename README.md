<p align="center"><img src="https://raw.githubusercontent.com/sciencemj/dotori/main/assets/acorn.svg" width="160" height="160" alt="A pixel-art acorn"></p>

<h1 align="center">dotori</h1>

<p align="center">
  <a href="https://pypi.org/project/dotori/"><img src="https://img.shields.io/pypi/v/dotori?color=cf8233" alt="PyPI version"></a>
  <a href="https://pypi.org/project/dotori/"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white" alt="Python 3.12+"></a>
  <img src="https://img.shields.io/badge/Mac-Apple%20Silicon-241c17?logo=apple&logoColor=white" alt="Mac with Apple Silicon">
  <a href="https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac"><img src="https://img.shields.io/badge/Hugging%20Face-Qwen4--35B--A3B-ffd21e?logo=huggingface&logoColor=ffd21e" alt="Model on Hugging Face"></a>
  <a href="https://github.com/sciencemj/dotori/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/dotori?color=7d9a4a" alt="MIT licence"></a>
</p>

*Dotori* (도토리) is Korean for acorn. A squirrel buries its acorns and digs up only the ones it needs. This engine does
the same with the experts of a large model. **D**isk-**O**ffloaded **T**ransformer, **O**n-demand **R**outed **I**nference.

It runs **Qwen4-35B-A3B** on an Apple Silicon Mac in **about 7.2 GB of memory**, at about 40 to 50 tokens a second.

[한국어](https://github.com/sciencemj/dotori/blob/main/README.ko.md) · [Model on Hugging Face](https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac)

Even in 4 bits the model is 31 GB, too big for the memory of most Macs. But each token uses only 8 of the 256 experts in
every layer, so this engine leaves the experts on the SSD and keeps only the most recently used ones in memory.

![Two bars, one block for each GB. On the SSD: the whole model, 31 GB, of which 18 GB are its 10,240 experts. In memory, for a short question: 7.2 of the Mac's 16 GB, of which 4.5 GB are the 2,543 experts used last.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/memory.en.svg)

## Try it

You need a Mac with Apple Silicon, 16 GB of memory, 35 GB of free disk space and [uv](https://docs.astral.sh/uv/).

```bash
uvx dotori
```

The first time you start it, dotori asks a few questions: whether to download the model (34 GB, into `~/.cache/huggingface`)
or use a folder you already have, how much memory it may use, how long a conversation can get, how much the model should
think, and which [turbo mode](#turbo-mode) to use. After that it starts in a few seconds.

```bash
dotori "Why is the sky blue?"     # one question
dotori --think off                # answer at once: off, low, high (default), xhigh
dotori --model ~/models/qwen4     # a folder you downloaded yourself
dotori serve                      # a server with an OpenAI-style API, see below
dotori pi                         # the coding agent pi with this model, see below
dotori settings                   # a screen to change the settings for good
dotori setup                      # the first questions again, step by step
```

`dotori` on its own opens a conversation screen. Enter sends, Ctrl-J starts a new line, Esc stops an answer, ↑ brings back
your last question, and `/exit` or Ctrl-D quits. The conversation stays in your terminal afterwards. The model's thoughts
fold away once it starts to answer.

The line at the bottom shows what the engine is doing right now. There is a column for each of the 40 layers: the more of
that layer's experts are in memory, the taller it is, and it lights up when one has just been fetched from the SSD. The two numbers beside it are
how many experts are in memory (`acorns`) and how many each token of the answer needed from the SSD on average
(`dug up a word`). While the model answers, its speed appears below the text. If you pass a question on the command line or
use a pipe, dotori only prints text.

If the window is at least 110 columns by 30 lines, a squirrel sits beside the conversation and shows what the model is
doing. It reads longer questions in a book, gets a thought bubble while the model thinks, digs while many experts come from
the SSD, eats while most are in memory, and jumps when the answer is done. Set `squirrel` to `off` in the settings to remove
it, along with the work it takes.

`/clear` starts a new conversation. `/continue` lists the last 20 so you can pick one up again, even after closing dotori.
Conversations are saved on your Mac in `~/.local/state/dotori/conversations`, one file each, and only you can read them.
dotori never deletes them, so remove the ones you don't want to keep. Questions asked on the command line or from a script are not saved.

The model also sees what it thought before its earlier answers, as Qwen recommends. This fills up the conversation sooner.
When space runs short, the oldest thoughts are dropped first. Set `keep_thoughts` to `off` to drop all of them.

`/save game.html` writes the code of the last answer into a new file in the folder where you started dotori. If the answer
has several blocks of code it takes the longest, and if it has none, the whole answer. It never overwrites a file. The model
cannot create files by itself here; for that, use [pi](#the-coding-agent-pi).

In a conversation, `/think high` changes how much the model thinks from the next answer on, and `/think` shows the current
level. After a change, the next question makes the model read the whole conversation again. `/turbo on`, `/turbo extreme`
and `/turbo off` switch [turbo mode](#turbo-mode) for this conversation, and `/turbo` shows the current mode. `/settings`
opens the settings, and Esc takes you back. `squirrel` changes at once. Thinking, answer and context
length, sampling, `keep_thoughts`, `repeats` and turbo mode change from the next answer on, and everything else the next time you start dotori.

If you ask for a drawing as SVG, the picture appears on the conversation screen while the model writes it, and the code
folds away below. macOS draws it, ignoring any scripts, files or web addresses in the code. Each character cell only fits
two pixels, so thin lines and small text look blurry. `/open` shows the last drawing sharp in your browser and
tells you where the file is.

### Pictures

```bash
uvx "dotori[pictures]" --picture receipt.jpg "What was the most expensive?"
```

In a conversation, write `/picture receipt.jpg What was the most expensive?`. You can drop a file on the terminal to insert
its name, or use a web address (`https://...`) instead. The first time you use a picture, dotori downloads another 0.9 GB. dotori reads JPEG, PNG,
WebP, HEIC (iPhone photos) and the first frame of a GIF. A picture takes up to 2,048 tokens, so anything larger than about
1,440 x 1,440 pixels is scaled down first.

### From Python

`uv add dotori`:

```python
from mlx_lm.utils import load_tokenizer
from dotori import Engine

folder = "..."  # the downloaded model
engine, tokenizer = Engine(folder), load_tokenizer(folder)
question = [{"role": "user", "content": "Hello!"}]
ids = tokenizer.apply_chat_template(question, add_generation_prompt=True)
for token in engine.stream(ids):  # the likeliest words; `pick=` takes a sampler of mlx-lm
    print(tokenizer.decode([token]), end="", flush=True)
engine.close()
```

Sometimes an answer starts repeating itself endlessly. `dotori.lm.Repeats` notices this, and also works in an mlx-lm loop:

```python
from dotori.lm import Repeats, other_than

repeats, said = Repeats(tokenizer.get_vocab()), []
for token in engine.stream(ids):
    said.append(token)
    if repeats.add(token):  # may be wrong with tables or data of many equal lines
        break  # repeats.start: how many tokens of `said` came before what it repeats
```

To continue from the point before the repetition, call `engine.stream` with a new state, `[*ids, *said[:repeats.start]]` and
`processors=[other_than([said[repeats.start]], len(ids) + repeats.start)]`, which keeps it from starting with the same word again.

From Python, [turbo mode](#turbo-mode) is off by default. To turn it on, use `Engine(folder, turbo=Turbo())` with
`from dotori.turbo import Turbo`. `Turbo(experts=5)` gives you extreme turbo mode, provided `Engine` also gets a file of
`matrices`. To see how a picture gets into `ids`, look at the top of `dotori.pictures`.

## A server for your programs

`dotori serve` answers at `http://127.0.0.1:8435/v1` like OpenAI's chat API, so for most programs that use OpenAI you only
need to change the base URL. Any model name and any API key will do.

```bash
curl http://127.0.0.1:8435/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8435/v1", api_key="none")
question = [{"role": "user", "content": "Why is the sky blue?"}]
for chunk in client.chat.completions.create(model="qwen4-35b-a3b", messages=question, stream=True):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- **What it can do:** `GET /v1/models` and `POST /v1/chat/completions`, with support for `stream`, `tools`, `tool_choice`,
  `stop`, `temperature`, `top_p`, `max_tokens` and `reasoning_effort` (`none`, `low`, `high`, `xhigh`; `minimal` counts as
  `low`, `medium` as `high`, `max` as `xhigh`). The model's thoughts are sent separately from the answer, in `reasoning_content`.
- **Pictures:** with `dotori[pictures]` installed, user messages can have `image_url` parts that contain the file itself
  (`data:image/jpeg;base64,...`), in requests of up to 16 MB. Web addresses are refused unless you set `web_pictures` to
  `on`. If you do, anyone who can use the server decides which addresses this Mac visits. It never visits addresses on your
  own network, and downloading all the pictures for one request may take at most 32 MB and 60 seconds.
- **Turbo mode:** `GET /v1/turbo` tells you which mode is on. `POST /v1/turbo` with `{"turbo": "on"}`, `"extreme"` or `"off"`
  changes it from the next answer on, for everyone who uses the server, until the server stops.
- **What it refuses:** videos, sound, `n` above 1, `response_format` (JSON mode), penalties and `logprobs`.
- **How it chooses words:** as Qwen recommends, with temperature 1.0 and `top_p` 0.95 when it thinks, and 0.7 and 0.8 when
  it does not. Values in a request or in your settings take priority.
- **No stray Chinese:** Qwen sometimes slips single Chinese words into answers in other languages. dotori only lets Chinese or
  Japanese begin where the model is sure of it, so translations and the characters in names still work. Korean answers with
  such a word dropped from 9 of 21 to 1 of 19, and with thinking from 6 of 8 to 1 of 10. The rule is off when you write
  Chinese or Japanese yourself.
- **Less stray English in Korean:** single English words end up in Korean answers because an unlikely word gets picked by
  chance now and then, so you see it mostly in long answers. When you write in Korean, dotori does not pick words with a
  probability below 10%, unless every word is below that. In long answers this cut stray words from 8.9 to 1.8 per 1,000
  tokens. You can change the 10% with `floor` in the settings; 0 turns the rule off.
- **No endless repetition:** the server ends an answer that only repeats itself and reports `length` as its `finish_reason`.
  In a conversation, dotori asks you instead: go back to before the repetition and try again, let it continue, or
  end the answer. You can turn this off with `repeats` in the settings.
- **One answer at a time:** up to 8 more requests wait their turn. If a program closes its connection, its answer stops.
- **Long conversations stay quick:** dotori remembers what it read in recent conversations and only reads what is new. A
  conversation can have up to 64,000 tokens including the answer, which takes about 8.6 GB of memory in total. You can change
  the length with [`context`](#settings). Answers never get longer than the `max_tokens` in your settings, even if a request asks for more.
- **Only this Mac can reach it,** and web pages open in your browser cannot. To use it from other machines, set `host` and an `api_key`. The
  connection is not encrypted.

## The coding agent pi

[pi](https://pi.dev) is a coding agent that reads, writes and runs code in the folder where you start it. If you have pi
installed, one command loads the model and starts pi with it:

```bash
dotori pi
dotori --turbo on pi --continue   # before `pi`: flags of dotori; behind it: options and questions for pi
```

The model stays loaded for as long as pi runs. If `dotori serve` is already running, pi uses that server and leaves it running
when you quit. Here a conversation can reach 128,000 tokens, which takes up to 9.4 GB of memory. If you changed `context` in
the [settings](#settings) or write `dotori --context 64000 pi`, that value is used instead. A server that is already running
keeps its own `context`. pi summarizes a conversation when
fewer than 16,000 tokens are left (`compaction.reserveTokens` in its own settings), so keep `context` well above that.

How much the model thinks also comes from the settings, and you can change it with `/thinking` in pi. `/turbo on`,
`/turbo extreme` and `/turbo off` switch [turbo mode](#turbo-mode) from the next answer on, and `/turbo` shows the current mode.
While it is on, the bottom of the screen says so. Pictures need `dotori[pictures]`.

dotori does not touch pi's own files, so plain `pi` does not know this model. To go on with an earlier session, use
`dotori pi --session ...` or `dotori pi --continue`. The server's log is in `~/.local/state/dotori/pi.log`.

If you would rather have the model in pi's own list, start `dotori serve` yourself, add this to `~/.pi/agent/models.json` and
choose the model with `/model`. `/turbo` is not available this way. Set `contextWindow` to dotori's `context`, and `apiKey` to
its `api_key` if you set one:

```json
{
  "providers": {
    "dotori": {
      "baseUrl": "http://127.0.0.1:8435/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "reasoning": true,
          "thinkingLevelMap": { "off": "none", "minimal": null, "medium": null, "xhigh": "xhigh" },
          "input": ["text", "image"],
          "contextWindow": 64000,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

## Settings

`dotori settings` opens a screen where you can change the model folder, memory, thinking, sampling and the server with the
arrow keys and Enter. Each setting has an explanation beside it. Your settings are saved in `~/.config/dotori/settings.json`, which
only you can read. Flags such as `--think high` or `--port 9000` override the file for one run; `dotori --help` lists them all.

`context` sets how long a conversation can get, in tokens. As you type, the screen shows how much memory your settings will
take, and it warns you when that is too much for your Mac:

| `context` | 8,000 | 16,000 | 32,000 | 64,000 (default) | 80,000 | 128,000 |
|---|---|---|---|---|---|---|
| peak memory | 7.9 GB | 8.0 GB | 8.2 GB | 8.6 GB | 8.8 GB | 9.4 GB |

Turning `draft` off saves 0.5 GB, and any change to `pool_gb` changes the total by the same amount.

`serve`, `settings` and `setup` only count as commands when they stand alone. To ask the model about one of these words, add
another word or a question mark. `pi` is always a command when it comes first, so put a question that begins with it in quotes.

## How fast

All of this was measured on one Mac: a 14-inch MacBook Pro with M5 (10 GPU cores), 16 GB of memory and a 512 GB SSD, plugged
in. The speed depends on the SSD and the memory. On this Mac the SSD delivers about 7 GB/s when reading experts, and the memory
153 GB/s according to Apple's [specifications](https://support.apple.com/en-us/125405). Expect less from a Mac where they are
slower. No other Mac has been tried yet.

This table compares the two [turbo modes](#turbo-mode) with `--turbo off`, all with the [calibrated matrices](#calibrated-matrices).
They took turns for three rounds, with other programs open:

| tokens/s | `off` | `on` | `extreme` |
|---|---|---|---|
| chat, the likeliest words | 26.2 | 47.3 | 49.6 |
| code, the same | 29.6 | 50.3 | 58.1 |
| tool calls, the same | 28.1 | 50.3 | 69.9 |
| conversation with `--think low`, with sampling | 25.8 | 45.4 | 54.1 |
| summary of a text of 8,000 tokens | 22.8 | 40.0 | 45.6 |

Reading the question takes as long as before. If you include that time, whole answers in a conversation were 1.6 times as fast
with `on` and 1.8 times with `extreme`, and the summary 1.3 and 1.4 times. That is for answers of the same length; with
thinking, `extreme` [writes more](#turbo-mode). Memory peaked at 7.9 GB in these tests.

A word takes 0.27 J with `on` and 0.22 J with `extreme`, down from 0.32. With both turbo mode and the
[steady clock](#how-it-works) off, it takes 0.18. The steady clock is always off on battery, so turbo mode probably costs more
energy there, but that was not measured. Nor was whether the Mac's screen stays as smooth.

The rest of this section is older and was measured without turbo mode.

dotori guesses up to three words ahead and checks them all at once ([how](#how-it-works)). How much faster that is
depends on how easy the text is to guess. The two ways took turns, with other programs open:

| tokens/s | `--draft off` | with guesses | |
|---|---|---|---|
| chat | 17.4 | 23.1 | +33% |
| code | 18.9 | 27.4 | +44% |
| tool calls | 19.0 | 28.2 | +49% |

These runs always took the likeliest word. With the usual sampling the gains were +16%, +26% and +43%, and +32% with thinking.
After a text of 56,000 tokens, an answer in plain English was only 6% faster because fewer guesses were right.

Guessing takes 0.4 to 0.8 GB of memory, which you can save with `--draft off`. In the next table, memory was measured with
guessing on. The speeds are older and were measured with it off:

| | speed with `--draft off` | peak memory |
|---|---|---|
| short questions (chat, code, tool calls), 60 tokens | 24.0 / 22.8 / 20.8 tokens/s | 7.2 GB |
| after a prompt of 2,600 tokens (read in 6.5 s) | 17 tokens/s | 7.7 GB |
| after a prompt of 16,000 tokens (read in 36 s) | 18 tokens/s | 7.9 GB |
| server, 12,000 tokens and then a second question | 18 tokens/s | 8.1 GB |
| a picture of 1,000 x 700 (first word after 3.6 s) | 21 tokens/s | 7.3 GB |
| server, 13,900 tokens, the largest picture and then a second question | 21 tokens/s | 8.1 GB |
| server, a conversation of 48,000 tokens with the largest picture (read in 2 min 5 s) | 19 tokens/s | 8.3 GB |
| the same at 56,000 tokens | 19 tokens/s | 8.8 GB |
| the same at the limit of 64,000 tokens | – | 8.9 GB |

The prompts of 2,600 and 16,000 tokens were measured while the screen kept the GPU busy, which costs about a sixth of
the speed. The speeds in the first four rows were measured with MLX 0.32.5 and everything else with 0.33.0. Other programs were open for
the rows with 48,000 tokens or more.

Long texts now take less memory: at most 8.5 GB up to 64,000 tokens and 9.3 GB up to 128,000. They are also read
faster: 16,000 tokens in 23 s, 64,000 in 1 min 41 s, 128,000 in 3 min 30 s.

The pool of experts always stays the same size. Only the rest grows with the length of the text, and it grows slowly:

![Four bars on a scale of 16 GB, the memory of the Mac. Most memory used: short questions 7.2 GB, after a prompt of 2,600 tokens 7.7 GB, after a prompt of 16,000 tokens 7.9 GB, server at its limit of 64,000 tokens 8.9 GB. In each, 4.5 GB are the pool of experts.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/situations.en.svg)

To measure your own Mac, clone this repository and run:

```bash
export QWEN4_MODEL=<folder of the model>
uv run tools/bench.py 60     # speed
uv run tools/check.py        # are the answers still those of the reference?
```

If you try another Mac, please open an issue with your results.

## How it works

The model has 40 layers with 256 experts each. A token uses 8 in every layer. Most of those were also used a short time
ago, so they are still in memory:

![A field of 10,240 dots, one for each expert: 40 layers down, 256 experts across. All are on the SSD, 18 GB. The 2,543 used last are lit, they are in memory too, 4.5 GB. The brightest are the 8 in every layer that this token uses.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/experts.en.svg)

Without [turbo mode](#turbo-mode), the GPU has to stop at each of the 40 layers to say which experts it needs. The techniques
below keep those stops short, and their numbers were measured without turbo mode. What turbo mode does instead is explained
[further down](#without-stops).

- **A pool of 4.5 GB** holds the 2,543 most recently used experts out of 10,240. Most of what a token needs is there.
- **Guessing one layer ahead.** While one layer runs, dotori guesses which experts the next one will choose and starts reading
  the ones it is sure about. Two in five of the missing experts are already on their way when they are needed. The SSD reads
  54 experts per word this way, compared with 46 without the guesses.
- **Guessing the next words.** The model comes with an extra layer, trained to guess the word after the next. It is right
  7 to 9 times out of 10, and the GPU needs only 1.35 times as long for two words as for one. When the layer is sure, the model
  reads up to three of its guesses together with the last word, and decides for itself what comes after each. At the first guess
  it disagrees with, that guess and everything after it are undone. So guessing changes the speed but not what the model says,
  apart from rounding.
- **No idle GPU.** While the SSD works, the GPU does everything that does not need the experts.
- **Straight into the GPU's memory.** Each expert is one piece in the file, so it can bypass the system's cache and be read
  directly into its place in the pool.
- **A steady clock.** macOS slows the GPU down in the tiny gaps between layers, so a helper thread keeps it busy with a very
  small task. That makes answers about a fifth faster but takes about twice the energy, so it is off on battery. It also rests
  while turbo mode writes, because there are no such gaps then. `Engine(folder, fast_gpu=False)` turns it off.

Here is how they work together in one layer, in a case where 2 of its 8 experts are not in the pool:

![Time lines of the GPU, the pool and the SSD while layer 12 runs, with the five steps that are listed below.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/layer.en.svg)

1. The GPU works through layer 12 until its 8 experts are chosen.
2. The engine looks for them in the pool, and the SSD starts reading the 2 that are missing.
3. Meanwhile the GPU does the work that does not need them: it runs the shared expert, which every token uses, and guesses
   what layer 13 will choose.
4. Guessed experts that are not in the pool are read as well, after the 2 that are needed now.
5. As soon as those 2 arrive, the 8 experts run and layer 13 begins. The guessed ones may still be on their way.

If nothing is missing, the GPU goes straight on, and the guess is checked while it works on the next layer. A long prompt is
read up to 2,048 tokens at a time. That takes nearly every expert, so the whole next layer is read from the SSD while the GPU
works on the current one.

In a long text, each token looks back at no more than 2,052 others, the ones that fit it best. Only these are read from the
stored conversation, so this step takes the same time after 100,000 tokens as after 10,000. Only choosing them takes
longer. From macOS 26.2 on, an M5 does that with its matrix units. Other Macs do it without them. On this Mac that took
2.5 times as long as with them, but still less than half as long as the old way.

A separate part of the model (0.9 GB) looks at pictures. It is read one layer at a time, only when a picture comes in, so a
million pixels need 0.4 GB instead of 1.6, and nothing stays in memory afterwards.

The SSD is only read, never written to.

With `--turbo off --matrices off` the answers are those of the 4-bit model. With the same order of operations, all 108
steps we checked matched Apple's mlx-lm to the last bit. Normally the engine joins some multiplications to be faster and reads
texts of more than 2,048 tokens in its own way. Both change the rounding a little. Over 49,000 tokens of mixed text, the second
changed the loss by -0.0018 ± 0.0024.

It also stores a conversation in 8 bits instead of 16 (`kv_bits`), which saves 0.6 GB at the limit. In a test with 16,000 tokens
that changed the answers no more than rounding does. With `kv_bits` set to 4, a conversation of 64,000 tokens takes at most
8.1 GB instead of 8.4. The wording of answers changes, but 448 of 482 questions were right both ways, and for 240 questions about
details in a text of 35,000 tokens it was 228 against 226. Answers of more than 600 tokens and thinking at `high` were not
compared, so 8 stays the default.

### Turbo mode

Turbo mode makes the words of an answer come faster, and it is on by default. To change it, set `turbo` to `extreme` or `off`
in the [settings](#settings), or write `/turbo extreme` or `/turbo off` in a conversation. While it is on, the frame around the
question says `turbo mode on` or `extreme turbo mode on`. Prompts are read the same way as without it.

| `turbo` | experts for a word | good for |
|---|---|---|
| `off` | 8 | running on battery, where it probably uses the least energy |
| `on` | 8 | everything else, especially thinking and `dotori pi` |
| `extreme` | 5 | short answers without thinking |

**Why there are two:** 5 experts make each word faster, but the model then more often keeps thinking where it could have stopped.
We had it read three of its own earlier thoughts again. At the 11 places where it might have ended, the average probability that it would
was 63% with turbo mode off, 62% with `on` and 39% with `extreme`. So long thoughts get longer. The table shows eight questions
with thinking at `high`, answered only once each, so chance plays a large part:

| | total tokens | total time | not finished after 16,000 tokens |
|---|---|---|---|
| `off` | 14,810 | 9 min 15 s | 0 |
| `on` | 20,234 | 7 min 19 s | 0 |
| `extreme` | 26,555 | 8 min 18 s | 1 |

**What else it costs:** with the setting "Prefer what is here" (`turbo_nearby`), an answer depends a little on what was said before. With `extreme` it also
differs from what the model would say with all 8 experts. In our tests neither made answers worse: of 482 questions without
thinking, `on` got 452 right, `extreme` 444, and the plain 4-bit model 448 ([below](#calibrated-matrices)). Those differences may
be chance. `extreme` put about as many foreign words into Korean answers (4.7 per 1,000 letters, against 5.0 with all 8 experts
and 7.2 in version 0.4.0).

![Two time lines of the GPU while it makes one word. Without turbo mode it stops in every layer between choosing the experts and running 8 of them, and some come from the SSD. With extreme turbo mode it does not stop, runs 5 experts, nearly all of them from memory, and guesses the next words faster. That gives 1.9 to 2.5 times the words a second.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/turbo.en.svg)

The picture shows `extreme`, and its numbers match those in the table. 1 to 4 apply to both modes, and you can switch each one
off in `dotori settings` under "Turbo mode in detail":

| | setting | default | what it does | the answers |
|---|---|---|---|---|
| 1 | `turbo_nonstop` | on | the GPU gets all 40 layers at once and does not stop at each | the same |
| 2 | `turbo_nearby` | on | experts in memory count a little more when a layer chooses, so fewer come from the SSD | a little different |
| 3 | `turbo_short` | on | guesses at the next words come from the 40,960 most common words and all Korean ones | the same |
| 4 | `turbo_trims` | on | the GPU starts sooner, and the next layer's experts are guessed with smaller numbers | the same |
| 5 | `turbo` | on | with `extreme` 5 experts of a layer work on a word. The model was trained with 8, and without the [matrices](#calibrated-matrices) all 8 work | different |

"The same" means apart from rounding. With `turbo_nearby`, an answer also depends a little on what was said before it, because
that decides which experts are in memory. `--turbo-nearby off` prevents that.

### Without stops

In turbo mode the GPU gets all 40 layers of a word at once. When a layer has chosen its experts, the GPU writes their numbers
into memory that it shares with the CPU, and waits there. A thread written in C looks the experts up, has the missing ones read
from the SSD, and writes back where they all are. Nothing has to be handed to the GPU between layers, and Python is not
involved at all.

Apple does not promise that a running GPU sees what the CPU writes in the meantime. So dotori compares both ways once
when it starts, and only uses this one if they agree to the last bit. At each layer the GPU waits about 50 ms at most.
If the thread's reply takes longer, the result is thrown away and the word is computed again with stops. After three such words in a row, dotori goes back to stopping
at each layer and tells you.

With `uvx` and `uv add` the C part comes precompiled. Installing from source needs a compiler (`xcode-select --install`). Without
one, the rest of turbo mode still works.

### Calibrated matrices

dotori also downloads a file (1.6 GB) with more accurate versions of the matrices that every word uses. It uses them instead of
the model's own, with and without turbo mode. They were rounded to 4 bits again from Qwen's original, this time so that the
errors cancel out on real texts. In extreme turbo mode they make up for much of what is lost by using fewer than 8 experts. With
5 experts, these tests came out about the same:

| | `--turbo off --matrices off` | `--turbo extreme` |
|---|---|---|
| maths in English and Korean, and Python: 482 questions | 448 right | 444 right |
| the 300 of these in Korean | 274 | 268 |
| loss on 24,000 words of text it did not write (nats per word, lower is better) | 1.72 | 1.57 |
| tool calls, 44, without and with thinking | 42, 44 | 40, 44 |
| questions about 40 simple pictures | 32 | 34 |
| facts found again in 40,000 tokens | 10 of 10 | 10 of 10 |

The differences in the number of right answers may be chance (p = 0.5, and 0.2 for the Korean ones).

If you set `matrices` to `off`, the file is not used and all 8 experts run. If you use your own model folder (`--model`), dotori
cannot know whether the matrices belong to that model. If it is this model, download the file and pass its path with `--matrices`:

```bash
uvx hf download sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac matrices.safetensors --revision matrices --local-dir .
dotori --model ~/models/qwen4 --matrices matrices.safetensors
```

## What it cannot do yet

- Videos.
- More than one answer at a time.
- Conversations above 128,000 tokens have not been tried. At 128,000 tokens it takes 9.3 GB. An earlier version took 9.8 GB with
  `pool_gb` 4, and on a 16 GB Mac where other programs were busy it had to swap: reading slowed down from 380 to 70 tokens/s.

## Thanks

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) for the model, and
  [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) for its 4-bit conversion
- Apple's [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm)
- [Textual](https://github.com/Textualize/textual), which draws the screens
- [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer), which gave us the idea of streaming experts from the SSD

The code is under the [MIT licence](https://github.com/sciencemj/dotori/blob/main/LICENSE); the model is under Apache 2.0. This is not an official Qwen project.
