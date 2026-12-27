<p align="center"><img src="https://raw.githubusercontent.com/sciencemj/dotori/main/assets/acorn.svg" width="160" height="160" alt="A pixel-art acorn"></p>

<h1 align="center">dotori</h1>

<p align="center">
  <a href="https://pypi.org/project/dotori/"><img src="https://img.shields.io/pypi/v/dotori?color=cf8233" alt="PyPI version"></a>
  <a href="https://pypi.org/project/dotori/"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white" alt="Python 3.12+"></a>
  <img src="https://img.shields.io/badge/Mac-Apple%20Silicon-241c17?logo=apple&logoColor=white" alt="Mac with Apple Silicon">
  <a href="https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac"><img src="https://img.shields.io/badge/Hugging%20Face-Qwen4--35B--A3B-ffd21e?logo=huggingface&logoColor=ffd21e" alt="Model on Hugging Face"></a>
  <a href="https://github.com/sciencemj/dotori/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/dotori?color=7d9a4a" alt="MIT licence"></a>
</p>

*Dotori* (도토리) is Korean for acorn. A squirrel buries its acorns and digs up only the ones it needs; this engine does
that with the experts of a large model. **D**isk-**O**ffloaded **T**ransformer, **O**n-demand **R**outed **I**nference.

Run **Qwen4-35B-A3B** on an Apple Silicon Mac in **about 7.2 GB of memory**, at about 40 to 50 tokens a second.

[한국어](https://github.com/sciencemj/dotori/blob/main/README.ko.md) · [Model on Hugging Face](https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac)

In 4 bits the model is 31 GB, too big for the memory of most Macs. But for each token it uses only 8 of the 256
experts in every layer. This engine leaves the experts on the SSD and keeps only those used last in memory.

![Two bars, one block for each GB. On the SSD: the whole model, 31 GB, of which 18 GB are its 10,240 experts. In memory, for a short question: 7.2 of the Mac's 16 GB, of which 4.5 GB are the 2,543 experts used last.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/memory.en.svg)

## Try it

You need a Mac with Apple Silicon, 16 GB of memory, 35 GB of free disk space and [uv](https://docs.astral.sh/uv/).

```bash
uvx dotori
```

The first start asks a few things step by step: whether to download the model (34 GB, into `~/.cache/huggingface`) or use a
folder you have, how much memory it may take, how long a conversation may get, how long it thinks, and which
[turbo mode](#turbo-mode) to use. After that it is ready in a few seconds.

```bash
dotori "Why is the sky blue?"     # one question
dotori --think off                # answer at once: off, low, high (default), xhigh
dotori --model ~/models/qwen4     # a folder you downloaded yourself
dotori serve                      # a server with an OpenAI-style API, see below
dotori pi                         # the coding agent pi with this model, see below
dotori settings                   # a screen to change the settings for good
dotori setup                      # the first questions again, step by step
```

`dotori` alone opens a conversation on a screen of its own. Enter sends, Ctrl-J starts a new line, Esc stops an answer, ↑
brings back the last question and `/exit` or Ctrl-D ends; the conversation then stays in the terminal. The thoughts of the
model fold away once it answers. The line at the bottom is what the engine does right now: a column for each of the 40 layers,
as high as it has experts in memory, and bright where one was just fetched from the SSD. The two numbers beside it are the
experts in memory (`acorns`) and how many each token of the answer needed from the SSD on average (`dug up a word`). While
it answers, the speed stands below the text. Given a question, or in a pipe, dotori only prints text.

In a window of at least 110 columns and 30 lines a squirrel sits beside the conversation and shows what the model is at: it
reads a longer question in a book, has a thought bubble while the model thinks, digs while many experts come from the SSD,
eats while most are in memory, and jumps when the answer is done. `squirrel` set to `off` in the settings takes it away, and
then it takes no work either.

`/clear` starts a new conversation, and `/continue` lists the last 20 to go on with one, also after dotori was closed.
Conversations are kept on your Mac in `~/.local/state/dotori/conversations`, one file each that only you can read. dotori does
not delete them; delete those you do not want to keep. A single question and scripts leave none.

The model sees what it thought before its earlier answers, as Qwen recommends. That fills a conversation sooner. When the
room gets short, the oldest thoughts are left out first; `keep_thoughts` set to `off` leaves out all of them.

In a conversation `/think high` changes how long it thinks from the next answer on, and `/think` shows it. After such a
change the next question reads the whole conversation again. `/turbo on`, `/turbo extreme` and `/turbo off` switch [turbo mode](#turbo-mode)
for this conversation, and `/turbo` shows it. `/settings` opens the settings and Esc goes back to the
conversation. Thinking, context length, sampling and turbo mode then count from the next answer on, the rest from the next
start on.

Ask for a drawing as SVG, and the picture appears on that screen while the model writes it; its code folds away below. macOS
paints it, without scripts, files or web addresses that the code may name. A letter holds two pixels, so thin lines and
small text get blurred: `/open` shows the last drawing sharp in your browser, and says where its file is.

### Pictures

```bash
uvx "dotori[pictures]" --picture receipt.jpg "What was the most expensive?"
```

In a conversation write `/picture receipt.jpg What was the most expensive?`; a file can be dropped on the terminal for
its name, and a web address (`https://...`) works in its place. The first picture downloads 0.9 GB more. JPEG, PNG, WebP,
HEIC (photos of an iPhone) and GIF work, of a GIF the first image. A picture takes up to 2,048 tokens: larger ones than
about 1,440 x 1,440 pixels are made smaller first.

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

An answer can get into repeating itself without end. `dotori.lm.Repeats` notices it, also in a loop of mlx-lm:

```python
from dotori.lm import Repeats, other_than

repeats, said = Repeats(tokenizer.get_vocab()), []
for token in engine.stream(ids):
    said.append(token)
    if repeats.add(token):  # may be wrong with tables or data of many equal lines
        break  # repeats.start: how many tokens of `said` came before what it repeats
```

To write anew from there, call `engine.stream` with a new state, `[*ids, *said[:repeats.start]]` and
`processors=[other_than([said[repeats.start]], len(ids) + repeats.start)]`: then it does not begin with the same word again.

`Engine(folder, turbo=Turbo())`, with `from dotori.turbo import Turbo`, turns [turbo mode](#turbo-mode) on; from Python it is
off otherwise. `Turbo(experts=5)` is extreme turbo mode, if `Engine` also gets a file of `matrices`. `dotori.pictures` shows at its top how a picture gets into `ids`.

## A server for your programs

`dotori serve` answers at `http://127.0.0.1:8435/v1` like OpenAI's chat API, so most programs that use OpenAI only
need this base URL. Any model name and any API key will do.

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

- **What it can do:** `GET /v1/models` and `POST /v1/chat/completions`, also with `stream`, `tools`, `tool_choice`, `stop`,
  `temperature`, `top_p`, `max_tokens` and `reasoning_effort` (`none`, `low`, `high`, `xhigh`; `minimal` counts as `low`,
  `medium` as `high`, `max` as `xhigh`). The model's thoughts come apart from the answer, in `reasoning_content`.
- **Pictures,** with `dotori[pictures]`: as `image_url` parts of the user that hold the file itself
  (`data:image/jpeg;base64,...`), in requests of up to 16 MB. Web addresses are refused unless you set `web_pictures` to
  `on`: then whoever may use the server decides which addresses this Mac visits. It never visits those of your own
  network, and the pictures of a request may have 32 MB and take 60 seconds together.
- **Turbo mode:** `GET /v1/turbo` says whether it is on, and `POST /v1/turbo` with `{"turbo": "on"}`, `"extreme"` or `"off"` switches it
  from the next answer on, for everyone who uses the server and until it ends.
- **What it refuses:** videos, sound, `n` above 1, `response_format` (JSON mode), penalties and `logprobs`.
- **How it chooses words:** as Qwen recommends, with temperature 1.0 and `top_p` 0.95, or 0.7 and 0.8 when it does not
  think. What a request or your settings say goes first.
- **No stray Chinese.** Qwen slips single Chinese words into answers in other languages. Here Chinese or Japanese may
  only begin where the model is sure of it, so translations and the characters of names still work. It cut the
  Korean answers with such a word from 9 of 21 to 1 of 19, and with thinking from 6 of 8 to 1 of 10. When you write Chinese or Japanese yourself, it is off.
- **Less stray English in Korean.** Single English words slip into Korean answers the same way: unlikely words that are
  chosen by chance now and then, so mostly in long answers. When you write Korean, words less likely than 10% are not
  chosen, unless all are. In long answers it cut such words from 8.9 to 1.8 in 1,000 tokens. `floor` in the settings
  changes the 10%; 0 turns it off.
- **No endless repetition.** An answer that only repeats itself is ended, with `length` as its `finish_reason`. A
  conversation asks you instead: write on anew from before it, let it go on, or end the answer. `repeats` in the settings
  turns this off.
- **One answer at a time.** Up to 8 more requests wait. A program that closes its connection stops its answer.
- **Long conversations stay quick.** What was read of the last ones is kept, so only what is new is read. A conversation may
  have up to 64,000 tokens with the answer, which takes about 8.6 GB of memory in all; [`context`](#settings) changes that. An
  answer is also cut at `max_tokens` of the settings, even if a request asks for more.
- **Only this Mac can reach it,** and web pages cannot. For other machines set `host` and an `api_key`; the connection is
  not encrypted.

## The coding agent pi

[pi](https://pi.dev) reads, writes and runs code in the folder where you start it. With pi installed, one command opens the
model and starts pi with it:

```bash
dotori pi
dotori --turbo on pi --continue   # before `pi`: flags of dotori; behind it: options and questions for pi
```

The model is there as long as pi runs. If a `dotori serve` runs already, pi uses that one and leaves it running. A
conversation may get 128,000 tokens long here, which takes up to 9.4 GB of memory; another `context` in the
[settings](#settings), or `dotori --context 64000 pi`, goes before that. How long the model thinks comes from the settings
too, and `/thinking` in pi changes it. `/turbo on`, `/turbo extreme` and `/turbo off` switch [turbo mode](#turbo-mode) from the next answer on, and `/turbo` shows it; while
it is on, the bottom of the screen says so. The files of pi stay as they are, so pi by itself does not know this model: go on with an earlier session by
`dotori pi --session ...` or `dotori pi --continue`. What the server has to say is in `~/.local/state/dotori/pi.log`. Pictures
need `dotori[pictures]`. pi sums up a conversation when less than 16,000 tokens are left (`compaction.reserveTokens` in its own settings), so keep `context` well above that.

To have the model in pi's own list instead, start `dotori serve` yourself and add this to `~/.pi/agent/models.json`. Then
choose it with `/model`. There is no `/turbo` then. `contextWindow` is the `context` of dotori, and `apiKey` its `api_key` if you set one:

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

`dotori settings` opens a screen where the arrow keys and Enter change the model folder, memory, thinking, sampling
and the server; beside each stands what it is for. It remembers them in `~/.config/dotori/settings.json`, which only you can read. A flag such as
`--think high` or `--port 9000` goes before the file, for one run; `dotori --help` lists them all.

How long a conversation may get is up to you: set `context`, in tokens. The screen shows how much memory your settings
will take, already while you type, and warns when that is too much for your Mac:

| `context` | 8,000 | 16,000 | 32,000 | 64,000 (default) | 80,000 | 128,000 |
|---|---|---|---|---|---|---|
| most memory | 7.9 GB | 8.0 GB | 8.2 GB | 8.6 GB | 8.8 GB | 9.4 GB |

With `draft` off it is 0.5 GB less, and `pool_gb` counts one to one.

`serve`, `settings` and `setup` are commands only as a single word: to ask the model about one, add a word or a question mark.
`pi` is one whenever it is the first word: put a question that begins with it in quotes.

## How fast

Measured on one Mac: a 14-inch MacBook Pro with M5 (10 GPU cores), 16 GB of memory and an SSD of 512 GB, on power. The speed
depends on the SSD and the memory: here the SSD gives about 7 GB/s when it reads experts, and the memory 153 GB/s by Apple's
[specifications](https://support.apple.com/en-us/125405). Expect less from a Mac where they are slower; no other Mac was
tried yet.

The two [turbo modes](#turbo-mode) against `--turbo off`, all with the [calibrated matrices](#calibrated-matrices). Three rounds in
turns, with other programs open:

| tokens/s | `off` | `on` | `extreme` |
|---|---|---|---|
| chat, the likeliest words | 26.2 | 47.3 | 49.6 |
| code, the same | 29.6 | 50.3 | 58.1 |
| tool calls, the same | 28.1 | 50.3 | 69.9 |
| conversation with `--think low`, chooses freely | 25.8 | 45.4 | 54.1 |
| summary of a text of 8,000 tokens | 22.8 | 40.0 | 45.6 |

Reading a question takes as long as before. With it, whole answers in a conversation came 1.6 times as fast with `on` and 1.8 times with
`extreme`, and the summary 1.3 and 1.4 times. That is for answers of the same length: with thinking, `extreme` [writes
more](#turbo-mode). The most memory was 7.9 GB in all of this. A word takes 0.27 J with `on` and 0.22 J with `extreme` instead of 0.32.
Without turbo mode and without the [steady clock](#how-it-works), which rests on battery, it takes 0.18: so on battery turbo
mode probably costs more energy, but that was not measured there. Whether the screen of the Mac stays
as smooth was not measured.

All that follows is older and without turbo mode.

dotori guesses up to three words ahead and checks them all at once ([how](#how-it-works)). How much faster that is
depends on how easy the text is to guess. Both ways took turns, with other programs open:

| tokens/s | `--draft off` | with guesses | |
|---|---|---|---|
| chat | 17.4 | 23.1 | +33% |
| code | 18.9 | 27.4 | +44% |
| tool calls | 19.0 | 28.2 | +49% |

These always took the likeliest word. With the usual sampling it was +16%, +26% and +43%, and +32% with thinking. After a
text of 56,000 tokens an answer in plain English was only 6% faster: fewer guesses were right.

The guesses take 0.4 to 0.8 GB, which `--draft off` saves. The memory in this table is with them. The speed is older and
without them:

| | speed with `--draft off` | most memory |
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
the speed, and the first four speeds with MLX 0.32.5. All else is from MLX 0.33.0, the rows with 48,000 tokens or more
with other programs open. Since then long texts take less memory: at most 8.5 GB up to 64,000 tokens and 9.3 GB up to 128,000.
They are read faster too: 16,000 tokens in 23 s, 64,000 in 1 min 41 s, 128,000 in 3 min 30 s.

The pool of experts always has the same size. What grows with the length of the text is the rest, and only slowly:

![Four bars on a scale of 16 GB, the memory of the Mac. Most memory used: short questions 7.2 GB, after a prompt of 2,600 tokens 7.7 GB, after a prompt of 16,000 tokens 7.9 GB, server at its limit of 64,000 tokens 8.9 GB. In each, 4.5 GB are the pool of experts.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/situations.en.svg)

To measure your own Mac, clone this repository and run:

```bash
export QWEN4_MODEL=<folder of the model>
uv run tools/bench.py 60     # speed
uv run tools/check.py        # are the answers still those of the reference?
```

Results from other Macs are welcome as an issue.

## How it works

The model has 40 layers with 256 experts each. A token uses 8 in every layer, and most of those were used a short time
ago, so they are still in memory:

![A field of 10,240 dots, one for each expert: 40 layers down, 256 experts across. All are on the SSD, 18 GB. The 2,543 used last are lit, they are in memory too, 4.5 GB. The brightest are the 8 in every layer that this token uses.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/experts.en.svg)

Without [turbo mode](#turbo-mode) the GPU has to stop at each of the 40 layers to say which experts it needs. These things keep
that short; [below](#without-stops) is what turbo mode does instead. The numbers are from without it:

- **A pool of 4.5 GB** holds the 2,543 experts used last, out of 10,240. Most of what a token needs is there.
- **Guessing one layer ahead.** While a layer runs, the choice of the next one is guessed, and what is clear of it is
  read. Two in five of the missing experts are already on their way when they are asked for. For a word the SSD reads
  54 experts, 46 without the guesses.
- **Guessing the next words.** The model comes with one more layer, trained to guess the word after the next. Its
  guesses are right 7 to 9 times out of 10, and for two words the GPU needs only 1.35 times as long as for one. When the
  layer is sure, the model reads its guesses, up to three, together with the last word, and says itself what comes after
  each. The first guess it does not agree with is taken back with all behind it. So the guesses change the speed, not
  what the model says, apart from rounding.
- **No idle GPU.** While the SSD works, the GPU does everything that does not need the experts.
- **Straight into the GPU's memory.** Each expert is one piece in the file, and is read past the system's cache right
  into its place in the pool.
- **A steady clock.** macOS slows the GPU down in the tiny gaps between two layers. A helper thread keeps it busy with
  a very small task. That makes answers about a fifth faster and takes about twice the energy, so it rests on battery,
  and while turbo mode writes, which has no such gaps.
  `Engine(folder, fast_gpu=False)` turns it off.

This is how they play together in one layer, here when 2 of its 8 experts are not in the pool:

![Time lines of the GPU, the pool and the SSD while layer 12 runs, with the five steps that are listed below.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/layer.en.svg)

1. The GPU works through layer 12 until its 8 experts are chosen.
2. The engine looks for them in the pool. The SSD starts to read the 2 that are missing.
3. Meanwhile the GPU does what does not need them: the shared expert, which every token uses, and a guess of what
   layer 13 will choose.
4. What the pool lacks of the guess is read as well, behind the 2 that are needed now.
5. As soon as those 2 are there, the 8 experts run and layer 13 begins. The guess may still be on its way.

If nothing is missing, the GPU goes straight on, and the guess is looked at while it works on the next layer. A long
prompt is read up to 2,048 tokens at a time. That takes nearly every expert, so the whole next layer is read while the
GPU works on this one.

In a long text each token looks back at 2,052 others at most, those that fit it best. Only these are read from the memory of the
conversation, so this step takes the same time after 100,000 tokens as after 10,000; only choosing them takes
longer. An M5 does that with its matrix units, from macOS 26.2 on. Other Macs do it without them, which on this Mac took
2.5 times as long as with them, but less than half as long as before.

Pictures are seen by a part of the model of its own, 0.9 GB. It is read one layer at a time, just when a picture comes,
so it needs 0.4 GB for a million pixels instead of 1.6 and nothing afterwards.

The SSD is only read, never written to.

With `--turbo off --matrices off` the answers are those of the 4-bit model: with the same order of operations, all 108 checked steps were equal to Apple's
mlx-lm to the last bit. The engine normally joins some multiplications to be faster, and reads texts of more than 2,048 tokens in
its own way. Both change the rounding a little; over 49,000 tokens of mixed text the second changed the loss by -0.0018 ± 0.0024.
It also remembers a conversation in 8 bits instead of 16 (`kv_bits`), which saves 0.6 GB at the limit. In a test with
16,000 tokens that changed the answers no more than the rounding does.
With `kv_bits` 4 a conversation of 64,000 tokens takes at most 8.1 GB instead of 8.4. The wording of answers changes, but 448 of 482
questions were right both ways, and 228 against 226 of 240 about details in a text of 35,000 tokens. Answers of more than 600 tokens and
thinking at `high` were not compared, so 8 stays the default.

### Turbo mode

It makes the words of an answer come faster, and is on by default. Set `turbo` to `extreme` or `off` in the
[settings](#settings), or write `/turbo extreme` or `/turbo off` in a conversation. The frame around the question then says
`turbo mode on` or `extreme turbo mode on`. Prompts are read as without it.

| `turbo` | experts for a word | good for |
|---|---|---|
| `off` | 8 | on battery, where it probably takes the least energy |
| `on` | 8 | all else, above all with thinking and with `dotori pi` |
| `extreme` | 5 | short answers without thinking |

**Why there are two:** 5 experts make each word faster, but the model then goes on more often where a thought could end. We had it
read three of its own thoughts again: at the 11 places where it might have ended, the chance that it does was 63% with turbo mode off,
62% with `on` and 39% with `extreme`. So long thoughts get longer. Eight questions with thinking at `high`, one answer each, so chance
has a large part in it:

| | tokens in all | time in all | not finished after 16,000 tokens |
|---|---|---|---|
| `off` | 14,810 | 9 min 15 s | 0 |
| `on` | 20,234 | 7 min 19 s | 0 |
| `extreme` | 26,555 | 8 min 18 s | 1 |

**What else it costs:** with "Prefer what is here" an answer depends a little on what was said before. With `extreme` it is
also no longer what the model with all 8 experts would say. In our tests neither made answers worse: of 482 questions without
thinking `on` got 452 right, `extreme` 444, and the plain 4-bit model 448 ([below](#calibrated-matrices)); that may all be chance. `extreme` put about as many foreign words into Korean answers (4.7 in
1,000 letters, against 5.0 with all 8 experts and 7.2 in version 0.4.0).

![Two time lines of the GPU while it makes one word. Without turbo mode it stops in every layer between choosing the experts and running 8 of them, and some come from the SSD. With extreme turbo mode it does not stop, runs 5 experts, nearly all of them from memory, and guesses the next words faster. That gives 1.9 to 2.5 times the words a second.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/turbo.en.svg)

The picture shows `extreme`. Its numbers are those of the table. 1 to 4 count in both modes, and `dotori settings` has a
switch for each under "Turbo mode in detail":

| | setting | default | what it does | the answers |
|---|---|---|---|---|
| 1 | `turbo_nonstop` | on | the GPU gets all 40 layers at once and does not stop at each | the same |
| 2 | `turbo_nearby` | on | experts in memory count a little more when a layer chooses, so fewer come from the SSD | a little different |
| 3 | `turbo_short` | on | guesses at the next words come from the 40,960 most common words and all Korean ones | the same |
| 4 | `turbo_trims` | on | the GPU starts sooner, and the next layer's experts are guessed with smaller numbers | the same |
| 5 | `turbo` | on | with `extreme` 5 experts of a layer work on a word. The model was trained with 8, and without the [matrices](#calibrated-matrices) all 8 work | different |

"The same" is apart from rounding. With `turbo_nearby` an answer also depends a little on what was said before it, because that
decides which experts are in memory. With `--turbo-nearby off` it does not.

### Without stops

In turbo mode the GPU gets all 40 layers of a word at once. Where a layer has chosen its experts, the GPU writes their numbers
into memory that it shares with the CPU, and waits there. A thread written in C looks for them, has the missing ones read,
and writes back where they are. So nothing has to be handed to the GPU between two layers, and Python is not
asked at all.

Apple does not promise that a GPU at work sees what the CPU writes meanwhile. So dotori compares both ways once when
it starts, and uses this one only if they agree to the last bit. The GPU waits about 50 ms at most; if an answer takes longer, the
result is thrown away and the word is made again with stops. After three such words in a row dotori goes on with stops and says so.

`uvx` and `uv add` bring the C part ready made. From the source it needs a compiler (`xcode-select --install`); without one the
rest of turbo mode works.

### Calibrated matrices

dotori also downloads a file with better versions of the matrices that every word uses, 1.6 GB, and takes them instead of
those of the model, with and without turbo mode. They were rounded to 4 bits once more from
Qwen's original, this time so that the errors cancel out on real texts. In extreme turbo mode they make up for
much of what fewer than 8 experts cost. With 5 experts these tests came out about the same:

| | `--turbo off --matrices off` | `--turbo extreme` |
|---|---|---|
| maths in English and Korean, and Python: 482 questions | 448 right | 444 right |
| of these 300 in Korean | 274 | 268 |
| surprise at 24,000 words it did not write (nats a word, less is better) | 1.72 | 1.57 |
| tool calls, 44, without and with thinking | 42, 44 | 40, 44 |
| questions about 40 simple pictures | 32 | 34 |
| facts found again in 40,000 tokens | 10 of 10 | 10 of 10 |

The differences in the questions may be chance (p = 0.5, and 0.2 for the Korean ones).

`matrices` set to `off` leaves the file out; then 8 experts run. With a model folder of your own (`--model`) dotori cannot know
whether the matrices belong to it: if it holds this model, download the file and name it.

```bash
uvx hf download sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac matrices.safetensors --revision matrices --local-dir .
dotori --model ~/models/qwen4 --matrices matrices.safetensors
```

## What it cannot do yet

- Videos.
- More than one answer at a time.
- Conversations above 128,000 tokens were not tried. That long it takes 9.3 GB. An earlier version took 9.8 GB with `pool_gb` 4,
  and a Mac with 16 GB where other programs were busy had to swap: reading slowed down from 380 to 70 tokens/s.

## Thanks

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) for the model, and
  [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) for its 4-bit conversion
- Apple's [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm)
- [Textual](https://github.com/Textualize/textual), which draws the screens
- [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer), which gave the idea to stream experts from the SSD

The code is under the [MIT licence](https://github.com/sciencemj/dotori/blob/main/LICENSE); the model is under Apache 2.0. This is not an official Qwen project.
