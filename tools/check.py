"""Does the engine still say the same? Compared with reference.json: for each prompt the first tokens, the log-probability
of the 32 likeliest words at every step, and a hash of all of them.   run.sh check.py [case ...]

reference.json was written by `check.py write` with an engine that agreed to the last bit with Apple's mlx-lm (all 108
steps of 9 prompts, mlx 0.32.3, 2026-12-25; for that the joined matrices had to be multiplied one by one). Another MLX
version rounds differently, and in 16 bits that is enough to move a probability by a few tenths, now and then more."""

import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_tokenizer

from dotori.engine import Engine
from bench import MODEL, PROMPTS

TOP, STEPS = 32, 12
file = Path(__file__).parent / "reference.json"


def cases() -> dict[str, list[int]]:
    tok = load_tokenizer(MODEL)
    lines = [f"Item {i}: shelf {i * 37 % 101}, {('red', 'green', 'blue')[i % 3]} box, weight {i * 53 % 997} grams.\n" for i in range(1, 200)]
    texts = PROMPTS | {
        "table": "".join(lines[:10]) + "Which box is the heaviest?",  # read in one piece at a desk
        "long": "".join(lines[:110]) + "On which shelf is item 97?",  # more than 2,048 tokens: attention over a choice of blocks
    }
    return {k: tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, enable_thinking=False) for k, t in texts.items()}


def steps(engine: Engine, ids: list[int], tokens: list[int] | None):
    """The log-probabilities after the prompt and after each of `tokens` (or of the likeliest ones)."""
    state = engine.state()
    for i in range(0, len(ids) - 1, 2048):
        engine.read(ids[i : min(i + 2048, len(ids) - 1)], state, answer=False)
    token = ids[-1]
    for k in range(STEPS):
        out = engine.read([token], state)[:, -1]
        p = np.array((out - mx.logsumexp(out, axis=-1, keepdims=True)).astype(mx.float32)).ravel()
        token = tokens[k] if tokens else int(p.argmax())
        yield p


engine, sha = Engine(MODEL, kv_bits=16), lambda p: hashlib.sha256(p.tobytes()).hexdigest()
if sys.argv[1:] == ["write"]:
    out = []
    for name, ids in cases().items():
        kept = list(steps(engine, ids, None))
        tops = [np.argsort(-p, kind="stable")[:TOP] for p in kept]  # stable: of equal ones the same first as argmax
        out.append({"id": name, "prompt_ids": ids, "tokens": [int(t[0]) for t in tops], "sha256": [sha(p) for p in kept],
                    "top": [[t.tolist(), [round(float(x), 4) for x in p[t]]] for t, p in zip(tops, kept)]})  # fmt: skip
    file.write_text(json.dumps({"mlx": mx.__version__, "chip": mx.device_info()["device_name"], "cases": out}))
    sys.exit(f"{file.name}: {len(out)} cases, {file.stat().st_size // 1000} KB")
reference = json.loads(file.read_text())
print(f"mlx {mx.__version__}, the reference was made with {reference['mlx']} on {reference['chip']}")
bits = total = 0
for case in reference["cases"]:
    if sys.argv[1:] and case["id"] not in sys.argv[1:]:
        continue
    kept = list(steps(engine, case["prompt_ids"], case["tokens"]))
    same = sum(sha(p) == h for p, h in zip(kept, case["sha256"]))
    far = [float(np.abs(p[t] - np.array(v)).max()) for p, (t, v) in zip(kept, case["top"])]
    behind = [float(p.max() - p[t]) for p, t in zip(kept, case["tokens"])]
    bits, total = bits + same, total + len(kept)
    print(f"{case['id']:6s} {len(case['prompt_ids']):5d} tokens: {same:2d} of {len(kept)} the same to the last bit; a likely word moved by up to {max(far):.2f}, the same first word {sum(b == 0 for b in behind)} times", flush=True)  # fmt: skip
print(f"{bits} of {total} the same to the last bit, MLX peak {mx.get_peak_memory() / 1e9:.2f} GB")
