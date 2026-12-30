"""How many experts do the words of a pass share?   run.sh overlap.py [words]
A kernel that reads such an expert once pays from about 20% on. Real answers with the drafts and the
rule for experts in memory (`nearby`); only the GPU stops at each layer, so that Python sees the choice."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from mlx_lm.utils import load_tokenizer

from bench import MODEL, PROMPTS
from dotori.engine import Engine
from dotori.turbo import Turbo

count = int(sys.argv[1]) if len(sys.argv) > 1 else 150
engine, tok = Engine(MODEL, turbo=Turbo(nonstop=False)), load_tokenizer(MODEL)
shared, bring = defaultdict(list), engine.bring


def look(layer, chosen, guess=None):
    if (S := chosen.shape[1]) > 1:
        shared[S].append(1 - len(np.unique(chosen)) / chosen.size)
    return bring(layer, chosen, guess)


engine.bring = look
readme = (Path(__file__).parents[1] / "README.ko.md").read_text()
asks = {name: (text, False) for name, text in PROMPTS.items()}
asks["thinking"] = (PROMPTS["code"], True)
asks["long text"] = (readme + "\n\n위 글을 처음 쓰는 사람에게 설명하듯 풀어서 다시 써 줘.", False)
for name, (text, think) in asks.items():
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=think)
    shared.clear()
    said = sum(1 for _ in engine.stream(ids, count=count))
    by = "   ".join(f"{S} words: {np.mean(v):4.0%} of {8 * S} read again ({len(v) // len(engine.model.L)} passes)" for S, v in sorted(shared.items()))
    print(f"{name:10s} behind {len(ids):6d}, {said} words   {by}", flush=True)
