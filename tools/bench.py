"""How fast are the words, and where does the time go?   run.sh bench.py [words] [attribute=a,b]
With an attribute of the engine (as `guess=True,False` or `turbo=None,Turbo()`) both ways take turns, a whole answer each."""

import os
import sys
import time
from ctypes import CDLL, c_uint64
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load_tokenizer

from dotori.engine import Engine
from dotori.turbo import Turbo

MODEL = Path(os.environ["QWEN4_MODEL"])  # the folder pack.py was run on

PROMPTS = {
    "chat": "기말고사가 2주 남았는데 운영체제, 알고리즘, 선형대수 세 과목을 준비해야 해. 하루 4시간씩 공부할 수 있을 때 현실적인 계획을 짜 줘.",
    "code": "파이썬으로 구간 목록을 받아 겹치는 구간을 합치는 함수를 작성하고, 시간 복잡도와 경계 조건을 설명해 줘.",
    "tools": '다음 요청을 처리할 도구 호출을 JSON 배열로만 답해. 도구: create_task(title, due), create_event(title, start, end), search_notes(query). 요청: "금요일까지 알고리즘 과제 제출이고, 내일 오후 3시부터 4시까지 스터디 있어. 지난번에 적어 둔 DP 메모도 찾아 줘." 오늘은 2026-12-24 목요일.',
}


def peak_gb() -> float:
    raw = (c_uint64 * 64)()
    CDLL(None).proc_pid_rusage(os.getpid(), 4, raw)
    return raw[30] / 1e9


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    what, ways = sys.argv[2].split("=") if len(sys.argv) > 2 else ("", "None")
    engine, tok, texts = Engine(MODEL, turbo=Turbo() if what == "turbo" else None), load_tokenizer(MODEL), {}
    for way in map(eval, ways.split(",")):
        if what == "turbo":
            engine.tune(way)
        elif what:
            setattr(engine, what, way)
        for name, text in PROMPTS.items():
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
            start, out = time.perf_counter(), []
            for token in engine.stream(ids, count=count):
                out.append(token)
                if len(out) == 1:
                    first = time.perf_counter()
                    engine.spent.clear()
            n, took = len(out) - 1, time.perf_counter() - first
            spent = {k: engine.spent[k] / n / (1 if k == "missing" else 1e6) for k in ("gpu", "ssd", "missing")}
            print(f"{what}={way!s:6s} {name:6s} {n / took:5.1f} words/s   {1e3 * took / n:5.1f} ms a word = waiting for GPU {spent['gpu']:4.1f} + SSD {spent['ssd']:4.1f}"
                  f" + rest {1e3 * took / n - spent['gpu'] - spent['ssd']:4.1f}   missing {spent['missing']:4.1f}   first word {first - start:.2f} s for {len(ids)}", flush=True)  # fmt: skip
            if texts.setdefault(name, out) != out:
                print("   not the same words as before!")
    print(f"mlx {mx.__version__}, peak memory of the process {peak_gb():.2f} GB")
