# qwen4-on-ssd

**Qwen4-35B-A3B**를 Apple Silicon Mac에서 **메모리 약 6.5GB**로 돌립니다. 속도는 초당 20~25토큰입니다.

[English](README.md) · [Hugging Face 모델](https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-on-ssd)

이 모델은 4비트로 줄여도 31GB라 대부분의 Mac 메모리에 들어가지 않습니다. 하지만 토큰 하나를 만들 때 층마다 전문가
256개 중 8개만 씁니다. 그래서 전문가는 SSD에 두고 최근에 쓴 것만 메모리에 둡니다.

## 써 보기

Apple Silicon Mac, 메모리 16GB, 빈 디스크 32GB, [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uvx --from git+https://github.com/sciencemj/qwen4-on-ssd qwen4-on-ssd
```

처음 한 번 모델을 받습니다(31GB, `~/.cache/huggingface`). 그다음부터는 몇 초 안에 켜집니다.

```bash
qwen4-on-ssd "하늘은 왜 파래?"           # 질문 하나
qwen4-on-ssd --think off                # 생각하지 않고 바로 답하기: off, low(기본), high, xhigh
qwen4-on-ssd --model ~/models/qwen4     # 직접 받은 모델 폴더
```

파이썬에서 쓰는 방법은 [영어 문서](README.md#try-it)에 있습니다.

## 속도

Mac 한 대(M5 16GB, 전원 연결, MLX 0.32.5)에서 잰 값입니다. 다른 칩이나 더 느린 SSD에서는 아직 재지 않았습니다.

| | 속도 | 최대 메모리 |
|---|---|---|
| 짧은 질문(대화, 코드, 도구 호출), 60토큰 | 24.0 / 22.8 / 20.8 tok/s | 6.5GB |
| 2,600토큰 입력 뒤(읽는 데 6.5초) | 17 tok/s | 7.2GB |
| 16,000토큰 입력 뒤(읽는 데 36초) | 18 tok/s | 7.6GB |

긴 입력 두 개는 화면이 GPU를 쓰는 중에 재서 약 6분의 1 느리게 나온 값입니다.

내 Mac에서 재려면 이 저장소를 받아 실행합니다. 결과를 이슈로 알려 주시면 고맙겠습니다.

```bash
export QWEN4_MODEL=<모델 폴더>
uv run tools/bench.py 60     # 속도
uv run tools/check.py        # 답이 기준과 같은지
```

## 빠른 이유

- **4.5GB 풀:** 전문가 10,240개 중 최근에 쓴 2,543개를 메모리에 둡니다. 필요한 것은 대부분 여기에 있습니다.
- **한 층 앞 예측:** 한 층을 계산하는 동안 다음 층이 고를 전문가를 예측해 미리 읽습니다. 메모리에 없던 것의 절반쯤을 맞힙니다.
- **쉬지 않는 GPU:** SSD를 읽는 동안 GPU는 전문가가 필요 없는 계산을 먼저 합니다.
- **GPU 메모리로 바로 읽기:** 전문가 하나가 파일에서 한 덩어리라, 시스템 캐시를 거치지 않고 풀의 제자리에 바로 읽습니다.
- **떨어지지 않는 클럭:** 층 사이의 짧은 틈에 macOS가 GPU를 늦춥니다. 도우미 스레드가 아주 작은 일을 계속 넣어 막습니다.
  답이 약 5분의 1 빨라지고 전기는 두 배쯤 써서, 배터리로 쓸 때는 켜지 않습니다. `Engine(folder, fast_gpu=False)`로 끕니다.

SSD는 읽기만 하고 쓰지 않습니다.

## 아직 안 되는 것

- 사진 읽기, 여러 단어 미리 찍기(MTP). 두 가지에 필요한 가중치는 모델 저장소에 이미 들어 있습니다.
- 동시에 여러 대화. 서버 기능도 없습니다.
- 16,000토큰보다 긴 입력은 재지 않았습니다. 길수록 메모리를 더 씁니다.

코드는 [MIT](LICENSE), 모델은 Apache 2.0입니다. Qwen의 공식 프로젝트가 아닙니다. 도움받은 프로젝트는
[영어 문서](README.md#thanks)에 적었습니다.
