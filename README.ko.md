<p align="center"><img src="https://raw.githubusercontent.com/sciencemj/dotori/main/assets/acorn.svg" width="160" height="160" alt="픽셀로 그린 도토리"></p>

<h1 align="center">dotori</h1>

다람쥐는 도토리를 묻어 두고 필요한 것만 꺼내 먹습니다. 이 엔진은 큰 모델의 전문가를 SSD에 묻어 두고 필요한 것만 꺼내 씁니다.
**D**isk-**O**ffloaded **T**ransformer, **O**n-demand **R**outed **I**nference.

**Qwen4-35B-A3B**를 Apple Silicon Mac에서 **메모리 약 6.5GB**로 돌립니다. 속도는 초당 20~25토큰입니다.

[English](README.md) · [Hugging Face 모델](https://huggingface.co/sciencemj/Qwen4-35B-A3B-4bit-on-ssd)

이 모델은 4비트로 줄여도 31GB라 대부분의 Mac 메모리에 들어가지 않습니다. 하지만 토큰 하나를 만들 때 층마다 전문가
256개 중 8개만 씁니다. 그래서 전문가는 SSD에 두고 최근에 쓴 것만 메모리에 둡니다.

![한 칸이 1GB인 막대 두 개. SSD에는 모델 전체 31GB가 있고 그중 18GB가 전문가 10,240개입니다. 짧은 질문에 답할 때 메모리는 Mac의 16GB 중 6.5GB를 쓰고, 그중 4.5GB가 최근에 쓴 전문가 2,543개입니다.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/memory.ko.svg)

## 써 보기

Apple Silicon Mac, 메모리 16GB, 빈 디스크 32GB, [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uvx dotori
```

처음 한 번 모델을 받습니다(31GB, `~/.cache/huggingface`). 그다음부터는 몇 초 안에 켜집니다.

```bash
dotori "하늘은 왜 파래?"           # 질문 하나
dotori --think off                # 생각하지 않고 바로 답하기: off, low(기본), high, xhigh
dotori --model ~/models/qwen4     # 직접 받은 모델 폴더
dotori serve                      # OpenAI 방식 API 서버(아래 참고)
dotori settings                   # 설정 화면
```

### 사진

```bash
uvx "dotori[pictures]" --picture receipt.jpg "제일 비싼 게 뭐야?"
```

대화 중에는 `/picture receipt.jpg 제일 비싼 게 뭐야?`로 씁니다. 파일을 터미널에 끌어다 놓으면 이름이 들어가고, 파일 대신
인터넷 주소(`https://...`)를 적어도 됩니다. 첫 사진 때 0.9GB를 더 받습니다. JPEG, PNG, WebP, HEIC(아이폰 사진), GIF(첫
장면만)를 읽습니다. 사진 한 장은 2,048토큰까지라, 약 1,440 x 1,440픽셀보다 크면 줄여서 봅니다.

파이썬에서 쓰는 방법은 [영어 문서](README.md#from-python)에 있습니다.

## 다른 프로그램에서 쓰기

`dotori serve`를 켜 두면 `http://127.0.0.1:8435/v1`에서 OpenAI 채팅 API처럼 답합니다. OpenAI를 쓰는 프로그램은 대부분
주소(base URL)만 바꾸면 됩니다. 모델 이름과 API 키는 아무 값이나 됩니다.

```bash
curl http://127.0.0.1:8435/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "하늘은 왜 파래?"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8435/v1", api_key="none")
question = [{"role": "user", "content": "하늘은 왜 파래?"}]
for chunk in client.chat.completions.create(model="qwen4-35b-a3b", messages=question, stream=True):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- **되는 것:** `GET /v1/models`, `POST /v1/chat/completions`. `stream`, `tools`, `tool_choice`, `stop`, `temperature`,
  `top_p`, `max_tokens`, `reasoning_effort`(`none`, `low`, `high`, `xhigh`. `minimal`은 `low`, `medium`은 `high`, `max`는
  `xhigh`로 봅니다)를 받습니다. 모델의 생각은 답과 섞지 않고 `reasoning_content`에 따로 보냅니다.
- **사진:** `dotori[pictures]`로 설치하면 사용자의 `image_url`을 받습니다. 파일 자체를 담아 보내야
  하고(`data:image/jpeg;base64,...`) 요청 하나는 16MB까지입니다. 인터넷 주소는 `web_pictures`를 `on`으로 바꿔야 받습니다.
  켜면 이 Mac이 어느 주소에 접속할지를 서버를 쓰는 쪽이 정하게 됩니다. 집이나 회사 안쪽 주소에는 접속하지 않고, 요청
  하나의 사진은 모두 합쳐 32MB, 60초까지입니다.
- **거절하는 것:** 동영상, 소리, 1보다 큰 `n`, `response_format`(JSON 모드), 페널티, `logprobs`.
- **단어를 고르는 방식:** Qwen이 권하는 값을 씁니다. 생각할 때는 temperature 1.0, `top_p` 0.95, 생각하지 않을 때는 0.7과
  0.8입니다. 요청이나 설정에 값을 적으면 그 값이 먼저입니다.
- **섞여 나오는 중국어 막기:** Qwen은 한국어 답에 한자 낱말을 하나씩 섞을 때가 있습니다. 여기서는 모델이 확신하는
  자리에서만 한자나 일본어를 시작하게 해서, 번역이나 이름의 한자는 그대로 나옵니다. 섞인 한국어 답은 21개 중
  9개에서 19개 중 1개로, 생각을 켰을 때는 8개 중 6개에서 10개 중 1개로 줄었습니다. 질문에 한자나 일본어를 쓰면 이 규칙은 꺼집니다.
  영어 조각은 그대로 섞입니다(한국어 답 셋 중 하나쯤).
- **한 번에 답 하나:** 나머지 요청은 8개까지 기다립니다. 프로그램이 연결을 끊으면 답도 멈춥니다.
- **긴 대화도 빠르게:** 최근 대화에서 읽은 내용을 기억해 두고 새로 붙은 부분만 읽습니다. 입력은 56,000토큰까지
  받습니다(`max_prompt`). 그때 메모리는 모두 8.3GB입니다. 요청이 더 길게 달라고 해도 답은 설정의 `max_tokens`에서
  끊습니다.
- **이 Mac에서만 접속:** 웹 페이지도 쓸 수 없습니다. 다른 기기에서 쓰려면 `host`와 `api_key`를 정하세요. 통신은 암호화하지
  않습니다.

## 설정

`dotori settings`를 실행하면 화살표 키와 Enter로 모델 폴더, 메모리, 생각 정도, 답 고르는 방식, 서버를 바꿀 수 있습니다.
설정은 나만 읽을 수 있는 `~/.config/dotori/settings.json`에 남습니다. `--think high`나 `--port 9000` 같은 옵션은
그 실행에서만 파일보다 먼저 적용됩니다. 전체 목록은 `dotori --help`로 봅니다.

`serve`와 `settings`는 한 단어만 썼을 때 명령입니다. 모델에게 그 단어를 물으려면 물음표나 다른 말을 붙이세요.

## 속도

Mac 한 대(M5 16GB, 전원 연결, MLX 0.32.5)에서 잰 값입니다. 다른 칩이나 더 느린 SSD에서는 아직 재지 않았습니다.

| | 속도 | 최대 메모리 |
|---|---|---|
| 짧은 질문(대화, 코드, 도구 호출), 60토큰 | 24.0 / 22.8 / 20.8 tok/s | 6.5GB |
| 2,600토큰 입력 뒤(읽는 데 6.5초) | 17 tok/s | 7.2GB |
| 16,000토큰 입력 뒤(읽는 데 36초) | 18 tok/s | 7.6GB |
| 서버에서 12,000토큰 입력 뒤 이어서 질문 | 18 tok/s | 7.7GB |
| 1,000 x 700 사진 한 장(첫 단어까지 3.6초) | 21 tok/s | 6.7GB |
| 서버에서 13,900토큰과 가장 큰 사진 입력 뒤 이어서 질문 | 21 tok/s | 7.7GB |
| 서버에서 가장 큰 사진이 든 48,000토큰 대화(읽는 데 2분 5초) | 19 tok/s | 8.1GB |
| 같은 대화가 한도인 56,000토큰일 때 | 19 tok/s | 8.3GB |

2,600토큰과 16,000토큰 입력은 화면이 GPU를 쓰는 중에 재서 약 6분의 1 느리게 나온 값입니다. 사진이 든 줄과
48,000토큰 이상인 줄은 MLX 0.33.0에서 쟀고, 48,000토큰 이상은 다른 프로그램도 켜 둔 채였습니다.

전문가 풀의 크기는 늘 같습니다. 글이 길어지면 나머지만 조금씩 늘어납니다.

![Mac의 메모리 16GB를 기준으로 그린 막대 네 개. 최대 메모리는 짧은 질문 6.5GB, 2,600토큰 입력 뒤 7.2GB, 16,000토큰 입력 뒤 7.6GB, 서버에서 한도인 56,000토큰까지 쓰면 8.3GB입니다. 넷 모두 4.5GB는 전문가 풀입니다.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/situations.ko.svg)

대화는 16비트 대신 8비트로 기억합니다(`kv_bits`). 한도까지 썼을 때 0.6GB가 줄고, 16,000토큰 시험에서 답은 반올림 차이만큼만
달라졌습니다.

내 Mac에서 재려면 이 저장소를 받아 실행합니다. 결과를 이슈로 알려 주시면 고맙겠습니다.

```bash
export QWEN4_MODEL=<모델 폴더>
uv run tools/bench.py 60     # 속도
uv run tools/check.py        # 답이 기준과 같은지
```

## 빠른 이유

이 모델은 층이 40개이고 층마다 전문가가 256개 있습니다. 토큰 하나는 층마다 8개를 쓰는데, 대부분 조금 전에도 쓴 것이라
아직 메모리에 있습니다.

![전문가 하나를 점 하나로 그린 점 10,240개. 세로로 40개 층, 가로로 전문가 256개입니다. SSD에는 모두 있고 18GB입니다. 최근에 쓴 2,543개는 켜져 있고 메모리에도 있으며 4.5GB입니다. 가장 밝은 점은 이번 토큰이 층마다 쓰는 8개입니다.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/experts.ko.svg)

GPU는 40개 층마다 멈춰서 어떤 전문가가 필요한지 알려야 합니다. 멈추는 시간은 이렇게 줄입니다.

- **4.5GB 풀:** 전문가 10,240개 중 최근에 쓴 2,543개를 메모리에 둡니다. 필요한 것은 대부분 여기에 있습니다.
- **한 층 앞 예측:** 한 층을 계산하는 동안 다음 층이 고를 전문가를 예측해 미리 읽습니다. 메모리에 없던 것의 절반쯤을 맞힙니다.
- **쉬지 않는 GPU:** SSD를 읽는 동안 GPU는 전문가가 필요 없는 계산을 먼저 합니다.
- **GPU 메모리로 바로 읽기:** 전문가 하나가 파일에서 한 덩어리라, 시스템 캐시를 거치지 않고 풀의 제자리에 바로 읽습니다.
- **떨어지지 않는 클럭:** 층 사이의 짧은 틈에 macOS가 GPU를 늦춥니다. 도우미 스레드가 아주 작은 일을 계속 넣어 막습니다.
  답이 약 5분의 1 빨라지고 전기는 두 배쯤 써서, 배터리로 쓸 때는 켜지 않습니다. `Engine(folder, fast_gpu=False)`로 끕니다.

한 층에서는 이렇게 맞물려 돌아갑니다. 전문가 8개 중 2개가 풀에 없을 때의 예입니다.

![12층을 계산하는 동안 GPU, 풀, SSD가 하는 일을 시간 순서로 그린 그림. 아래 다섯 단계와 같습니다.](https://raw.githubusercontent.com/sciencemj/dotori/main/assets/layer.ko.svg)

1. GPU가 12층을 계산해 전문가 8개를 고릅니다.
2. 엔진이 풀에서 8개를 찾습니다. 없는 2개는 SSD에서 읽기 시작합니다.
3. 그동안 GPU는 그 2개가 없어도 되는 일을 합니다. 모든 토큰이 쓰는 공용 전문가를 계산하고, 13층이 무엇을 고를지 예측합니다.
4. 예측한 것 중 풀에 없는 것도 읽습니다. 지금 필요한 2개가 먼저입니다.
5. 2개가 다 들어오면 바로 전문가 8개를 계산하고 13층으로 넘어갑니다. 예측한 것은 아직 읽는 중일 수 있습니다.

없는 것이 없으면 GPU는 멈추지 않고 넘어가고, 예측은 다음 층을 계산하는 동안 확인합니다. 긴 입력은 한 번에 2,048토큰까지
읽습니다. 이때는 거의 모든 전문가가 필요해서, 한 층을 계산하는 동안 다음 층 전체를 읽습니다.

사진은 모델의 다른 부분(0.9GB)이 봅니다. 사진이 올 때만 한 층씩 읽어서, 100만 픽셀에 1.6GB 대신 0.4GB만 쓰고 끝나면 남기지
않습니다.

SSD는 읽기만 하고 쓰지 않습니다.

## 아직 안 되는 것

- 여러 단어 미리 찍기(MTP). 필요한 가중치는 모델 저장소에 이미 들어 있습니다.
- 동영상 읽기.
- 동시에 여러 답 만들기.
- 56,000토큰보다 긴 입력은 8비트로는 재지 않았습니다. 길수록 메모리를 더 씁니다.

코드는 [MIT](LICENSE), 모델은 Apache 2.0입니다. Qwen의 공식 프로젝트가 아닙니다. 도움받은 프로젝트는
[영어 문서](README.md#thanks)에 적었습니다.
