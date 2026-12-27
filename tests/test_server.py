"""The server over real HTTP, with an engine that says what the test tells it to."""

import base64
import io
import json
import re
import threading
import time
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("mlx.core")

from mlx_lm.tool_parsers import qwen3_coder  # noqa: E402

from dotori import server as module  # noqa: E402
from dotori import settings, web  # noqa: E402
from dotori.model import State  # noqa: E402
from dotori.server import Brain, Server  # noqa: E402

SPECIAL = {256: "<think>", 257: "</think>", 258: "<tool_call>", 259: "</tool_call>"}
SPECIAL[260] = "<picture>"
REST = "<parameter=city>\nSeoul\n</parameter>\n</function>\n</tool_call>"
CALL = f"<tool_call>\n<function=weather>\n{REST}"
TOOL = {
    "type": "function",
    "function": {
        "name": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


class Text:
    """A detokenizer: whole letters only."""

    def __init__(self) -> None:
        self.held = b""

    def add_token(self, token: int) -> None:
        self.held += SPECIAL[token].encode() if token in SPECIAL else bytes([token])

    def finalize(self) -> None:
        self.held = self.held.decode(errors="replace").encode()

    @property
    def last_segment(self) -> str:
        try:
            text, self.held = self.held.decode(), b""
        except UnicodeDecodeError:
            return ""
        return text


class Tokenizer:
    """One token a byte; the marks have a token of their own, if `marks`."""

    think_end, think_end_id = "</think>", 257
    tool_call_start, tool_call_end = "<tool_call>", "</tool_call>"
    tool_parser = staticmethod(qwen3_coder.parse_tool_call)
    detokenizer = property(lambda self: Text())
    get_vocab = staticmethod(lambda: {"ä¸Ń": 1})

    def __init__(self, marks: bool = True):
        self.marks = marks

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = {text: i for i, text in SPECIAL.items()} if self.marks else {}
        parts = re.split("(</?think>|</?tool_call>|<picture>)", text)
        return [i for p in parts for i in ([ids[p]] if p in ids else p.encode())]

    def apply_chat_template(
        self, messages: Any, tools: Any, reasoning_effort: str, **_: Any
    ) -> str:
        names = [t["function"]["name"] for t in tools or []]
        text = f"{reasoning_effort} {names}\n"
        for m in messages:
            text += f"{m['role']}: {'<think></think>' if m['role'] == 'assistant' else ''}"
            parts = m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}]
            text += "".join(part.get("text", "<picture>") for part in parts)
            text += f"{m.get('tool_calls') or ''}\n"
        return f"{text}assistant: <think>{'</think>' if reasoning_effort == 'off' else ''}"


class Engine:
    """Says `reply`, one token each time `go` allows it."""

    step = 16
    picture_id = 260

    def __init__(self) -> None:
        self.reply: list[int] = []
        self.asked: list[list[int]] = []  # what `stream` was given
        self.processors: list[Any] = []
        self.read_tokens, self.pause, self.running, self.most = 0, 0.0, 0, 0
        self.closed = False
        self.turbo: Any = None
        self.trouble, self.matrices = "", "better"

    def says(self, text: str, marks: bool = True) -> None:
        self.reply = Tokenizer(marks).encode(text)

    def state(self) -> Any:
        return State(0)

    def read_all(self, ids: list[int], state: Any, stop: Any) -> None:
        for i in range(0, len(ids), self.step):
            if stop():
                return
            state.n += len(ids[i : i + self.step])
            self.read_tokens += len(ids[i : i + self.step])

    def stream(
        self, ids: list[int], state: Any, count: int, pick: Any, processors: list[Any]
    ) -> Iterator[int]:
        self.asked.append(ids)
        self.processors = processors
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            for _ in range(count):
                if not self.reply:
                    return
                time.sleep(self.pause)
                yield self.reply.pop(0)
        finally:
            self.running -= 1

    def tune(self, turbo: Any) -> None:
        self.turbo = turbo

    def close(self) -> None:
        self.closed = True


class Client:
    def __init__(self, server: Server):
        self.server, self.engine = server, server.brain.engine

    def send(
        self, body: Any, path: str = "/v1/chat/completions", method: str = "POST", **headers: str
    ) -> Any:
        link = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=20)
        names = {"Content-Type": "application/json"}
        names |= {k.replace("_", "-"): v for k, v in headers.items()}
        link.request(method, path, body if isinstance(body, bytes) else json.dumps(body), names)
        return link.getresponse()

    def ask(self, content: Any = "Hello", status: int = 200, **more: Any) -> Any:
        body = {"model": "any", "messages": [{"role": "user", "content": content}], **more}
        answer = self.send(body)
        got = json.loads(answer.read())
        assert answer.status == status, got
        return got

    def stream(self, **more: Any) -> list[dict[str, Any]]:
        body = {"messages": [{"role": "user", "content": "Hello"}], "stream": True, **more}
        answer = self.send(body)
        assert answer.getheader("Content-Type") == "text/event-stream"
        events = answer.read().decode().split("\n\n")
        assert events[-2:] == ["data: [DONE]", ""]
        return [json.loads(e.removeprefix("data: ")) for e in events[:-2]]


def start(tokenizer: Any, engine: Any, **changed: Any) -> Server:
    values = {name: s.default for name, s in settings.SETTINGS.items()}
    args = SimpleNamespace(**(values | {"port": 0} | changed))
    server = Server(args)
    server.brain = Brain(engine, tokenizer, args)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    return server


def end(server: Server) -> None:
    server.shutdown()
    server.server_close()
    server.brain.close()


@pytest.fixture
def client(request: pytest.FixtureRequest) -> Iterator[Client]:
    server = start(Tokenizer(), Engine, **getattr(request, "param", {}))
    yield Client(server)
    end(server)
    assert server.brain.engine.closed


def until(true: Any) -> None:
    for _ in range(300):
        if true():
            return
        time.sleep(0.01)
    raise AssertionError("it did not happen in 3 seconds")


@pytest.mark.parametrize("marks", [True, False])  # False: the marks come letter by letter
def test_an_answer_with_its_thoughts_apart(client: Client, marks: bool):
    client.engine.says("I must greet.</think>안녕! <b>", marks)
    got = client.ask()
    assert got["object"] == "chat.completion" and got["id"].startswith("chatcmpl-")
    choice = got["choices"][0]
    assert choice["finish_reason"] == "stop" and choice["index"] == 0
    message = {"role": "assistant", "content": "안녕! <b>", "refusal": None}
    assert choice["message"] == {**message, "reasoning_content": "I must greet."}
    usage = got["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    thoughts = len("I must greet.") + (1 if marks else len("</think>"))
    assert usage["completion_tokens_details"]["reasoning_tokens"] == thoughts


def test_a_stream(client: Client):
    client.engine.says("Hm</think>Hi")
    chunks = client.stream(stream_options={"include_usage": True})
    assert len({c["id"] for c in chunks}) == 1
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    *some, last = chunks
    assert last["choices"] == [] and last["usage"]["completion_tokens"] == 5
    assert all(c["usage"] is None for c in some)
    assert [c["choices"][0]["delta"] for c in some] == [
        {"role": "assistant", "content": ""},
        {"reasoning_content": "H"},
        {"reasoning_content": "m"},
        {"content": "H"},
        {"content": "i"},
        {},
    ]
    assert [c["choices"][0]["finish_reason"] for c in some] == [None] * 5 + ["stop"]
    client.engine.says("Hm</think>Hi")
    assert all("usage" not in c for c in client.stream())


@pytest.mark.parametrize("marks", [True, False])
def test_tool_calls(client: Client, marks: bool):
    client.engine.says(f"</think>Let me see.{CALL}{CALL.replace('Seoul', 'Jeju')}", marks)
    choice = client.ask(tools=[TOOL])["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Let me see."
    calls = choice["message"]["tool_calls"]
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"city": "Seoul"},
        {"city": "Jeju"},
    ]
    assert calls[0]["id"] != calls[1]["id"] and "index" not in calls[0]
    assert calls[0]["type"] == "function" and calls[0]["function"]["name"] == "weather"

    client.engine.says(f"</think>{CALL}{CALL}", marks)
    deltas = [c["choices"][0]["delta"] for c in client.stream(tools=[TOOL])]
    assert [c["index"] for d in deltas for c in d.get("tool_calls", [])] == [0, 1]
    assert not any(d.get("content") for d in deltas)

    client.engine.says(f"</think>{CALL}{CALL}", marks)
    choice = client.ask(tools=[TOOL], parallel_tool_calls=False)["choices"][0]
    assert len(choice["message"]["tool_calls"]) == 1 and choice["message"]["content"] is None


def test_what_is_no_call_stays_text(client: Client):
    client.engine.says(f"</think>{CALL}")
    choice = client.ask(tools=[TOOL], tool_choice="none")["choices"][0]
    assert choice["message"]["content"] == CALL and choice["finish_reason"] == "stop"
    client.engine.says("</think><tool_call>weather, please</tool_call>!")
    choice = client.ask(tools=[TOOL])["choices"][0]
    assert choice["message"]["content"] == "<tool_call>weather, please</tool_call>!"
    client.engine.says(f"</think>{CALL}")
    choice = client.ask(tools=[TOOL], max_tokens=20)["choices"][0]
    assert choice["finish_reason"] == "length" and "tool_calls" not in choice["message"]


def test_a_tool_that_must_be_called(client: Client):
    encode = Tokenizer().encode
    named = {"type": "function", "function": {"name": "weather"}}
    client.engine.says(f"Hm</think>{REST}")
    message = client.ask(tools=[TOOL], tool_choice=named)["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["arguments"] == '{"city": "Seoul"}'
    assert message["reasoning_content"] == "Hm"
    start = "<tool_call>\n<function=weather>\n"
    assert client.engine.asked[-1] == encode(f"</think>{start}")

    client.engine.says(REST)
    got = client.ask(tools=[TOOL], tool_choice=named, reasoning_effort="none")
    assert got["choices"][0]["message"]["tool_calls"]
    assert client.engine.asked[-1] == encode(f"</think>{start}")
    client.engine.says(REST)
    got = client.ask(tools=[TOOL], tool_choice=named, reasoning_effort="none", max_tokens=40)
    assert got["choices"][0]["finish_reason"] == "length"
    assert got["usage"]["completion_tokens"] == 40  # with what it was made to say
    client.engine.says("</think>" + CALL.removeprefix("<tool_call>"))
    got = client.ask(tools=[TOOL], tool_choice="required")
    assert got["choices"][0]["finish_reason"] == "tool_calls"
    assert client.engine.asked[-1] == encode("</think><tool_call>")


def test_stop_texts_and_the_longest_answer(client: Client):
    client.engine.says("END</think>one two END three")
    chunks = client.stream(stop=["END", "never"])
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "one two " and chunks[-1]["choices"][0]["finish_reason"] == "stop"
    client.engine.says("</think>one EN")
    assert client.ask(stop="END")["choices"][0]["message"]["content"] == "one EN"
    client.engine.says("</think>one two")
    got = client.ask(max_completion_tokens=4)
    assert got["choices"][0]["message"]["content"] == "one"
    assert got["choices"][0]["finish_reason"] == "length"
    assert got["usage"]["completion_tokens"] == 4


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"messages": []}, "messages"),
        ({"messages": [{"role": "robot", "content": ""}]}, "messages[0].role"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
            "messages[0].content",
        ),
        ({"messages": [{"role": "assistant", "tool_calls": [{}]}]}, "messages[0].tool_calls"),
        ({"n": 2}, "n"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"presence_penalty": 1.5}, "presence_penalty"),
        ({"temperature": 3}, "temperature"),
        ({"temperature": True}, "temperature"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"stop": ["a", ""]}, "stop"),
        ({"reasoning_effort": "huge"}, "reasoning_effort"),
        ({"tools": [{"type": "custom"}]}, "tools"),
        ({"tools": [TOOL], "tool_choice": {"type": "function"}}, "tool_choice"),
        ({"tool_choice": "required"}, "tool_choice"),
        ({"messages": [{"role": "user", "content": "long " * 20000}]}, "messages"),
        ({"messages": [{"role": "user", "content": "long " * 600000}]}, "messages"),
    ],
)
def test_what_cannot_work_is_refused(client: Client, body: dict[str, Any], param: str):
    answer = client.send({"messages": [{"role": "user", "content": "Hello"}], **body})
    error = json.loads(answer.read())["error"]
    assert (answer.status, error["type"], error["param"]) == (400, "invalid_request_error", param)
    assert error["message"]


def test_what_common_clients_send_is_taken(client: Client):
    client.engine.says("</think>ok")
    call = {"id": "1", "type": "function", "function": {"name": "weather", "arguments": '{"a": 1}'}}
    messages = [
        {"role": "developer", "content": "Be brief.", "name": "boss"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "He"}, {"type": "text", "text": "y"}],
        },
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": "Sunny \ud83d"},
    ]
    harmless = {"n": 1, "logprobs": False, "seed": 7, "user": "u", "top_p": 0, "temperature": 0}
    harmless |= {
        "presence_penalty": 0.0,
        "stop": None,
        "store": False,
        "reasoning_effort": "medium",
    }
    answer = client.send({"messages": messages, **harmless})
    assert answer.status == 200, answer.read()


def test_other_ways_to_get_it_wrong(client: Client):
    def status(*args: Any, **kwargs: Any) -> int:
        answer = client.send(*args, **kwargs)
        assert json.loads(answer.read())["error"]["message"]
        return answer.status

    assert status(b"{") == 400
    assert status([1]) == 400
    assert status({}, path="/v1/embeddings") == 404
    assert status({}, method="PUT") == 501
    assert status({}, Content_Type="text/plain") == 415
    assert status(b"", Content_Length=str(1 << 30)) == 413
    assert status(b"", Content_Length="x") == 411


@pytest.mark.parametrize("client", [{"turbo": "off"}], indirect=True)
def test_turbo_mode_can_be_switched(client: Client):
    def turbo(body: Any = b"", method: str = "POST", **more: Any) -> Any:
        answer = client.send(body, method=method, path="/v1/turbo", **more)
        said = json.loads(answer.read())
        return said if answer.status == 200 else answer.status

    assert turbo(method="GET") == {"turbo": "off", "message": "turbo mode off"}
    assert turbo({"turbo": "on"}) == {"turbo": "on", "message": "turbo mode on"}
    assert client.engine.turbo.experts == 8 and turbo(method="GET")["turbo"] == "on"
    said = {"turbo": "extreme", "message": "extreme turbo mode on"}
    assert turbo({"turbo": "extreme"}) == said == turbo(method="GET")
    assert client.engine.turbo.experts == 5
    for wrong in ({}, {"turbo": "yes"}, {"turbo": ["on"]}, [1], b"{"):
        assert turbo(wrong) == 400
    assert turbo({"turbo": "off"}, Content_Type="text/plain") == 415
    assert turbo({"turbo": "off"}, Host="evil.example") == 403
    assert client.engine.turbo
    assert turbo({"turbo": "off"})["turbo"] == "off" and not client.engine.turbo


@pytest.mark.parametrize("how, mode", [("on", "turbo mode"), ("extreme", "extreme turbo mode")])
def test_turbo_mode_waits_for_the_answer(client: Client, how: str, mode: str):
    client.engine.says("</think>" + "a" * 40)
    client.engine.pause = 0.1
    asking = threading.Thread(target=client.ask)
    asking.start()
    until(lambda: client.engine.running)
    answer = client.send({"turbo": how}, path="/v1/turbo")
    assert json.loads(answer.read())["message"] == f"{mode} on from the next answer on"
    assert client.engine.running and not client.engine.turbo
    asking.join()
    until(lambda: client.engine.turbo)


def test_the_list_of_models(client: Client):
    answer = client.send(b"", "/v1/models", "GET")
    got = json.loads(answer.read())
    assert got["object"] == "list" and got["data"][0]["id"] == module.MODEL


def test_a_web_page_cannot_use_it(client: Client):
    port = client.server.server_address[1]
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1.evil.example", "", "[::1"):
        assert client.send({}, Host=host).status == 403
    for host in (f"localhost:{port}", "127.0.0.1"):
        answer = client.send(b"", "/v1/models", "GET", Host=host, Origin="http://evil.example")
        assert answer.status == 200
        assert not [name for name, _ in answer.getheaders() if name.lower().startswith("access-")]
    assert client.send(b"", method="OPTIONS").status == 501


@pytest.mark.parametrize("client", [{"api_key": "secret"}], indirect=True)
def test_the_api_key(client: Client):
    assert client.send(b"", "/v1/models", "GET").status == 401
    answer = client.send({}, Authorization="Bearer wrong")
    assert answer.status == 401
    assert json.loads(answer.read())["error"]["code"] == "invalid_api_key"
    assert client.send(b"", "/v1/models", "GET", Authorization="Bearer secret").status == 200


def test_requests_wait_their_turn_and_too_many_are_refused(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    client.engine.pause = 0.01
    client.engine.says("</think>" + "a" * 100)
    client.server.room = threading.BoundedSemaphore(2)
    got: list[Any] = []
    threads = [threading.Thread(target=lambda: got.append(client.ask())) for _ in range(2)]
    for thread in threads:
        thread.start()
    until(lambda: not client.server.room._value)  # both are in
    assert client.ask(status=503)["error"]["code"] == "server_is_overloaded"
    for thread in threads:
        thread.join()
    assert len(got) == 2 and client.engine.most == 1
    until(lambda: client.server.room._value)  # an answer arrives just before its place is free
    client.engine.says("</think>ok")
    assert client.ask()["choices"][0]["message"]["content"] == "ok"


@pytest.mark.parametrize("stream", [True, False])
def test_a_client_that_leaves_stops_the_answer(client: Client, stream: bool):
    client.engine.pause = 0.01
    client.engine.says("</think>" + "a" * 5000)
    link = HTTPConnection("127.0.0.1", client.server.server_address[1])
    body = {"messages": [{"role": "user", "content": "Hello"}], "stream": stream}
    link.request(
        "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
    )
    until(lambda: client.engine.running)
    if stream:
        response = link.getresponse()
        response.read(10)
        response.close()
    link.close()
    until(lambda: not client.engine.running)
    assert len(client.engine.reply) > 4000
    client.engine.says("</think>next")
    assert client.ask()["choices"][0]["message"]["content"] == "next"


def test_an_error_of_the_engine_is_told_without_the_conversation(
    client: Client, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    def fails(ids: Any, *_: Any) -> None:
        raise OSError(bytes(next(iter(client.server.brain.kept))).decode())

    monkeypatch.setattr(client.engine, "stream", fails)
    assert client.ask(status=500)["error"]["type"] == "server_error"
    answer = client.send({"messages": [{"role": "user", "content": "Hello"}], "stream": True})
    assert '"server_error"' in answer.read().decode().split("\n\n")[-2]
    log = capfd.readouterr().err
    assert "OSError" in log and "Hello" not in log
    assert not client.server.brain.kept


def test_what_was_read_is_not_read_again(client: Client):
    def ask(*contents: str, **more: Any) -> tuple[int, int, int]:
        """Tokens: all, known before, read now."""
        client.engine.says("</think>ok")
        before = client.engine.read_tokens
        roles = ["user", "assistant"] * len(contents)
        messages = [{"role": r, "content": c} for r, c in zip(roles, contents, strict=False)]
        usage = json.loads(client.send({"messages": messages, **more}).read())["usage"]
        known = usage["prompt_tokens_details"]["cached_tokens"]
        return usage["prompt_tokens"], known, client.engine.read_tokens - before

    first, known, _ = ask("one")
    assert known == 0
    assert ask("one") == (first, first - 1, 0)
    second, known, new = ask("one", "ok", "two")
    assert known == first - 1 and new == second - 1 - known
    ask("something else")
    assert ask("one", "ok", "other")[1] == first - 1  # goes on from before the change
    ask("a third")
    assert ask("one", "ok", "two")[1] == first - 1  # the longer one had to leave
    assert len(client.server.brain.kept) <= module.KEPT


def picture(seed: int = 0, width: int = 256, kind: str = "PNG") -> dict[str, Any]:
    """64 tokens, if 256 wide."""
    image, out = pytest.importorskip("PIL.Image"), io.BytesIO()
    image.effect_noise((width, 256), 1 + seed).convert("RGB").save(out, kind)
    data = base64.b64encode(out.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def test_pictures_are_read_and_not_mixed_up(client: Client):
    def ask(*parts: Any) -> tuple[int, int]:
        client.engine.says("</think>ok")
        usage = client.ask([*parts, {"type": "text", "text": "What is it?"}])["usage"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    words, _ = ask()
    one, two = picture(1), picture(2)
    assert ask(one)[0] == words + 64
    assert ask(one) == (words + 64, words + 63)
    assert ask(two) == (words + 64, 0)  # as large as the first, but another
    assert ask(one, two)[0] == words + 128


@pytest.mark.parametrize("client", [{"web_pictures": "on"}], indirect=True)
def test_pictures_from_the_web(client: Client, monkeypatch: pytest.MonkeyPatch):
    file = base64.b64decode(picture()["image_url"]["url"].partition(",")[2])
    asked: list[tuple[str, int]] = []

    def get(url: str, most: int, end: float) -> bytes:
        asked.append((url, most))
        if "gone" in url:
            raise ValueError("cannot get the picture from the web: 404")
        return file

    monkeypatch.setattr(web, "get", get)
    a, b = ({"type": "image_url", "image_url": {"url": f"https://a.example/{n}"}} for n in "ab")
    client.engine.says("</think>ok")
    words = client.ask([a, b])["usage"]["prompt_tokens"]
    client.engine.says("</think>ok")
    assert client.ask([picture(), picture()])["usage"]["prompt_tokens"] == words > 128
    most = web.LARGEST
    assert asked == [("https://a.example/a", most), ("https://a.example/b", most - len(file))]
    a["image_url"]["url"] += "/gone"
    assert "404" in client.ask([a], status=400)["error"]["message"]


@pytest.mark.parametrize("client", [{"context": 256}], indirect=True)
def test_pictures_that_cannot_be_read_are_refused(client: Client):
    def refused(part: Any, role: str = "user") -> str:
        answer = client.send({"messages": [{"role": role, "content": [part]}]})
        error = json.loads(answer.read())["error"]
        assert answer.status == 400 and error["param"].startswith("messages"), error
        return error["message"]

    def link(url: Any) -> dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": url}}

    for url in ("file:///etc/passwd", "ftp://example.com/a.png", "data:text/html;base64,AA", 7):
        assert "must be data:" in refused(link(url))
    assert "web_pictures is on" in refused(link("https://example.com/a.png"))
    assert "base64" in refused(link("data:image/png;base64,A"))
    assert "can be read" in refused(link("data:image/png;base64,AAAA"))
    assert "of the user" in refused(picture(), "system")
    assert "at least 288 tokens" in refused(picture(width=1152))
    text = {"role": "user", "content": [picture(), {"type": "text", "text": "a <picture>"}]}
    assert "mark" in json.loads(client.send({"messages": [text]}).read())["error"]["message"]

    def missing() -> None:
        raise ValueError("no vision.safetensors")

    client.server.brain.get_sight = missing
    assert "no vision.safetensors" in refused(picture())


@pytest.mark.parametrize("client", [{"context": 300}], indirect=True)
def test_all_that_is_kept_is_no_longer_than_the_longest_conversation(client: Client):
    for letter in "abc":
        client.engine.says("</think>ok")
        client.ask(letter * 150)
        assert sum(len(k) for k in client.server.brain.kept) <= 300
    assert len(client.server.brain.kept) == 1


def test_words_are_chosen_as_qwen_recommends_unless_told_otherwise(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    chosen: list[tuple[float, float]] = []

    def sampler(temperature: float, top_p: float, top_k: int) -> None:
        chosen.append((temperature, top_p))

    monkeypatch.setattr("mlx_lm.sample_utils.make_sampler", sampler)
    client.ask(reasoning_effort="high")
    client.ask(reasoning_effort="none")
    client.ask(reasoning_effort="none", temperature=0.2)
    client.server.brain.args.top_p = 0.5  # of the settings
    client.ask(reasoning_effort="none")
    assert chosen == [(1.0, 0.95), (0.7, 0.8), (0.2, 0.8), (0.7, 0.5)]


def test_chinese_is_held_back_unless_the_user_writes_it(client: Client):
    for content, count in (("날씨를 중국어로", 1), ("溫故知新의 뜻은?", 0), ("ありがとう", 0)):
        client.ask(content)
        assert len(client.engine.processors) == count
    parts = [{"type": "text", "text": "天气"}]
    client.ask(parts)
    assert client.engine.processors == []


def test_korean_gets_a_floor_unless_the_settings_name_one(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    floors: list[float] = []
    monkeypatch.setattr("dotori.lm.chooser", lambda *how: floors.append(how[3]))
    client.ask("Tell me about kimchi")
    client.ask("김치에 대해 알려 줘")
    client.ask([{"type": "text", "text": "김치"}])
    client.server.brain.args.floor = 5
    client.ask("김치에 대해 알려 줘")
    client.server.brain.args.floor = 0
    client.ask("김치에 대해 알려 줘")
    assert floors == [0, 0.1, 0.1, 0.05, 0]


def test_an_answer_that_only_repeats_itself_is_ended(client: Client):
    for on in (True, False):
        client.server.brain.args.repeats = "on" if on else "off"
        client.engine.says("</think>" + "and so on, " * 100)
        got = client.ask()
        assert got["choices"][0]["finish_reason"] == ("length" if on else "stop")
        assert (got["usage"]["completion_tokens"] < 400) == on
    client.engine.says("</think>ok")
    assert client.ask()["choices"][0]["finish_reason"] == "stop"


def test_the_real_engine_goes_on_from_a_copy(tmp_path: Path):
    from test_engine import tiny

    from dotori.engine import Engine

    tiny(tmp_path)

    def answers(*talks: list[str]) -> list[Any]:
        server = start(Tokenizer(marks=False), lambda: Engine(tmp_path, pool_gb=0.001))
        got = []
        for talk in talks:
            messages = [{"role": "user", "content": text} for text in talk]
            body = {"messages": messages, "temperature": 0, "max_tokens": 20}
            got.append(json.loads(Client(server).send(body).read()))
        end(server)
        return got

    *_, again, after = answers(["one"], ["one"], ["one", "two"])
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    for got, talk in ((again, ["one"]), (after, ["one", "two"])):
        assert got["choices"][0]["message"] == answers(talk)[0]["choices"][0]["message"]


def test_it_does_not_start_open_to_the_network_or_on_a_taken_port(client: Client):
    def args(**changed: Any) -> Any:
        values = {name: s.default for name, s in settings.SETTINGS.items()}
        return SimpleNamespace(**(values | changed))

    with pytest.raises(SystemExit, match="api_key"):
        module.serve(args(host="0.0.0.0"))
    with pytest.raises(SystemExit, match="Cannot listen"):
        module.serve(args(port=client.server.server_address[1]))


def test_the_answer_ends_where_the_context_does(client: Client):
    client.engine.says("</think>abcdef")
    prompt = client.ask()["usage"]["prompt_tokens"]
    client.server.brain.args.context = prompt + 4
    client.engine.says("</think>abcdef")
    answer = client.ask()
    assert answer["choices"][0]["finish_reason"] == "length"
    assert answer["choices"][0]["message"]["content"] == "abc"  # the fourth is the mark
    client.server.brain.args.context = prompt
    error = client.ask(status=400)["error"]
    assert error["code"] == "context_length_exceeded" and f"{prompt} tokens" in error["message"]
