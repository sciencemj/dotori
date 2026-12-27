"""The chat part of OpenAI's API over HTTP, for programs on this Mac:   dotori serve"""

import base64
import copy
import hmac
import json
import queue
import select
import socket
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit

from dotori import web
from dotori.settings import SETTINGS, THINK, floor, sampling

MODEL = "qwen4-35b-a3b"
LARGEST = 16 << 20  # bytes of a request
WAITING = 8  # requests that may wait while one is answered
KEPT = 3  # conversations whose reading is kept, if there is room (see `Brain.read`)

# OpenAI's levels of thinking and this model's
EFFORTS = {name: name for name in THINK} | {
    "none": "off",
    "minimal": "low",
    "medium": "high",
    "max": "xhigh",
}
# What would change the answer and cannot be done, with the values that ask for nothing.
CANNOT: dict[str, tuple[Any, ...]] = {
    "n": (1,),
    "logprobs": (False,),
    "frequency_penalty": (0,),
    "presence_penalty": (0,),
    "logit_bias": ({},),
    "response_format": ({"type": "text"},),
    "modalities": (["text"],),
    "functions": ([],),
    "web_search_options": (),
}


class Refusal(Exception):
    """An error as OpenAI's API tells it."""

    def __init__(self, status: int, message: str, param: str | None = None, code: str = ""):
        self.status = status
        kind = "invalid_request_error" if status < 500 else "server_error"
        self.body = {
            "error": {"message": message, "type": kind, "param": param, "code": code or None}
        }


# What the client sent


def number(body: dict[str, Any], name: str, default: Any, low: float, high: float) -> Any:
    """A number of the request, whole if the default is."""
    if (value := body.get(name)) is None:
        return default
    kinds = int if isinstance(default, int) else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
        whole = "whole " if isinstance(default, int) else ""
        raise Refusal(400, f"{name} must be a {whole}number from {low} to {high}.", name)
    return value


def read_messages(given: Any) -> list[dict[str, Any]]:
    """The messages as the chat template wants them; `data` in a part is the file of a picture."""
    if not isinstance(given, list) or not given:
        raise Refusal(400, "messages must be a list with at least one message.", "messages")
    messages = []
    for i, m in enumerate(given):
        at = f"messages[{i}]"
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise Refusal(
                400, "The role must be system, developer, user, assistant or tool.", f"{at}.role"
            )
        content = m.get("content")
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "image_url" and role == "user":
                    parts.append({"type": "image", "data": read_picture(part, f"{at}.content")})
                elif kind in ("text", "refusal") and isinstance(part.get(kind), str):
                    parts.append({"type": "text", "text": part[kind]})
                else:
                    raise Refusal(
                        400,
                        f"This server reads text, and pictures of the user, not parts of type "
                        f"{kind!r} here.",
                        f"{at}.content",
                    )
            content = parts
            if all(part["type"] == "text" for part in parts):
                content = "".join(part["text"] for part in parts)
        elif not isinstance(content, str | None):
            raise Refusal(400, "The content must be a text or a list of parts.", f"{at}.content")
        message = {"role": role, "content": content or ""}
        if role == "tool":
            message["tool_call_id"] = m.get("tool_call_id")
        if role == "assistant":
            thoughts = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(thoughts, str):
                message["reasoning_content"] = thoughts
            try:
                message["tool_calls"] = [read_call(call) for call in m.get("tool_calls") or []]
            except (AttributeError, KeyError, TypeError, ValueError):
                raise Refusal(
                    400,
                    "Each call must have a function with a name and arguments as a JSON object.",
                    f"{at}.tool_calls",
                ) from None
        messages.append(message)
    return messages


def read_picture(part: dict[str, Any], at: str) -> bytes | str:
    """The file, or the web address it is to be got from."""
    url = part["image_url"].get("url") if isinstance(part.get("image_url"), dict) else None
    url = url if isinstance(url, str) else ""
    if url.startswith(("http://", "https://")):
        return url
    head, _, data = url.partition(",")
    if not head.startswith("data:image/") or not head.endswith(";base64"):
        raise Refusal(400, "image_url.url must be data:image/jpeg;base64,... or a web address.", at)
    try:
        return base64.b64decode(data)
    except ValueError:
        raise Refusal(400, "The picture is not base64.", at) from None


def get_pictures(messages: list[dict[str, Any]], allowed: bool) -> None:
    """Puts the file in the place of each web address. One limit of size and time is for all, so a
    request cannot send this Mac to any number of addresses."""
    left, end = web.LARGEST, time.monotonic() + web.SECONDS
    for i, message in enumerate(messages):
        for part in message["content"] if isinstance(message["content"], list) else []:
            if isinstance(url := part.get("data"), str):
                at = f"messages[{i}].content"
                if not allowed:
                    raise Refusal(
                        400,
                        "This server gets nothing from the web unless web_pictures is on in its "
                        "settings. Send the picture itself: data:image/jpeg;base64,...",
                        at,
                    )
                try:
                    part["data"] = web.get(url, left, end)
                except ValueError as error:
                    raise Refusal(400, f"{error}.", at) from None
                left -= len(part["data"])


def open_pictures(messages: list[dict[str, Any]], most: int) -> list[Any]:
    """The pictures in the messages, which keep only a mark of each. Stops above `most` tokens."""
    from dotori.pictures import Picture

    found: list[Any] = []
    for i, message in enumerate(messages):
        for part in message["content"] if isinstance(message["content"], list) else []:
            if part["type"] == "image":
                try:
                    found.append(Picture.open(part.pop("data")))
                except ValueError as error:
                    raise Refusal(400, f"{error}.", f"messages[{i}].content") from None
            if (size := sum(map(len, found))) > most:
                raise too_long(f"at least {size} tokens", most)
    return found


def too_long(size: str, most: int) -> Refusal:
    return Refusal(
        400,
        f"The prompt has {size}; with the answer there is room for {most} tokens (context in the "
        "settings of this server).",
        "messages",
        "context_length_exceeded",
    )


def read_call(call: Any) -> dict[str, Any]:
    function = call["function"]
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    function = {"name": str(function["name"]), "arguments": dict(arguments)}
    return {"id": call.get("id"), "function": function}


def read_tools(body: dict[str, Any], start: str) -> tuple[list[dict[str, Any]], str]:
    """The tools, and the text an answer must start with so that it calls the tool asked for."""
    tools, choice = body.get("tools") or [], body.get("tool_choice") or "auto"
    names = set()
    try:
        for tool in tools:
            function = tool["function"]
            if tool["type"] != "function" or not isinstance(function["name"], str):
                raise ValueError
            if not isinstance(function.get("parameters"), dict | None):
                raise ValueError
            names.add(function["name"])
    except (AttributeError, KeyError, TypeError, ValueError):
        raise Refusal(
            400, "Each tool must be of type function, with a name and a schema.", "tools"
        ) from None
    if choice == "none":
        return [], ""
    if choice == "auto":
        return tools, ""
    if choice == "required" and tools:
        return tools, start
    if isinstance(choice, dict) and choice.get("type") == "function":
        function = choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name in names:
            return tools, f"{start}\n<function={name}>\n"
    raise Refusal(
        400,
        "tool_choice must be none, auto, required or a function that is one of the tools.",
        "tool_choice",
    )


# What the client gets


class Split:
    """Sorts the text of an answer, as it comes in pieces, into thoughts, content and tool calls.
    It gives them as the `delta`s of OpenAI's API."""

    def __init__(
        self, tokenizer: Any, thinking: bool, tools: list[Any], stop: list[str], single: bool
    ):
        self.tokenizer, self.tools, self.single = tokenizer, tools, single
        self.ends = {
            "reasoning_content": [tokenizer.think_end],
            "content": [*stop, *([tokenizer.tool_call_start] if tools else [])],
            "call": [tokenizer.tool_call_end],
        }
        self.part = "reasoning_content" if thinking else "content"
        self.held, self.calls, self.done = "", 0, False

    def add(self, text: str, last: bool = False) -> Iterator[dict[str, Any]]:
        self.held += text
        while not self.done:
            ends = self.ends[self.part]
            found = [(at, end) for end in ends if (at := self.held.find(end)) >= 0]
            if not found:
                break
            at, end = min(found)
            piece, self.held = self.held[:at], self.held[at + len(end) :]
            yield from self.give(piece, end)
            if self.part != "content":
                self.part = "content"
            elif end == self.tokenizer.tool_call_start:
                self.part = "call"
            else:
                self.done = True
        if self.done or (self.part == "call" and not last):
            return  # a call is given as a whole
        # The end of the text may be the start of a mark: wait for more.
        starts = [end[:n] for end in ends for n in range(1, len(end))]
        wait = 0 if last else max((len(s) for s in starts if self.held.endswith(s)), default=0)
        piece, self.held = self.held[: len(self.held) - wait], self.held[len(self.held) - wait :]
        yield from self.give(piece)

    def give(self, piece: str, end: str = "") -> Iterator[dict[str, Any]]:
        if self.part == "call":
            try:
                call = self.tokenizer.tool_parser(piece, self.tools)
                function = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
            except Exception:  # the parser meets whatever the model wrote: show that instead
                yield {"content": self.tokenizer.tool_call_start + piece + end}
                return
            yield {
                "tool_calls": [
                    {
                        "index": self.calls,
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": function,
                    }
                ]
            }
            self.calls += 1
            self.done = self.single
        elif piece:
            yield {self.part: piece}


# The engine


@dataclass
class Job:
    """One answer to make."""

    ids: list[Any]  # tokens, and `Spot`s of pictures
    limit: int
    pick: Callable[[Any], Any]
    thinking: bool
    force: list[int]  # what to say right after the thoughts
    split: Split
    processors: list[Any]
    out: queue.SimpleQueue[int | Exception | None] = field(default_factory=queue.SimpleQueue)
    gone: threading.Event = field(default_factory=threading.Event)  # nobody waits for it any more
    repeated: bool = False  # it ended because it only repeated itself
    known: int = 0  # tokens of the prompt that had been read before
    speed: float = 0


class Brain:
    """The engine, in a thread of its own: MLX wants its arrays used where they were made. That
    thread also makes one answer after the other."""

    def __init__(
        self,
        engine: Callable[[], Any],
        tokenizer: Any,
        args: Any,
        get_sight: Callable[[], None] = lambda: None,
    ):
        """`get_sight` is called when pictures come: it gets the weights they need."""
        from dotori.lm import Repeats, no_stray_chinese

        self.thread = ThreadPoolExecutor(1)
        self.engine = self.thread.submit(engine).result()
        self.tokenizer, self.args, self.get_sight = tokenizer, args, get_sight
        self.tokenizer_lock = threading.Lock()  # it is not made for several threads
        vocab = tokenizer.get_vocab()
        self.rule, self.repeats = no_stray_chinese(vocab), Repeats(vocab)
        self.kept: dict[tuple[Any, ...], Any] = {}  # tokens: the state after them, last used last
        self.closing = False

    def close(self) -> None:
        self.closing = True
        self.thread.submit(self.engine.close)
        self.thread.shutdown()

    def job(self, body: Any) -> Job:
        """What to do for a request, or a Refusal."""
        from dotori.lm import asked_in_chinese, asked_in_korean, chooser
        from dotori.pictures import place

        args, tokenizer = self.args, self.tokenizer
        if not isinstance(body, dict):
            raise Refusal(400, "The request must be a JSON object.")
        for name, fine in CANNOT.items():
            if body.get(name) is not None and body[name] not in fine:
                raise Refusal(400, f"This server cannot do {name}.", name, "unsupported_parameter")
        messages = read_messages(body.get("messages"))
        tools, force = read_tools(body, tokenizer.tool_call_start)
        effort = body.get("reasoning_effort") or args.think
        if not isinstance(effort, str) or effort not in EFFORTS:
            raise Refusal(
                400, f"reasoning_effort must be one of: {', '.join(EFFORTS)}.", "reasoning_effort"
            )
        effort = EFFORTS[effort]
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else stop
        if (
            not isinstance(stop, list)
            or len(stop) > 4
            or not all(isinstance(s, str) and s for s in stop)
        ):
            raise Refusal(400, "stop must be a text or up to 4 texts.", "stop")
        limits = [
            number(body, n, 1 << 30, 1, 1 << 30) for n in ("max_tokens", "max_completion_tokens")
        ]
        temperature, top_p = sampling(args, thinking=effort != "off")
        temperature = number(body, "temperature", temperature, 0, 2)
        top_p = number(body, "top_p", top_p, 0, 1)
        get_pictures(messages, args.web_pictures == "on")
        with self.tokenizer_lock:  # one large picture after the other, too
            shown = open_pictures(messages, args.context)
        if shown:
            try:
                self.get_sight()
            except ValueError as error:
                raise Refusal(400, f"{error}.", "messages") from None
        with self.tokenizer_lock:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=tools or None,
                enable_thinking=effort != "off",
                reasoning_effort=effort,
            )
            text = text.encode("utf-8", "replace").decode()  # half a letter of UTF-16: "?"
            # No text has 32 letters a token: do not even count the tokens of a book.
            short = len(text) <= 32 * args.context
            ids = tokenizer.encode(text, add_special_tokens=False) if short else []
            forced = tokenizer.encode(force, add_special_tokens=False) if force else []
        if shown and short:
            try:
                ids = place(ids, shown, self.engine.picture_id)
            except ValueError as error:
                raise Refusal(400, f"{error}.", "messages") from None
        if not short or len(ids) >= args.context:
            size = f"{len(ids)} tokens" if short else f"{len(text)} letters"
            raise too_long(size, args.context)
        least = floor(args, asked_in_korean(messages))
        return Job(
            ids,
            min(args.max_tokens, args.context - len(ids), *limits),
            chooser(temperature if top_p else 0, top_p, args.top_k, least),
            effort != "off",
            forced,
            Split(
                tokenizer, effort != "off", tools, stop, body.get("parallel_tool_calls") is False
            ),
            [] if asked_in_chinese(messages) else [self.rule],
        )

    def switch(self, how: str) -> Future[None]:
        """Turbo mode "on", "extreme" or "off", from the next answer on."""

        def tune() -> None:
            from dotori.turbo import turbo

            self.args.turbo = how
            self.engine.tune(turbo(self.args))

        return self.thread.submit(tune)

    def start(self, job: Job) -> None:
        self.thread.submit(self.answer, job)

    # From here on in the engine's thread.

    def answer(self, job: Job) -> None:
        """Puts the tokens of the answer into `job.out`, then None or what went wrong."""
        try:
            state = self.read(job)
            count, start = 0, time.perf_counter()
            self.repeats.reset()
            with state.lend() as lent, closing(self.say(job, lent)) as tokens:
                for token in tokens:
                    count += 1
                    if count == 1:
                        start = time.perf_counter()
                    else:
                        job.speed = (count - 1) / (time.perf_counter() - start)
                    job.out.put(token)
                    if self.args.repeats == "on" and self.repeats.add(token):
                        job.repeated = True
                        break
        except Exception as error:
            self.kept.clear()  # the keys and values it was lent may be broken too
            job.out.put(error)
        else:
            job.out.put(None)

    def left(self, job: Job) -> bool:
        return self.closing or job.gone.is_set()

    def read(self, job: Job) -> Any:
        """A state that has read the prompt but for its last token. It is kept for the next question
        of the same conversation: a state cannot go back, so the answer goes on from a lent one,
        and that question from a copy. All kept states together hold no more tokens than the
        longest conversation."""
        ids = tuple(job.ids[:-1])
        known = max((k for k in self.kept if k == ids[: len(k)]), key=len, default=())
        state = self.kept.pop(known, None)
        if state:
            self.kept[known] = state
        state = copy.deepcopy(state) or self.engine.state()
        while self.kept and (
            len(self.kept) >= KEPT or sum(len(k) for k in self.kept) + len(ids) > self.args.context
        ):
            del self.kept[next(iter(self.kept))]
        job.known = len(known)
        self.engine.read_all(ids[len(known) :], state, lambda: self.left(job))
        if state.n:
            self.kept[ids[: state.n]] = state
        return state

    def say(self, job: Job, state: Any) -> Iterator[int]:
        ids, force, count = job.ids[-1:], job.force, job.limit
        if force and not job.thinking:
            yield from force
            count -= len(force)
            ids, force = ids + force, []
        while count > 0 and not self.left(job):
            for token in self.engine.stream(ids, state, count, job.pick, job.processors):
                yield token
                count -= 1
                if self.left(job):
                    return
                if force and token == self.tokenizer.think_end_id:
                    yield from force
                    count -= len(force)
                    ids, force = [token, *force], []  # the state has not read `token` yet
                    break
            else:
                return


# HTTP


class Server(ThreadingHTTPServer):
    brain: Brain  # comes after the port is taken: that fails sooner

    def __init__(self, args: Any):
        self.key, self.created = args.api_key, int(time.time())
        # On this Mac only: then a page of the web that points a name of its own to 127.0.0.1 must
        # not get in either. Its requests carry that name.
        local = ip_address(args.host).is_loopback
        self.names = {args.host, "127.0.0.1", "localhost"} if local else None
        self.room = threading.BoundedSemaphore(1 + WAITING)
        super().__init__((args.host, args.port), Handler)


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60  # seconds a client may keep us waiting for its bytes
    disable_nagle_algorithm = True  # words are to arrive one by one
    streaming = False

    def do_GET(self) -> None:
        self.run(self.models)

    def do_POST(self) -> None:
        self.run(self.chat)

    def run(self, act: Callable[[bytes], None]) -> None:
        try:
            # First take in what was sent: a closed connection with bytes left loses the answer.
            sent = self.rfile.read(self.length())
            self.check_access()
            act(sent)
        except Refusal as error:
            self.fail(error)
        except (ConnectionError, TimeoutError):
            self.log_message("the client has left")
        except Exception as error:
            # not the message of the error: it might hold a piece of the conversation
            where = "".join(traceback.format_tb(error.__traceback__))
            print(f"{type(error).__name__}\n{where}", file=sys.stderr)
            self.fail(Refusal(500, "Something went wrong here; the server's terminal says where."))

    def length(self) -> int:
        given = self.headers.get("Content-Length") or "0"
        if self.headers.get("Transfer-Encoding") or not given.isdecimal():
            raise Refusal(411, "Send the request in one piece, with its Content-Length.")
        if int(given) > LARGEST:
            raise Refusal(413, f"The request is larger than {LARGEST >> 20} MB.")
        return int(given)

    def check_access(self) -> None:
        try:
            name = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        except ValueError:
            name = None
        if self.server.names and name not in self.server.names:
            raise Refusal(403, "This server answers only to 127.0.0.1 and localhost.")
        given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if self.server.key and not hmac.compare_digest(given.encode(), self.server.key.encode()):
            raise Refusal(401, "This is not the API key of this server.", code="invalid_api_key")

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        self.fail(Refusal(code, message or "This request cannot be read."))

    def fail(self, error: Refusal) -> None:
        try:
            if self.streaming:
                self.event(error.body)
            else:
                self.reply(error.body, error.status)
        except (ConnectionError, TimeoutError):
            pass

    def reply(self, body: Any, status: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def event(self, body: Any) -> None:
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        self.wrote = time.monotonic()

    def at(self, path: str) -> bool:
        return urlsplit(self.path).path.rstrip("/") == path

    def read(self, sent: bytes) -> Any:
        # A web page can send other types to any address without being asked for permission.
        if self.headers.get_content_type() != "application/json":
            raise Refusal(415, "The Content-Type must be application/json.")
        try:
            return json.loads(sent)
        except (ValueError, RecursionError):
            raise Refusal(400, "The request is not JSON.") from None

    def turbo(self, how: str = "") -> None:
        """Not of OpenAI's API: which turbo mode is on, after it was set to `how`."""
        from dotori.cli import turbo_mode

        brain = self.server.brain
        try:
            if how:
                brain.switch(how).result(timeout=3)
        except TimeoutError:  # an answer is being written
            mode = "extreme turbo mode on" if how == "extreme" else f"turbo mode {how}"
            return self.reply({"turbo": how, "message": f"{mode} from the next answer on"})
        self.reply({"turbo": brain.args.turbo, "message": turbo_mode(brain.engine)})

    def models(self, _: bytes) -> None:
        if self.at("/v1/turbo"):
            return self.turbo()
        if not self.at("/v1/models"):
            raise Refusal(404, "There are only GET /v1/models and POST /v1/chat/completions.")
        model = {
            "id": MODEL,
            "object": "model",
            "created": self.server.created,
            "owned_by": "dotori",
            "context_length": self.server.brain.args.context,
        }
        self.reply({"object": "list", "data": [model]})

    def chat(self, sent: bytes) -> None:
        if self.at("/v1/turbo"):
            body = self.read(sent)
            how = body.get("turbo") if isinstance(body, dict) else None
            ways = SETTINGS["turbo"].choices
            if how not in ways:
                raise Refusal(400, f"turbo must be one of: {', '.join(ways)}.", "turbo")
            return self.turbo(how)
        if not self.at("/v1/chat/completions"):
            raise Refusal(404, "There are only GET /v1/models and POST /v1/chat/completions.")
        body = self.read(sent)
        brain = self.server.brain
        job = brain.job(body)
        options = body.get("stream_options")
        usage = isinstance(options, dict) and bool(options.get("include_usage"))
        if not self.server.room.acquire(blocking=False):
            raise Refusal(
                503, "Too many requests are waiting already.", code="server_is_overloaded"
            )
        try:
            brain.start(job)
            self.answer(job, bool(body.get("stream")), usage)
        finally:
            job.gone.set()
            self.server.room.release()

    def answer(self, job: Job, stream: bool, with_usage: bool) -> None:
        said, thought = 0, 0
        split, text = job.split, self.server.brain.tokenizer.detokenizer

        def deltas() -> Iterator[dict[str, Any]]:
            nonlocal said, thought
            for token in self.tokens(job):
                said += 1
                thought += split.part == "reasoning_content"
                text.add_token(token)
                yield from split.add(text.last_segment)
                if split.done:
                    return
            text.finalize()
            yield from split.add(text.last_segment, last=True)

        def end() -> tuple[str, dict[str, Any]]:
            finish = "tool_calls" if split.calls else "stop"
            if (said >= job.limit or job.repeated) and not split.done:
                finish = "length"
            return finish, {
                "prompt_tokens": len(job.ids),
                "completion_tokens": said,
                "total_tokens": len(job.ids) + said,
                "prompt_tokens_details": {"cached_tokens": job.known},
                "completion_tokens_details": {"reasoning_tokens": thought},
            }

        head = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk" if stream else "chat.completion",
            "created": int(time.time()),
            "model": MODEL,
        }
        if stream:
            usage = self.stream(head, deltas(), end, with_usage)
        else:
            message = whole(deltas())
            finish, usage = end()
            choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": finish}
            self.reply({**head, "choices": [choice], "usage": usage})
        self.log_message(
            "%d tokens read (%d known), %d said, %.1f a second",
            len(job.ids),
            job.known,
            usage["completion_tokens"],
            job.speed,
        )

    def stream(
        self,
        head: dict[str, Any],
        deltas: Iterable[dict[str, Any]],
        end: Callable[[], tuple[str, dict[str, Any]]],
        with_usage: bool,
    ) -> dict[str, Any]:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> None:
            choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            self.event({**head, "choices": [choice], **({"usage": None} if with_usage else {})})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.streaming = True
        chunk({"role": "assistant", "content": ""})
        for delta in deltas:
            chunk(delta)
        finish, usage = end()
        chunk({}, finish)
        if with_usage:
            self.event({**head, "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        return usage

    def tokens(self, job: Job) -> Iterator[int]:
        """The tokens of the answer as they come, for as long as the client is there."""
        while True:
            try:
                token = job.out.get(timeout=0.5)
            except queue.Empty:
                token = -1
            readable = select.select([self.connection], [], [], 0)[0]
            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                raise ConnectionAbortedError
            if self.streaming and time.monotonic() - self.wrote > 5:
                self.wfile.write(b": still at it\n\n")  # a comment, so that nobody gives up
                self.wrote = time.monotonic()
            if token is None:
                return
            if isinstance(token, Exception):
                raise token
            if token >= 0:
                yield token


def whole(deltas: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The message that these deltas make together."""
    message: dict[str, Any] = {"role": "assistant", "content": "", "refusal": None}
    for delta in deltas:
        for call in delta.get("tool_calls", []):
            del call["index"]
        for part, new in delta.items():
            message[part] = message[part] + new if part in message else new
    if "tool_calls" in message:
        message["content"] = message["content"] or None
    return message


@contextmanager
def opened(args: Any) -> Iterator[Server]:
    """The server with its model, ready for `serve_forever`."""
    from mlx_lm.utils import load_tokenizer

    from dotori.cli import get_sight, model_folder, turbo_mode
    from dotori.engine import Engine
    from dotori.turbo import turbo

    if not ip_address(args.host).is_loopback and not args.api_key:
        sys.exit("Other machines could use this server: set an api_key first, or host 127.0.0.1.")
    try:
        server = Server(args)
    except OSError as error:
        sys.exit(f"Cannot listen on {args.host}:{args.port}: {error.strerror}")
    folder = model_folder(args)
    print("Opening the model ...", flush=True)
    server.brain = Brain(
        lambda: Engine(
            folder,
            args.pool_gb,
            fast_gpu=args.fast_gpu == "on",
            kv_bits=int(args.kv_bits),
            draft=args.draft == "on",
            turbo=turbo(args),
            matrices=args.matrices,
        ),
        load_tokenizer(folder),
        args,
        lambda: get_sight(args, folder),
    )
    if server.brain.engine.turbo:
        print(turbo_mode(server.brain.engine), flush=True)
    try:
        yield server
    finally:
        server.server_close()
        server.brain.close()


def serve(args: Any) -> None:
    """Runs until Ctrl-C."""
    with opened(args) as server:
        key = "your API key" if args.api_key else "any API key"
        url = f"http://{args.host}:{args.port}/v1"
        print(f"Ready: base URL {url}, {key}. Ctrl-C ends.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nClosing ...")
