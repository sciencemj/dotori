"""`dotori pi` with a stand-in for pi that tells what it got and asks the server a question."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("mlx.core")
from test_server import Engine, Tokenizer, end, start  # noqa: E402

from dotori import cli, pi, settings  # noqa: E402
from dotori.cli import arguments, for_pi  # noqa: E402
from dotori.pictures import Picture  # noqa: E402
from dotori.server import Brain, Server  # noqa: E402

PI = """#!{python}
import json, os, sys, urllib.request
given = sys.argv[1:]
provider = json.loads(os.environ["DOTORI_PI"])
model, key = provider["models"][0]["id"], os.environ[provider["apiKey"][1:]]
body = {{"model": model, "messages": [{{"role": "user", "content": "Hi"}}]}}
head = {{"Content-Type": "application/json", "Authorization": "Bearer " + key}}
url = provider["baseUrl"] + "/chat/completions"
ask = urllib.request.Request(url, json.dumps(body).encode(), head)
with urllib.request.urlopen(ask) as answer:
    kind = json.load(answer)["object"]
json.dump([given, provider, kind], open({out!r}, "w"))
print("on the screen", file=sys.stderr)
sys.exit(3)
"""


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where the stand-in for pi writes what it got."""
    out, program = tmp_path / "got.json", tmp_path / "bin/pi"
    program.parent.mkdir()
    program.write_text(PI.format(python=sys.executable, out=str(out)))
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(program.parent), prepend=":")
    return out


def of(**changed: Any) -> Any:
    values = {name: s.default for name, s in settings.SETTINGS.items()}
    return SimpleNamespace(**(values | {"rest": []} | changed))


def test_what_is_for_pi_and_what_for_dotori():
    assert for_pi(["pi"]) == ([], [])
    given = ["--turbo", "on", "--pool-gb=3", "pi", "--continue", "pi", "--think", "x"]
    assert for_pi(given) == (["--turbo", "on", "--pool-gb=3"], ["--continue", "pi", "--think", "x"])
    for no in (["what", "is", "pi"], ["--think", "low"], [], ["--", "pi"], ["--api-key", "pi"]):
        assert for_pi(no) == (no, None)
    args = arguments(["--turbo", "on", "pi", "-c", "--thinking", "low"])
    assert (args.command, args.turbo, args.rest) == ("pi", "on", ["-c", "--thinking", "low"])
    assert arguments(["--", "pi"]).command == "chat"


def test_conversations_with_pi_may_be_longer(monkeypatch: pytest.MonkeyPatch):
    assert arguments(["pi"]).context == 128_000 and arguments([]).context == 64_000
    assert arguments(["--context", "64000", "pi"]).context == 64_000
    values, _ = settings.load()
    monkeypatch.setattr(settings, "load", lambda: (values | {"context": 32_000}, []))
    assert arguments(["pi"]).context == 32_000


def test_the_server_runs_as_long_as_pi(
    fake: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    servers: list[Server] = []

    @contextmanager
    def opened(args: Any) -> Iterator[Server]:
        server = Server(args)
        args.port = server.server_port
        server.brain = Brain(Engine, Tokenizer(), args)
        servers.append(server)
        yield server
        server.server_close()
        server.brain.close()

    monkeypatch.setattr(pi, "opened", opened)
    monkeypatch.setattr(pi, "there", lambda _: False)
    args = of(port=0, api_key="$secret", context=5000, think="high", rest=["-p", "Fix it"])
    assert pi.run(args) == 3
    given, provider, kind = json.loads(fake.read_text())
    assert given[2:] == ["--model", "dotori/qwen4-35b-a3b", "--thinking", "high", "-p", "Fix it"]
    assert kind == "chat.completion" and "$secret" not in json.dumps(provider)
    model = provider["models"][0]
    assert (model["contextWindow"], model["maxTokens"]) == (5000, 5000)
    assert model["thinkingLevelMap"]["off"] == "none"
    assert given[:2] == ["--extension", str(pi.EXTENSION)] and servers[0].brain.engine.closed
    # the screen is for pi: the server's lines are in a file
    assert capfd.readouterr().err == "on the screen\n"
    assert "tokens read" in (pi.history.folder().parent / "pi.log").read_text()


def test_a_server_that_runs_already_is_used_and_left_alone(
    fake: Path, capsys: pytest.CaptureFixture[str]
):
    server = start(Tokenizer(), Engine, api_key="k", context=5000)
    try:
        args = of(port=server.server_port, api_key="k", host="0.0.0.0", context=128_000)
        assert pi.there(args) == 5000 and not pi.there(of(port=server.server_port, api_key="other"))
        assert pi.run(args) == 3
        _, provider, kind = json.loads(fake.read_text())
        assert kind == "chat.completion" and provider["models"][0]["contextWindow"] == 5000
        assert "Using the dotori that runs" in capsys.readouterr().out and pi.there(args)
    finally:
        end(server)
    assert not pi.there(args)


INSIDE = """
import extension from {file!r};
const told = [], pi = {{
  registerProvider: (name, provider) => told.push([name, provider.models[0].id]),
  on: (event, act) => (pi[event] = act),
  registerCommand: (name, command) => (pi[name] = command),
}};
const setStatus = (_, text) => told.push(text ?? null), notify = (...all) => told.push(all);
const ctx = {{ ui: {{ setStatus, notify }} }};
extension(pi);
await pi.session_start({{}}, ctx);
for (const how of ["on", "", "of", "extreme", " off "]) await pi.turbo.handler(how, ctx);
told.push(pi.turbo.getArgumentCompletions("of"), pi.turbo.getArgumentCompletions("on"));
console.log(JSON.stringify(told));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js, as pi does")
def test_turbo_mode_inside_pi():
    server = start(Tokenizer(), Engine, api_key="k", turbo="off")
    try:
        provider = json.dumps(pi.provider(of(port=server.server_port)))
        env = {**os.environ, "DOTORI_PI": provider, pi.KEY: "k"}
        code = INSIDE.format(file=pi.EXTENSION.as_uri())
        node = ["node", "--no-warnings", "--input-type=module", "-e", code]
        out = subprocess.run(node, env=env, capture_output=True, text=True, timeout=30)
    finally:
        end(server)
    assert json.loads(out.stdout or "0") == [
        ["dotori", "qwen4-35b-a3b"],
        None,
        "turbo mode on",
        ["turbo mode on", "info"],
        "turbo mode on",
        ["turbo mode on", "info"],
        ["Turbo mode: turbo must be one of: on, extreme, off.", "error"],
        "extreme turbo mode on",
        ["extreme turbo mode on", "info"],
        None,
        ["turbo mode off", "info"],
        [{"value": "off", "label": "off"}],
        None,
    ], out.stderr


def test_without_pi_nothing_is_opened(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PATH", "/nowhere")
    monkeypatch.setattr(sys, "argv", ["dotori", "pi"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(cli, "model_folder", lambda _: pytest.fail("opened"))
    with pytest.raises(SystemExit, match="https://pi.dev"):
        cli.main()


def test_without_pillow_a_command_is_named(
    fake: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setattr(cli, "find_spec", lambda _: None)
    monkeypatch.setattr(pi, "find_spec", lambda _: None)
    with pytest.raises(ValueError, match="uvx"):
        Picture.open(b"")

    monkeypatch.setattr(sys, "argv", ["dotori", "--picture", "a.jpg", "What?"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(cli, "model_folder", lambda _: pytest.fail("opened"))
    with pytest.raises(SystemExit, match="uvx"):
        cli.main()

    server = start(Tokenizer(), Engine)
    try:
        assert pi.run(of(port=server.server_port)) == 3
    finally:
        end(server)
    assert 'uvx "dotori[pictures]" pi' in capsys.readouterr().out
    assert json.loads(fake.read_text())[1]["models"][0]["input"] == ["text"]
