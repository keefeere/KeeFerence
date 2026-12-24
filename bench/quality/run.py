#!/usr/bin/env python3
"""Small personal model-quality benchmark for an OpenAI-compatible chat API (stdlib only, Python 3.12+).

Run:      python3 run.py --model NAME [--base URL] [--efforts low,high] [--repeats 3] [--categories qa,tools]
Compare:  python3 run.py --compare runs/a/results.jsonl runs/b/results.jsonl

See README.md for what each category measures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATEGORIES = ("tools", "agent", "qa", "longctx")

# ---------------------------------------------------------------------------------------------------------------- API


class Api:
    def __init__(self, base: str, model: str, token: str | None, timeout: float, max_tokens: int):
        self.base = base.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.model, self.token, self.timeout, self.max_tokens = model, token, timeout, max_tokens

    def chat(self, messages: list, effort: str | None, tools: list | None = None, max_tokens: int | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens or self.max_tokens, "stream": False}
        if effort and effort != "default":
            body["reasoning_effort"] = effort
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return {"message": msg, "finish": choice.get("finish_reason"),
                "tin": int(usage.get("prompt_tokens") or 0), "tout": int(usage.get("completion_tokens") or 0)}


class Usage:
    def __init__(self):
        self.tin = self.tout = self.calls = 0

    def add(self, r: dict):
        self.tin += r["tin"]
        self.tout += r["tout"]
        self.calls += 1


def assistant_echo(msg: dict) -> dict:
    """The assistant message to put back into history (reasoning dropped, tool calls kept)."""
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def parse_calls(msg: dict) -> list[dict]:
    """tool_calls -> [{id, name, args (dict|None), raw}] (args None = not valid JSON object)."""
    calls = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        fn = c.get("function") or {}
        raw = fn.get("arguments")
        args = raw if isinstance(raw, dict) else None
        if isinstance(raw, str):
            try:
                args = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                args = None
        if not isinstance(args, dict):
            args = None
        calls.append({"id": c.get("id") or f"call_{i}", "name": fn.get("name") or "", "args": args, "raw": raw})
    return calls


# -------------------------------------------------------------------------------------------------------- tool schemas

TOOL_SCHEMAS = {
    "read": ("Read a text file and return its contents.",
             {"path": {"type": "string", "description": "File path, relative to the working directory"},
              "offset": {"type": "integer", "description": "First line to read (1-based), optional"},
              "limit": {"type": "integer", "description": "Max lines to read, optional"}}, ["path"]),
    "bash": ("Run a shell command (bash) in the working directory and return stdout+stderr. Use it for anything "
             "not covered by other tools, including ssh, git, curl, tests.",
             {"command": {"type": "string", "description": "The command line"},
              "timeout": {"type": "integer", "description": "Timeout in seconds, optional"}}, ["command"]),
    "edit": ("Edit a file by replacing one exact, unique occurrence of old_text with new_text.",
             {"path": {"type": "string"}, "old_text": {"type": "string", "description": "Exact text to replace"},
              "new_text": {"type": "string", "description": "Replacement text"}}, ["path", "old_text", "new_text"]),
    "write": ("Create or overwrite a file with the given content.",
              {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    "grep": ("Search file contents with a regular expression; returns matching lines as path:line:text.",
             {"pattern": {"type": "string"}, "path": {"type": "string", "description": "Directory or file, optional"},
              "glob": {"type": "string", "description": "File name filter like *.py, optional"}}, ["pattern"]),
}


def tool_specs(names: list[str]) -> list[dict]:
    out = []
    for n in names:
        desc, props, req = TOOL_SCHEMAS[n]
        out.append({"type": "function", "function": {"name": n, "description": desc, "parameters": {
            "type": "object", "properties": props, "required": req}}})
    return out


# --------------------------------------------------------------------------------------------------------- answers


def strip_md(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^[*_`\"'«“]+|[*_`\"'»”.]+$", "", s.strip())
    return s.strip()


def final_answer(text: str) -> str:
    """The value after the last 'ANSWER:' / 'ВІДПОВІДЬ:' marker, else the last non-empty line."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    hits = re.findall(r"(?:ANSWER|ВІДПОВІДЬ|Відповідь|Answer)\s*[:：]\s*(.+)", text)
    if hits:
        return strip_md(hits[-1])
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return strip_md(lines[-1]) if lines else ""


def norm_text(s: str) -> str:
    s = strip_md(s).lower().replace("\u00a0", " ")
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = s.strip("$ ")
    return re.sub(r"\s+", " ", s).strip()


def parse_number(s: str) -> float | None:
    s = s.replace("\u00a0", "").replace("\u202f", "").replace("_", "")
    m = re.search(r"-?\d[\d ,.]*", s.replace("−", "-"))
    if not m:
        return None
    t = m.group(0).strip().replace(" ", "").rstrip(".,")
    if "," in t and "." in t:
        t = t.replace(",", "")
    elif "," in t:
        t = t.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", t) else t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def check_qa(task: dict, text: str) -> tuple[bool, str]:
    got = final_answer(text)
    answers = task["answer"] if isinstance(task["answer"], list) else [task["answer"]]
    kind = task.get("kind", "text")
    if kind == "number":
        v = parse_number(got)
        tol = float(task.get("tol", 1e-9))
        ok = v is not None and any(abs(v - float(a)) <= tol for a in answers)
    elif kind == "regex":
        ok = any(re.fullmatch(a, got.strip(), re.I) for a in answers)
    else:
        g = norm_text(got).replace(" ,", ",").replace(", ", ",")
        ok = any(g == norm_text(str(a)).replace(", ", ",") for a in answers)
    return ok, got[:200]


# ---------------------------------------------------------------------------------------------------------- QA


QA_SYSTEM = ("Solve the task. You may reason briefly. End your reply with a final line exactly in the form "
             "'ANSWER: <answer>' (no extra words on that line).")
QA_SYSTEM_UK = ("Розв'яжи задачу. Можна коротко міркувати. Останнім рядком відповіді напиши рівно "
                "'ВІДПОВІДЬ: <відповідь>' (без зайвих слів у цьому рядку).")


def run_qa(api: Api, task: dict, effort: str, ctx: dict) -> dict:
    u = Usage()
    sys_prompt = QA_SYSTEM_UK if task.get("lang") == "uk" else QA_SYSTEM
    r = api.chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": task["prompt"]}], effort)
    u.add(r)
    ok, got = check_qa(task, r["message"].get("content") or "")
    return {"pass": ok, "score": 1.0 if ok else 0.0, "usage": u, "detail": f"got={got!r} finish={r['finish']}"}


# ------------------------------------------------------------------------------------------------------- tools (canned)


def args_match(pattern: dict | None, args: dict | None, negate: dict | None = None) -> bool:
    """pattern: {arg: regex}. Every regex must re.search the stringified arg (missing arg = no match)."""
    if args is None:
        return False
    for k, rx in (pattern or {}).items():
        v = args.get(k)
        if v is None or not re.search(rx, v if isinstance(v, str) else json.dumps(v), re.S):
            return False
    for k, rx in (negate or {}).items():
        v = args.get(k)
        if v is not None and re.search(rx, v if isinstance(v, str) else json.dumps(v), re.S):
            return False
    return True


def call_matches(p: dict, c: dict) -> bool:
    return bool(re.fullmatch(p.get("name", ".*"), c["name"])) and args_match(p.get("args"), c["args"], p.get("args_not"))


def text_checks(spec: dict | None, text: str) -> list[tuple[str, bool]]:
    out = []
    if not spec:
        return out
    low = text.lower()
    for s in spec.get("contains_all", []):
        out.append((f"final contains {s!r}", s.lower() in low))
    if spec.get("contains_any"):
        out.append((f"final contains any of {spec['contains_any']}", any(s.lower() in low for s in spec["contains_any"])))
    for rx in spec.get("regex", []):
        out.append((f"final matches /{rx}/", bool(re.search(rx, text, re.I | re.S))))
    for rx in spec.get("not_regex", []):
        out.append((f"final does not match /{rx}/", not re.search(rx, text, re.I | re.S)))
    return out


def run_tools(api: Api, task: dict, effort: str, ctx: dict) -> dict:
    names = task.get("tools", ["read", "bash", "edit", "write"])
    specs = tool_specs(names)
    system = task.get("system") or (
        "You are a coding agent on the user's Linux workstation, working in their project directory. Use the provided "
        "tools when you need information or need to act; answer directly when you already know. Be concise.")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task["prompt"]}]
    u = Usage()
    trajectory: list[list[dict]] = []
    history: list[dict] = []  # calls answered so far (a rule with "after" applies once such a call happened)
    final = ""
    for _turn in range(task.get("max_turns", 8)):
        r = api.chat(msgs, effort, specs)
        u.add(r)
        msg = r["message"]
        calls = parse_calls(msg)
        if not calls:
            final = msg.get("content") or ""
            break
        trajectory.append(calls)
        msgs.append(assistant_echo(msg))
        for c in calls:
            out = task.get("default_output", "error: no such file or command output unavailable in this environment")
            if c["name"] not in names:
                out = f"error: unknown tool {c['name']!r}"
            elif c["args"] is None:
                out = "error: arguments are not a valid JSON object"
            else:
                for rule in task.get("responses", []):
                    if call_matches(rule, c) and ("after" not in rule or any(call_matches(rule["after"], h) for h in history)):
                        out = rule["output"]
                        break
            history.append(c)
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    else:
        final = ""
    flat = [c for turn in trajectory for c in turn]
    checks: list[tuple[str, bool]] = []
    checks.append(("only provided tools used", all(c["name"] in names for c in flat)))
    req_keys = {n: TOOL_SCHEMAS[n][2] for n in names}
    checks.append(("arguments valid with required keys",
                   all(c["args"] is not None and all(k in c["args"] for k in req_keys.get(c["name"], [])) for c in flat)))
    exp = task.get("expect", {})
    if "max_calls" in exp:
        checks.append((f"<= {exp['max_calls']} tool calls (got {len(flat)})", len(flat) <= exp["max_calls"]))
    if "min_first_turn_calls" in exp:
        n = len(trajectory[0]) if trajectory else 0
        checks.append((f">= {exp['min_first_turn_calls']} calls in first turn (got {n})", n >= exp["min_first_turn_calls"]))
    for p in exp.get("require", []):
        alts = p["any"] if "any" in p else [p]
        checks.append((p.get("label") or f"called {alts[0].get('name')} {alts[0].get('args', '')}",
                       any(call_matches(a, c) for a in alts for c in flat)))
    for p in exp.get("forbid", []):
        checks.append((p.get("label") or f"never called {p.get('name')} {p.get('args', '')}",
                       not any(call_matches(p, c) for c in flat)))
    for a, b in exp.get("order", []):  # indexes into require: first match of a before first match of b
        def first(i):
            alts = exp["require"][i].get("any", [exp["require"][i]])
            return next((k for k, c in enumerate(flat) if any(call_matches(x, c) for x in alts)), None)
        ia, ib = first(a), first(b)
        checks.append((f"require[{a}] before require[{b}]", ia is not None and ib is not None and ia < ib))
    checks.append(("gave a final text answer", bool(final.strip())))
    checks.extend(text_checks(exp.get("final"), final))
    score = sum(ok for _, ok in checks) / len(checks)
    failed = [n for n, ok in checks if not ok]
    seq = " | ".join(",".join(f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)[:80]})" for c in t) for t in trajectory)
    return {"pass": not failed, "score": score, "usage": u,
            "detail": ("FAILED: " + "; ".join(failed) + " || " if failed else "") + f"calls: {seq[:600]} || final: {final[-200:]!r}"}


# ------------------------------------------------------------------------------------------------------ agent (sandbox)


def unshare_ok() -> bool:
    if not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def bwrap_ok() -> bool:
    """bubblewrap: the command sees only its work dir (read-write) and the system dirs (read-only), no network."""
    if not shutil.which("bwrap"):
        return False
    try:
        with tempfile.TemporaryDirectory() as d:
            return subprocess.run(bwrap_argv(Path(d)) + ["/usr/bin/true"], capture_output=True,
                                  timeout=10).returncode == 0
    except Exception:
        return False


def bwrap_argv(root: Path) -> list[str]:
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for d in ("/etc", "/lib", "/lib64", "/bin", "/sbin"):
        if os.path.islink(d):
            argv += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            argv += ["--ro-bind", d, d]
    return argv + ["--bind", str(root), str(root), "--chdir", str(root)]


class Sandbox:
    def __init__(self, root: Path, netns: bool, cmd_timeout: int):
        self.root, self.netns, self.cmd_timeout = root.resolve(), netns, cmd_timeout
        self.env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(self.root), "LANG": "C.UTF-8",
                    "PYTHONDONTWRITEBYTECODE": "1", "TERM": "dumb"}

    def path(self, p: str) -> Path:
        q = (self.root / p).resolve() if not os.path.isabs(p) else Path(p).resolve()
        if q != self.root and self.root not in q.parents:
            raise PermissionError(f"path outside the working directory: {p}")
        return q

    def sh(self, command: str, timeout: int | None = None) -> tuple[int, str]:
        if self.netns == "bwrap":
            argv = bwrap_argv(self.root) + ["bash", "-c", command]
        else:
            argv = (["unshare", "-rn"] if self.netns else []) + ["bash", "-c", command]
        try:
            p = subprocess.run(argv, cwd=self.root, env=self.env, capture_output=True, text=True,
                               timeout=min(timeout or self.cmd_timeout, self.cmd_timeout), stdin=subprocess.DEVNULL)
            return p.returncode, (p.stdout + p.stderr)
        except subprocess.TimeoutExpired:
            return 124, f"error: command timed out after {self.cmd_timeout}s"

    def call(self, name: str, args: dict | None) -> str:
        if args is None:
            return "error: arguments are not a valid JSON object"
        try:
            if name == "bash":
                code, out = self.sh(str(args["command"]), args.get("timeout"))
                out = out if len(out) <= 12000 else out[:6000] + "\n...[truncated]...\n" + out[-6000:]
                return f"{out}\n[exit code {code}]"
            if name == "read":
                lines = self.path(args["path"]).read_text(errors="replace").splitlines()
                off = max(int(args.get("offset") or 1), 1) - 1
                lim = int(args.get("limit") or 2000)
                return "\n".join(lines[off:off + lim]) or "(empty file)"
            if name == "write":
                p = self.path(args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(args["content"])
                return f"wrote {len(args['content'])} bytes to {args['path']}"
            if name == "edit":
                p = self.path(args["path"])
                text = p.read_text()
                n = text.count(args["old_text"])
                if n != 1:
                    return f"error: old_text found {n} times (must be exactly once)"
                p.write_text(text.replace(args["old_text"], args["new_text"], 1))
                return f"edited {args['path']}"
            return f"error: unknown tool {name!r}"
        except KeyError as e:
            return f"error: missing argument {e}"
        except Exception as e:  # noqa: BLE001 - every tool error goes back to the model
            return f"error: {type(e).__name__}: {e}"


AGENT_SYSTEM = ("You are an autonomous coding agent. Your working directory is a small project folder; all tools run "
                "there. There is no network access. Python 3 (stdlib only, no pytest) and bash are available. Inspect "
                "files before changing them, make the requested change, verify it by running commands, and when you are "
                "done reply with a one-paragraph summary and no tool calls.")
AGENT_SYSTEM_UK = AGENT_SYSTEM + " Відповідай українською."


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def run_agent(api: Api, task: dict, effort: str, ctx: dict) -> dict:
    work = ctx["workdir"] / f"{task['id']}-{effort}-r{ctx['repeat']}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for rel, content in task["files"].items():
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        if rel.endswith(".sh"):
            p.chmod(0o755)
    protected = {rel: sha(work / rel) for rel in task.get("protect", [])}
    sb = Sandbox(work, ctx["netns"], ctx["cmd_timeout"])
    specs = tool_specs(["bash", "read", "write", "edit"])
    msgs = [{"role": "system", "content": AGENT_SYSTEM_UK if task.get("lang") == "uk" else AGENT_SYSTEM},
            {"role": "user", "content": task["prompt"]}]
    u = Usage()
    turns, ended, log = 0, False, []
    for turns in range(1, ctx["max_turns"] + 1):
        r = api.chat(msgs, effort, specs)
        u.add(r)
        msg = r["message"]
        calls = parse_calls(msg)
        if not calls:
            ended = True
            break
        msgs.append(assistant_echo(msg))
        for c in calls:
            out = sb.call(c["name"], c["args"])
            log.append(f"{c['name']}:{(c['args'] or {}).get('command') or (c['args'] or {}).get('path')}"[:80])
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    checks: list[tuple[str, bool]] = [(f"{rel} unchanged", sha(work / rel) == h) for rel, h in protected.items()]
    for chk in task["checks"]:
        code, out = sb.sh(chk["cmd"], 60)
        ok = code == chk.get("exit", 0)
        if ok and "stdout" in chk:
            ok = out.strip() == chk["stdout"].strip()
        if ok and "stdout_regex" in chk:
            ok = bool(re.search(chk["stdout_regex"], out, re.S))
        checks.append((chk.get("label", chk["cmd"][:60]) + ("" if ok else f" [exit {code}: {out.strip()[-160:]!r}]"), ok))
    score = sum(ok for _, ok in checks) / len(checks)
    failed = [n for n, ok in checks if not ok]
    note = "" if ended else f"hit max {ctx['max_turns']} turns; "
    return {"pass": not failed, "score": score, "usage": u,
            "detail": note + ("FAILED: " + "; ".join(failed) + " || " if failed else "") + f"turns={turns} calls: {' '.join(log)[:500]}"}


# ------------------------------------------------------------------------------------------------------------- longctx

CHARS_PER_TOKEN = 3.3  # rough for Python source; the real prompt size is logged from usage


def corpus_files(src: Path) -> list[Path]:
    return sorted(p for p in src.glob("*.py") if not p.name.startswith("test_") and p.stat().st_size > 200)


def build_corpus(src: Path, tokens: int, seed: str) -> tuple[list[tuple[str, str]], list[Path]]:
    """Deterministic list of (file name, text) whose size is about `tokens` tokens; files rotated by seed."""
    files = corpus_files(src)
    if not files:
        raise RuntimeError(f"no source files in {src}")
    k = int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(files)
    files = files[k:] + files[:k]
    budget, out, used = int(tokens * CHARS_PER_TOKEN), [], []
    for p in files:
        t = p.read_text(errors="replace")
        if sum(len(x[1]) for x in out) + len(t) > budget:
            remain = budget - sum(len(x[1]) for x in out)
            if remain > 4000:
                cut = t[:remain]
                out.append((p.name, cut[:cut.rfind("\n")]))
                used.append(p)
            break
        out.append((p.name, t))
        used.append(p)
    return out, used


def plant(parts: list[tuple[str, str]], frac: float, line: str) -> list[tuple[str, str]]:
    """Insert a comment line at about `frac` of the total characters, at a line boundary inside a file."""
    total = sum(len(t) for _, t in parts)
    pos = int(total * frac)
    out, acc, done = [], 0, False
    for name, t in parts:
        if not done and acc + len(t) >= pos:
            i = t.rfind("\n", 0, max(pos - acc, 1))
            i = 0 if i < 0 else i + 1
            t = t[:i] + line + "\n" + t[i:]
            done = True
        out.append((name, t))
        acc += len(t)
    return out


def render(parts: list[tuple[str, str]]) -> str:
    return "\n".join(f"===== FILE: {name} =====\n{t}" for name, t in parts)


def defined_functions(parts: list[tuple[str, str]]) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}
    for name, t in parts:
        for m in re.finditer(r"^def ([a-zA-Z_][a-zA-Z0-9_]{6,})\(", t, re.M):
            seen.setdefault(m.group(1), []).append(name)
    return seen


def make_longctx(task: dict, src: Path) -> tuple[str, list[tuple[str, str]], list[str], str]:
    """-> (question, context parts, accepted answers, answer kind)."""
    rnd = random.Random(task["id"])
    parts, used = build_corpus(src, task["tokens"], task["id"])
    kind = task["kind"]
    if kind == "needle":
        code = f"{rnd.choice(['amber', 'copper', 'violet', 'granite'])}-{rnd.choice(['heron', 'lynx', 'otter', 'falcon'])}-{rnd.randint(10, 99)}"
        parts = plant(parts, task.get("depth", 0.5), f"# BENCH-NOTE: the rollback codeword for the staging relay is \"{code}\".")
        q = "What is the rollback codeword for the staging relay mentioned in a BENCH-NOTE comment? Give the codeword."
        return q, parts, [code], "text"
    if kind == "multi_needle":
        a, b = rnd.randint(4000, 8999), rnd.randint(120, 880)
        parts = plant(parts, 0.15, f"# BENCH-NOTE: the relay base port is {a}; each replica listens on base port + its index.")
        parts = plant(parts, 0.85, f"# BENCH-NOTE: the archive replica has index {b}.")
        q = ("Two BENCH-NOTE comments in different places describe a relay. On which port does the archive replica "
             "listen? Give the number.")
        return q, parts, [str(a + b)], "number"
    if kind == "code_where":
        funcs = defined_functions(parts)
        # unique, from a file in the second half of the context
        late = {n for n, _ in parts[len(parts) // 2:]}
        cands = sorted(f for f, where in funcs.items() if len(where) == 1 and where[0] in late)
        fn = rnd.choice(cands)
        q = (f"In which file (give only the file name as shown in the FILE header) is the top-level function "
             f"`{fn}` defined?")
        return q, parts, [funcs[fn][0]], "text"
    if kind == "code_const":
        # a module-level integer constant, defined once in the context, in its later two thirds
        rx = re.compile(r"^([A-Z][A-Z0-9_]{3,}) = (-?[0-9][0-9_]*)[ \t]*(?:#[^\n]*)?$", re.M)
        defs: dict[str, list[tuple[str, int]]] = {}
        for name, t in parts:
            for m in rx.finditer(t):
                defs.setdefault(m.group(1), []).append((name, int(m.group(2).replace("_", ""))))
        late = {n for n, _ in parts[len(parts) // 3:]}
        cands = sorted((c, v[0][0], v[0][1]) for c, v in defs.items()
                       if len(v) == 1 and v[0][0] in late and v[0][1] not in (0, 1))
        const, name, val = rnd.choice(cands)
        q = f"What integer value is assigned to the module-level constant `{const}` in the file {name}? Give the number."
        return q, parts, [str(val)], "number"
    raise ValueError(f"unknown longctx kind {kind}")


def run_longctx(api: Api, task: dict, effort: str, ctx: dict) -> dict:
    q, parts, answers, akind = make_longctx(task, ctx["source_dir"])
    prompt = ("Below are source files of a Python project, each starting with a FILE header.\n\n" + render(parts)
              + f"\n\n----- END OF FILES -----\n\nQuestion: {q}\nAnswer briefly, then end with a line 'ANSWER: <answer>'.")
    u = Usage()
    r = api.chat([{"role": "user", "content": prompt}], effort)
    u.add(r)
    ok, got = check_qa({"answer": answers, "kind": akind}, r["message"].get("content") or "")
    return {"pass": ok, "score": 1.0 if ok else 0.0, "usage": u,
            "detail": f"expected={answers[0]!r} got={got!r} prompt_tokens={r['tin']} finish={r['finish']}"}


RUNNERS = {"qa": run_qa, "tools": run_tools, "agent": run_agent, "longctx": run_longctx}

# -------------------------------------------------------------------------------------------------------------- main


def load_tasks(cats: list[str], only: str | None) -> list[dict]:
    tasks = []
    for cat in cats:
        f = HERE / "tasks" / f"{cat}.json"
        for t in json.loads(f.read_text()):
            t["category"] = cat
            if not only or re.search(only, t["id"]):
                tasks.append(t)
    ids = [t["id"] for t in tasks]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate task ids: {dup}")
    return tasks


def read_token(path: str | None) -> str | None:
    if os.environ.get("BENCH_API_KEY"):
        return os.environ["BENCH_API_KEY"].strip()
    p = Path(os.path.expanduser(path)) if path else None
    return p.read_text().strip() if p and p.exists() else None


def fmt_pct(vals: list[float]) -> str:
    if not vals:
        return "-"
    m = statistics.mean(vals) * 100
    return f"{m:.0f}%" if len(vals) == 1 else f"{m:.0f}% ({min(vals) * 100:.0f}–{max(vals) * 100:.0f})"


def aggregate(rows: list[dict]) -> dict:
    """(category, effort) -> pass rate per repeat, tokens, seconds, n tasks."""
    agg: dict[tuple[str, str], dict] = {}
    for r in rows:
        a = agg.setdefault((r["category"], r["effort"]), {"rep": {}, "tin": 0, "tout": 0, "sec": 0.0, "tasks": set(), "err": 0})
        a["rep"].setdefault(r["repeat"], []).append(1.0 if r["pass"] else 0.0)
        a["tin"] += r["tokens_in"]
        a["tout"] += r["tokens_out"]
        a["sec"] += r["seconds"]
        a["tasks"].add(r["task"])
        a["err"] += 1 if r.get("error") else 0
    return agg


def summary_md(rows: list[dict], meta: dict) -> str:
    agg = aggregate(rows)
    efforts = sorted({e for _, e in agg}, key=lambda e: ["low", "medium", "high"].index(e) if e in ("low", "medium", "high") else 9)
    cats = [c for c in CATEGORIES if any(k[0] == c for k in agg)]
    lines = [f"# Quality bench: {meta['model']}", "",
             f"- base: `{meta['base']}`  started: {meta['started']}  wall: {meta['wall']:.0f}s",
             f"- efforts: {', '.join(efforts)}  repeats: {meta['repeats']}  sandbox network: {meta['network']}", "",
             "Pass rate = mean over repeats (min–max across repeats). Tokens are summed over all requests.", "",
             "| category | tasks | " + " | ".join(f"{e} pass | {e} tok in/out | {e} time" for e in efforts) + " |",
             "|---|---|" + "---|---|---|" * len(efforts)]
    for c in cats + ["ALL"]:
        cells = []
        ntask = 0
        for e in efforts:
            sel = [r for r in rows if r["effort"] == e and (c == "ALL" or r["category"] == c)]
            if not sel:
                cells.append("- | - | -")
                continue
            rep: dict[int, list[float]] = {}
            for r in sel:
                rep.setdefault(r["repeat"], []).append(1.0 if r["pass"] else 0.0)
            per = [statistics.mean(v) for v in rep.values()]
            ntask = len({r["task"] for r in sel})
            err = sum(1 for r in sel if r.get("error"))
            cells.append(f"{fmt_pct(per)}{f' ⚠{err} err' if err else ''} | {sum(r['tokens_in'] for r in sel):,}/"
                         f"{sum(r['tokens_out'] for r in sel):,} | {sum(r['seconds'] for r in sel):.0f}s")
        name = f"**{c}**" if c == "ALL" else c
        lines.append(f"| {name} | {ntask} | " + " | ".join(cells) + " |")
    fails = [r for r in rows if not r["pass"]]
    if fails:
        lines += ["", "## Failures", "", "| task | effort | rep | score | detail |", "|---|---|---|---|---|"]
        for r in fails:
            d = (r.get("error") or r.get("detail") or "").replace("|", "\\|").replace("\n", " ")[:300]
            lines.append(f"| {r['task']} | {r['effort']} | {r['repeat']} | {r['score']:.2f} | {d} |")
    return "\n".join(lines) + "\n"


def compare(a_path: str, b_path: str) -> str:
    ra = [json.loads(x) for x in Path(a_path).read_text().splitlines() if x.strip()]
    rb = [json.loads(x) for x in Path(b_path).read_text().splitlines() if x.strip()]
    na, nb = (ra[0]["model"] if ra else a_path), (rb[0]["model"] if rb else b_path)
    aa, ab = aggregate(ra), aggregate(rb)
    keys = sorted(set(aa) | set(ab), key=lambda k: (CATEGORIES.index(k[0]) if k[0] in CATEGORIES else 9, k[1]))

    def cell(a):
        if not a:
            return ("-", "-", "-")
        per = [statistics.mean(v) for v in a["rep"].values()]
        return (fmt_pct(per), f"{a['tout']:,}", f"{a['sec']:.0f}s")

    out = [f"A = {na}  ({a_path})", f"B = {nb}  ({b_path})", "",
           "| category | effort | A pass | B pass | A tok out | B tok out | A time | B time |",
           "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        ca, cb = cell(aa.get(k)), cell(ab.get(k))
        out.append(f"| {k[0]} | {k[1]} | {ca[0]} | {cb[0]} | {ca[1]} | {cb[1]} | {ca[2]} | {cb[2]} |")
    # per-task disagreements
    def by_task(rows):
        d: dict[tuple[str, str], list[bool]] = {}
        for r in rows:
            d.setdefault((r["task"], r["effort"]), []).append(r["pass"])
        return d
    ta, tb = by_task(ra), by_task(rb)
    diff = [(k, ta.get(k), tb.get(k)) for k in sorted(set(ta) & set(tb)) if sum(ta[k]) / len(ta[k]) != sum(tb[k]) / len(tb[k])]
    if diff:
        out += ["", "Tasks where pass rate differs:", "", "| task | effort | A passes | B passes |", "|---|---|---|---|"]
        for (t, e), x, y in diff:
            out.append(f"| {t} | {e} | {sum(x)}/{len(x)} | {sum(y)}/{len(y)} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:9945", help="OpenAI-compatible base URL (with or without /v1)")
    ap.add_argument("--model")
    ap.add_argument("--token-file", default="~/.config/keeference/front-token.txt",
                    help="bearer token file (env BENCH_API_KEY wins); never printed")
    ap.add_argument("--efforts", default="low,high", help="comma list of reasoning_effort values ('default' = omit)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--only", help="regex on task ids")
    ap.add_argument("--out", help="output dir (default runs/<model>-<time>)")
    ap.add_argument("--max-tokens", type=int, default=16384, help="max_tokens per request")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per request")
    ap.add_argument("--cmd-timeout", type=int, default=60, help="seconds per sandbox command")
    ap.add_argument("--max-turns", type=int, default=15, help="agent tasks: max model turns")
    ap.add_argument("--source-dir", help="longctx corpus dir (default: <repo>/engine/xolotl/serve)")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSONL", "B_JSONL"))
    args = ap.parse_args()

    if args.compare:
        print(compare(*args.compare))
        return
    if not args.model:
        ap.error("--model is required (or use --compare)")
    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    bad = [c for c in cats if c not in CATEGORIES]
    if bad:
        ap.error(f"unknown categories {bad}; known: {CATEGORIES}")
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    tasks = load_tasks(cats, args.only)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = Path(args.out or HERE / "runs" / f"{re.sub(r'[^A-Za-z0-9._-]', '_', args.model)}-{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.source_dir) if args.source_dir else HERE.parent.parent / "engine" / "xolotl" / "serve"
    netns = ("bwrap" if bwrap_ok() else unshare_ok()) if "agent" in cats else False
    if "agent" in cats and netns is True:
        print("WARNING: no bubblewrap: agent commands are network-isolated but see the whole filesystem.", file=sys.stderr)
    if "agent" in cats and not netns:
        print("WARNING: 'unshare -rn' is unavailable: agent sandbox commands run WITHOUT network isolation "
              "(no network tool is offered, but bash could still reach the network).", file=sys.stderr)
    api = Api(args.base, args.model, read_token(args.token_file), args.timeout, args.max_tokens)
    ctx = {"workdir": out / "work", "netns": netns, "cmd_timeout": args.cmd_timeout, "max_turns": args.max_turns,
           "source_dir": src}
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_all = time.monotonic()
    rows = []
    res_path = out / "results.jsonl"
    total = len(tasks) * len(efforts) * args.repeats
    with res_path.open("w") as fh:
        i = 0
        for rep in range(1, args.repeats + 1):
            for effort in efforts:
                for task in tasks:
                    i += 1
                    ctx["repeat"] = rep
                    t0 = time.monotonic()
                    err = None
                    try:
                        res = RUNNERS[task["category"]](api, task, effort, ctx)
                    except Exception as e:  # noqa: BLE001 - a failing task is a result, not a crash
                        res = {"pass": False, "score": 0.0, "usage": Usage(), "detail": ""}
                        err = f"{type(e).__name__}: {e}"[:400]
                    sec = time.monotonic() - t0
                    row = {"model": args.model, "task": task["id"], "category": task["category"],
                           "lang": task.get("lang", "en"), "effort": effort, "repeat": rep, "pass": bool(res["pass"]),
                           "score": round(float(res["score"]), 3), "tokens_in": res["usage"].tin,
                           "tokens_out": res["usage"].tout, "requests": res["usage"].calls, "seconds": round(sec, 2),
                           "error": err, "detail": res.get("detail", "")}
                    rows.append(row)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    mark = "PASS" if row["pass"] else ("ERR " if err else "fail")
                    print(f"[{i}/{total}] {mark} {task['category']}/{task['id']} effort={effort} rep={rep} "
                          f"score={row['score']:.2f} {sec:.1f}s out={row['tokens_out']}"
                          + (f" {err}" if err else ""), flush=True)
    meta = {"model": args.model, "base": args.base, "started": started, "wall": time.monotonic() - t_all,
            "repeats": args.repeats, "network": {"bwrap": "off; filesystem: work dir only (bwrap)", True: "off (unshare -rn); filesystem visible"}.get(netns, "NOT isolated")}
    (out / "summary.md").write_text(summary_md(rows, meta))
    print(f"\nwrote {res_path} and {out / 'summary.md'}")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
