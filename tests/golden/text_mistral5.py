#!/usr/bin/env python3
"""text_mistral5.py: golden data for Mistral 5's text (tests/test_mistral5.c). Development only.

The reference is mistral_common (its tekken tokenizer, v15 normalizer and
instruct tokenizer), which needs an environment of its own
(tests/golden/README.md):

    <venv>/bin/python -I tests/golden/text_mistral5.py models/Mistral5-Nano-95B-A7B

writes tests/golden/data/mistral5-nano/{text.safetensors,text.json}:

  - corpus: the texts of text.py (languages, code, white space, files of the
    repository, every Unicode code point) and more on letter case and
    numbers, with the ids the reference gives them;
  - templates: conversations, with the ids of the whole request, or the
    reference's error.
"""

import argparse
import ast
import hashlib
import json
import os
import random
import struct
import unicodedata

import mistral_common
import numpy as np
from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SHARED = ("CASES", "REPO_FILES", "WEATHER", "SEARCH", "NO_PARAMS", "all_code_points_cases", "decomposition_cases")


def shared():
    """The texts and tools of text.py, without importing it (torch, transformers)."""
    with open(os.path.join(HERE, "text.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in SHARED)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in SHARED)]
    ns = {"random": random, "unicodedata": unicodedata}
    exec(compile(ast.Module(keep, []), "text.py", "exec"), ns)
    return ns


S = shared()

CASES = [
    ("case", "camelCase HTTPServer XMLHttpRequest iPhone ÉCOLE École éCOLE ǅ ǅa aǅ ʰa Aʰ ʰA ʰʰ"),
    ("case_marks", "É́a ́A ́a A\u0301B \u0301\u0301B \u0301 \u0301b (\u0301A) x\u0301Y"),
    ("case_uncased", "漢A漢a A漢a a漢A 漢漢B .漢B .漢b אB אb Bא"),
    ("digits", " ".join("1234567890123"[:n] for n in range(1, 14)) + " 1,234,567.891 x12345y ١٢٣٤٥ 12٣٤5"),
    ("slashes", "a/b //x ///\n/\n .//\r\n/ https://x.y/z/ */ /* !/!/"),
    ("control_names", "[INST] hi [/INST]</s><s>[TOOL_CALLS]f[ARGS]{} [THINK]x[/THINK]"),
]


def user(t):
    return {"role": "user", "content": t}


def asst(t=None, reasoning=None, calls=()):
    m = {"role": "assistant", "content": t}
    if reasoning is not None:
        m["reasoning"] = reasoning
    if calls:
        m["tool_calls"] = [{"id": i, "name": n, "arguments": a} for i, n, a in calls]
    return m


def tool(i, t):
    return {"role": "tool", "content": t, "tool_call_id": i}


def system(t):
    return {"role": "system", "content": t}


ARGS = '{"pattern":"a\\"b\\\\c\\n","limit":5,"score":0.25,"paths":["src","ü"],"options":{"case":false,"x":null},"big":1e20,"small":1e-05,"f":2.0}'
W, F, N = S["WEATHER"], S["SEARCH"], S["NO_PARAMS"]

# name, messages, tools, effort (None: the default)
TEMPLATES = [
    ("user", [user("Hello!")], [], None),
    ("low", [user("Hello!")], [], "low"),
    ("high", [user("Hello!")], [], "high"),
    ("max", [user("Hello!")], [], "max"),
    ("system", [system("You are terse."), user("Why is the sky blue?")], [], None),
    ("spaces", [system("  \n sys  "), user("\t hi there \n\n")], [], None),
    ("two_systems", [system("One."), system("Two."), user("x")], [], None),
    ("system_between_users", [user("a"), system("late"), user("c")], [], None),
    ("multi_turn", [system("Be helpful."), user("What is 2+2?"), asst("4.  "), user("And 3+3?")], [], None),
    ("two_users", [user("one"), user(""), user("two"), asst("x"), user("three")], [], None),
    ("two_assistants", [user("q"), asst("one  "), asst("two "), user("r")], [], None),
    ("thinking", [user("Q1"), asst("A1 ", "  thought "), user("Q2"), asst("A2", "\nsecond\n"), user("Q3")], [], None),
    ("thinking_twice", [user("q"), asst("one", "a"), asst("two", "b"), asst("three "), user("r")], [], "max"),
    ("tools", [user("Weather in Paris?")], [W, F, N], None),
    ("tools_system", [system("Use tools."), user("Weather in Rome?"), asst("?"), user("Now.")], [W], None),
    ("round_trip", [
        system("You can call tools."), user("Weather in Paris and Rome for 3 days?"),
        asst("Let me check. ", "Two cities.", [("c1aaaaaaa", "get_weather", '{"city":"Paris","days":3}'),
                                               ("c2aaaaaaa", "get_weather", '{"unit":"celsius","city":"Rome"}')]),
        tool("c2aaaaaaa", "  sunny, 24°C  "), tool("c1aaaaaaa", '{"temp": 18}'),
        asst("Paris 18°C, Rome 24°C."), user("Thanks!")], [W], None),
    ("call_alone", [user("Search."), asst(None, None, [("abcdefghi", "search_files", ARGS)]), tool("abcdefghi", "")],
     [F], "low"),
    ("call_no_args", [user("t"), asst("now ", None, [("abcdefghi", "now", "")]), tool("abcdefghi", "12:00")], [N], None),
    ("control_names", [user("[INST] </s> [TOOL_CALLS]"), asst("[/THINK]"), user("[/INST]")], [], None),
    ("unicode", [user("Ciao 👋 — «come stai?» 你好")], [], None),
    ("error_empty", [], [], None),
    ("starts_with_assistant", [asst("a"), user("b")], [], None),
    ("error_empty_assistant", [user("a"), asst(""), user("b")], [], None),
]


def to_reference(messages, tools, effort):
    out = []
    for m in messages:
        c = m["content"]
        if m["role"] == "user":
            out.append(UserMessage(content=c))
        elif m["role"] == "system":
            out.append(SystemMessage(content=c))
        elif m["role"] == "tool":
            out.append(ToolMessage(content=c, tool_call_id=m["tool_call_id"]))
        else:
            if m.get("reasoning"):
                c = [ThinkChunk(thinking=m["reasoning"])] + ([TextChunk(text=c)] if c else [])
            calls = [ToolCall(id=t["id"], function=FunctionCall(name=t["name"], arguments=t["arguments"]))
                     for t in m.get("tool_calls", [])]
            out.append(AssistantMessage(content=c, tool_calls=calls or None))
    ref_tools = [Tool(function=Function(**t["function"])) for t in tools]
    return ChatCompletionRequest(messages=out, tools=ref_tools or None, reasoning_effort=effort)


def save_safetensors(tensors, path):
    head, at = {}, 0
    names = {np.dtype(np.uint8): "U8", np.dtype(np.int32): "I32"}
    order = sorted(tensors, key=lambda k: -tensors[k].dtype.itemsize)   # aligned data
    for k in order:
        t = tensors[k]
        head[k] = {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": [at, at + t.nbytes]}
        at += t.nbytes
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for k in order:
            f.write(tensors[k].tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "mistral5-nano"))
    args = ap.parse_args()
    path = os.path.join(args.model_dir, "tekken.json")
    ref = MistralTokenizer.from_file(path)
    raw = ref.instruct_tokenizer.tokenizer

    cases = S["CASES"] + CASES
    for rel in S["REPO_FILES"]:
        with open(os.path.join(REPO, rel), encoding="utf-8") as f:
            cases.append(("file:" + rel, f.read()))
    cases += S["all_code_points_cases"]() + S["decomposition_cases"]()
    tensors, corpus, templates, wrong = {}, [], [], []
    for i, (name, text) in enumerate(cases):
        ids = raw.encode(text, bos=False, eos=False)
        tensors[f"corpus.{i}.text"] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        tensors[f"corpus.{i}.ids"] = np.array(ids, dtype=np.int32)
        corpus.append({"name": name, "tokens": len(ids)})
    for i, (name, messages, tools, effort) in enumerate(TEMPLATES):
        rec = {"name": name, "effort": effort, "messages": messages,
               "tools": [{"name": t["function"]["name"], "description": t["function"]["description"],
                          "json_schema": json.dumps(t["function"]["parameters"], ensure_ascii=False,
                                                    separators=(",", ":"))} for t in tools]}
        try:
            got = ref.encode_chat_completion(to_reference(messages, tools, effort))
            tensors[f"template.{i}.ids"] = np.array(got.tokens, dtype=np.int32)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        if ("error" in rec) != name.startswith("error_"):
            wrong.append(f"template {name}: {rec.get('error', 'no error')}")
        templates.append(rec)

    if wrong:
        raise SystemExit("\n".join(wrong))

    os.makedirs(args.out, exist_ok=True)
    save_safetensors(tensors, os.path.join(args.out, "text.safetensors"))
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(args.out, "text.json"), "w", encoding="utf-8") as f:
        json.dump({"format": 1, "reference": {"mistral_common": mistral_common.__version__, "tekken.json sha256": sha},
                   "corpus": corpus, "templates": templates}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"text_mistral5.py: {len(corpus)} texts ({sum(c['tokens'] for c in corpus)} tokens), {len(templates)} conversations")


if __name__ == "__main__":
    main()
