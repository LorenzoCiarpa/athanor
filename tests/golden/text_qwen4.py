#!/usr/bin/env python3
"""text_qwen4.py: golden data for Qwen4's chat encoding and output parser
(step C9 of the cpu-only line; tests/test_qwen4.c, qwen4_text_golden).
Development only.

The reference is the checkpoint's own encoding_qwen4.py (Qwen4ChatEncoder,
parse_assistant_response_ids), which needs no tokenizer to render:

  - templates: the conversations of text.py (Qwen3.5's cases) and a few of
    Qwen4's own (tool results reordered by their call ids, system messages
    anywhere, tags in text), rendered by render_string with
    enable_thinking = the case's thinking flag (effort high, or off), byte for
    byte; with --tokenizer (tokenizer-compat/tokenizer.json) also the ids
    of the rendered string, as athanor tokenizes it;
  - corpus (with --tokenizer): text.py's texts (hand-written cases, files of
    this repository, every code point in a few contexts, decompositions with
    shuffled marks) and the ids the checkpoint's tokenizer.json gives them
    with the tokenizers library (no NFC, ignore_merges);
  - parse: model outputs, and the reasoning, content and tool calls the
    reference parser gives for them. Its input is token ids whose control
    tokens (<think>, </think>, <tool_call>, </tool_call>, <|im_end|>) delimit
    the blocks; a stand-in tokenizer gives each tag an id and every other
    character its own, so decoding is exact.

    tests/golden/.venv-qwen4/bin/python -I tests/golden/text_qwen4.py models/Qwen4-35B-A3B-FP8 \\
        --tokenizer models/Qwen4-35B-A3B-FP8/tokenizer-compat/tokenizer.json

writes tests/golden/data/qwen4-35b-a3b/text.json (and, with --tokenizer,
text.safetensors: the corpus's texts, ids and decoded texts).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    sys.dont_write_bytecode = True   # nothing written next to the checkpoint's encoding_qwen4.py
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


def call(name, args, cid=None):
    c = {"type": "function", "function": {"name": name, "arguments": args}}
    if cid is not None:
        c["id"] = cid
    return c


def qwen4_cases(text):
    """Qwen4's own conversations: (name, messages, tools, generate, thinking)."""
    return [
        ("q4_tool_results_reordered", [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {"role": "assistant", "content": "", "tool_calls": [call("get_weather", {"city": "Paris"}, "a1"),
                                                                 call("get_weather", {"city": "Rome"}, "b2")]},
            {"role": "tool", "content": "Rome: 24", "tool_call_id": "b2"},
            {"role": "tool", "content": "Paris: 18", "tool_call_id": "a1"},
        ], [text.WEATHER], True, True),
        ("q4_tool_results_unmatched", [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [call("get_weather", {"city": "Paris"}, "a1")]},
            {"role": "tool", "content": "second", "tool_call_id": "zz"},
            {"role": "tool", "content": "first", "tool_call_id": "a1"},
        ], [text.WEATHER], True, False),
        ("q4_system_late", [
            {"role": "user", "content": "a"},
            {"role": "system", "content": "late"},
            {"role": "user", "content": "b"},
        ], None, True, True),
        ("q4_tags_in_text", [
            {"role": "user", "content": "Write <think> and </think> and <tool_call> literally."},
        ], None, True, False),
        ("q4_assistant_whitespace", [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": " \n Answer with trailing space. \n", "reasoning_content": "\n\n  why \n"},
            {"role": "user", "content": "Q2"},
        ], None, True, True),
        ("q4_call_values", [
            {"role": "user", "content": "Run it."},
            {"role": "assistant", "content": "Running.", "tool_calls": [call("search_files", {
                "pattern": "x", "limit": 5, "recursive": False, "n": None, "paths": ["a", "b"], "opts": {"k": 1}})]},
        ], [text.SEARCH], True, True),
    ]


# Model outputs for the parser: (name, thinking, output). With thinking the
# generation prompt ended in <think>, which the reference's input includes;
# without, it ended in <think></think>.
PARSE = [
    ("think_answer", True, "Two plus two.\nIt is 4.</think>The answer is 4."),
    ("think_newlines", True, "\n\nreason\n\n</think>\n\nAnswer\n"),
    ("think_empty", True, "</think>Direct."),
    ("plain", False, "Plain answer, no thinking."),
    ("plain_with_tags", False, "Text with <think> inside and a < sign."),
    ("one_call", True, "Need the weather.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                       "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"),
    ("two_calls", False, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
                         "</tool_call><tool_call>\n<function=now>\n</function>\n</tool_call>"),
    ("call_values", False, "Searching.<tool_call>\n<function=search_files>\n<parameter=pattern>\n*.c\n</parameter>\n"
                           "<parameter=limit>\n10\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n"
                           "<parameter=opts>\n{\"case\": false, \"x\": null}\n</parameter>\n<parameter=paths>\n"
                           "[\"src\", \"ü\"]\n</parameter>\n<parameter=zip>\n007\n</parameter>\n<parameter=text>\n"
                           "line one\nline two\n</parameter>\n<parameter=none>\nnull\n</parameter>\n</function>\n"
                           "</tool_call>"),
    ("im_end", False, "Done.<|im_end|>"),
]

TAGS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"]


class CharTokenizer:
    """Each tag one id (allow_special), every other character its own."""

    def tokenize_segment(self, text, allow_special=True):
        ids, i = [], 0
        while i < len(text):
            tag = next((t for t in TAGS if allow_special and text.startswith(t, i)), None)
            if tag:
                ids.append(-1 - TAGS.index(tag))
                i += len(tag)
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, **kw):
        return "".join(TAGS[-1 - i] if i < 0 else chr(i) for i in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--tokenizer", help="tokenizer-compat/tokenizer.json, for the ids of the rendered prompts")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "qwen4-35b-a3b"))
    args = ap.parse_args()
    enc_path = os.path.join(args.model_dir, "encoding_qwen4.py")
    enc = load("encoding_qwen4", enc_path)
    text = load("athanor_text_cases", os.path.join(HERE, "text.py"))
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)

    encoder = enc.Qwen4ChatEncoder(None)
    templates = []
    for name, messages, tools, gen, think in list(text.TEMPLATES) + qwen4_cases(text):
        rec = {"name": name, "generate": gen, "thinking": think}
        rec["messages"], rec["tools"] = text.c_view(messages, tools)
        for m, c in zip(messages, rec["messages"]):   # call ids too (c_view leaves them out)
            for t, ct in zip(m.get("tool_calls", []), c.get("tool_calls", [])):
                if "id" in t:
                    ct["id"] = t["id"]
        try:
            s = encoder.render_string(messages, tools, add_generation_prompt=gen, enable_thinking=think)
        except ValueError as e:
            rec["error"] = str(e)
            templates.append(rec)
            continue
        rec["text"] = s
        if tok:
            rec["ids"] = tok.encode(s, add_special_tokens=False).ids
        templates.append(rec)

    corpus = []
    if tok:
        repo = os.path.dirname(os.path.dirname(HERE))
        cases = list(text.CASES)
        for rel in text.REPO_FILES:
            with open(os.path.join(repo, rel), encoding="utf-8") as f:
                cases.append(("file:" + rel, f.read()))
        cases += text.all_code_points_cases() + text.decomposition_cases()
        import numpy as np
        from safetensors.numpy import save_file
        tensors = {}
        for i, (name, t) in enumerate(cases):
            ids = tok.encode(t, add_special_tokens=False).ids
            back = tok.decode(ids, skip_special_tokens=False)
            tensors[f"corpus.{i}.text"] = np.frombuffer(t.encode("utf-8"), dtype=np.uint8).copy()
            tensors[f"corpus.{i}.ids"] = np.array(ids, dtype=np.int32)
            tensors[f"corpus.{i}.decoded"] = np.frombuffer(back.encode("utf-8"), dtype=np.uint8).copy()
            corpus.append({"name": name, "bytes": len(t.encode("utf-8")), "tokens": len(ids)})
        os.makedirs(args.out, exist_ok=True)
        save_file(tensors, os.path.join(args.out, "text.safetensors"))

    ct = CharTokenizer()
    parse = []
    for name, think, out in PARSE:
        prefill = "<think>" if think else "<think></think>"
        r = enc.parse_assistant_response_ids(ct.tokenize_segment(prefill + out), ct)
        parse.append({"name": name, "thinking": think, "output": out,
                      "reasoning": r["reasoning_content"], "content": r["content"],
                      "tool_calls": [{"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}
                                     for c in r["tool_calls"]]})

    with open(enc_path, "rb") as f:
        enc_sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "about": "athanor Qwen4 text golden data: tests/golden/text_qwen4.py, checked by tests/test_qwen4.c",
        "reference": {"encoding_qwen4.py sha256": enc_sha},
        "templates": templates,
        "parse": parse,
        "corpus": corpus,
    }
    if args.tokenizer:
        with open(args.tokenizer, "rb") as f:
            manifest["reference"]["tokenizer.json sha256"] = hashlib.sha256(f.read()).hexdigest()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "text.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(templates)} templates ({sum('error' in t for t in templates)} errors), {len(parse)} parser cases, "
          f"{len(corpus)} corpus texts ({sum(c['tokens'] for c in corpus)} tokens)")


if __name__ == "__main__":
    sys.exit(main())
