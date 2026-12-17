#!/usr/bin/env python3
"""Evaluate one translation backend against the checked-in JSONL datasets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("colloquial", "finance")
NUMBER = re.compile(
    r"(?<![0-9.])(?:([+-])[ \t]*)?((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    r"(?:\.[0-9]+)?|\.[0-9]+)([ \t]*%)?"
)
HYPHEN_RANGE = re.compile(r"(?<=[0-9])(?:-|[ \t]+-[ \t]+)(?=\$?[0-9])")


def load_cases(datasets):
    seen = set()
    hashes = {}
    cases = []
    for dataset in datasets:
        raw = (ROOT / "benchmarks" / "data" / f"{dataset}.jsonl").read_bytes()
        hashes[dataset] = hashlib.sha256(raw).hexdigest()
        for line in raw.decode("utf-8").splitlines():
            case = json.loads(line)
            if case["id"] in seen:
                raise ValueError(f"duplicate case: {case['id']}")
            seen.add(case["id"])
            cases.append({**case, "dataset": dataset})
    return cases, hashes


def normalized(text):
    return unicodedata.normalize("NFKC", text).replace("−", "-")


def numbers(text):
    # Compact 150-152 is a range, not 150 followed by negative 152.
    text = HYPHEN_RANGE.sub(" – ", normalized(text))
    return Counter(
        (Decimal((match[1] or "") + match[2].replace(",", "")), bool(match[3]))
        for match in NUMBER.finditer(text)
    )


def inspect_translation(case, translation):
    source_numbers = numbers(case["source"])
    actual_numbers = numbers(translation)
    target = normalized(translation)
    missing_literals = [
        literal for literal in case.get("required_literals", [])
        if not re.search(r"(?<![a-zA-Z0-9_])" + re.escape(normalized(literal))
                         + r"(?![a-zA-Z0-9_])", target, re.IGNORECASE | re.ASCII)
    ]

    def display(bag):
        values = []
        for number, percent in sorted(bag.elements()):
            value = format(number, "f")
            if "." in value:
                value = value.rstrip("0").rstrip(".")
            values.append(value + ("%" if percent else ""))
        return values

    return {
        "missing_numbers": display(source_numbers - actual_numbers),
        "extra_numbers": display(actual_numbers - source_numbers),
        "missing_literals": missing_literals,
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def translate_http(endpoint, timeout, token, backend, model, source):
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if backend == "llama":
        body = {
            "model": model,
            "messages": [{"role": "user", "content":
                          "将以下文本翻译为简体中文，注意只需要输出翻译后的结果，"
                          "不要额外解释：\n\n" + source}],
            "temperature": 0,
            "max_tokens": 256,
        }
    else:
        body = {"text": source}
    request = Request(endpoint, json.dumps(body).encode("utf-8"), headers)
    try:
        with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
            raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("response is too large")
            data = json.loads(raw)
    except HTTPError as exc:
        exc.close()
        raise
    if backend == "llama":
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("completion truncated")
        return choice["message"]["content"]
    return data["translation"]


def measure(translate, job, *, deadline_ms=3000):
    case, iteration = job
    started = time.perf_counter()
    row = {"id": case["id"], "dataset": case["dataset"], "iteration": iteration,
           "source": case["source"], "reference": case["reference"],
           "review_checks": case["checks"]}
    try:
        output = translate(case["source"])
        if not isinstance(output, str) or not output.strip():
            raise ValueError("translation must be nonempty text")
    except Exception as exc:
        row["latency_ms"] = (time.perf_counter() - started) * 1000
        row["error"] = f"HTTP_{exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        return row
    row["latency_ms"] = (time.perf_counter() - started) * 1000
    if row["latency_ms"] >= deadline_ms:
        row["error"] = "DeadlineExceeded"
        return row
    row["translation"] = output
    row["heuristic_flags"] = inspect_translation(case, output)
    return row


def summarize(rows):
    success = [row for row in rows if "error" not in row]
    times = sorted(row["latency_ms"] for row in success)

    def percentile(p):
        return round(times[math.ceil(p * len(times)) - 1], 2) if times else None

    return {
        "requests": len(rows), "case_count": len({row["id"] for row in rows}),
        "successes": len(success), "success_rate": len(success) / len(rows) if rows else None,
        "within_1s": sum(sample <= 1000 for sample in times),
        "within_1s_rate": sum(sample <= 1000 for sample in times) / len(rows) if rows else None,
        "max_success_ms": round(max(times), 2) if times else None,
        "errors": dict(Counter(row["error"] for row in rows if "error" in row)),
        "success_latency_ms": {"p50": percentile(0.50), "p95": percentile(0.95),
                               "p99": percentile(0.99)},
        "heuristic_flagged_successes": sum(any(row["heuristic_flags"].values()) for row in success),
    }


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("opus", "rules", "http", "llama"), required=True)
    parser.add_argument("--normalize-finance", action="store_true", help="apply source normalization before OPUS")
    parser.add_argument("--protect-entities", action="store_true", help="test round trips of entity markers on supported finance formats")
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--case-id", action="append", help="repeat to run selected case IDs only")
    parser.add_argument("--endpoint", help="complete URL for the HTTP/llama backend")
    parser.add_argument("--model", default="local", help="model name served by llama-server")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--beam-size", type=positive_int, default=1)
    parser.add_argument("--concurrency", type=positive_int, default=1)
    parser.add_argument("--repeats", type=positive_int, default=1)
    parser.add_argument("--timeout", type=positive_int, default=3, help="HTTP socket timeout in seconds, capped by deadline")
    parser.add_argument("--deadline-ms", type=positive_int, default=3000, help="hard result deadline, at most 3000 ms")
    parser.add_argument("--label", required=True, help="backend revision / run label")
    parser.add_argument("--output", type=Path, help="write report to a new file, or default to stdout")
    args = parser.parse_args(argv)
    if args.deadline_ms > 3000:
        parser.error("--deadline-ms cannot exceed 3000")
    if args.protect_entities and not args.normalize_finance:
        parser.error("--protect-entities requires --normalize-finance")
    if args.normalize_finance and args.backend != "opus":
        parser.error("--normalize-finance requires --backend opus")
    sys.path.insert(0, str(ROOT / "src"))
    from flashmt.pipeline.deadline import DeadlineRunner
    from flashmt.pipeline.trading import normalize_for_opus, translate_by_rule, translate_with_entity_markers

    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    cases, hashes = load_cases(datasets)
    if args.case_id:
        requested = set(args.case_id)
        unknown = requested - {case["id"] for case in cases}
        if unknown:
            parser.error(f"unknown case IDs in selected datasets: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in requested]
        datasets = tuple(name for name in datasets if any(case["dataset"] == name for case in cases))
        hashes = {name: hashes[name] for name in datasets}

    if args.backend == "opus":
        if not args.model_dir or not args.tokenizer_dir:
            parser.error("opus requires --model-dir and --tokenizer-dir")
        from flashmt.engines.opus import OpusEngine

        try:
            engine = OpusEngine(args.model_dir, args.tokenizer_dir, threads=args.threads,
                                workers=args.concurrency, beam_size=args.beam_size)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            parser.exit(2, f"Could not initialize OPUS: {exc}\n")

        def translate(text):
            if args.protect_entities:
                return translate_with_entity_markers(engine, text)
            return engine(normalize_for_opus(text) if args.normalize_finance else text)

        config = {"threads_per_worker": args.threads, "beam_size": args.beam_size,
                  "normalize_finance": args.normalize_finance, "protect_entities": args.protect_entities}
    elif args.backend == "rules":
        translate = translate_by_rule
        config = {}
    else:
        endpoint = urlsplit(args.endpoint or "")
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username is not None:
            parser.error("http/llama requires a complete HTTP(S) --endpoint without URL credentials")
        token = os.environ.get("FLASHMT_API_KEY")
        if token and endpoint.scheme != "https" and endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
            parser.error("the API key may only be sent over HTTPS or to loopback")
        socket_seconds = min(args.timeout, args.deadline_ms / 1000)
        translate = partial(translate_http, args.endpoint, socket_seconds, token, args.backend, args.model)
        config = {"http_socket_timeout_s": socket_seconds, "llama_model": args.model if args.backend == "llama" else None}

    seed = 2026
    jobs = [(case, iteration) for iteration in range(1, args.repeats + 1) for case in cases]
    random.Random(seed).shuffle(jobs)
    warmup_case = {"id": "warmup", "dataset": "warmup", "source": "See you later.",
                   "reference": "回头见。", "checks": []}
    if args.backend == "rules" or args.protect_entities:
        warmup_case = {**warmup_case, "source": "SPY calls at $1.20"}
    ran_at = datetime.now(timezone.utc).isoformat()
    with (
        DeadlineRunner(translate, workers=args.concurrency, seconds=args.deadline_ms / 1000) as bounded,
        ThreadPoolExecutor(max_workers=args.concurrency) as executor,
    ):
        sample = partial(measure, bounded, deadline_ms=args.deadline_ms)
        warmups = list(executor.map(sample, [(warmup_case, i) for i in range(1, args.concurrency + 1)]))
        start = time.perf_counter()
        rows = list(executor.map(sample, jobs))
        elapsed = time.perf_counter() - start

    report = {
        "run_at_utc": ran_at, "label": args.label, "backend": args.backend,
        "config": {**config, "concurrency": args.concurrency, "repeats": args.repeats,
                   "deadline_ms": args.deadline_ms, "warmup_requests": len(warmups),
                   "warmup_errors": summarize(warmups)["errors"], "shuffle_seed": seed,
                   "case_ids": sorted(args.case_id) if args.case_id else None},
        "dataset_sha256": hashes,
        "wall_time_s": round(elapsed, 4),
        "attempts_per_s": round(len(rows) / elapsed, 2),
        "successes_per_s": round(sum("error" not in row for row in rows) / elapsed, 2),
        "summary": {name: summarize([row for row in rows if row["dataset"] == name])
                    for name in datasets},
        "results": rows,
    }
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
