import io
import json
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import unittest
from unittest.mock import patch

from benchmarks import run


class BenchmarkTests(unittest.TestCase):
    def test_datasets_have_unique_ids_and_review_criteria(self):
        cases, hashes = run.load_cases(run.DATASETS)
        self.assertEqual(set(hashes), set(run.DATASETS))
        for dataset in run.DATASETS:
            self.assertGreaterEqual(sum(case["dataset"] == dataset for case in cases), 10)
        for case in cases:
            for key in ("source", "reference", "checks"):
                self.assertTrue(case[key], (case["id"], key))
        by_id = {case["id"]: case for case in cases}
        self.assertIn("$145 PUTS ODTE .45", by_id["fin-001"]["source"])
        self.assertIn("OUT 80%", by_id["fin-002"]["source"])

    def test_preserved_values_and_literals(self):
        case = {"source": "SPCX $145 .45 -2.50% 64,000 150-152 0DTE",
                "required_literals": ["SPCX"]}
        equivalent = "ＳＰＣＸ的 $145、0.45、− 2.5％、64000、150 - 152，0DTE"
        self.assertFalse(any(run.inspect_translation(case, equivalent).values()))
        wrong = "XSPCX 145 45 2.5% 64000 150 152 0DTE"
        flags = run.inspect_translation(case, wrong)
        self.assertEqual(flags["missing_literals"], ["SPCX"])
        self.assertEqual(flags["missing_numbers"], ["-2.5%", "0.45"])
        self.assertEqual(flags["extra_numbers"], ["2.5%", "45"])

    def test_numeric_flags_do_not_claim_semantic_correctness(self):
        case = {"source": "Buy at 150; sell at 165."}
        self.assertFalse(any(run.inspect_translation(case, "150 卖出，165 买入。").values()))

    def test_summary_handles_failures_and_small_samples(self):
        summary = run.summarize([
            {"id": "x", "latency_ms": 4, "heuristic_flags": {"x": ["bad"]}},
            {"id": "x", "latency_ms": 90, "error": "HTTP_503"},
            {"id": "y", "latency_ms": 2, "heuristic_flags": {"x": []}},
        ])
        self.assertEqual(summary["errors"], {"HTTP_503": 1})
        self.assertEqual(summary["success_rate"], 2 / 3)
        self.assertEqual(summary["success_latency_ms"], {"p50": 2, "p95": 4, "p99": 4})
        self.assertEqual(summary["heuristic_flagged_successes"], 1)

    def test_http_and_llama_protocols(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/chat/completions":
                    if payload["model"] != "stub" or "example" not in payload["messages"][0]["content"]:
                        self.send_error(400)
                        return
                    response = {"choices": [{"finish_reason": "stop", "message": {"content": "好"}}]}
                elif payload["text"].startswith("Hey,"):
                    self.send_error(503)
                    return
                else:
                    response = {"translation": "示例"}
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                self.assertEqual(run.translate_http(base + "/v1/chat/completions", 2, None,
                                                    "llama", "stub", "example"), "好")
                with patch.dict("os.environ", {"FLASHMT_API_KEY": ""}), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(run.main([
                        "--backend", "http", "--endpoint", base + "/v1/translate",
                        "--dataset", "colloquial", "--label", "stub", "--concurrency", "4",
                        "--repeats", "2",
                    ]), 0)
                report = json.loads(out.getvalue())
                summary = report["summary"]["colloquial"]
                self.assertEqual(summary["errors"], {"HTTP_503": 2})
                self.assertEqual(summary["requests"], 2 * summary["case_count"])
                self.assertEqual(report["config"]["warmup_requests"], 4)
                self.assertTrue(all(row["id"] != "warmup" for row in report["results"]))
                with patch.dict("os.environ", {"FLASHMT_API_KEY": ""}), redirect_stdout(io.StringIO()) as out:
                    run.main(["--backend", "http", "--endpoint", base + "/v1/translate",
                              "--case-id", "fin-002", "--label", "filtered"])
                report = json.loads(out.getvalue())
                self.assertEqual(list(report["summary"]), ["finance"])
                self.assertEqual([row["id"] for row in report["results"]], ["fin-002"])
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
