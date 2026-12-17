import sys
from threading import Event
import unittest
from unittest.mock import patch

from benchmarks import run

sys.path.insert(0, str(run.ROOT / "src"))
from flashmt.pipeline.deadline import BackendBusy, DeadlineExceeded, DeadlineRunner
from flashmt.pipeline.trading import (
    EntityProtectionFailed, UnsupportedTradingText, normalize_for_opus,
    translate_by_rule, translate_with_entity_markers,
)


class TradingPipelineTests(unittest.TestCase):
    def test_partial_exit_and_remaining_scope(self):
        source = "SPY out 80%, stop at BE on rest."
        self.assertEqual(normalize_for_opus(source),
                         "Closed 80% of the SPY position. Set the stop loss at the break-even price for the remaining position.")
        self.assertEqual(translate_by_rule(source), "SPY：已平掉 80% 的仓位；剩余仓位的止损设在保本价。")
        self.assertIn("剩余仓位", translate_by_rule("SPY LOWS ，OUT 80% 、 SET BREAKEVEN STOP ON REST"))

    def test_positional_option_entities_and_no_invented_action(self):
        self.assertEqual(translate_by_rule("GS calls $820 $2.50 12/18 added SL2"),
                         "GS 看涨期权已加仓：行权价 $820，期权价格 $2.50，到期日 12/18，止损价 2。")
        self.assertIn("行权价 $135，期权价格 $2.82，到期日 12/19，止损价 2.45",
                      translate_by_rule("ANT puts $135 $2.82 12/19 added SL 2.45"))
        self.assertEqual(translate_by_rule("GOOGL calls at $2.26"), "GOOGL 看涨期权，期权价格 $2.26。")
        self.assertNotIn("买入", translate_by_rule("GOOGL setting up needs a breakout"))

    def test_ambiguous_and_partial_matches_are_rejected(self):
        for source in ("ANT calls taking more 20% at $4.05", "NOT SPY calls at $2.26",
                       "SPY out 100%, stop at BE on rest.", "SPY calls at $2.26\nNo fills yet.",
                       "SPY calls at $2.26, but I did not buy it"):
            with self.subTest(source=source), self.assertRaises(UnsupportedTradingText):
                translate_by_rule(source)
        self.assertEqual(normalize_for_opus("ANT calls taking more 20% at $4.05"),
                         "ANT call options taking more 20% at $4.05")

    def test_entity_markers_require_a_lossless_round_trip(self):
        source = "GOOGL calls at $2.26"
        output = translate_with_entity_markers(lambda text: text.lower(), source)
        self.assertIn("GOOGL", output)
        self.assertIn("$2.26", output)
        self.assertNotIn("qzazq", output)
        with self.assertRaises(EntityProtectionFailed):
            translate_with_entity_markers(lambda _: "QZAZQ QZAZQ", source)

    def test_deadline_discards_and_keeps_stalled_slot_occupied(self):
        started, release = Event(), Event()

        def stalled(_):
            started.set()
            release.wait(2)
            return "过期译文"

        with DeadlineRunner(stalled, workers=1, seconds=0.1) as translate:
            try:
                with self.assertRaises(DeadlineExceeded):
                    translate("first")
                self.assertTrue(started.is_set())
                with self.assertRaises(BackendBusy):
                    translate("second")
            finally:
                release.set()

    def test_benchmark_discards_late_output(self):
        case = {"id": "deadline", "dataset": "finance", "source": "quote", "reference": "报价", "checks": []}
        with patch.object(run.time, "perf_counter", side_effect=[10, 13.01]):
            row = run.measure(lambda _: "报价", (case, 1))
        self.assertEqual(row["error"], "DeadlineExceeded")
        self.assertNotIn("translation", row)
        self.assertEqual(run.summarize([row])["within_1s"], 0)


if __name__ == "__main__":
    unittest.main()
