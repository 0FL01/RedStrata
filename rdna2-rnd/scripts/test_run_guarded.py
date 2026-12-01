"""Offline regression checks; no real GPU faults, commands or resets are injected."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import run_guarded as rg
from gpu_guard_policy import boot_incidents, live_fault, journal_text

BDF = "0000:2d:00.0"
DEV = f"amdgpu {BDF}: "
OTHER = "amdgpu 0000:2e:00.0: "
PAGE = "[gfxhub] page fault (src_id:0 ring:24 vmid:6 pasid:4378)"
NOTICE = "[drm] device wedged, but no recovery needed"


def entries(*messages):
    return [dict(MESSAGE=m, __CURSOR=str(i), __MONOTONIC_TIMESTAMP=str(i * 1000),
                 __REALTIME_TIMESTAMP=str(1000000 - i * 1000)) for i, m in enumerate(messages)]


def ring(name="gfx_0.0.0"):
    return [DEV + f"ring {name} timeout, signaled seq=3, emitted seq=6",
            DEV + f"Starting {name} ring reset", DEV + f"Ring {name} reset succeeded", DEV + NOTICE]


class PolicyTest(unittest.TestCase):
    def classify(self, *lines):
        return boot_incidents(entries(*lines), BDF)

    def test_real_signature_and_pasid_grouping(self):
        result = self.classify(DEV + PAGE, DEV + "PERMISSION_FAULTS: 0x3",
                               DEV + PAGE.replace("ring:24", "ring:88"), *ring())
        self.assertEqual([(i["kind"], i["status"]) for i in result],
                         [("memory_fault", "needs_probe"), ("ring_timeout", "recovered")])
        self.assertEqual(result[0]["pasid"], "4378")
        self.assertEqual(len(result[0]["events"]), 3)
        self.assertEqual(len(result[1]["events"]), 4)

    def test_distinct_contexts(self):
        result = self.classify(DEV + PAGE, DEV + PAGE.replace("4378", "4379"))
        self.assertEqual(len(result), 2)

    def test_recovered_vcn_and_gfx(self):
        result = self.classify(*ring("vcn_dec_0"), *ring())
        self.assertEqual([x["status"] for x in result], ["recovered", "recovered"])

    def test_unmatched_or_failed_recovery_is_not_excused(self):
        for lines in ([DEV + NOTICE], [ring()[0]], [ring()[0], ring()[2].replace(DEV, OTHER)],
                      [ring()[0], ring("sdma0")[2]], [ring()[0], DEV + "Ring gfx_0.0.0 reset failed", *ring()],
                      [ring()[0], *ring()], [DEV + "GPU reset begin!", DEV + "GPU reset succeeded, trying to resume"],
                      [DEV + "GPU reset begin!", DEV + "GPU reset end with ret = -1"]):
            with self.subTest(lines=lines):
                self.assertTrue(any(i["status"] in ("failed", "unresolved") for i in self.classify(*lines)))

    def test_full_reset_requires_matching_completion(self):
        result = self.classify(DEV + "GPU reset begin!", DEV + "GPU mode1 reset",
                               DEV + "GPU reset succeeded, trying to resume", DEV + "GPU reset end with ret = 0")
        self.assertEqual([x["status"] for x in result], ["recovered"])

    def test_suspend_only_exempts_mode_reset_in_complete_suspend(self):
        pm = ["PM: suspend entry (deep)", DEV + "MODE1 reset", DEV + "GPU mode1 reset",
              DEV + "GPU smu mode1 reset", "PM: suspend exit"]
        self.assertEqual([x["status"] for x in self.classify(*pm)], ["recovered"])
        self.assertEqual(self.classify(*pm[:-1])[0]["status"], "unresolved")
        self.assertEqual(self.classify(pm[1])[0]["status"], "unresolved")
        self.assertTrue(any(x["status"] == "failed" for x in self.classify(
            *pm[:-1], DEV + "GPU reset failed", pm[-1])))

    def test_kernel_context_and_other_device(self):
        self.assertEqual(self.classify(OTHER + PAGE, *[s.replace(DEV, OTHER) for s in ring()]), [])
        self.assertEqual(self.classify(DEV + PAGE.replace("vmid:6", "vmid:0"))[0]["status"], "unresolved")

    def test_live_policy(self):
        for line in [PAGE, "PERMISSION_FAULTS: 0x3", "MAPPING_ERROR: 0x0", "MORE_FAULTS: 0x1"]:
            self.assertEqual(live_fault(dict(MESSAGE=DEV + line), BDF, "kernel"), "memory")
        for line in [*ring(), DEV + "GPU reset after VM fault", DEV + PAGE.replace("pasid:4378", "pasid:0"),
                     "oom-kill: process", "PM: suspend entry (deep)"]:
            self.assertEqual(live_fault(dict(MESSAGE=line), BDF, "kernel"), "hard")
        self.assertIsNone(live_fault(dict(MESSAGE=OTHER + "GPU reset failed"), BDF, "kernel"))
        self.assertIsNone(live_fault(dict(MESSAGE=DEV + "default settings"), BDF, "kernel"))
        self.assertEqual(live_fault(dict(MESSAGE="GPU was wedged", _COMM="kwin_wayland"), BDF, "desktop"), "hard")

    def test_binary_journal_message(self):
        self.assertEqual(journal_text(list(PAGE.encode())), PAGE)
        with self.assertRaises(TypeError):
            journal_text(None)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.device = self.root / BDF
        self.device.mkdir()
        (self.device / "mem_info_vram_total").write_text(str(4 << 30))
        (self.device / "mem_info_vram_used").write_text("0")
        with patch.object(rg, "gpu_device", return_value=self.device), patch.object(rg, "runtime_dir", return_value=None):
            self.guard = rg.Guard(self.root)
        self.guard.terminate = Mock()
        self.guard.watcher = Mock()
        self.guard.watcher.is_alive.return_value = False
        self.kernel = entries("boot", DEV + PAGE, *ring(), "last")
        self.desktop = entries("desktop anchor")

    def query(self, scope, *args):
        source = self.kernel if scope == "kernel" else self.desktop
        if args[:1] == ("-n",):
            return source[-1:]
        if args[:1] == ("--cursor",):
            return next((source[i:] for i, e in enumerate(source) if e["__CURSOR"] == args[1]), [])
        return source

    def append(self, scope, text, **extra):
        source = self.kernel if scope == "kernel" else self.desktop
        source.append(dict(MESSAGE=text, __CURSOR=str(len(source)), **extra))

    def test_admission_checks_real_history_with_probe(self):
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe") as probe:
            self.guard.admit()
        probe.assert_called_once()
        self.assertEqual(self.guard.health, "passed")
        self.assertFalse(self.guard.unsafe.is_set())
        self.guard.save()
        self.assertEqual(json.loads((self.root / "stop-reasons.json").read_text()), [])

    def test_unresolved_history_blocks_before_probe_and_writes_receipt(self):
        self.kernel = entries("boot", ring()[0])
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe") as probe:
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                self.guard.__enter__()
        probe.assert_not_called()
        self.assertTrue(json.loads((self.root / "stop-reasons.json").read_text()))

    def test_probe_failure_blocks(self):
        with patch.object(rg, "journal", side_effect=self.query), patch.object(
                rg, "run_health_probe", side_effect=subprocess.TimeoutExpired("probe", 30)):
            with self.assertRaises(subprocess.TimeoutExpired):
                self.guard.__enter__()
        self.assertEqual(self.guard.health, "failed")
        self.assertTrue(self.guard.unsafe.is_set())

    def test_new_fault_during_probe_blocks(self):
        def probe(*args, **kwargs):
            self.append("kernel", DEV + PAGE)
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe", side_effect=probe):
            with self.assertRaisesRegex(RuntimeError, "fresh kernel fault"):
                self.guard.__enter__()
        self.assertEqual(self.guard.health, "failed")

    def test_live_incremental_journal_and_warning_dedup(self):
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe"):
            self.guard.admit()
            n = len(self.guard.warnings)
            self.append("kernel", DEV + PAGE)
            self.guard.check()
            self.guard.check()
            self.assertEqual(len(self.guard.warnings), n + 1)
            lines = (self.root / "kernel.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)
            self.append("kernel", ring()[0])
            self.append("kernel", ring()[2])
            with self.assertRaisesRegex(RuntimeError, "fresh kernel fault"):
                self.guard.check()
        self.assertTrue(self.guard.unsafe.is_set())

    def test_lost_cursor_and_low_vram_fail_closed(self):
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe"):
            self.guard.admit()
            (self.device / "mem_info_vram_used").write_text(str(3 << 30))
            self.kernel.clear()
            with self.assertRaisesRegex(RuntimeError, "VRAM below.*cursor lost"):
                self.guard.check()

    def test_clean_boot_skips_probe(self):
        self.kernel = entries("boot")
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe") as probe:
            self.guard.admit()
        probe.assert_not_called()

    def test_no_repeated_boot_console_noise_but_fresh_probe_each_time(self):
        self.guard.cache = self.root
        buf = io.StringIO()
        with patch.object(rg, "journal", side_effect=self.query), patch.object(rg, "run_health_probe") as probe:
            with contextlib.redirect_stderr(buf):
                self.guard.admit()
                self.guard.admit()
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(buf.getvalue().count("HIP health probe passed"), 1)

    def test_join_before_final_check(self):
        calls = []
        self.guard.watcher.join.side_effect = lambda **_: calls.append("joined")
        self.guard.check = lambda: calls.append("final")
        self.guard.__exit__(None, None, None)
        self.assertEqual(calls, ["joined", "final"])

    def test_final_check_failure_and_unfinished_monitor(self):
        self.guard.check = Mock(side_effect=RuntimeError("late fault"))
        with self.assertRaisesRegex(RuntimeError, "late fault"):
            self.guard.__exit__(None, None, None)
        self.guard.check.reset_mock()
        self.guard.watcher.is_alive.return_value = True
        with self.assertRaisesRegex(RuntimeError, "monitor did not finish"):
            self.guard.__exit__(None, None, None)
        self.guard.check.assert_not_called()

    def test_launch_after_unsafe_does_not_start_child(self):
        self.guard.fail("unsafe")
        with patch.object(rg, "subprocess") as sp:
            with self.assertRaisesRegex(RuntimeError, "unsafe"):
                self.guard.launch(["never"])
            sp.Popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
