"""serve/test_runconfig.py - #564: the web page's Settings view of the run config (GET / POST /config), against the
mock engine: only the listed keys change, every other key of the file stays, a bad value changes nothing, and only
PolyStrata's own page may write it (JSON, no foreign Origin, the API key when one is set).

    python -m unittest serve.test_runconfig
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import runconfig
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, engine_args, run_config, serve

ROOT = Path(__file__).resolve().parents[1]
CFG = {"exe": "engine/strata.exe", "args": ["--pack", "data/packs/q2_0", "--kv", "int8", "--spec-min-p", "0.5"],
       "model_name": "qwen3.8-flash-next-q2_0", "port": 8080, "host": "0.0.0.0", "api_key": "",
       "sampling": {"temperature": 0.7, "presence_penalty": 1.5},
       "mcp_servers": {"files": {"command": "npx", "args": ["-y", "server-filesystem", "."]}},
       "cors_origins": ["http://localhost:3000"]}


class Apply(unittest.TestCase):
    def test_only_the_named_keys_change(self):
        new, changed = runconfig.apply(CFG, {"sampling.top_p": 0.95, "reasoning_budget_tokens": 4096,
                                             "vram_reserve_mib": 2048, "aliases": "qwen, local", "lazy_load": True})
        self.assertEqual(changed, ["sampling.top_p", "reasoning_budget_tokens", "vram_reserve_mib", "aliases",
                                   "lazy_load"])
        self.assertEqual(new["sampling"], {"temperature": 0.7, "presence_penalty": 1.5, "top_p": 0.95})
        self.assertEqual(new["args"][-2:], ["--vram-reserve-mib", "2048"])
        self.assertEqual(new["aliases"], ["qwen", "local"])
        for k in ("exe", "model_name", "port", "host", "api_key", "mcp_servers", "cors_origins"):
            self.assertEqual(new[k], CFG[k], k)
        self.assertEqual(CFG["sampling"], {"temperature": 0.7, "presence_penalty": 1.5})   # the input is left alone

    def test_null_is_the_default_again(self):
        cfg, _ = runconfig.apply(CFG, {"vram_reserve_mib": 2048, "fit_max_tokens": True})
        new, changed = runconfig.apply(cfg, {"vram_reserve_mib": None, "fit_max_tokens": None,
                                             "sampling.temperature": None, "idle_unload_s": None})
        self.assertEqual(changed, ["vram_reserve_mib", "fit_max_tokens", "sampling.temperature"])
        self.assertEqual(new["args"], CFG["args"])
        self.assertNotIn("fit_max_tokens", new)
        self.assertEqual(new["sampling"], {"presence_penalty": 1.5})
        new, _ = runconfig.apply({"sampling": {"top_k": 20}}, {"sampling.top_k": None})
        self.assertNotIn("sampling", new)                                 # an empty block goes

    def test_truncate_middle_is_an_opt_in_boolean_setting(self):
        cfg, changed = runconfig.apply(CFG, {"truncate_middle": True})
        self.assertTrue(cfg["truncate_middle"])
        self.assertEqual(changed, ["truncate_middle"])
        cfg, _ = runconfig.apply(cfg, {"truncate_middle": None})
        self.assertNotIn("truncate_middle", cfg)
        with self.assertRaisesRegex(ValueError, "truncate_middle"):
            runconfig.apply(CFG, {"truncate_middle": "yes"})

    def test_refused(self):
        for changes in ({"api_key": "x"}, {"host": "0.0.0.0"}, {"mcp_servers": {}}, {"before_load": "calc.exe"},
                        {"args": []}, {"exe": "evil.exe"}, {"trusted_origins": ["*"]}, {"allowed_hosts": ["*"]},
                        {"sampling.temperature": -1}, {"sampling.top_p": 0}, {"sampling.top_k": 65},
                        {"sampling.min_p": 2}, {"reasoning_budget_tokens": 1.5}, {"fit_max_tokens": "yes"},
                        {"effort_position": "middle"}, {"vram_reserve_mib": -5}, {"idle_unload_s": True},
                        {"aliases": [1]}, {}, None, ["x"]):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runconfig.apply(CFG, changes)
        with self.assertRaises(ValueError):                              # one bad value: nothing is applied
            runconfig.apply(CFG, {"fit_max_tokens": True, "sampling.top_k": 0})
        # strata-poly takes top_k 0 (no limit)
        new, _ = runconfig.apply({**CFG, "exe": "/x/strata-poly-ec320c9d"}, {"sampling.top_k": 0})
        self.assertEqual(new["sampling"]["top_k"], 0)

    def test_server_startup_only_and_lazy_vision(self):
        cfg, changed = runconfig.apply({**CFG, "vision": {"gpu": True}}, {"lazy_load": True})
        self.assertEqual(changed, ["lazy_load"])
        self.assertTrue(cfg["lazy_load"])
        view = runconfig.view(cfg, "model.json")
        help_ = {k["key"]: k["help"] for k in view["keys"]}
        self.assertEqual({key for key, text in help_.items() if "Server startup only" in text},
                         {"api_monitor", "lazy_load", "open_browser", "switch_on_request"})
        self.assertIn("--open", help_["open_browser"])
        self.assertIn("vision encoder", help_["lazy_load"])
        self.assertIn("Restart the server", view["note"])

    def test_reserve_edit_preserves_values_and_repeatable_flags(self):
        flag = "--vram-reserve-mib"
        before = ["--native-dense-gguf", flag, "--native-mtp", "--native-dense-gguf=part two",
                  "--vision", "--control-vector", flag + "=99", "--control-vector", "second"]
        after = ["--native-turn-cache", "--spec 2"]
        raw = [flag, "1000", *before, flag + "=2048", flag + " 3000", *after]
        cfg = {**CFG, "args": raw}
        self.assertEqual(runconfig.value_of(cfg, "vram_reserve_mib"), 3000)
        self.assertEqual(runconfig.apply(cfg, {"vram_reserve_mib": 3000}), (cfg, []))
        new, changed = runconfig.apply(cfg, {"vram_reserve_mib": 0})
        self.assertEqual(changed, ["vram_reserve_mib"])
        self.assertEqual(new["args"], [*before, flag, "0", *after])
        self.assertEqual(runconfig.value_of(new, "vram_reserve_mib"), 0)
        for source in (cfg, new):
            cleared, changed = runconfig.apply(source, {"vram_reserve_mib": None})
            self.assertEqual(changed, ["vram_reserve_mib"])
            self.assertEqual(cleared["args"], before + after)
            self.assertIsNone(runconfig.value_of(cleared, "vram_reserve_mib"))
        self.assertEqual(cfg["args"], raw)
        self.assertIn("Native MTP", runconfig.view(cfg, "model.json")["note"])
        self.assertNotIn("Native MTP", runconfig.view({"args": ["--native", "--native-mtp"]}, "m")["note"])

    def test_dangling_reserve_can_be_removed_or_repaired(self):
        cfg = {"args": ["--vision", "--vram-reserve-mib"]}
        self.assertEqual(runconfig.apply(cfg, {"vram_reserve_mib": None})[0]["args"], ["--vision"])
        self.assertEqual(runconfig.apply(cfg, {"vram_reserve_mib": 500})[0]["args"], cfg["args"] + ["500"])

    def test_view(self):
        v = runconfig.view({**CFG, "args": CFG["args"] + ["--vram-reserve-mib", "1500"]}, "x/strata-q2_0.json")
        self.assertEqual(v["file"], "strata-q2_0.json")
        got = {k["key"]: k for k in v["keys"]}
        self.assertEqual(got["sampling.temperature"]["value"], 0.7)
        self.assertEqual(got["vram_reserve_mib"]["value"], 1500)
        self.assertIsNone(got["fit_max_tokens"]["value"])
        self.assertIsNone(got["truncate_middle"]["value"])
        self.assertEqual(got["anthropic_thinking"]["choices"], ["model", "on_request"])
        self.assertNotIn("api_key", got)
        self.assertNotIn("mcp_servers", got)


class Http(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "strata-q2_0.json"
        self.path.write_text(json.dumps(CFG, indent=1), encoding="utf-8")
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.config_path = str(self.path)
        self.httpd = serve(self.svc, port=0)
        self.host = f"127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def call(self, method, body=None, headers=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(f"http://{self.host}/config", method=method, headers=h,
                                     data=None if body is None else (body if isinstance(body, bytes)
                                                                     else json.dumps(body).encode()))
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_read_and_write_from_the_page(self):
        status, v = self.call("GET")
        self.assertEqual(status, 200, v)
        self.assertEqual({k["key"]: k["value"] for k in v["keys"]}["sampling.temperature"], 0.7)
        config_id = v["config_id"]
        self.assertTrue(config_id)
        self.assertNotIn(self.dir.name, config_id)
        changes = {"sampling.temperature": 1.0, "open_browser": False}
        with contextlib.redirect_stdout(io.StringIO()):
            status, v = self.call("POST", {"config_id": config_id, "set": changes}, {"Origin": f"http://{self.host}"})
        self.assertEqual(status, 200, v)
        self.assertEqual(v["config_id"], config_id)
        self.assertEqual(v["changed"], ["sampling.temperature", "open_browser"])
        cfg = self.saved()
        self.assertEqual(cfg["sampling"]["temperature"], 1.0)
        self.assertIs(cfg["open_browser"], False)
        for k in ("mcp_servers", "cors_origins", "host", "args", "exe"):
            self.assertEqual(cfg[k], CFG[k], k)
        self.assertEqual(json.loads((self.path.parent / "strata-q2_0.json.bak").read_text(encoding="utf-8")), CFG)
        status, v = self.call("POST", {"set": {"open_browser": False}})   # no Origin (a script on this PC): allowed
        self.assertEqual((status, v["changed"]), (200, []))

    def test_stale_page_cannot_edit_another_config_with_the_same_basename(self):
        origin = {"Origin": f"http://{self.host}"}
        old = self.call("GET")[1]
        other = self.path.parent / "other" / self.path.name
        other.parent.mkdir()
        other.write_bytes(self.path.read_bytes())
        before = other.read_bytes()
        self.svc.config_path = str(other)
        current = self.call("GET")[1]
        self.assertEqual(old["file"], current["file"])
        self.assertNotEqual(old["config_id"], current["config_id"])
        body = {"set": {"open_browser": True}}
        self.assertEqual(self.call("POST", body, origin)[0], 400)       # an older page without an id
        for headers in (origin, {}):                                    # scripts can opt in too
            for stale in (old["config_id"], None, ""):
                self.assertEqual(self.call("POST", {**body, "config_id": stale}, headers)[0], 409)
        for path in (self.path, other):
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_suffix(".json.bak").exists())

    def test_load_save_and_response_use_one_path(self):
        other = self.path.with_name("other.json")
        other.write_text("{}", encoding="utf-8")
        original_load = runconfig.load
        original_id = self.call("GET")[1]["config_id"]

        def load(path):
            cfg = original_load(path)
            # Even a path change bypassing the switch lock must not redirect a loaded config.
            self.svc.config_path = str(other)
            return cfg

        with mock.patch.object(runconfig, "load", load), contextlib.redirect_stdout(io.StringIO()):
            for method, body in (("GET", None), ("POST", {"config_id": original_id, "set": {"open_browser": True}})):
                self.svc.config_path = str(self.path)
                status, v = self.call(method, body)
                self.assertEqual((status, v["file"], v["config_id"]), (200, self.path.name, original_id))
        self.assertTrue(self.saved()["open_browser"])
        self.assertEqual(other.read_text(encoding="utf-8"), "{}")
        self.assertFalse(other.with_suffix(".json.bak").exists())

    def test_reserve_matches_launch_across_get_post_and_reset(self):
        flag = "--vram-reserve-mib"
        cfg = {**CFG, "args": [flag + "=1234", "--vision", flag + " 2048", "--kv=int8"]}
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        for method, body, expected in (("GET", None, 2048), ("POST", {"set": {"vram_reserve_mib": 1500}}, 1500),
                                       ("POST", {"set": {"vram_reserve_mib": None}}, None)):
            with contextlib.redirect_stdout(io.StringIO()):
                status, v = self.call(method, body)
                argv = engine_args(run_config(self.path))
            self.assertEqual(status, 200)
            self.assertEqual({k["key"]: k["value"] for k in v["keys"]}["vram_reserve_mib"], expected)
            reserves = [int(argv[i + 1]) for i, a in enumerate(argv) if a == flag]
            self.assertEqual(reserves[-1] if reserves else None, expected)
        self.assertEqual(self.saved()["args"], ["--vision", "--kv=int8"])

    def test_only_from_strata_s_own_page(self):
        before = self.path.read_bytes()
        status, _ = self.call("POST", {"set": {"fit_max_tokens": True}}, {"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        status, _ = self.call("POST", b'{"set": {"fit_max_tokens": true}}', {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        config_id = self.call("GET")[1]["config_id"]
        for body in ({"set": {"api_key": ""}}, {"set": {"mcp_servers": {"x": {"command": "calc"}}}},
                     {"set": {"sampling.top_k": 0}}, {"nothing": 1}, b"not json"):
            if isinstance(body, dict):
                body["config_id"] = config_id
            status, b = self.call("POST", body, {"Origin": f"http://{self.host}"})
            self.assertEqual(status, 400, (body, b))
        self.assertEqual(self.path.read_bytes(), before)                 # nothing was written
        self.assertFalse((self.path.parent / "strata-q2_0.json.bak").exists())

    def test_the_api_key(self):
        self.svc.api_key = "secret"
        self.assertEqual(self.call("GET")[0], 401)
        self.assertEqual(self.call("POST", {"set": {"fit_max_tokens": True}})[0], 401)
        with contextlib.redirect_stdout(io.StringIO()):
            status, _ = self.call("POST", {"set": {"fit_max_tokens": True}}, {"Authorization": "Bearer secret"})
        self.assertEqual(status, 200)
        self.assertIs(self.saved()["fit_max_tokens"], True)

    def test_without_a_run_config(self):
        self.svc.config_path = None
        self.assertEqual(self.call("GET")[0], 404)
        self.assertEqual(self.call("POST", {"set": {"fit_max_tokens": True}})[0], 404)

    def test_the_page_has_the_view(self):
        web = ROOT / "serve" / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("cfg-card", "cfg-form", "cfg-save", "cfg-msg"):
            self.assertIn(f'id="{el}"', html)
        self.assertIn('fetch("config", {method: "POST", headers: headers(true)', js)
        self.assertIn("cfgId = c.config_id", js)
        self.assertIn("JSON.stringify({config_id: cfgId, set})", js)


if __name__ == "__main__":
    unittest.main()
