import json
import os
import tempfile
import unittest
from unittest import mock

from local_llm_tuner import apply


class TargetEnvTest(unittest.TestCase):
    def test_quantized(self):
        env = apply.target_env("q8_0", 24576)
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        self.assertEqual(env["OLLAMA_FLASH_ATTENTION"], "1")
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "24576")
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "1")

    def test_f16_removes_kv_and_fa(self):
        env = apply.target_env("f16", 8192)
        self.assertIsNone(env["OLLAMA_KV_CACHE_TYPE"])
        self.assertIsNone(env["OLLAMA_FLASH_ATTENTION"])
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "8192")

    def test_rejects_bad_input(self):
        with self.assertRaises(apply.ApplyError):
            apply.target_env("q2", 8192)
        with self.assertRaises(apply.ApplyError):
            apply.target_env("q8_0", 512)


class SystemdTest(unittest.TestCase):
    def test_parse(self):
        out = 'Environment="OLLAMA_HOST=0.0.0.0" OLLAMA_KV_CACHE_TYPE=q8_0 PATH=/usr/bin\n'
        self.assertEqual(
            apply.parse_systemd_env(out, apply.MANAGED), {"OLLAMA_KV_CACHE_TYPE": "q8_0"}
        )
        self.assertEqual(apply.parse_systemd_env("Environment=\n", apply.MANAGED), {})

    def test_dropin(self):
        text = apply.systemd_dropin({"OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_FLASH_ATTENTION": None})
        self.assertIn("[Service]", text)
        self.assertIn('Environment="OLLAMA_KV_CACHE_TYPE=q8_0"', text)
        self.assertNotIn("FLASH", text)


class CommandsTest(unittest.TestCase):
    def test_windows(self):
        cmds = apply.commands_for("windows", {"OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_FLASH_ATTENTION": None})
        self.assertEqual(cmds[0], "setx OLLAMA_KV_CACHE_TYPE q8_0")
        self.assertIn("reg delete", cmds[1])


class ApplyRollbackTest(unittest.TestCase):
    """apply then rollback against a fake environment store."""

    def setUp(self):
        self.store = {"OLLAMA_CONTEXT_LENGTH": "4096", "OLLAMA_HOST": "x"}
        self.tmp = tempfile.mkdtemp()
        self.backup = os.path.join(self.tmp, "backup.json")

        def read(backend):
            return {k: self.store.get(k) for k in apply.MANAGED}

        def write(backend, env):
            for k, v in env.items():
                if v is None:
                    self.store.pop(k, None)
                else:
                    self.store[k] = v

        self.patches = [
            mock.patch.object(apply, "read_current", read),
            mock.patch.object(apply, "write_env", write),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_dry_run_writes_nothing(self):
        r = apply.run_apply("q8_0", 24576, yes=False, backend="windows", backup_path=self.backup)
        self.assertFalse(r["applied"])
        self.assertEqual(self.store["OLLAMA_CONTEXT_LENGTH"], "4096")
        self.assertFalse(os.path.exists(self.backup))
        self.assertEqual(r["changes"]["OLLAMA_CONTEXT_LENGTH"], {"from": "4096", "to": "24576"})

    def test_apply_twice_then_rollback_restores_original(self):
        apply.run_apply("q8_0", 24576, yes=True, backend="windows", backup_path=self.backup)
        self.assertEqual(self.store["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        apply.run_apply("q4_0", 32768, yes=True, backend="windows", backup_path=self.backup)
        with open(self.backup) as f:
            self.assertEqual(json.load(f)["env"]["OLLAMA_CONTEXT_LENGTH"], "4096")
        r = apply.run_rollback(yes=True, backup_path=self.backup)
        self.assertTrue(r["applied"])
        self.assertEqual(self.store, {"OLLAMA_CONTEXT_LENGTH": "4096", "OLLAMA_HOST": "x"})
        self.assertFalse(os.path.exists(self.backup))

    def test_failed_write_leaves_no_backup(self):
        with mock.patch.object(apply, "write_env", side_effect=apply.ApplyError("needs root")):
            with self.assertRaises(apply.ApplyError):
                apply.run_apply("q8_0", 24576, yes=True, backend="systemd", backup_path=self.backup)
        self.assertFalse(os.path.exists(self.backup))

    def test_rollback_without_backup(self):
        with self.assertRaises(apply.ApplyError):
            apply.run_rollback(yes=True, backup_path=self.backup)


@unittest.skipUnless(os.name == "nt", "Windows registry")
class WindowsRegistryTest(unittest.TestCase):
    """The real winreg code, pointed at a throwaway key instead of Environment."""

    KEY = r"Software\llm-tuner-test"

    def setUp(self):
        import winreg

        self.winreg = winreg
        winreg.CreateKey(winreg.HKEY_CURRENT_USER, self.KEY).Close()
        winreg_mod = winreg

        def key(write=False):
            access = winreg_mod.KEY_READ | (winreg_mod.KEY_SET_VALUE if write else 0)
            return winreg_mod.OpenKey(winreg_mod.HKEY_CURRENT_USER, self.KEY, 0, access)

        self.patches = [
            mock.patch.object(apply, "_win_key", key),
            mock.patch.object(apply, "_win_broadcast", lambda: None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.winreg.DeleteKey(self.winreg.HKEY_CURRENT_USER, self.KEY)

    def test_write_read_delete(self):
        apply.write_env("windows", {"OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_CONTEXT_LENGTH": "24576"})
        cur = apply.read_current("windows")
        self.assertEqual(cur["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        self.assertEqual(cur["OLLAMA_CONTEXT_LENGTH"], "24576")
        apply.write_env("windows", {"OLLAMA_KV_CACHE_TYPE": None, "OLLAMA_CONTEXT_LENGTH": None})
        cur = apply.read_current("windows")
        self.assertIsNone(cur["OLLAMA_KV_CACHE_TYPE"])
        self.assertIsNone(cur["OLLAMA_CONTEXT_LENGTH"])


if __name__ == "__main__":
    unittest.main()
