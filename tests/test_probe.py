import unittest

from local_llm_tuner import probe


class ParseNvidiaSmiTest(unittest.TestCase):
    def test_single_gpu(self):
        out = "0, NVIDIA GeForce RTX 4060, 8188, 1085, 6873, 561.09, 8.9\n"
        [gpu] = probe.parse_nvidia_smi(out)
        self.assertEqual(gpu["name"], "NVIDIA GeForce RTX 4060")
        self.assertEqual(gpu["vram_total_mib"], 8188)
        self.assertEqual(gpu["vram_free_mib"], 6873)
        self.assertEqual(gpu["compute_capability"], "8.9")
        self.assertTrue(gpu["fp8_capable"])

    def test_multi_gpu_and_unknown_cc(self):
        out = (
            "0, NVIDIA GeForce RTX 3090, 24576, 500, 24076, 550.54, 8.6\n"
            "1, Some GPU, 8192, 0, 8192, 550.54, [N/A]\n"
        )
        gpus = probe.parse_nvidia_smi(out)
        self.assertEqual(len(gpus), 2)
        self.assertFalse(gpus[0]["fp8_capable"])
        self.assertIsNone(gpus[1]["compute_capability"])
        self.assertFalse(gpus[1]["fp8_capable"])

    def test_skips_malformed_lines(self):
        self.assertEqual(probe.parse_nvidia_smi("garbage\n\n"), [])


class Fp8Test(unittest.TestCase):
    def test_thresholds(self):
        self.assertFalse(probe.supports_fp8("8.6"))
        self.assertTrue(probe.supports_fp8("8.9"))
        self.assertTrue(probe.supports_fp8("9.0"))
        self.assertTrue(probe.supports_fp8("12.0"))
        self.assertFalse(probe.supports_fp8(None))


class OllamaVersionTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(
            probe.parse_ollama_version("ollama version is 0.7.0\n"), "0.7.0"
        )

    def test_with_client_warning(self):
        out = (
            "Warning: could not connect to a running Ollama instance\n"
            "Warning: client version is 0.12.3\n"
        )
        self.assertEqual(probe.parse_ollama_version(out), "0.12.3")

    def test_unknown(self):
        self.assertIsNone(probe.parse_ollama_version("nope"))


class OllamaBaseUrlTest(unittest.TestCase):
    def test_default(self):
        self.assertEqual(probe.ollama_base_url({}), "http://127.0.0.1:11434")

    def test_bind_all_maps_to_loopback(self):
        self.assertEqual(
            probe.ollama_base_url({"OLLAMA_HOST": "0.0.0.0"}),
            "http://127.0.0.1:11434",
        )

    def test_host_and_port(self):
        self.assertEqual(
            probe.ollama_base_url({"OLLAMA_HOST": "192.168.0.5:8080"}),
            "http://192.168.0.5:8080",
        )

    def test_scheme_kept(self):
        self.assertEqual(
            probe.ollama_base_url({"OLLAMA_HOST": "https://box.local/"}),
            "https://box.local:11434",
        )


class OllamaPsTest(unittest.TestCase):
    def test_partial_offload(self):
        mib = 1024 * 1024
        payload = {
            "models": [
                {
                    "name": "qwen2.5-coder:7b",
                    "size": 6000 * mib,
                    "size_vram": 4500 * mib,
                    "context_length": 32768,
                }
            ]
        }
        [m] = probe.parse_ollama_ps(payload)
        self.assertEqual(m["size_vram_mib"], 4500)
        self.assertEqual(m["gpu_fraction"], 0.75)
        self.assertEqual(m["context_length"], 32768)

    def test_empty(self):
        self.assertEqual(probe.parse_ollama_ps({"models": None}), [])


class WarningsTest(unittest.TestCase):
    def _report(self, **ollama):
        base = {
            "installed": True,
            "server_running": True,
            "server_url": "http://127.0.0.1:11434",
            "loaded_models": [],
        }
        base.update(ollama)
        return {
            "system": {"is_wsl": False},
            "gpu": {"devices": [{"name": "x"}]},
            "ollama": base,
        }

    def test_clean(self):
        self.assertEqual(probe.build_warnings(self._report()), [])

    def test_server_down(self):
        [w] = probe.build_warnings(self._report(server_running=False))
        self.assertIn("not reachable", w)

    def test_cpu_offload(self):
        report = self._report(
            loaded_models=[{"name": "m", "gpu_fraction": 0.6}]
        )
        [w] = probe.build_warnings(report)
        self.assertIn("60% in VRAM", w)


if __name__ == "__main__":
    unittest.main()
