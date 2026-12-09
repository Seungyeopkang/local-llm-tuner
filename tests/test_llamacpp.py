import json
import os
import struct
import tempfile
import unittest

from local_llm_tuner import llamacpp, tune


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kvs):
    """Minimal GGUF v3 header with the given (key, type, value) entries."""
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kvs))
    for key, vtype, value in kvs:
        out += _str(key) + struct.pack("<I", vtype)
        if vtype == 8:
            out += _str(value)
        elif vtype == 9:  # array of strings
            out += struct.pack("<I", 8) + struct.pack("<Q", len(value))
            out += b"".join(_str(v) for v in value)
        elif vtype == 4:
            out += struct.pack("<I", value)
        elif vtype == 6:
            out += struct.pack("<f", value)
    with open(path, "wb") as f:
        f.write(out)


class GgufTest(unittest.TestCase):
    def test_reads_arch_context_and_layers(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            write_gguf(p, [
                ("general.architecture", 8, "qwen2"),
                ("general.name", 8, "Qwen2.5 Coder 7B"),
                ("tokenizer.ggml.tokens", 9, ["a", "bb", "ccc"] * 1000),
                ("qwen2.rope.freq_base", 6, 1000000.0),
                ("qwen2.context_length", 4, 32768),
                ("qwen2.block_count", 4, 28),
            ])
            self.assertEqual(
                llamacpp.model_info(p), {"arch": "qwen2", "max_ctx": 32768, "layers": 28}
            )

    def test_not_gguf(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.bin")
            with open(p, "wb") as f:
                f.write(b"NOPE" + b"\0" * 20)
            with self.assertRaises(llamacpp.LlamaCppError):
                llamacpp.model_info(p)


class OllamaBlobTest(unittest.TestCase):
    def test_manifest_paths(self):
        p = llamacpp.ollama_manifest_path("qwen2.5-coder:7b", "M")
        self.assertEqual(p, os.path.join("M", "manifests", "registry.ollama.ai", "library", "qwen2.5-coder", "7b"))
        p = llamacpp.ollama_manifest_path("someone/model", "M")
        self.assertEqual(p, os.path.join("M", "manifests", "registry.ollama.ai", "someone", "model", "latest"))

    def test_resolve_installed_model(self):
        with tempfile.TemporaryDirectory() as d:
            man = llamacpp.ollama_manifest_path("tiny:1b", d)
            os.makedirs(os.path.dirname(man))
            with open(man, "w") as f:
                json.dump({"layers": [
                    {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:t"},
                    {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc"},
                ]}, f)
            os.makedirs(os.path.join(d, "blobs"))
            blob = os.path.join(d, "blobs", "sha256-abc")
            open(blob, "w").close()
            self.assertEqual(llamacpp.resolve_model("tiny:1b", d), blob)
            with self.assertRaises(llamacpp.LlamaCppError):
                llamacpp.resolve_model("missing:1b", d)


class FitTest(unittest.TestCase):
    def test_parse_fit_output(self):
        # llama-fit-params' stdout, measured with qwen2.5-coder:7b on 8 GB.
        self.assertEqual(llamacpp.parse_fit_output("-c 32768 -ngl -1\n"), -1)
        self.assertEqual(llamacpp.parse_fit_output("-c 49152 -ngl 27\n"), 27)
        self.assertIsNone(llamacpp.parse_fit_output("error: failed to load model\n"))

    def test_kv_args(self):
        self.assertEqual(llamacpp.kv_args("q8_0"), ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
        self.assertEqual(llamacpp.kv_args("f16")[:2], ["-fa", "auto"])

    def test_output_has_command_line(self):
        rec = {"kv": "q8_0", "num_ctx": 32768, "reaches_target": True}
        t = {
            "backend": "llama.cpp", "model": "m", "model_max_ctx": 32768, "target_ctx": 32768,
            "margin_mib": 300, "results": {"f16": {"kv": "f16", "max_ctx": 24576, "quality_ok": True}},
            "recommendation": rec, "config": {"command": llamacpp.command_line("m.gguf", rec)},
        }
        text = tune.format_text(t)
        self.assertIn('llama-server -m "m.gguf" -c 32768 -ngl all -np 1 -fa on -ctk q8_0 -ctv q8_0', text)
        self.assertNotIn("setx", text)


if __name__ == "__main__":
    unittest.main()
