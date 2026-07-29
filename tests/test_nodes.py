import importlib.util
from pathlib import Path
import sys
import types
import unittest

torch_stub = types.ModuleType("torch")
torch_stub.Tensor = object
sys.modules.setdefault("torch", torch_stub)

module_path = Path(__file__).resolve().parents[1] / "nodes.py"
spec = importlib.util.spec_from_file_location("remote_llama_nodes", module_path)
remote_nodes = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(remote_nodes)

_chat_completions_url = remote_nodes._chat_completions_url
_extract_text = remote_nodes._extract_text
_build_payload = remote_nodes._build_payload


class RemoteNodeHelpersTest(unittest.TestCase):
    def test_endpoint_normalization(self):
        self.assertEqual(
            _chat_completions_url("http://host:8080"),
            "http://host:8080/v1/chat/completions",
        )
        self.assertEqual(
            _chat_completions_url("http://host:8080/v1"),
            "http://host:8080/v1/chat/completions",
        )

    def test_extract_text(self):
        payload = {"choices": [{"message": {"content": "hello"}}]}
        self.assertEqual(_extract_text(payload), "hello")

    def test_original_parameter_defaults_are_preserved(self):
        required = remote_nodes.RemoteLlamaParameters.INPUT_TYPES()["required"]
        defaults = {name: spec[1]["default"] for name, spec in required.items()}
        self.assertEqual(defaults, {
            "max_tokens": 1024, "top_k": 30, "top_p": 0.9,
            "min_p": 0.05, "typical_p": 1.0, "temperature": 0.8,
            "repeat_penalty": 1.0, "frequency_penalty": 0.0,
            "present_penalty": 0.0, "mirostat_mode": 0,
            "mirostat_eta": 0.1, "mirostat_tau": 5.0, "state_uid": -1,
        })

    def test_chat_defaults_match_original_node(self):
        required = remote_nodes.RemoteLlamaChat.INPUT_TYPES()["required"]
        self.assertEqual(required["preset_prompt"][1]["default"], "Normal - Describe")
        self.assertEqual(required["inference_mode"][1]["default"], "one by one")
        self.assertEqual(required["max_frames"][1]["default"], 24)
        self.assertEqual(required["max_size"][1]["default"], 256)
        self.assertEqual(required["seed"][1]["default"], 0)
        self.assertFalse(required["force_offload"][1]["default"])
        self.assertFalse(required["save_states"][1]["default"])

    def test_payload_maps_original_presence_penalty_name(self):
        payload = _build_payload(
            {"model": "vlm"},
            [{"role": "user", "content": "hello"}],
            {"max_tokens": 1024, "present_penalty": 0.5, "state_uid": 8},
            42,
        )
        self.assertNotIn("present_penalty", payload)
        self.assertNotIn("state_uid", payload)
        self.assertEqual(payload["presence_penalty"], 0.5)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["model"], "vlm")


if __name__ == "__main__":
    unittest.main()
