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


if __name__ == "__main__":
    unittest.main()
