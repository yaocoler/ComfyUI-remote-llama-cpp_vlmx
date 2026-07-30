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


class RemoteTextToImagePromptTest(unittest.TestCase):
    def setUp(self):
        self.captured = {}

        def fake_request_completion(
            connection, messages, max_tokens, temperature, enable_thinking=False
        ):
            self.captured["connection"] = connection
            self.captured["messages"] = messages
            self.captured["max_tokens"] = max_tokens
            self.captured["temperature"] = temperature
            self.captured["enable_thinking"] = enable_thinking
            return self.response

        self.response = "  a white cat in the rain  "
        self._original = remote_nodes._request_completion
        remote_nodes._request_completion = fake_request_completion
        self.addCleanup(setattr, remote_nodes, "_request_completion", self._original)
        self.node = remote_nodes.RemoteLlamaTextToImagePrompt()

    def test_transparent_passthrough_by_default(self):
        prompt = self.node.generate(
            connection={"endpoint": "http://x"},
            system_prompt="You are a prompt writer.",
            user_prompt="apple",
            internal_prompt_engineering="Disabled",
            raw_mode="Disabled",
            output_mode="Raw",
            language="Auto",
            max_tokens=512,
            temperature=0.8,
        )
        self.assertEqual(
            self.captured["messages"],
            [
                {"role": "system", "content": "You are a prompt writer."},
                {"role": "user", "content": "apple"},
            ],
        )
        # Raw mode leaves the response untouched, including whitespace.
        self.assertEqual(prompt, (self.response,))
        # Thinking defaults to disabled so a reasoning model doesn't burn the
        # whole max_tokens budget on a hidden <think> block and return "".
        self.assertFalse(self.captured["enable_thinking"])

    def test_thinking_mode_enabled_is_passed_through(self):
        self.node.generate(
            connection={"endpoint": "http://x"},
            system_prompt="",
            user_prompt="apple",
            internal_prompt_engineering="Disabled",
            raw_mode="Disabled",
            output_mode="Raw",
            language="Auto",
            max_tokens=512,
            temperature=0.8,
            thinking_mode="Enabled",
        )
        self.assertTrue(self.captured["enable_thinking"])

    def test_raw_mode_overrides_internal_prompt_engineering(self):
        self.node.generate(
            connection={"endpoint": "http://x"},
            system_prompt="",
            user_prompt="apple",
            internal_prompt_engineering="Enabled",
            raw_mode="Enabled",
            output_mode="Raw",
            language="Auto",
            max_tokens=512,
            temperature=0.8,
        )
        self.assertEqual(
            self.captured["messages"],
            [{"role": "user", "content": "apple"}],
        )

    def test_text_output_mode_strips_whitespace(self):
        prompt = self.node.generate(
            connection={"endpoint": "http://x"},
            system_prompt="",
            user_prompt="apple",
            internal_prompt_engineering="Disabled",
            raw_mode="Disabled",
            output_mode="Text",
            language="Auto",
            max_tokens=512,
            temperature=0.8,
        )
        self.assertEqual(prompt, ("a white cat in the rain",))


if __name__ == "__main__":
    unittest.main()
