"""ComfyUI nodes for a remote OpenAI-compatible llama.cpp server."""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import torch
from PIL import Image


def _chat_completions_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("Remote server URL cannot be empty.")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _tensor_to_data_url(image: torch.Tensor, quality: int = 90) -> str:
    array = image.detach().cpu().numpy()
    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError("Expected one image tensor, received a batch.")
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected an HWC image tensor, got shape {array.shape}.")

    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    pil_image = Image.fromarray(array)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_text(response: Dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected remote response: {response}") from exc

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _request_completion(
    connection: Dict[str, Any],
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float,
) -> str:
    headers = {"Content-Type": "application/json"}
    api_key_env = connection.get("api_key_env", "")
    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: Dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    model = connection.get("model", "").strip()
    if model:
        payload["model"] = model

    try:
        response = requests.post(
            connection["endpoint"],
            json=payload,
            headers=headers,
            timeout=connection["timeout"],
            verify=connection["verify_ssl"],
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        detail = ""
        if exc.response is not None:
            detail = f"\nRemote response: {exc.response.text[:2000]}"
        raise RuntimeError(
            f"Remote llama.cpp request failed: {exc}{detail}"
        ) from exc

    try:
        return _extract_text(response.json())
    except ValueError as exc:
        raise RuntimeError(
            f"Remote server returned non-JSON data: {response.text[:2000]}"
        ) from exc


class RemoteLlamaConnection:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": (
                    "STRING",
                    {"default": "http://127.0.0.1:8080", "multiline": False},
                ),
                "model": (
                    "STRING",
                    {"default": "", "multiline": False},
                ),
                "api_key_env": (
                    "STRING",
                    {"default": "LLAMA_API_KEY", "multiline": False},
                ),
                "timeout": (
                    "INT",
                    {"default": 300, "min": 1, "max": 3600, "step": 1},
                ),
                "verify_ssl": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("REMOTE_LLAMA_CONNECTION",)
    RETURN_NAMES = ("connection",)
    FUNCTION = "connect"
    CATEGORY = "remote-llama-cpp"

    def connect(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        timeout: int,
        verify_ssl: bool,
    ):
        return (
            {
                "endpoint": _chat_completions_url(base_url),
                "model": model,
                "api_key_env": api_key_env.strip(),
                "timeout": timeout,
                "verify_ssl": verify_ssl,
            },
        )


class RemoteLlamaChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "connection": ("REMOTE_LLAMA_CONNECTION",),
                "prompt": (
                    "STRING",
                    {"default": "Describe the image.", "multiline": True},
                ),
                "system_prompt": (
                    "STRING",
                    {"default": "", "multiline": True},
                ),
                "max_tokens": (
                    "INT",
                    {"default": 1024, "min": 1, "max": 32768, "step": 1},
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.2,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                    },
                ),
                "jpeg_quality": (
                    "INT",
                    {"default": 90, "min": 40, "max": 100, "step": 1},
                ),
                "image_mode": (
                    ["all in one request", "one request per image"],
                    {"default": "all in one request"},
                ),
            },
            "optional": {
                "images": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("response", "responses")
    OUTPUT_IS_LIST = (False, True)
    FUNCTION = "generate"
    CATEGORY = "remote-llama-cpp"

    @staticmethod
    def _messages(
        prompt: str,
        system_prompt: str,
        images: List[torch.Tensor],
        jpeg_quality: int,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})

        content: List[Dict[str, Any]] = [
            {"type": "text", "text": prompt}
        ]
        for image in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _tensor_to_data_url(image, jpeg_quality)
                    },
                }
            )
        messages.append({"role": "user", "content": content})
        return messages

    def generate(
        self,
        connection: Dict[str, Any],
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        jpeg_quality: int,
        image_mode: str,
        images: Optional[torch.Tensor] = None,
    ):
        image_list = list(images) if images is not None else []

        if image_mode == "one request per image" and image_list:
            outputs = [
                _request_completion(
                    connection,
                    self._messages(
                        prompt, system_prompt, [image], jpeg_quality
                    ),
                    max_tokens,
                    temperature,
                )
                for image in image_list
            ]
        else:
            outputs = [
                _request_completion(
                    connection,
                    self._messages(
                        prompt, system_prompt, image_list, jpeg_quality
                    ),
                    max_tokens,
                    temperature,
                )
            ]

        return ("\n\n".join(outputs), outputs)


NODE_CLASS_MAPPINGS = {
    "RemoteLlamaConnection": RemoteLlamaConnection,
    "RemoteLlamaChat": RemoteLlamaChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RemoteLlamaConnection": "Remote llama.cpp Connection",
    "RemoteLlamaChat": "Remote llama.cpp Chat",
}
