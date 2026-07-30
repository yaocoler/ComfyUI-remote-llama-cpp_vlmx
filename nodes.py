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
    enable_thinking: bool = False,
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
        # Reasoning models (e.g. Qwen3/Qwen3.5/Qwen3.6) can otherwise spend the
        # entire max_tokens budget on a hidden <think> block and return an
        # empty "content" with finish_reason "length". Servers/templates that
        # don't recognize this kwarg simply ignore it.
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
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
                "thinking_mode": (
                    ["Disabled", "Enabled"],
                    {
                        "default": "Disabled",
                        "tooltip": "Qwen3/Qwen3.5/Qwen3.6 等推理模型默认会输出隐藏的思考过程；"
                        "若保持 Enabled 且 max_tokens 不够大，模型可能把全部 token 都用在思考上，"
                        "导致最终回复为空。不需要看到思考过程时请保持 Disabled。",
                    },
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
        thinking_mode: str = "Disabled",
        images: Optional[torch.Tensor] = None,
    ):
        image_list = list(images) if images is not None else []
        enable_thinking = thinking_mode == "Enabled"

        if image_mode == "one request per image" and image_list:
            outputs = [
                _request_completion(
                    connection,
                    self._messages(
                        prompt, system_prompt, [image], jpeg_quality
                    ),
                    max_tokens,
                    temperature,
                    enable_thinking,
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
                    enable_thinking,
                )
            ]

        return ("\n\n".join(outputs), outputs)


class RemoteLlamaTextToImagePrompt:
    """Transparent system/user passthrough for text-to-image prompt writing.

    Mirrors the local ``llama_cpp_text_to_image_prompt`` node: by default it
    sends ``system_prompt``/``user_prompt`` to the remote server unmodified
    and returns the response unmodified, with no hidden analysis, reasoning,
    planning, self-check, or chain-of-thought prompt injected.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "connection": ("REMOTE_LLAMA_CONNECTION",),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "例如：你是一名 AI 绘图 Prompt 专家。只输出最终 Prompt。",
                        "tooltip": "直接作为 system 消息发送；节点不会自动包装或改写。",
                    },
                ),
                "user_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "例如：苹果",
                        "tooltip": "直接作为 user 消息发送；节点不会自动包装或改写。",
                    },
                ),
                "internal_prompt_engineering": (
                    ["Disabled", "Enabled"],
                    {
                        "default": "Disabled",
                        "tooltip": "默认关闭。开启后才允许节点加入可选的 Prompt 优化指令。",
                    },
                ),
                "raw_mode": (
                    ["Disabled", "Enabled"],
                    {
                        "default": "Disabled",
                        "tooltip": "开启后强制禁用内部增强，并原样发送输入、原样返回模型内容。",
                    },
                ),
                "output_mode": (
                    ["Raw", "Text", "JSON", "Markdown"],
                    {
                        "default": "Raw",
                        "tooltip": "Raw 原样返回；JSON 只验证模型输出，不重排或包装内容。",
                    },
                ),
                "language": (
                    ["Auto", "Chinese", "English", "Japanese"],
                    {
                        "default": "Auto",
                        "tooltip": "仅在 Internal Prompt Engineering 开启时作为输出语言建议。",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {"default": 1024, "min": 1, "max": 32768, "step": 1},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.01},
                ),
                "thinking_mode": (
                    ["Disabled", "Enabled"],
                    {
                        "default": "Disabled",
                        "tooltip": "Qwen3/Qwen3.5/Qwen3.6 等推理模型默认会输出隐藏的思考过程；"
                        "若保持 Enabled 且 max_tokens 不够大，模型可能把全部 token 都用在思考上，"
                        "导致 prompt 为空。不需要看到思考过程时请保持 Disabled。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "generate"
    CATEGORY = "remote-llama-cpp"

    def generate(
        self,
        connection: Dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        internal_prompt_engineering: str,
        raw_mode: str,
        output_mode: str,
        language: str,
        max_tokens: int,
        temperature: float,
        thinking_mode: str = "Disabled",
    ):
        use_internal_prompt = (
            internal_prompt_engineering == "Enabled" and raw_mode != "Enabled"
        )
        effective_system_prompt = system_prompt
        if use_internal_prompt:
            enhancement_instructions = [
                "Improve the user input into a directly usable image-generation prompt.",
                "Preserve the user's intent and output only the final prompt.",
                "Do not include explanations, intermediate work, headings, or commentary.",
            ]
            if language != "Auto":
                enhancement_instructions.append(
                    f"Use {language} for the final response when appropriate."
                )
            if output_mode == "JSON":
                enhancement_instructions.append("Return valid JSON without a code fence.")
            elif output_mode == "Markdown":
                enhancement_instructions.append("Return Markdown.")
            elif output_mode == "Text":
                enhancement_instructions.append("Return plain text.")
            internal_prompt = " ".join(enhancement_instructions)
            effective_system_prompt = (
                f"{system_prompt}\n\n{internal_prompt}"
                if system_prompt
                else internal_prompt
            )

        messages: List[Dict[str, Any]] = []
        if effective_system_prompt.strip():
            messages.append({"role": "system", "content": effective_system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        prompt = _request_completion(
            connection, messages, max_tokens, temperature, thinking_mode == "Enabled"
        )
        if raw_mode != "Enabled" and output_mode == "Text":
            prompt = prompt.strip()
        elif raw_mode != "Enabled" and output_mode == "JSON":
            import json

            json.loads(prompt)
        return (prompt,)


NODE_CLASS_MAPPINGS = {
    "RemoteLlamaConnection": RemoteLlamaConnection,
    "RemoteLlamaChat": RemoteLlamaChat,
    "RemoteLlamaTextToImagePrompt": RemoteLlamaTextToImagePrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RemoteLlamaConnection": "Remote llama.cpp Connection",
    "RemoteLlamaChat": "Remote llama.cpp Chat",
    "RemoteLlamaTextToImagePrompt": "Remote llama.cpp Text to Image Prompt",
}
