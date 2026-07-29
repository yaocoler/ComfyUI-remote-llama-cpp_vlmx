"""ComfyUI nodes for an OpenAI-compatible remote llama.cpp server."""

from __future__ import annotations

import base64
import copy
import io
import os
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import torch
from PIL import Image


PRESET_PROMPTS = {
    "Empty - Nothing": "",
    "Normal - Describe": "Describe this @.",
    "Prompt Style - Tags": "Your task is to generate a clean list of comma-separated tags for a text-to-@ AI, based *only* on the visual information in the @. Limit the output to a maximum of 50 unique tags. Strictly describe visual elements like subject, clothing, environment, colors, lighting, and composition. Do not include abstract concepts, interpretations, marketing terms, or technical jargon (e.g., no 'SEO', 'brand-aligned', 'viral potential'). The goal is a concise list of visual descriptors. Avoid repeating tags.",
    "Prompt Style - Simple": "Analyze the @ and generate a simple, single-sentence text-to-@ prompt. Describe the main subject and the setting concisely.",
    "Prompt Style - Detailed": "Generate a detailed, artistic text-to-@ prompt based on the @. Combine the subject, their actions, the environment, lighting, and overall mood into a single, cohesive paragraph of about 2-3 sentences. Focus on key visual details.",
    "Prompt Style - Extreme Detailed": "Generate an extremely detailed and descriptive text-to-@ prompt from the @. Create a rich paragraph that elaborates on the subject's appearance, textures of clothing, specific background elements, the quality and color of light, shadows, and the overall atmosphere. Aim for a highly descriptive and immersive prompt.",
    "Prompt Style - Cinematic": "Act as a master prompt engineer. Create a highly detailed and evocative prompt for an @ generation AI. Describe the subject, their pose, the environment, the lighting, the mood, and the artistic style (e.g., photorealistic, cinematic, painterly). Weave all elements into a single, natural language paragraph, focusing on visual impact.",
    "Creative - Detailed Analysis": "Describe this @ in detail, breaking down the subject, attire, accessories, background, and composition into separate sections.",
    "Creative - Summarize Video": "Summarize the key events and narrative points in this video.",
    "Creative - Short Story": "Write a short, imaginative story inspired by this @ or video.",
    "Creative - Refine & Expand Prompt": "Refine and enhance the following user prompt for creative text-to-@ generation. Keep the meaning and keywords, make it more expressive and visually rich. Output **only the improved prompt text itself**, without any reasoning steps, thinking process, or additional commentary.",
    "Vision - *Bounding Box": 'Locate every instance that belongs to the following categories: "#". Report bbox coordinates in {"bbox_2d": [x1, y1, x2, y2], "label": "string"} JSON format as a List.',
}
PRESET_TAGS = list(PRESET_PROMPTS)
EMPTY_IMAGE_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAACXBIWXMAAAsTAAALEwEA"
    "mpwYAAAADElEQVQImWP4//8/AAX+Av5Y8msOAAAAAElFTkSuQmCC"
)


class AnyType(str):
    def __ne__(self, other):
        return False


ANY_TYPE = AnyType("*")


def _chat_completions_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("Remote server URL cannot be empty.")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _image_to_data_url(image: torch.Tensor, max_size: Optional[int] = None) -> str:
    array = image.detach().cpu().numpy()
    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError("Expected one image tensor, received a batch.")
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected an HWC image tensor, got shape {array.shape}.")
    pil_image = Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8))
    if max_size is not None and max(pil_image.size) > max_size:
        scale = max_size / max(pil_image.size)
        size = (max(1, int(pil_image.width * scale)), max(1, int(pil_image.height * scale)))
        pil_image = pil_image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_text(response: Dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected remote response: {response}") from exc
    if isinstance(content, str):
        return content.removeprefix(": ").lstrip()
    if isinstance(content, list):
        return "".join(
            item["text"] for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ).removeprefix(": ").lstrip()
    return str(content)


def _build_payload(
    connection: Dict[str, Any],
    messages: List[Dict[str, Any]],
    parameters: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    payload = {k: v for k, v in parameters.items() if k != "state_uid"}
    if "present_penalty" in payload:
        payload["presence_penalty"] = payload.pop("present_penalty")
    payload.update({"messages": messages, "seed": seed, "stream": False})
    model = connection.get("model", "").strip()
    if model:
        payload["model"] = model
    return payload


def _request_completion(
    connection: Dict[str, Any],
    messages: List[Dict[str, Any]],
    parameters: Dict[str, Any],
    seed: int,
) -> str:
    headers = {"Content-Type": "application/json"}
    api_key_env = connection.get("api_key_env", "")
    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.post(
            connection["endpoint"],
            json=_build_payload(connection, messages, parameters, seed),
            headers=headers,
            timeout=connection["timeout"],
            verify=connection["verify_ssl"],
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        detail = f"\nRemote response: {exc.response.text[:2000]}" if exc.response is not None else ""
        raise RuntimeError(f"Remote llama.cpp request failed: {exc}{detail}") from exc
    try:
        return _extract_text(response.json())
    except ValueError as exc:
        raise RuntimeError(f"Remote server returned non-JSON data: {response.text[:2000]}") from exc


def _sanitize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    clean = copy.deepcopy(messages)
    for message in clean:
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    item["image_url"]["url"] = EMPTY_IMAGE_URL
    return clean


class RemoteLlamaConnection:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "base_url": ("STRING", {"default": "http://127.0.0.1:8080", "multiline": False}),
            "model": ("STRING", {"default": "", "multiline": False}),
            "api_key_env": ("STRING", {"default": "LLAMA_API_KEY", "multiline": False}),
            "timeout": ("INT", {"default": 300, "min": 1, "max": 3600, "step": 1}),
            "verify_ssl": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("REMOTE_LLAMA_CONNECTION",)
    RETURN_NAMES = ("connection",)
    FUNCTION = "connect"
    CATEGORY = "remote-llama-cpp"

    def connect(self, base_url, model, api_key_env, timeout, verify_ssl):
        return ({"endpoint": _chat_completions_url(base_url), "model": model,
                 "api_key_env": api_key_env.strip(), "timeout": timeout,
                 "verify_ssl": verify_ssl},)


class RemoteLlamaParameters:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "max_tokens": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 1}),
            "top_k": ("INT", {"default": 30, "min": 0, "max": 1000, "step": 1}),
            "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
            "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
            "typical_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "temperature": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.01}),
            "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            "frequency_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "present_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01}),
            "mirostat_mode": ("INT", {"default": 0, "min": 0, "max": 2, "step": 1}),
            "mirostat_eta": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
            "mirostat_tau": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            "state_uid": ("INT", {"default": -1, "min": -1, "max": 999999, "step": 1}),
        }}

    RETURN_TYPES = ("REMOTE_LLAMA_PARAMS",)
    RETURN_NAMES = ("parameters",)
    FUNCTION = "process"
    CATEGORY = "remote-llama-cpp"

    def process(self, **kwargs):
        return (kwargs,)


class RemoteLlamaChat:
    _messages: Dict[str, List[Dict[str, Any]]] = {}
    _system_prompts: Dict[str, str] = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "connection": ("REMOTE_LLAMA_CONNECTION",),
                "preset_prompt": (PRESET_TAGS, {"default": PRESET_TAGS[1]}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True}),
                "system_prompt": ("STRING", {"default": "", "multiline": True}),
                "inference_mode": (["one by one", "images", "video"], {"default": "one by one"}),
                "max_frames": ("INT", {"default": 24, "min": 2, "max": 1024, "step": 1}),
                "max_size": ("INT", {"default": 256, "min": 128, "max": 16384, "step": 64}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                "force_offload": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Compatibility input only. The remote server controls model unloading.",
                }),
                "save_states": ("BOOLEAN", {"default": False}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
            "optional": {
                "parameters": ("REMOTE_LLAMA_PARAMS",),
                "images": ("IMAGE",),
                "queue_handler": (ANY_TYPE,),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("output", "output_list", "state_uid")
    OUTPUT_IS_LIST = (False, True, False)
    FUNCTION = "process"
    CATEGORY = "remote-llama-cpp"

    def process(
        self, connection, preset_prompt, custom_prompt, system_prompt,
        inference_mode, max_frames, max_size, seed, force_offload,
        save_states, unique_id, parameters=None, images=None, queue_handler=None,
    ):
        del force_offload, queue_handler
        parameters = dict(parameters or {})
        state_uid = parameters.pop("state_uid", -1)
        uid = str(unique_id).rpartition(".")[-1] if state_uid == -1 else str(state_uid)
        video_input = inference_mode == "video"
        effective_system = (
            "Treat the input image sequence as a video rather than unrelated static frames. "
            + system_prompt
            if video_input else system_prompt
        )

        if self._system_prompts.get(uid) != effective_system:
            messages: List[Dict[str, Any]] = []
            self._messages.pop(uid, None)
            self._system_prompts[uid] = effective_system
            if effective_system.strip():
                messages.append({"role": "system", "content": effective_system})
        elif save_states:
            messages = copy.deepcopy(self._messages.get(uid, []))
        else:
            messages = []

        if custom_prompt.strip() and "*" not in preset_prompt:
            prompt = custom_prompt
        else:
            prompt = PRESET_PROMPTS[preset_prompt].replace("#", custom_prompt.strip()).replace(
                "@", "video" if video_input else "image"
            )
        image_list = list(images) if images is not None else []
        if video_input and image_list:
            indices = np.linspace(0, len(image_list) - 1, max_frames, dtype=int)
            image_list = [image_list[index] for index in indices]

        user_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        outputs: List[str] = []
        if inference_mode == "one by one" and image_list:
            for image in image_list:
                content = copy.deepcopy(user_content)
                content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(image)}})
                request_messages = messages + [{"role": "user", "content": content}]
                outputs.append(_request_completion(connection, request_messages, parameters, seed))
            combined: List[str] = []
            for index, text in enumerate(outputs):
                if len(outputs) > 1:
                    combined.append(f"====== Image {index + 1} ======")
                combined.append(text)
            output = "\n\n".join(combined)
            final_messages = messages + [{"role": "user", "content": user_content}]
        else:
            for image in image_list:
                limit = max_size if len(image_list) > 1 else None
                user_content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(image, limit)}})
            final_messages = messages + [{"role": "user", "content": user_content}]
            output = _request_completion(connection, final_messages, parameters, seed)
            outputs = [output]

        if save_states:
            final_messages.append({"role": "assistant", "content": output})
            self._messages[uid] = _sanitize_messages(final_messages)
        elif uid not in self._messages:
            self._system_prompts.pop(uid, None)
        return (output, outputs, int(uid) if uid.isdigit() else -1)


NODE_CLASS_MAPPINGS = {
    "RemoteLlamaConnection": RemoteLlamaConnection,
    "RemoteLlamaParameters": RemoteLlamaParameters,
    "RemoteLlamaChat": RemoteLlamaChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RemoteLlamaConnection": "Remote llama.cpp Connection",
    "RemoteLlamaParameters": "Remote llama.cpp Parameters",
    "RemoteLlamaChat": "Remote llama.cpp Instruct Advanced",
}
