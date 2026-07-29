# ComfyUI Remote llama.cpp VLM

Connect ComfyUI to an OpenAI-compatible remote llama.cpp multimodal server.
GGUF/mmproj files and GPU inference remain on the remote machine; ComfyUI only
sends HTTP requests.

## 中文说明

### 远程服务器

在拥有模型和 GPU 的电脑上启动 `llama-server`：

```powershell
llama-server.exe `
  -m D:\models\model.gguf `
  --mmproj D:\models\mmproj.gguf `
  --host 0.0.0.0 `
  --port 8080
```

仅建议在可信局域网内监听 `0.0.0.0`。如需通过公网连接，请使用 HTTPS、身份认证、防火墙或 VPN，切勿直接暴露无认证的推理端口。

### ComfyUI 电脑

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/yaocoler/ComfyUI-remote-llama-cpp_vlmx.git
..\..\python_embeded\python.exe -m pip install -r `
  .\ComfyUI-remote-llama-cpp_vlmx\requirements.txt
```

重启 ComfyUI，然后连接：

1. `Remote llama.cpp Connection`
2. `Remote llama.cpp Parameters`（可选）
3. `Remote llama.cpp Instruct Advanced`

连接地址示例：`http://192.168.1.100:8080`。节点会自动请求
`/v1/chat/completions`。如远程服务需要 API Key，请将 Key 保存到
ComfyUI 进程的 `LLAMA_API_KEY` 环境变量，不要写进工作流。

高级指令节点尽量保持原 `ComfyUI-llama-cpp` 节点的参数、选项和默认值，
包括全部提示词预设、`one by one / images / video` 模式、图像尺寸与视频抽帧、
随机种子、对话状态，以及独立采样参数节点。`force_offload` 仅为工作流兼容而保留；
远程模型的加载与卸载由服务器管理。

## English

### Remote server

Run `llama-server` on the machine that owns the models and GPU:

```powershell
llama-server.exe `
  -m D:\models\model.gguf `
  --mmproj D:\models\mmproj.gguf `
  --host 0.0.0.0 `
  --port 8080
```

Only listen on `0.0.0.0` inside a trusted LAN. For internet access, use HTTPS,
authentication, firewall rules, or a VPN. Never expose an unauthenticated
inference endpoint directly to the public internet.

### ComfyUI machine

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/yaocoler/ComfyUI-remote-llama-cpp_vlmx.git
..\..\python_embeded\python.exe -m pip install -r `
  .\ComfyUI-remote-llama-cpp_vlmx\requirements.txt
```

Restart ComfyUI and connect:

1. `Remote llama.cpp Connection`
2. `Remote llama.cpp Parameters` (optional)
3. `Remote llama.cpp Instruct Advanced`

Example URL: `http://192.168.1.100:8080`. The node automatically targets
`/v1/chat/completions`. If authentication is required, store the key in the
ComfyUI process environment variable `LLAMA_API_KEY` instead of the workflow.

The advanced instruct node preserves the original `ComfyUI-llama-cpp`
parameters, options, and defaults wherever they apply remotely: all prompt
presets, `one by one / images / video` modes, resizing and video sampling, seed,
conversation state, and a separate sampling-parameter node. `force_offload`
is retained only for workflow compatibility because the server owns the remote
model lifecycle.

## Compatibility

- OpenAI-compatible `/v1/chat/completions`
- Text, image, multi-image, and sampled-video input
- Original prompt presets and sampling defaults
- Optional conversation history
- Optional bearer-token authentication
- HTTP/HTTPS with configurable certificate verification

This project does not load `llama_cpp`, GGUF, mmproj, CUDA, or OpenMP libraries
inside the ComfyUI process.
