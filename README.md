# ComfyUI Remote llama.cpp VLM

Connect ComfyUI to a remote OpenAI-compatible llama.cpp multimodal server.
GGUF/mmproj files and GPU inference stay on the remote machine; the ComfyUI
process only sends HTTP requests.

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

只建议在可信局域网中监听 `0.0.0.0`。如需跨公网使用，请配置 HTTPS、认证、
防火墙或 VPN，不要直接暴露无认证端口。

### ComfyUI 电脑

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/yaocoler/ComfyUI-remote-llama-cpp_vlmx.git
..\..\python_embeded\python.exe -m pip install -r `
  .\ComfyUI-remote-llama-cpp_vlmx\requirements.txt
```

重启 ComfyUI，然后使用：

1. `Remote llama.cpp Connection`
2. `Remote llama.cpp Chat`

连接地址示例：

```text
http://192.168.1.100:8080
```

节点会自动请求 `/v1/chat/completions`。如远程服务需要 API Key，请将 Key
保存到 ComfyUI 进程的 `LLAMA_API_KEY` 环境变量，不要写入工作流。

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
2. `Remote llama.cpp Chat`

Example server URL:

```text
http://192.168.1.100:8080
```

The node automatically targets `/v1/chat/completions`. If authentication is
required, store the key in the ComfyUI process environment variable
`LLAMA_API_KEY` instead of putting secrets in the workflow.

## Compatibility

- OpenAI-compatible `/v1/chat/completions`
- Text and image inputs
- Multiple images in one request
- One request per image mode
- Optional bearer-token authentication
- HTTP/HTTPS with configurable certificate verification

This project does not load `llama_cpp`, GGUF, mmproj, CUDA, or OpenMP libraries
inside the ComfyUI process.
