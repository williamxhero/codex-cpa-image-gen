# Codex CPA Image Gen

在 Codex 中通过 CPA 生成图片，保存到本地，并在聊天回复中直接预览。

- `generate_image` 先检查 `gpt-image-2.6-flare` 是否可用，每次生成一张图，校验后保存。失败不自动重试，已有文件不会被覆盖。
- 工具返回图片和 Markdown 嵌入行。启用并信任可选的 Codex 钩子后，回复漏图时会要求助手补上预览。

## 接入 Codex

运行 `python -m pip install requests Pillow`，将 `imagegen_mcp.py` 注册为 Python 启动的 stdio MCP 服务 `cpa_image_gen`。在服务环境变量中设置 `CPA_BASE_URL`（不含 `/v1`），通过 `env_vars` 透传系统环境变量 `CPA_KEY`。
