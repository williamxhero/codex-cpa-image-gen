# Codex CPA Image Gen

在 Codex 中通过 CPA 生成图片，保存到本地，并在聊天回复中直接预览。

- `generate_image` 将调用者提供的 `prompt` 原样提交给 `gpt-image-2.6-flare`，每次生成一张图并校验后保存。失败不自动重试，已有文件不会被覆盖。
- 未提供 `output_path` 时，文件保存到 `$CODEX_HOME/generated_images/`。提供 `output_path` 时，它是本机本地绝对或相对路径，相对路径以 MCP 进程工作目录为基准。路径必须以 `.png`、`.jpg`、`.jpeg` 或 `.webp` 结尾，父目录会按需创建。
- 工具返回绝对文件路径、格式、尺寸、SHA-256 和可直接嵌入的 Markdown。CPA 请求错误与本地保存错误会分别报告。
- 工具返回图片和 Markdown 嵌入行。启用并信任可选的 Codex 钩子后，回复漏图时会要求助手补上预览。
- 项目资产应在调用时传入最终 `output_path`，由 MCP 直接保存到目标文件。不要先保存到默认目录，再由 Agent 复制到项目目录。

## 接入 Codex

运行 `python -m pip install requests Pillow`，将 `imagegen_mcp.py` 注册为 Python 启动的 stdio MCP 服务 `cpa_image_gen`。在服务环境变量中设置 `CPA_BASE_URL`（不含 `/v1`），通过 `env_vars` 透传系统环境变量 `CPA_KEY`。
