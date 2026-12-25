# Codex CPA Image Gen

在 Codex 中通过 CPA 生成图片，保存到本地，并在聊天回复中直接预览。

- `generate_image` 将调用者提供的 `prompt` 原样提交给 `gpt-image-2.6-flare`，每次生成一张图并校验后保存。失败不自动重试，已有文件不会被覆盖。
- 未提供 `output_path` 时，文件保存到 `$CODEX_HOME/generated_images/`。提供 `output_path` 时，它是本机本地绝对或相对路径，相对路径以 MCP 进程工作目录为基准。路径必须以 `.png`、`.jpg`、`.jpeg` 或 `.webp` 结尾，父目录会按需创建。
- 工具返回绝对文件路径、格式、尺寸、SHA-256 和可直接嵌入的 Markdown。CPA 请求错误与本地保存错误会分别报告。
- 工具返回图片和 Markdown 嵌入行。启用并信任可选的 Codex 钩子后，回复漏图时会要求助手补上预览。
- 项目资产应在调用时传入最终 `output_path`，由 MCP 直接保存到目标文件。不要先保存到默认目录，再由 Agent 复制到项目目录。

## 接入 Codex

运行 `python -m pip install requests Pillow`，将 `imagegen_mcp.py` 注册为 Python 启动的 stdio MCP 服务 `image_gen_cpa`。在服务环境变量中设置 `CPA_BASE_URL`（不含 `/v1`），通过 `env_vars` 透传系统环境变量 `CPA_KEY`。


## 图片附件

`generate_image` 支持 `input_images`。CPA 当前实际运行的 OpenAI 兼容服务没有独立的图片上传接口，参考图必须在一次 `POST ${CPA_BASE_URL}/v1/images/edits` 的 `multipart/form-data` 请求中作为重复的 `image` 文件字段传递，服务端随后把它交给图片模型。每个本地图片对象至少包含 `path`，也可以提供 `asset_id`、`source` 和 `license`。工具记录输入文件 SHA-256、文件数量、传输端点和字段。`input_image_ids`、`input_image_bindings` 保留在 schema 中以兼容旧调用，但当前 CPA 路由不提供持久图片 ID，因此传入时会明确报错，不会静默改为纯文字生图。

带附件的回执包含 `attachment_capability: multipart_image_edits`、`input_image_ids: []`、输入素材 SHA-256、实际传输方式和模型响应中的真实 `request_id`（当前服务端可能不返回该字段，回执会保留 `null`，不会伪造编号）。

## 图片响应兼容（MCP 1.2.0）

参数不变。每次独立判断 data[0]，优先使用非空 b64_json，再识别 url。支持 PNG、JPEG、WebP 的 Base64 data URI 及 HTTPS 图片链接。回执 response_kind 为 b64_json、b64_json:data_uri、url:data_uri 或 url:https，mcp_version 表示当前实现版本。已有进程须重新连接，或按相同 Codex 配置新建 stdio 连接核对 initialize 版本。

HTTPS 结果由独立连接 GET 一次，无 CPA 鉴权、无重定向，限 443 端口和 64 MiB。默认只连接公网地址。使用 Fake-IP DNS 的本机可在 MCP env 中设 CPA_IMAGE_FAKE_IP="1"，仅额外允许域名解析到 198.18.0.0/15，仍校验 TLS 证书。下载链接不写入回执。响应异常、下载失败或图片解码失败均停止，不重新提交生图。所有方式共用原有格式、文件校验和 SHA256 回执。
