---
name: imagegen-cpa
description: Generate raster images through the Codex-global local CPA image route when a user asks Codex to create an image through CPA. Use generate_image and always embed the saved image inline in the final chat reply. Do not use for publishing or arbitrary image editing.
---

# Image generation through local CPA

Use the globally registered `cpa_image_gen` MCP tool `generate_image` when it is available. The provider-switch BATs enable this MCP only in CPA mode. When Codex is signed in with an official account, the MCP is disabled, so use the built-in `image_gen` tool instead. Do not try to call a disabled or unavailable backend.

The tool checks the configured CPA route and exact model before sending one request. A configured `CPA_KEY` is required, but its presence alone does not prove that the active Codex connection is CPA.

## Workflow

1. Infer a concrete prompt from the user's request. Ask a question only when a missing detail prevents a useful image. Keep user-specified details intact. The tool receives the complete prompt and does not read or add business context.
2. For a new image, call `generate_image` once with `prompt`. Set `size` only when the user specifies dimensions or aspect. When the asset belongs in the current project or workspace, choose the final non-overwriting file path first and pass it as `output_path` in the same call. Use the default generated-images directory only for preview-only work. Never generate to the default directory and copy the result afterward. Each call may incur CPA charges.
3. Do not retry a failed or unknown request. Do not switch endpoint or model.
4. After each successful generation, read `chat_embed` from the JSON in the MCP text block. It is a ready-to-use Markdown image line. Include it verbatim as a standalone line in the final assistant reply, even if an `image` block was also forwarded with `image(block)`. Tool output can be hidden in the chat. The numeric `bytes` field is only the file size.
5. Before sending the final reply, check that it contains one `![...](...)` image embed for every successful generation. Do not substitute a plain link such as `[image](path)`. A plain file link may accompany the inline image.
6. If the path is missing, recover the saved file or save the returned image block locally and embed it. If no usable image is available, explain the problem. Never regenerate to fix a preview or claim the user saw the tool output. Report route or validation failures.

The default output is `$CODEX_HOME/generated_images/` (or `~/.codex/generated_images/`). A supplied `output_path` is a local absolute or relative path resolved from the MCP process working directory. It must end in `.png`, `.jpg`, `.jpeg`, or `.webp`, and its parent directories are created when needed. The tool never overwrites an existing file. Configure the endpoint as `CPA_BASE_URL` in the MCP server's `env` map and forward the host's `CPA_KEY` with the server's `env_vars` list. Never store the key in source code or ask the user to paste it in chat, prompts, receipts, or results.

## Inline display enforcement

On this Codex installation, a user-level `PostToolUse` hook copies the returned image bytes to a temporary preview file and provides its exact Markdown embed as internal context. The final assistant reply should use that embed. The Stop hook records validation silently and does not rewrite or block the final reply. Do not claim a separate assistant message was automatically appended.

This skill is available across Codex projects after global installation. A listed model route proves only that CPA advertises the model. A successful validated bitmap proves that the request returned an image. Neither proves the upstream provider identity beyond CPA's response.
