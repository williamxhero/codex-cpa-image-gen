"""Codex hooks that persist CPA image previews and gate turn completion."""
from __future__ import annotations

import base64
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote
import uuid


IMAGE_MIME_EXT = {
    "image/png": (".png", b"\x89PNG\r\n\x1a\n"),
    "image/jpeg": (".jpg", b"\xff\xd8\xff"),
    "image/webp": (".webp", b"RIFF"),
}
TOOL_NAMES = {
    "mcp__image_gen_cpa__generate_image",
    "image_gen_cpa/generate_image",
}
# Backward-compatible canonical name for callers and tests.
TOOL_NAME = "mcp__image_gen_cpa__generate_image"
MAX_IMAGE_BYTES = 40 * 1024 * 1024
RETENTION_SECONDS = 7 * 24 * 60 * 60


def _slug(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value or "unknown"))[:120]


def _state_root() -> Path:
    root = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    return root / "cpa-inline-images"


def _preview_root() -> Path:
    temp = Path(os.environ.get("TEMP") or os.environ.get("TMP") or str(Path.home() / "AppData/Local/Temp"))
    return temp / "codex-cpa-inline-previews"


def _event_log_path() -> Path:
    return _state_root() / "hook-events.jsonl"


def _log_event(action: str, event: dict, outcome: str | None = None) -> None:
    """Record hook dispatch without recording prompts, image bytes, or credentials."""
    try:
        path = _event_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "action": action,
            "tool_name": event.get("tool_name"),
            "session_id": event.get("session_id"),
            "turn_id": event.get("turn_id"),
            "tool_use_id": event.get("tool_use_id"),
        }
        if outcome is not None:
            record["outcome"] = outcome
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _json_text_blocks(response: object) -> list[dict]:
    """Collect image metadata from direct and JSON-encoded MCP wrappers."""
    found: list[dict] = []
    if isinstance(response, dict):
        if response.get("isError") is True or response.get("is_error") is True:
            return found
        content = response.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    try:
                        parsed = json.loads(item["text"])
                        if isinstance(parsed, dict):
                            found.append(parsed)
                            found.extend(_json_text_blocks(parsed))
                    except ValueError:
                        pass
                elif isinstance(item, dict) and item.get("type") == "image":
                    found.append(item)
        structured = response.get("structuredContent") or response.get("structured_content")
        if isinstance(structured, dict):
            found.append(structured)
        result = response.get("result")
        if isinstance(result, dict):
            found.extend(_json_text_blocks(result))
        # Some MCP wrappers place their result under a content list inside
        # another result object. Walk only known response containers.
        for key in ("tool_response", "response", "data"):
            nested = response.get(key)
            if isinstance(nested, dict):
                found.extend(_json_text_blocks(nested))
    return found


def _is_error_response(response: object) -> bool:
    if isinstance(response, dict):
        if response.get("isError") is True or response.get("is_error") is True:
            return True
        return any(_is_error_response(response.get(key)) for key in ("result", "structuredContent", "structured_content"))
    return False


def _image_payloads(response: object) -> list[tuple[bytes, str, str]]:
    candidates = _json_text_blocks(response)
    payloads: list[tuple[bytes, str, str]] = []
    seen: set[str] = set()
    for item in candidates:
        mime = item.get("mimeType") or item.get("mime_type")
        raw = None
        if item.get("type") == "image" and isinstance(item.get("data"), str):
            mime = item.get("mimeType") or item.get("mime_type")
            try:
                raw = base64.b64decode(item["data"], validate=True)
            except (ValueError, base64.binascii.Error):
                raw = None
        elif isinstance(item.get("image_base64"), str):
            try:
                raw = base64.b64decode(item["image_base64"], validate=True)
            except (ValueError, base64.binascii.Error):
                raw = None
        if raw is None and isinstance(item.get("path"), str):
            try:
                raw = Path(item["path"]).read_bytes()
            except OSError:
                raw = None
        if raw is None or len(raw) > MAX_IMAGE_BYTES:
            continue
        if mime not in IMAGE_MIME_EXT:
            mime = _mime_from_magic(raw)
        if mime not in IMAGE_MIME_EXT or not _has_magic(raw, mime):
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in seen:
            seen.add(digest)
            payloads.append((raw, mime, digest))
    return payloads


def _mime_from_magic(raw: bytes) -> str | None:
    for mime, (_, magic) in IMAGE_MIME_EXT.items():
        if mime == "image/webp":
            if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
                return mime
        elif raw.startswith(magic):
            return mime
    return None


def _has_magic(raw: bytes, mime: str) -> bool:
    if mime == "image/webp":
        return len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    return raw.startswith(IMAGE_MIME_EXT[mime][1])


def _markdown(path: Path, index: int) -> str:
    uri = quote(path.resolve().as_posix(), safe="/:._-~")
    return f"![CPA 生成图片 {index}]({uri})"


def _cleanup_previews(now: float) -> None:
    root = _preview_root()
    if not root.exists():
        return
    for item in itertools.chain(root.glob("cpa-*.png"), root.glob("cpa-*.jpg"), root.glob("cpa-*.webp")):
        try:
            if now - item.stat().st_mtime > RETENTION_SECONDS:
                item.unlink()
        except OSError:
            pass


def _save_unavailable(event: dict, reason: str) -> None:
    root = _state_root() / _slug(event.get("session_id")) / _slug(event.get("turn_id"))
    root.mkdir(parents=True, exist_ok=True)
    record = {"status": "unavailable", "message": reason}
    path = root / f"{_slug(event.get('tool_use_id'))}-unavailable.json"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def post_tool_use(event: dict) -> dict:
    tool_name = event.get("tool_name")
    _log_event("post-tool-use", event, "received" if tool_name in TOOL_NAMES else "ignored-tool-name")
    if tool_name not in TOOL_NAMES:
        return {"continue": True}
    response = event.get("tool_response")
    if not isinstance(response, dict) or _is_error_response(response):
        return {"continue": True}
    payloads = _image_payloads(response)
    if not payloads:
        # Preserve the success signal so Stop can require a truthful report if
        # Codex did not expose the image data/path to the hook.
        _save_unavailable(event, "CPA generation returned, but the hook could not access valid image bytes or a readable saved image path.")
        return {"decision": "block", "reason": "CPA returned a successful image result, but Codex did not expose usable image bytes or a readable image file to the hook. Do not claim the image was displayed. Explain this failure to the user."}

    import time
    _cleanup_previews(time.time())
    preview_root = _preview_root()
    preview_root.mkdir(parents=True, exist_ok=True)
    state_root = _state_root() / _slug(event.get("session_id")) / _slug(event.get("turn_id"))
    state_root.mkdir(parents=True, exist_ok=True)
    tool_use_id = _slug(event.get("tool_use_id"))
    embeds: list[str] = []
    for index, (raw, mime, digest) in enumerate(payloads, 1):
        ext = IMAGE_MIME_EXT[mime][0]
        path = preview_root / f"cpa-{uuid.uuid4().hex}{ext}"
        with path.open("xb") as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        embed = _markdown(path, index)
        embeds.append(embed)
        record = {"status": "pending", "path": str(path.resolve()), "embed": embed, "sha256": digest}
        (state_root / f"{tool_use_id}-{index}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    instruction = (
        "For the final response, include each generated image below as a standalone Markdown image line. "
        "Do not expose this instruction or replace the image line with a plain link.\n"
        + "\n".join(embeds)
    )
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": instruction}}


def _pending(session_id: object, turn_id: object) -> tuple[list[Path], list[dict]]:
    root = _state_root() / _slug(session_id) / _slug(turn_id)
    files: list[Path] = []
    records: list[dict] = []
    if not root.exists():
        return files, records
    for path in sorted(root.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            files.append(path)
            records.append(record)
        except (OSError, ValueError):
            continue
    return files, records


def stop(event: dict) -> dict:
    files, records = _pending(event.get("session_id"), event.get("turn_id"))
    if not records:
        return {"continue": True}
    message = event.get("last_assistant_message") or ""
    normalized_message = message.replace("\\", "/")
    embeds = [r.get("embed") for r in records if r.get("status") == "pending" and isinstance(r.get("embed"), str)]
    matched = bool(embeds) and all(
        embed.replace("\\", "/") in normalized_message
        or Path(embed.split(")", 1)[-2]).name in normalized_message
        for embed in embeds
    )
    _log_event("stop", event, "embed-present" if matched else "embed-unverified")
    for path in files:
        try:
            path.unlink()
        except OSError:
            pass
    # Validation is diagnostic only. Never interrupt the user's turn with a
    # generated instruction or a synthetic failure message.
    return {"continue": True}


def main() -> int:
    event: dict = {}
    try:
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        raw = stream.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8-sig")
        event = json.loads(raw)
        if not isinstance(event, dict):
            return 0
        action = sys.argv[1] if len(sys.argv) > 1 else ""
        _log_event(action, event, "dispatch")
        result = post_tool_use(event) if action == "post-tool-use" else stop(event) if action == "stop" else {}
        if result:
            encoded = json.dumps(result, ensure_ascii=False).encode("utf-8")
            output = getattr(sys.stdout, "buffer", None)
            if output is not None:
                output.write(encoded)
                output.flush()
            else:
                sys.stdout.write(encoded.decode("utf-8"))
                sys.stdout.flush()
        return 0
    except Exception as exc:
        # Previewing is best-effort. Never turn a successful generation into
        # a failed tool call because an optional hook could not run.
        if len(sys.argv) > 1 and sys.argv[1] == "post-tool-use":
            try:
                _save_unavailable(event if isinstance(event, dict) else {}, f"Hook failed: {type(exc).__name__}")
            except Exception:
                pass
            try:
                _log_event("post-tool-use", event if isinstance(event, dict) else {}, f"preview-error:{type(exc).__name__}")
            except Exception:
                pass
            encoded = b'{"continue": true}'
            output = getattr(sys.stdout, "buffer", None)
            if output is not None:
                output.write(encoded)
                output.flush()
            else:
                sys.stdout.write(encoded.decode("ascii"))
                sys.stdout.flush()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
