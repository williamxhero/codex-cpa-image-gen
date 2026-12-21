"""Codex MCP tool for one-shot image generation through the local CPA route."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from datetime import datetime
from urllib.parse import quote, urlsplit

import requests
from PIL import Image


MODEL = "gpt-image-2.6-flare"
BASE_URL_ENV = "CPA_BASE_URL"
API_KEY_ENV = "CPA_KEY"
ALLOWED_SIZES = {"auto", "1024x1024", "1024x1536", "1536x1024"}
DEFAULT_SIZE = "1024x1024"
PROTOCOL_VERSION = "2024-11-05"
SERVER_ROOT = Path(__file__).resolve().parents[1]


class ToolError(Exception):
    pass


def _base_url() -> str:
    value = os.environ.get(BASE_URL_ENV, "").strip().rstrip("/")
    if not value:
        raise ToolError(f"{BASE_URL_ENV} is missing from the MCP environment. Configure it in the cpa_image_gen server settings.")
    try:
        parsed = urlsplit(value)
        valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname) and parsed.username is None and parsed.password is None and not parsed.query and not parsed.fragment
    except ValueError:
        valid = False
    if not valid:
        raise ToolError(f"{BASE_URL_ENV} must be an http(s) URL without embedded credentials, query, or fragment.")
    return value


def _session() -> requests.Session:
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not isinstance(key, str) or not key or any(ch in key for ch in "\r\n"):
        raise ToolError(f"{API_KEY_ENV} is unavailable to the MCP process. Set it in the host environment and pass it through with env_vars in the cpa_image_gen server configuration.")
    session = requests.Session()
    session.trust_env = False
    session.mount("http://", requests.adapters.HTTPAdapter(max_retries=0))
    session.headers.update({"Authorization": "Bearer " + key})
    return session


def _json_response(response: requests.Response, stage: str = "CPA request") -> dict:
    if response.status_code < 200 or response.status_code >= 300:
        if response.status_code in (401, 403):
            raise ToolError(f"{stage} authentication failed with HTTP {response.status_code}. Check that CPA_KEY is current and authorized.")
        detail = ""
        try:
            payload = response.json()
        except (ValueError, requests.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                message = error.get("message") or error.get("detail") or error.get("code")
                if isinstance(message, str) and message.strip():
                    detail = f": {message.strip()}"
            elif isinstance(error, str) and error.strip():
                detail = f": {error.strip()}"
        raise ToolError(f"{stage} failed with HTTP {response.status_code}{detail}.")
    try:
        value = response.json()
    except (ValueError, requests.JSONDecodeError):
        raise ToolError(f"{stage} returned an invalid JSON response.") from None
    if not isinstance(value, dict):
        raise ToolError(f"{stage} returned an unexpected response format.")
    return value


def _check_route(session: requests.Session, base_url: str) -> None:
    try:
        with session.get(base_url + "/v1/models", timeout=(5, 15), allow_redirects=False) as response:
            payload = _json_response(response, "CPA route check")
    except requests.RequestException:
        raise ToolError("Could not check the local CPA model route. No image request was sent.") from None
    models = payload.get("data")
    if not isinstance(models, list) or not any(
        isinstance(item, dict) and item.get("id") == MODEL for item in models
    ):
        raise ToolError(f"Local CPA does not currently advertise {MODEL}. No image request was sent.")


def _validate_output_path(value: str | None) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolError("output_path must be a non-empty local path when provided.")
    path = Path(value).expanduser()
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ToolError("output_path must end in .png, .jpg, .jpeg, or .webp.")
    if path.exists():
        raise ToolError("The output path already exists. The image request was not sent and the existing file was not overwritten.")
    return path


def _output_path(value: Path | None, image_format: str) -> Path:
    extensions = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
    if image_format not in extensions:
        raise ToolError("CPA returned an unsupported image format.")
    if value:
        path = value
        if path.suffix.lower() not in {extensions[image_format], ".jpeg" if image_format == "JPEG" else ""}:
            raise ToolError("The requested output path extension does not match the returned image format.")
    else:
        home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = home / "generated_images" / f"cpa-image-{stamp}{extensions[image_format]}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ToolError(f"Image saving failed while creating the output directory: {error}") from None
    return path


def generate_image(prompt: str, size: str = DEFAULT_SIZE, output_path: str | None = None) -> dict:
    """Check CPA's model list, send one generation request, validate and save one bitmap."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 20000:
        raise ToolError("prompt must be non-empty text no longer than 20,000 characters.")
    if size not in ALLOWED_SIZES:
        raise ToolError("size must be auto, 1024x1024, 1024x1536, or 1536x1024.")
    destination = _validate_output_path(output_path)

    base_url = _base_url()
    session = _session()
    _check_route(session, base_url)
    try:
        with session.post(
            base_url + "/v1/images/generations",
            json={"model": MODEL, "prompt": prompt, "n": 1, "size": size},
            timeout=(5, 420), allow_redirects=False,
        ) as response:
            payload = _json_response(response, "CPA image request")
    except requests.Timeout:
        raise ToolError("Image request outcome is unknown after a timeout. Do not retry automatically.") from None
    except requests.RequestException:
        raise ToolError("Image request outcome is unknown after a transport error. Do not retry automatically.") from None

    items = payload.get("data")
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        raise ToolError("CPA did not return exactly one image. Do not retry automatically.")
    encoded = items[0].get("b64_json")
    if not isinstance(encoded, str):
        raise ToolError("CPA returned an unsupported image response. Do not retry automatically.")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            image_format = image.format
            dimensions = image.size
    except Exception:
        raise ToolError("The returned image could not be decoded and validated. Do not retry automatically.") from None

    path = _output_path(destination, image_format)
    try:
        with path.open("xb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
    except FileExistsError:
        raise ToolError("Image saving failed because the output path already exists. The generated image was not overwritten. Do not retry automatically.") from None
    except OSError as error:
        raise ToolError(f"Image saving failed: {error}. Do not retry automatically.") from None

    return {
        "path": str(path.resolve()), "format": image_format, "dimensions": dimensions,
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        "model_requested": MODEL,
        "model_reported": payload.get("model") if isinstance(payload.get("model"), str) else None,
        "image_bytes": raw,
    }


TOOL = {
    "name": "generate_image",
    "description": (
        "Generate exactly one image through the local CPA route using gpt-image-2.6-flare. "
        "Reads the endpoint from CPA_BASE_URL and credentials from CPA_KEY, supplied through MCP server environment settings. "
        "Passes the supplied prompt to CPA unchanged, checks GET /v1/models first, sends one request, "
        "validates and saves the returned bitmap under CODEX_HOME/generated_images by default. "
        "An output_path is a local absolute or relative destination path, resolved from the MCP process working directory. "
        "The parent directory is created when needed, and existing files are never overwritten. "
        "The result identifies request failures separately from local saving failures and returns the image for inline display. "
        "On success, copy the returned chat_embed Markdown image line verbatim into the final assistant reply "
        "so the image is directly visible in chat. Never retries or changes endpoints/models. "
        "Use when the user asks for CPA image generation."
    ),
    "inputSchema": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "prompt": {"type": "string", "description": "The complete image-generation prompt."},
            "size": {"type": "string", "enum": sorted(ALLOWED_SIZES), "default": DEFAULT_SIZE},
            "output_path": {"type": "string", "description": "Optional local absolute or relative destination ending in .png, .jpg, .jpeg, or .webp. Relative paths resolve from the MCP process working directory. Parent directories are created when needed. Existing files are never overwritten."},
        },
        "required": ["prompt"],
    },
    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
}


def _success(request_id, result):
    # MCP image content carries base64-encoded bytes plus a MIME type. Keep the
    # binary image intact until this boundary so it cannot be mistaken for a
    # byte count or plain text in the tool response.
    image_bytes = result.pop("image_bytes")
    image_data = base64.b64encode(image_bytes).decode("ascii")
    image_path = result["path"].replace("\\", "/")
    summary = {key: value for key, value in result.items() if key != "dimensions"}
    summary["dimensions"] = list(result["dimensions"])
    summary["chat_embed"] = f"![Generated image]({quote(image_path, safe='/:')})"
    return {
        "jsonrpc": "2.0", "id": request_id,
        "result": {"content": [
            {"type": "text", "text": json.dumps(summary, ensure_ascii=False)},
            {"type": "image", "data": image_data, "mimeType": {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[result["format"]]},
        ]},
    }


def handle(message: dict) -> dict | None:
    method = message.get("method")
    request_id = message.get("id")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None
    if method == "initialize":
        params = message.get("params") or {}
        version = params.get("protocolVersion", PROTOCOL_VERSION)
        return {"jsonrpc": "2.0", "id": request_id, "result": {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "cpa_image_gen", "version": "1.0.0"},
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": [TOOL]}}
    if method == "tools/call":
        params = message.get("params") or {}
        if params.get("name") != TOOL["name"]:
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Unknown tool."}}
        try:
            args = params.get("arguments") or {}
            result = generate_image(args.get("prompt"), args.get("size", DEFAULT_SIZE), args.get("output_path"))
            return _success(request_id, result)
        except ToolError as error:
            return {"jsonrpc": "2.0", "id": request_id, "result": {"isError": True, "content": [{"type": "text", "text": str(error)}]}}
    if request_id is None:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found."}}


def serve() -> None:
    # Codex sends MCP stdio frames as UTF-8. Python on Windows can otherwise
    # bind these streams to the active legacy console code page (often GBK),
    # corrupting non-ASCII tool arguments before JSON parsing.
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")
    for line in sys.stdin:
        try:
            message = json.loads(line)
            reply = handle(message)
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")) + "\n")
                sys.stdout.flush()
        except Exception:
            # Keep protocol stdout clean and avoid logging user prompt or credentials.
            sys.stderr.write("cpa_image_gen: invalid MCP request\n")
            sys.stderr.flush()


if __name__ == "__main__":
    serve()
