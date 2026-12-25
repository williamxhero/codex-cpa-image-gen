"""Codex MCP tool for one-shot image generation through the local CPA route."""
from __future__ import annotations

import base64
import hashlib
import http.client
import io
import ipaddress
import json
import os
from pathlib import Path
import socket
import ssl
import sys
from datetime import datetime
from urllib.parse import quote, urlsplit

import requests
from PIL import Image


MODEL = "gpt-image-2.6-flare"
BASE_URL_ENV = "CPA_BASE_URL"
API_KEY_ENV = "CPA_KEY"
SERVER_VERSION = "1.2.0"
MAX_DOWNLOAD = 64 * 1024 * 1024
ALLOWED_SIZES = {"auto", "1024x1024", "1024x1536", "1536x1024"}
DEFAULT_SIZE = "1024x1024"
PROTOCOL_VERSION = "2024-11-05"
SERVER_ROOT = Path(__file__).resolve().parents[1]


class ToolError(Exception):
    pass


def _base_url() -> str:
    value = os.environ.get(BASE_URL_ENV, "").strip().rstrip("/")
    if not value:
        raise ToolError(f"{BASE_URL_ENV} is missing from the MCP environment. Configure it in the image_gen_cpa server settings.")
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
        raise ToolError(f"{API_KEY_ENV} is unavailable to the MCP process. Set it in the host environment and pass it through with env_vars in the image_gen_cpa server configuration.")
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


def _allowed_address(host, address):
    ip = ipaddress.ip_address(address)
    if ip.is_global and not ip.is_multicast:
        return True
    # Some local DNS proxies assign synthetic IPv4 addresses to public DNS names.
    return (os.getenv("CPA_IMAGE_FAKE_IP") == "1"
            and ip in ipaddress.ip_network("198.18.0.0/15")
            and "." in host and host.rstrip(".").split(".")[-1].isalpha()
            and not host.rstrip(".").endswith((".local", ".localhost", ".internal")))


class _ImageConnection(http.client.HTTPSConnection):
    """Connect to a checked address while verifying TLS against the original hostname."""

    def connect(self):
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        for family, kind, proto, _, address in addresses:
            if not _allowed_address(self.host, address[0]):
                continue
            with socket.socket(family, kind, proto) as sock:
                sock.settimeout(self.timeout)
                sock.connect(address)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
            return
        raise ToolError("Image URL has no public address. Do not retry automatically.")


def _download_image(url: str) -> bytes:
    # Never forward the CPA session, cookies or Authorization to a storage provider.
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.port not in (None, 443) or parsed.fragment or "\\" in url
                or any(ord(c) < 33 for c in url)):
            raise ToolError("Unsafe image URL. Expected public HTTPS. Do not retry automatically.")
        target = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
        conn = _ImageConnection(parsed.hostname, 443, timeout=60, context=ssl.create_default_context())
        try:
            conn.request("GET", target, headers={"Accept": "image/*"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ToolError(f"Image download failed with HTTP {response.status}. Do not retry automatically.")
                # HTTPResponse.length tracks remaining bytes and changes during read().
                expected = response.length
                if expected is not None and expected > MAX_DOWNLOAD:
                    raise ToolError("Image download exceeds size limit.")
                raw = response.read(MAX_DOWNLOAD + 1)
                if len(raw) > MAX_DOWNLOAD or (expected is not None and len(raw) != expected):
                    raise ToolError("Image download incomplete or exceeds size limit.")
                return raw
        finally:
            conn.close()
    except (ValueError, OSError, http.client.HTTPException, OverflowError):
        raise ToolError("Image download failed. Do not retry automatically.") from None


def _image_result(payload: dict) -> tuple[bytes, str]:
    items = payload.get("data")
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        raise ToolError("CPA did not return exactly one image. Do not retry automatically.")
    item = items[0]
    for field in ("b64_json", "url"):
        value = item.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        source = field
        if value[:5].lower() == "data:":
            prefix, _, value = value.partition(",")
            if prefix.lower() not in {"data:image/" + fmt + ";base64" for fmt in ("png", "jpeg", "jpg", "webp")}:
                raise ToolError("Unsupported image data URI. Do not retry automatically.")
            source += ":data_uri"
        elif field == "url":
            return _download_image(value), "url:https"
        try:
            return base64.b64decode(value, validate=True), source
        except ValueError:
            raise ToolError("Invalid image Base64. Do not retry automatically.") from None
    # Only report known field types, never raw URLs, payloads or unknown keys.
    shape = ", ".join(f"{k}={type(item[k]).__name__ if k in item else 'absent'}"
                      for k in ("b64_json", "url", "error"))
    raise ToolError(f"CPA returned an unsupported image response ({shape}). Do not retry automatically.")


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


def _attachment_path(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ToolError("input image path must be a non-empty local path.")
    path = Path(value).expanduser()
    if not path.is_file():
        raise ToolError(f"Input image does not exist or is not a file: {path}")
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception:
        raise ToolError(f"Input image could not be decoded: {path}") from None
    return path


def _prepare_images(attachments: list[dict]) -> tuple[list[tuple[str, tuple[str, object, str]]], list[dict]]:
    files, records = [], []
    for attachment in attachments:
        path = _attachment_path(attachment["path"])
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        with Image.open(path) as image:
            mime = Image.MIME.get(image.format, "application/octet-stream")
        files.append(("image", (path.name, io.BytesIO(raw), mime)))
        records.append({"asset_id": attachment.get("asset_id", path.stem), "source": attachment.get("source"), "license": attachment.get("license"), "path": str(path.resolve()), "sha256": digest})
    return files, records


def generate_image(prompt: str, size: str = DEFAULT_SIZE, output_path: str | None = None, input_image_ids: list[str] | None = None, input_images: list[dict] | None = None, input_image_bindings: list[dict] | None = None) -> dict:
    """Check CPA's model list, send one generation request, validate and save one bitmap."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 20000:
        raise ToolError("prompt must be non-empty text no longer than 20,000 characters.")
    if size not in ALLOWED_SIZES:
        raise ToolError("size must be auto, 1024x1024, 1024x1536, or 1536x1024.")
    destination = _validate_output_path(output_path)
    input_image_ids = [] if input_image_ids is None else input_image_ids
    if not isinstance(input_image_ids, list) or any(not isinstance(x, str) or not x.strip() for x in input_image_ids):
        raise ToolError("input_image_ids must be a list of non-empty strings.")
    input_images = [] if input_images is None else input_images
    if not isinstance(input_images, list) or any(not isinstance(x, dict) or not isinstance(x.get("path"), str) for x in input_images):
        raise ToolError("input_images must be a list of objects with a local path.")
    if input_image_bindings is not None and (not isinstance(input_image_bindings, list) or any(not isinstance(x, dict) for x in input_image_bindings)):
        raise ToolError("input_image_bindings must be a list of objects.")
    if input_image_ids:
        raise ToolError("This CPA route does not provide persistent image IDs. Pass local files through input_images.")
    if input_image_bindings:
        raise ToolError("This CPA route does not provide image binding IDs. Pass local files through input_images.")

    base_url = _base_url()
    session = _session()
    _check_route(session, base_url)
    image_files, input_records = _prepare_images(input_images)
    request_payload = {"model": MODEL, "prompt": prompt, "n": 1, "size": size}
    request_url = base_url + ("/v1/images/edits" if image_files else "/v1/images/generations")
    response_request_id = None
    try:
        post_arguments = {"data": request_payload, "timeout": (5, 420), "allow_redirects": False}
        if image_files:
            post_arguments["files"] = image_files
        else:
            post_arguments["json"] = request_payload
            del post_arguments["data"]
        with session.post(request_url, **post_arguments) as response:
            headers = getattr(response, "headers", {})
            if hasattr(headers, "get"):
                response_request_id = headers.get("x-request-id") or headers.get("request-id") or headers.get("x-cpa-request-id")
            payload = _json_response(response, "CPA image request")
    except requests.Timeout:
        raise ToolError("Image request outcome is unknown after a timeout. Do not retry automatically.") from None
    except requests.RequestException:
        raise ToolError("Image request outcome is unknown after a transport error. Do not retry automatically.") from None

    raw, response_kind = _image_result(payload)
    try:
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
        "response_kind": response_kind, "mcp_version": SERVER_VERSION,
        "request_id": (payload.get("request_id") if isinstance(payload.get("request_id"), str) else payload.get("id") if isinstance(payload.get("id"), str) else (payload.get("request", {}).get("id") if isinstance(payload.get("request"), dict) and isinstance(payload.get("request", {}).get("id"), str) else response_request_id)),
        "attachment_capability": "multipart_image_edits" if image_files else "not_requested",
        "input_image_ids": [],
        "input_image_bindings": [],
        "input_image_records": input_records,
        "transmission": {"method": "POST", "endpoint": request_url, "content_type": "multipart/form-data", "image_field": "image", "image_count": len(image_files)} if image_files else {"method": "POST", "endpoint": request_url, "content_type": "application/json"},
        "request_payload": request_payload,
        "model_reported": payload.get("model") if isinstance(payload.get("model"), str) else None,
        "image_bytes": raw,
    }


TOOL = {
    "name": "generate_image",
    "description": (
        "Generate exactly one image through the local CPA route using gpt-image-2.6-flare. "
        "Reads the endpoint from CPA_BASE_URL and credentials from CPA_KEY, supplied through MCP server environment settings. "
        "Passes the supplied prompt to CPA unchanged, checks GET /v1/models first, sends one request, "
        "accepts b64_json, data URIs or a public HTTPS result URL, validates and saves the bitmap under CODEX_HOME/generated_images by default. "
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
            "input_image_ids": {"type": "array", "items": {"type": "string"}, "description": "Unsupported by this CPA route because it exposes no persistent image-ID API. Use input_images with local file paths."},
            "input_images": {"type": "array", "items": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}, "asset_id": {"type": "string"}, "source": {"type": "string"}, "license": {"type": "string"}}}, "description": "Local reference files included directly in one multipart POST to /v1/images/edits as repeated image fields. No standalone upload or image ID is used."},
            "input_image_bindings": {"type": "array", "items": {"type": "object"}, "description": "Unsupported by this CPA route because it does not issue persistent image IDs. Use input_images with local file paths."},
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
            "serverInfo": {"name": "image_gen_cpa", "version": SERVER_VERSION},
            "instructions": (
                "imagegen-cpa | generate_image(prompt, size?, output_path?, input_images?) "
                "is registered as tools.mcp__image_gen_cpa__generate_image in functions.exec. "
                "This deferred namespace is published from the MCP tools/list catalog."
            ),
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
            if any(key in args for key in ("input_image_ids", "input_images", "input_image_bindings")):
                result = generate_image(args.get("prompt"), args.get("size", DEFAULT_SIZE), args.get("output_path"), args.get("input_image_ids"), args.get("input_images"), args.get("input_image_bindings"))
            else:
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
            sys.stderr.write("image_gen_cpa: invalid MCP request\n")
            sys.stderr.flush()


if __name__ == "__main__":
    serve()
