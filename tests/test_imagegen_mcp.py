import base64
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import requests

import imagegen_mcp as target


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload = payload or {}
        self.status_code = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, models=None, generated=None, post_error=None):
        self.models = models if models is not None else [{"id": target.MODEL}]
        self.generated = generated
        self.post_error = post_error
        self.get_calls = []
        self.post_calls = []

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return FakeResponse({"data": self.models})

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        if self.post_error:
            raise self.post_error
        return FakeResponse(self.generated)


def png_b64():
    out = io.BytesIO()
    Image.new("RGB", (8, 6), (255, 20, 50)).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


class ImagegenMcpTests(unittest.TestCase):
    def setUp(self):
        self.config_env = patch.dict("os.environ", {target.BASE_URL_ENV: "http://cpa.test/"})
        self.config_env.start()
        self.addCleanup(self.config_env.stop)

    def test_base_url_comes_from_environment_and_is_normalized(self):
        with patch.dict("os.environ", {target.BASE_URL_ENV: "https://images.example.test/api/"}):
            self.assertEqual(target._base_url(), "https://images.example.test/api")

    def test_base_url_is_required_and_rejects_embedded_credentials(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(target.ToolError, "CPA_BASE_URL is missing"):
                target._base_url()
        with patch.dict("os.environ", {target.BASE_URL_ENV: "https://user:secret@example.test"}):
            with self.assertRaisesRegex(target.ToolError, "without embedded credentials"):
                target._base_url()

    def test_session_uses_process_environment_key(self):
        with patch.dict("os.environ", {"CPA_KEY": "  test-key  "}):
            session = target._session()
        self.assertEqual(session.headers["Authorization"], "Bearer test-key")

    def test_authentication_error_is_actionable(self):
        with self.assertRaisesRegex(target.ToolError, "authentication failed.*Check that CPA_KEY"):
            target._json_response(FakeResponse(status=401))

    def test_initialize_and_list_tool(self):
        initialized = target.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        self.assertEqual(initialized["result"]["protocolVersion"], "2025-03-26")
        listed = target.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual([x["name"] for x in listed["result"]["tools"]], ["generate_image"])

    def test_stdio_server_reads_and_writes_unicode_as_utf8(self):
        script = r'''import json, sys
import imagegen_mcp as target
def fake_generate(prompt, size, output_path):
    return {
        "prompt": prompt, "image_bytes": b"x", "format": "PNG", "path": "x.png",
        "dimensions": (1, 1), "bytes": 1, "sha256": "x",
        "model_requested": target.MODEL, "model_reported": target.MODEL,
    }
target.generate_image = fake_generate
target.serve()
'''
        prompt = "一只橘猫正在抓一只灰色小老鼠。"
        request = {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "generate_image", "arguments": {"prompt": prompt}},
        }
        raw_request = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
        completed = subprocess.run(
            [sys.executable, "-c", script], input=raw_request, capture_output=True,
            cwd=Path(target.__file__).resolve().parent, timeout=10,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", errors="replace"))
        response = json.loads(completed.stdout.decode("utf-8"))
        summary = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(summary["prompt"], prompt)

    def test_one_validated_image_saved_and_returned(self):
        session = FakeSession(generated={"model": target.MODEL, "data": [{"b64_json": png_b64()}]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_session", return_value=session):
            dest = Path(tmp) / "image.png"
            result = target.generate_image("A red circle", "1024x1024", str(dest))
            self.assertTrue(dest.is_file())
            self.assertEqual(result["dimensions"], (8, 6))
            self.assertEqual(result["format"], "PNG")
            self.assertEqual(len(session.get_calls), 1)
            self.assertEqual(len(session.post_calls), 1)
            self.assertEqual(session.get_calls[0][0], "http://cpa.test/v1/models")
            self.assertEqual(session.post_calls[0][0], "http://cpa.test/v1/images/generations")
            self.assertEqual(session.post_calls[0][1]["json"]["model"], target.MODEL)
            self.assertEqual(session.post_calls[0][1]["json"]["n"], 1)

    def test_prompt_is_sent_without_semantic_rewriting(self):
        session = FakeSession(generated={"model": target.MODEL, "data": [{"b64_json": png_b64()}]})
        prompt = "  保留前后空白和中文 prompt  直接发送  "
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_session", return_value=session):
            target.generate_image(prompt, output_path=str(Path(tmp) / "image.png"))
        self.assertEqual(session.post_calls[0][1]["json"]["prompt"], prompt)

    def test_unavailable_route_sends_no_generation(self):
        session = FakeSession(models=[{"id": "another-model"}])
        with patch.object(target, "_session", return_value=session):
            with self.assertRaisesRegex(target.ToolError, "No image request was sent"):
                target.generate_image("A red circle")
        self.assertEqual(session.post_calls, [])

    def test_timeout_is_unknown_and_not_retried(self):
        session = FakeSession(post_error=requests.Timeout())
        with patch.object(target, "_session", return_value=session):
            with self.assertRaisesRegex(target.ToolError, "outcome is unknown"):
                target.generate_image("A red circle")
        self.assertEqual(len(session.post_calls), 1)

    def test_existing_file_is_not_overwritten(self):
        session = FakeSession(generated={"data": [{"b64_json": png_b64()}]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_session", return_value=session):
            dest = Path(tmp) / "image.png"
            dest.write_bytes(b"keep")
            with self.assertRaisesRegex(target.ToolError, "not overwritten"):
                target.generate_image("A red circle", output_path=str(dest))
            self.assertEqual(session.get_calls, [])
            self.assertEqual(session.post_calls, [])
            self.assertEqual(dest.read_bytes(), b"keep")

    def test_invalid_output_path_is_rejected_before_route_or_request(self):
        session = FakeSession()
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_session", return_value=session):
            with self.assertRaisesRegex(target.ToolError, "must end in"):
                target.generate_image("A red circle", output_path=str(Path(tmp) / "image"))
        self.assertEqual(session.get_calls, [])
        self.assertEqual(session.post_calls, [])

    def test_http_error_reports_request_stage_and_service_detail(self):
        response = FakeResponse({"error": {"message": "prompt rejected"}}, status=400)
        with self.assertRaisesRegex(target.ToolError, "CPA image request failed with HTTP 400: prompt rejected"):
            target._json_response(response, "CPA image request")

    def test_invalid_size_is_rejected_before_route_or_request(self):
        session = FakeSession()
        with patch.object(target, "_session", return_value=session):
            with self.assertRaises(target.ToolError):
                target.generate_image("A red circle", "1x1")
        self.assertEqual(session.get_calls, [])
        self.assertEqual(session.post_calls, [])

    def test_mcp_tool_call_returns_error_without_retry(self):
        session = FakeSession(post_error=requests.ConnectionError())
        with patch.object(target, "_session", return_value=session):
            result = target.handle({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "generate_image", "arguments": {"prompt": "A red circle"}}})
        self.assertTrue(result["result"]["isError"])
        self.assertIn("Do not retry", result["result"]["content"][0]["text"])
        self.assertEqual(len(session.post_calls), 1)

    def test_mcp_success_converts_image_bytes_to_image_content(self):
        session = FakeSession(generated={"model": target.MODEL, "data": [{"b64_json": png_b64()}]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_session", return_value=session):
            result = target.handle({
                "jsonrpc": "2.0", "id": 9, "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {"prompt": "A red circle", "output_path": str(Path(tmp) / "image.png")}},
            })
        content = result["result"]["content"]
        self.assertEqual(content[1]["type"], "image")
        self.assertEqual(content[1]["mimeType"], "image/png")
        summary = json.loads(content[0]["text"])
        self.assertIn("chat_embed", summary)
        self.assertTrue(summary["chat_embed"].startswith("![Generated image]("))
        self.assertIn("image.png)", summary["chat_embed"])
        raw = base64.b64decode(content[1]["data"], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()


if __name__ == "__main__":
    unittest.main()
