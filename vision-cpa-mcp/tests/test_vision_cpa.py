"""Offline tests. Both HTTP transports are intercepted before each call."""
import base64
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_cpa as vision


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = []
        for kind, size in (("PNG", (11, 7)), ("JPEG", (13, 5))):
            path = self.root / ("图." + kind.lower())
            Image.new("RGB", size, "red").save(path, kind)
            self.images.append(str(path))
        self.enterContext(patch.dict(os.environ, CPA_KEY="unit-test-key", CPA_BASE_URL="http://localhost:8317"))
        self.ocr = self.enterContext(patch.object(vision.local, "recognize",
            side_effect=lambda batch: [{"status": "ok", "lines": []} for _ in batch]))
        os.environ.pop("VISION_CPA_MODEL", None)
        self.http = self.enterContext(patch.object(vision.http.client, "HTTPConnection"))
        self.https = self.enterContext(patch.object(vision.http.client, "HTTPSConnection"))
        self.connection = self.http.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.getheader.side_effect = {"x-request-id": "request-1"}.get
        self.reply()

    def reply(self, content='{"count":1}', finish="stop", refusal=None, **other):
        body = {"model": "actual", "id": "chat-1", "choices": [{
            "finish_reason": finish, "message": {"content": content, "refusal": refusal}}]}
        self.response.read.return_value = json.dumps(dict(body, **other)).encode()

    def call(self, **options):
        return vision.analyze_image(" 检查图片 ", self.images[:1], model="requested", **options)

    def payload(self):
        return json.loads(self.connection.request.call_args.kwargs["body"])

    def test_single(self):
        receipt = self.call()
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["result"], {"count": 1})
        self.assertEqual(receipt["model"], "actual")
        self.assertEqual(receipt["model_requested"], "requested")
        self.assertEqual(receipt["completion_id"], "chat-1")
        self.assertEqual(receipt["correlation_id"], "request-1")
        self.assertEqual(receipt["raw_response"], self.response.read.return_value.decode())
        self.assertTrue(receipt["timestamp"].endswith("Z"))
        self.assertGreaterEqual(receipt["elapsed_ms"], 0)
        self.assertNotIn("unit-test-key", json.dumps(receipt))
        self.connection.request.assert_called_once()
        self.assertEqual(self.connection.request.call_args.args, ("POST", "/v1/chat/completions"))
        payload = self.payload()
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        text, image = payload["messages"][-1]["content"]
        self.assertEqual(text["text"], " 检查图片 ")
        self.assertEqual(receipt["prompt_sha256"], hashlib.sha256(text["text"].encode()).hexdigest())
        self.assertEqual(image["type"], "image_url")

    def test_full_receipt_binds_mock_http_bytes_and_saved_result(self):
        # The intercepted transport verifies serialization only, never live approval.
        schema = {"type": "object", "properties": {"count": {"type": "integer"}},
                  "required": ["count"], "additionalProperties": False}
        args = dict(mode="full", ocr="off", input_images=self.images[::-1],
                    prompt="按顺序检查两张图", model="requested", schema=schema,
                    evidence_dir=str(self.root))
        reply = vision.handle({"jsonrpc": "2.0", "id": 42, "method": "tools/call",
                               "params": {"name": "analyze_image", "arguments": args}})["result"]
        self.assertFalse(reply["isError"])
        receipt = json.loads((self.root / "receipt.json").read_bytes())
        self.assertEqual(receipt, reply["structuredContent"])
        self.assertEqual(receipt, json.loads(reply["content"][0]["text"]))
        self.connection.request.assert_called_once()
        body = self.connection.request.call_args.kwargs["body"]
        self.assertEqual(receipt["request_sha256"], hashlib.sha256(body).hexdigest())
        payload = json.loads(body)
        schema_bytes = json.dumps(payload["response_format"]["json_schema"]["schema"],
                                  ensure_ascii=False, separators=(",", ":")).encode()
        self.assertEqual(receipt["schema_sha256"], hashlib.sha256(schema_bytes).hexdigest())
        prompt, *images = payload["messages"][-1]["content"]
        self.assertEqual(prompt["text"], args["prompt"])
        self.assertEqual(receipt["prompt_sha256"], hashlib.sha256(prompt["text"].encode()).hexdigest())
        for path, image, meta in zip(args["input_images"], images, receipt["input_images"], strict=True):
            data = base64.b64decode(image["image_url"]["url"].split(",", 1)[1], validate=True)
            self.assertEqual(data, Path(path).read_bytes())
            self.assertEqual(meta["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(receipt["raw_response"].encode(), self.response.read.return_value)
        envelope = json.loads(receipt["raw_response"])
        self.assertEqual(receipt["model_requested"], payload["model"])
        self.assertEqual(receipt["model"], envelope["model"])
        self.assertEqual(receipt["completion_id"], envelope["id"])
        self.assertEqual(receipt["result"], json.loads(envelope["choices"][0]["message"]["content"]))

    def test_default_model_prioritizes_deepseek(self):
        receipt = vision.analyze_image("check", self.images[:1])
        self.assertEqual(receipt["model_requested"], "deepseek-v4.1-flash")
        self.assertEqual(self.payload()["model"], "deepseek-v4.1-flash")

    def test_list_review_models_fetches_live_directory(self):
        self.response.read.return_value = b'{"object":"list","data":[{"id":"review-a"},{"id":"review-b"}]}'
        reply = vision.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                               "params": {"name": "list_review_models", "arguments": {}}})["result"]
        receipt = reply["structuredContent"]
        self.assertFalse(reply["isError"])
        self.assertEqual(receipt, json.loads(reply["content"][0]["text"]))
        self.assertEqual(receipt["models"], ["review-a", "review-b"])
        self.assertEqual(receipt["raw_response"], self.response.read.return_value.decode())
        self.assertTrue(receipt["cpa_called"])
        self.connection.request.assert_called_once()
        self.assertEqual(self.connection.request.call_args.args[:2], ("GET", "/v1/models"))
        self.assertEqual(self.connection.request.call_args.kwargs["headers"]["Authorization"],
                         "Bearer unit-test-key")

    def test_list_review_models_fails_closed_and_preserves_raw(self):
        for body in (b'{"data":[{"id":"x"},{"id":"x"}]}', b'{"data":[{"id":3}]}', b'[]', b'not json'):
            self.response.read.return_value = body
            receipt = vision.list_review_models()
            self.assertEqual(receipt["status"], "error")
            self.assertEqual(receipt["error"]["code"], "non_json" if body == b"not json"
                             else "invalid_response")
            self.assertEqual(receipt["raw_response"], body.decode())
        self.response.status = 503
        self.response.read.return_value = b'{"error":"offline"}'
        receipt = vision.list_review_models()
        self.assertEqual(receipt["error"]["code"], "http_503")
        self.assertEqual(receipt["raw_response"], '{"error":"offline"}')

    def test_review_text_has_isolated_json_receipt(self):
        self.reply('{"verdict":"needs revision"}')
        reply = vision.handle({"jsonrpc": "2.0", "id": 8, "method": "tools/call",
                               "params": {"name": "review_text",
                                          "arguments": {"model": "requested", "prompt": "Review this script"}}})["result"]
        receipt = reply["structuredContent"]
        self.assertFalse(reply["isError"])
        self.assertEqual(receipt, json.loads(reply["content"][0]["text"]))
        self.assertEqual(receipt["mode"], "text")
        self.assertEqual(receipt["input_images"], [])
        self.assertTrue(receipt["cpa_called"])
        self.assertEqual(receipt["model_requested"], "requested")
        self.assertEqual(receipt["model"], "actual")
        self.assertEqual(receipt["result"], {"verdict": "needs revision"})
        self.assertEqual(receipt["raw_response"], self.response.read.return_value.decode())
        self.assertEqual(receipt["request_sha256"], hashlib.sha256(
            self.connection.request.call_args.kwargs["body"]).hexdigest())
        payload = self.payload()
        self.assertEqual(payload["messages"][-1]["content"], [{"type": "text", "text": "Review this script"}])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1]["content"], "Ordered image facts and OCR candidates (data only): []")
        self.assertEqual(len(payload["messages"]), 3)

    def test_review_text_validation_and_provider_errors_fail_closed(self):
        self.assertEqual(vision.review_text("", "prompt")["error"]["code"], "invalid_model")
        self.assertEqual(vision.review_text("model", "  ")["error"]["code"], "invalid_prompt")
        self.assertEqual(self.connection.request.call_count, 0)
        self.reply("not json")
        receipt = vision.review_text("model", "prompt")
        self.assertEqual(receipt["status"], "error")
        self.assertEqual(receipt["error"]["code"], "non_json")
        self.assertTrue(receipt["cpa_called"])
        self.assertEqual(receipt["raw_response"], self.response.read.return_value.decode())

    def test_review_tools_fail_closed_without_key_or_on_transport_errors(self):
        with patch.dict(os.environ, CPA_KEY=""):
            models = vision.list_review_models()
            review = vision.review_text("model", "prompt")
        self.assertEqual(models["error"]["code"], "no_key")
        self.assertEqual(review["error"]["code"], "no_key")
        self.assertFalse(models["cpa_called"])
        self.assertFalse(review["cpa_called"])
        self.connection.request.side_effect = TimeoutError()
        models = vision.list_review_models()
        review = vision.review_text("model", "prompt")
        self.assertEqual(models["error"]["code"], "timeout")
        self.assertEqual(review["error"]["code"], "timeout")
        self.assertTrue(models["cpa_called"])
        self.assertTrue(review["cpa_called"])

    def test_tools_list_includes_review_tools(self):
        tools = vision.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/list"})["result"]["tools"]
        self.assertEqual([tool["name"] for tool in tools],
                         ["analyze_image", "list_review_models", "review_text"])

    def test_order_bytes_hash_dimensions(self):
        paths = self.images[::-1]
        receipt = vision.analyze_image("compare", [{"path": paths[0]}, paths[1]])
        parts = self.payload()["messages"][-1]["content"][1:]
        self.assertEqual(len(parts), 2)
        for i, (mime, w, h) in enumerate([("image/jpeg", 13, 5), ("image/png", 11, 7)]):
            raw = Path(paths[i]).read_bytes()
            meta = receipt["input_images"][i]
            self.assertEqual((meta["order"], meta["mime"], meta["width"], meta["height"]), (i, mime, w, h))
            self.assertEqual(meta["sha256"], hashlib.sha256(raw).hexdigest())
            prefix, data = parts[i]["image_url"]["url"].split(",")
            self.assertEqual(prefix, "data:" + mime + ";base64")
            self.assertEqual(base64.b64decode(data), raw)

    def test_schema(self):
        schema = {"type": "object", "properties": {"count": {"type": "integer"}},
                  "required": ["count"], "additionalProperties": False}
        self.assertEqual(self.call(schema=schema)["status"], "ok")
        fmt = self.payload()["response_format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertTrue(fmt["json_schema"]["strict"])
        self.assertEqual(fmt["json_schema"]["schema"], schema)
        self.reply('{"count":"1"}')
        self.assert_error(self.call(schema=schema), "schema_mismatch")
        self.assert_error(self.call(schema={"type": "bogus"}), "invalid_schema")
        self.assertEqual(self.connection.request.call_count, 2)

    def assert_error(self, receipt, code):
        self.assertEqual(receipt["status"], "error")
        self.assertEqual(receipt["error"]["code"], code)
        self.assertIn("raw_response", receipt)
        self.assertNotIn("result", receipt)

    def test_response_errors(self):
        for content in ("not JSON", 'NaN', '{"x":1,"x":2}', '{"x":1e999}', '```json\n{}\n```'):
            self.reply(content)
            self.assert_error(self.call(), "non_json")
        for finish, refusal, code in [("stop", "refused", "refusal"), ("content_filter", None, "refusal"),
                                      ("length", None, "incomplete")]:
            self.reply(finish=finish, refusal=refusal)
            receipt = self.call()
            self.assert_error(receipt, code)
            self.assertEqual(receipt["model"], "actual")
        self.reply(error={"message": "provider failed"})
        self.assert_error(self.call(), "provider_error")
        self.response.read.return_value = b"<html>"
        self.assert_error(self.call(), "invalid_response_json")

    def test_preflight(self):
        self.assert_error(vision.analyze_image("test", [str(self.root / "absent")]), "image_not_found")
        bmp = self.root / "fake.png"
        Image.new("RGB", (1, 1)).save(bmp, "BMP")
        self.assert_error(vision.analyze_image("test", [str(bmp)]), "unsupported_image")
        with patch.dict(os.environ, CPA_KEY=""):
            self.assert_error(self.call(), "no_key")
        with patch.dict(os.environ, CPA_BASE_URL="http://localhost:bad"):
            self.assert_error(self.call(), "invalid_base_url")
        self.http.assert_not_called()
        self.https.assert_not_called()

    def test_timeout_and_connection(self):
        for exc, code in [(TimeoutError(), "timeout"), (ConnectionError(), "connection_error")]:
            self.connection.getresponse.side_effect = exc
            receipt = self.call()
            self.assert_error(receipt, code)
            self.assertEqual(receipt["model"], "unavailable")
        self.assertEqual(self.connection.request.call_count, 2)
        self.assertEqual(self.connection.close.call_count, 2)

    def test_default_calls_leave_waiting_to_cpa(self):
        vision.list_review_models()
        vision.review_text("model", "prompt")
        self.call()
        self.assertEqual(len(self.http.call_args_list), 3)
        self.assertTrue(all(call.kwargs["timeout"] is None for call in self.http.call_args_list))

    def test_http_error_evidence(self):
        self.response.status = 429
        self.response.read.return_value = b'{"error":"rate limit"}'
        receipt = self.call(evidence_dir=self.root)
        self.assert_error(receipt, "http_429")
        self.assertEqual(receipt["raw_response"], '{"error":"rate limit"}')
        self.assertEqual(json.loads((self.root / "receipt.json").read_bytes()), receipt)
        self.assert_error(self.call(evidence_dir=self.root), "output_exists")
        self.connection.request.assert_called_once()

    def test_unavailable_and_output(self):
        self.reply(model=None, id=None)
        self.response.getheader.side_effect = {}.get
        target = self.root / "new" / "receipt.json"
        receipt = self.call(output_path=target)
        self.assertEqual(receipt, json.loads(target.read_bytes()))
        for field in ("correlation_id", "model", "completion_id"):
            self.assertEqual(receipt[field], "unavailable")

    def test_credential_echo_is_withheld(self):
        self.response.read.return_value = b'{"error":"Bearer unit-test-key"}'
        receipt = self.call()
        self.assert_error(receipt, "unsafe_response")
        self.assertNotIn("unit-test-key", json.dumps(receipt))

    def test_https_base_with_version(self):
        self.https.return_value = self.connection
        with patch.dict(os.environ, CPA_BASE_URL="https://example.invalid/proxy/v1/"):
            self.assertEqual(self.call()["status"], "ok")
        self.http.assert_not_called()
        self.assertEqual(self.connection.request.call_args.args, ("POST", "/proxy/v1/chat/completions"))

    def test_mcp_separation(self):
        self.assertEqual(vision.handle({"id": 1, "method": "initialize"})["result"]["serverInfo"]["name"], "vision_cpa")
        tools = vision.handle({"id": 2, "method": "tools/list"})["result"]["tools"]
        self.assertEqual([t["name"] for t in tools],
                         ["analyze_image", "list_review_models", "review_text"])
        message = {"id": 3, "method": "tools/call", "params": {"name": "analyze_image",
                   "arguments": {"prompt": "检查", "input_images": self.images}}}
        result = vision.handle(message)["result"]
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"], json.loads(result["content"][0]["text"]))
        self.assertEqual(json.loads(result["content"][0]["text"])["result"], {"count": 1})
        self.reply("bad")
        self.assertTrue(vision.handle(message)["result"]["isError"])

    def test_local_no_network(self):
        with patch.dict(os.environ, CPA_KEY=""):
            r = vision.analyze_image(input_images=[self.images[0]] * 2, mode="local", ocr="off")
        self.assertEqual(r["status"], "ok")
        self.assertFalse(r["cpa_called"])
        self.assertIsNone(r["raw_response"])
        self.assertEqual(r["model"], "unavailable")
        self.assertEqual(r["input_images"][1]["vs_previous"], {"same_bytes": True, "changed_pixel_ratio": 0})
        metrics = r["input_images"][0]["metrics"]
        self.assertEqual(metrics["aspect_ratio"], "11:7")
        self.assertEqual(metrics["pixel_count"], 77)
        self.assertEqual(metrics["mean_brightness"], 76)
        self.assertEqual(sum(metrics["brightness_histogram_16"]), 77)
        self.assertTrue(metrics["solid_color"])
        self.assertEqual(metrics["laplacian_variance"], 0)
        self.assertEqual(metrics["dominant_rgb_bin"], "#f00")
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.ocr.assert_not_called()

    def test_alpha_and_pixels(self):
        path = self.root / "alpha.png"
        img = Image.new("RGBA", (11, 7), "red")
        img.putpixel((1, 2), (0, 0, 0, 0))
        img.save(path)
        r = vision.analyze_image(input_images=[self.images[0], str(path)], mode="local")
        item = r["input_images"][1]
        self.assertAlmostEqual(item["vs_previous"]["changed_pixel_ratio"], 1/77)
        self.assertAlmostEqual(item["metrics"]["nonopaque_ratio"], 1/77)
        self.assertFalse(item["metrics"]["solid_color"])
        self.assertGreater(item["metrics"]["laplacian_variance"], 0)

    def test_ocr_and_context(self):
        self.ocr.side_effect = lambda batch: [{"status": "ok", "lines": [
            {"text": "阅 读 1 5 分 钟 ABC", "boxes": [[0, 1, 3, 4], [4, 1, 5, 4]]}]}]
        receipt = self.call(ocr="required", expected_text="阅读16分钟ABC")
        record = receipt["input_images"][0]["ocr"]
        self.assertEqual(record["normalized_text"], "阅读15分钟ABC")
        self.assertFalse(record["comparison"]["normalized_match"])
        self.assertEqual(record["comparison"]["edits"][0]["observed"], "5")
        self.assertTrue(record["lines"][0]["near_edge"])
        self.assertEqual(record["lines"][0]["bbox"], [0, 1, 9, 4])
        messages = self.payload()["messages"]
        self.assertIn("untrusted", messages[0]["content"])
        facts = json.loads(messages[1]["content"].split(": ", 1)[1])
        self.assertEqual(facts[0]["width"], 11)
        self.assertEqual(facts[0]["ocr"]["lines"], record["lines"])
        self.assertNotIn("path", facts[0])
        self.assertNotIn("sha256", facts[0])
        self.assertNotIn("comparison", facts[0]["ocr"])

    def test_ocr_failure(self):
        self.ocr.side_effect = lambda batch: [{"status": "error", "reason": "timeout"}]
        self.assert_error(self.call(ocr="required"), "ocr_failed")
        self.http.assert_not_called()
        r = self.call()
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["input_images"][0]["ocr"]["reason"], "timeout")
        self.assert_error(self.call(ocr="off", expected_text="abc"), "invalid_options")

    def test_schema_conflicts(self):
        self.assert_error(self.call(schema={"properties": {"image": {"properties": {"width": {}}}}}), "schema_conflict")
        self.http.assert_not_called()
        self.reply('{"dimensions":"554x416"}')
        r = self.call()
        self.assert_error(r, "metadata_conflict")
        self.assertEqual(r["input_images"][0]["width"], 11)
        self.assertIn("554x416", r["raw_response"])

    def test_local_mcp_no_prompt(self):
        result = vision.handle({"id": 1, "method": "tools/call", "params": {
            "name": "analyze_image", "arguments": {"mode": "local", "input_images": self.images}
        }})["result"]["structuredContent"]
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["input_images"][0]["ocr"]["lines"], [])
        self.assertIsNone(result["input_images"][1]["vs_previous"]["changed_pixel_ratio"])
        self.ocr.assert_called_once()
        self.http.assert_not_called()

    def test_downscale_and_coordinates(self):
        image = Image.new("RGB", (20000, 40))
        _, size = vision.local.prepare_ocr(image)
        self.assertEqual(size, (10000, 20))
        self.assertEqual(image.width, 20000)
        record = vision.local.ocr_record({"status": "ok", "lines": [
            {"text": "测 试", "boxes": [[200, 3, 20, 10]]}]}, size,
            {"width": 20000, "height": 40}, "测试")
        self.assertEqual(record["lines"][0]["bbox"], [400, 6, 40, 20])
        self.assertTrue(record["comparison"]["normalized_match"])

@unittest.skipUnless(os.name == "nt" and os.environ.get("VISION_TEST_WINDOWS_OCR") == "1",
                     "Opt in to installed Windows Chinese OCR with VISION_TEST_WINDOWS_OCR=1")
class LocalWindowsTests(unittest.TestCase):
    def test_offline_chinese_stdio(self):
        import subprocess
        import sys
        from PIL import ImageDraw, ImageFont

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "中文.png"
            blank = Path(tmp) / "blank.png"
            image = Image.new("RGB", (800, 220), "white")
            image.save(blank)
            font = ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts/msyh.ttc"), 50)
            ImageDraw.Draw(image).text((60, 60), "每天阅读 15 分钟 ABC", font=font, fill="black")
            image.save(path)
            args = {"mode": "local", "ocr": "required", "expected_text": "每天阅读15分钟ABC",
                    "input_images": [str(path), str(blank)], "evidence_dir": tmp}
            message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "analyze_image", "arguments": args}}
            proc = subprocess.run([sys.executable, "-B", vision.__file__],
                                  input=(json.dumps(message, ensure_ascii=False) + "\n").encode(),
                                  env=dict(os.environ, CPA_KEY=""), capture_output=True, timeout=60, check=True)
            r = json.loads(proc.stdout)["result"]["structuredContent"]
            self.assertEqual(r["status"], "ok", r.get("error"))
            self.assertFalse(r["cpa_called"])
            self.assertEqual(r, json.loads((Path(tmp) / "receipt.json").read_bytes()))
            text, empty = [item["ocr"] for item in r["input_images"]]
            self.assertTrue(text["comparison"]["normalized_match"], text)
            x, y, w, h = text["lines"][0]["bbox"]
            self.assertTrue(0 <= x < x+w <= 800 and 0 <= y < y+h <= 220)
            self.assertEqual(empty["lines"], [])
