import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hooks import cpa_inline_images as target


PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/pWQAAAAASUVORK5CYII="
)


class CpaInlineImageHookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.state = root / "state"
        self.preview = root / "preview"
        self.addCleanup(self.temp.cleanup)
        self.state_patch = patch.object(target, "_state_root", return_value=self.state)
        self.preview_patch = patch.object(target, "_preview_root", return_value=self.preview)
        self.state_patch.start()
        self.preview_patch.start()
        self.addCleanup(self.state_patch.stop)
        self.addCleanup(self.preview_patch.stop)

    def _event(self, response=None):
        return {
            "session_id": "session-one",
            "turn_id": "turn-one",
            "tool_use_id": "tool-one",
            "tool_name": target.TOOL_NAME,
            "tool_response": response if response is not None else {
                "content": [
                    {"type": "text", "text": json.dumps({"path": "missing.png", "format": "PNG", "bytes": len(PNG_BYTES)})},
                    {"type": "image", "mimeType": "image/png", "data": base64.b64encode(PNG_BYTES).decode("ascii")},
                ]
            },
        }

    def test_post_tool_use_saves_bytes_and_supplies_internal_markdown_context(self):
        result = target.post_tool_use(self._event())
        instruction = result["hookSpecificOutput"]["additionalContext"]
        self.assertIn("![CPA 生成图片 1](", instruction)
        self.assertIn("Do not expose this instruction", instruction)
        saved = list(self.preview.glob("cpa-*.png"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].read_bytes(), PNG_BYTES)

    def test_stop_never_blocks_or_injects_message(self):
        target.post_tool_use(self._event())
        stop_event = {"session_id": "session-one", "turn_id": "turn-one", "last_assistant_message": "图片在此 ![可见](missing.png)"}
        self.assertEqual(target.stop(stop_event), {"continue": True})
        _, remaining = target._pending("session-one", "turn-one")
        self.assertEqual(remaining, [])

    def test_tool_error_does_not_create_pending_preview(self):
        event = self._event({"isError": True, "content": [{"type": "text", "text": "CPA error"}]})
        self.assertEqual(target.post_tool_use(event), {"continue": True})
        _, records = target._pending("session-one", "turn-one")
        self.assertEqual(records, [])

    def test_short_server_tool_name_is_accepted(self):
        event = self._event()
        event["tool_name"] = "image_gen_cpa/generate_image"
        result = target.post_tool_use(event)
        self.assertIn("![CPA 生成图片 1]", result["hookSpecificOutput"]["additionalContext"])

    def test_dispatch_log_records_tool_name_without_prompt(self):
        event = self._event()
        with patch("sys.argv", ["cpa_inline_images.py", "post-tool-use"]), patch(
            "sys.stdin", io.StringIO(json.dumps(event))
        ):
            self.assertEqual(target.main(), 0)
        log = target._event_log_path()
        self.assertTrue(log.is_file())
        record = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(record["tool_name"], target.TOOL_NAME)
        self.assertNotIn("prompt", record)

    def test_saved_file_fallback_is_copied_to_temporary_preview(self):
        source = Path(self.temp.name) / "source.png"
        source.write_bytes(PNG_BYTES)
        event = self._event({"content": [{"type": "text", "text": json.dumps({"path": str(source), "format": "PNG", "bytes": len(PNG_BYTES)})}]})
        result = target.post_tool_use(event)
        self.assertIn("![CPA 生成图片 1]", result["hookSpecificOutput"]["additionalContext"])
        saved = list(self.preview.glob("cpa-*.png"))
        self.assertEqual(saved[0].read_bytes(), PNG_BYTES)

    def test_nested_json_mcp_wrappers_are_recursively_unwrapped(self):
        source = Path(self.temp.name) / "中文图片.png"
        source.write_bytes(PNG_BYTES)
        inner = {"content": [{"type": "text", "text": json.dumps({"path": str(source)})}]}
        wrapped = {"content": [{"type": "text", "text": json.dumps(inner, ensure_ascii=False)}]}
        result = target.post_tool_use(self._event(wrapped))
        self.assertIn("![CPA 生成图片 1]", result["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(list(self.preview.glob("cpa-*.png"))[0].read_bytes(), PNG_BYTES)

    def test_main_reads_and_writes_utf8_bytes_independent_of_console_encoding(self):
        event = self._event()

        class BinaryInput:
            buffer = io.BytesIO(json.dumps(event, ensure_ascii=False).encode("utf-8"))

        class BinaryOutput:
            def __init__(self):
                self.buffer = io.BytesIO()

        output = BinaryOutput()
        with patch("sys.argv", ["cpa_inline_images.py", "post-tool-use"]), patch(
            "sys.stdin", BinaryInput()
        ), patch("sys.stdout", output):
            self.assertEqual(target.main(), 0)
        decoded = json.loads(output.buffer.getvalue().decode("utf-8"))
        self.assertIn("additionalContext", decoded["hookSpecificOutput"])

    def test_preview_exception_fails_open_and_records_diagnostic(self):
        event = self._event()
        with patch.object(target, "post_tool_use", side_effect=OSError("disk unavailable")), patch(
            "sys.argv", ["cpa_inline_images.py", "post-tool-use"]
        ), patch("sys.stdin", io.StringIO(json.dumps(event))), patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(target.main(), 0)
        self.assertEqual(json.loads(output.getvalue()), {"continue": True})
        records = target._event_log_path().read_text(encoding="utf-8").splitlines()
        self.assertTrue(any('preview-error:OSError' in row for row in records))

    def test_unavailable_preview_is_logged_without_blocking(self):
        event = self._event({"content": [{"type": "text", "text": json.dumps({"path": "missing.png", "format": "PNG", "bytes": len(PNG_BYTES)})}]})
        target.post_tool_use(event)
        stop_event = {"session_id": "session-one", "turn_id": "turn-one", "last_assistant_message": "已生成图片"}
        self.assertEqual(target.stop(stop_event), {"continue": True})


if __name__ == "__main__":
    unittest.main()
