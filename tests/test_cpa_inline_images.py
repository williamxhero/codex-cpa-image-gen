import base64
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

    def test_post_tool_use_saves_bytes_and_returns_markdown_instruction(self):
        result = target.post_tool_use(self._event())
        instruction = result["hookSpecificOutput"]["additionalContext"]
        self.assertIn("![CPA 生成图片 1](", instruction)
        saved = list(self.preview.glob("cpa-*.png"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].read_bytes(), PNG_BYTES)

    def test_stop_blocks_until_final_message_embeds_image(self):
        target.post_tool_use(self._event())
        stop_event = {"session_id": "session-one", "turn_id": "turn-one", "last_assistant_message": "图片在此 ![可见](missing.png)"}
        blocked = target.stop(stop_event)
        self.assertEqual(blocked["decision"], "block")
        required = blocked["reason"].splitlines()[-1]
        ordinary_link = required.replace("![", "[", 1)
        self.assertEqual(target.stop({**stop_event, "last_assistant_message": ordinary_link})["decision"], "block")
        allowed = target.stop({**stop_event, "last_assistant_message": f"图片如下\n\n{required}"})
        self.assertEqual(allowed, {"continue": True})
        _, remaining = target._pending("session-one", "turn-one")
        self.assertEqual(remaining, [])

    def test_tool_error_does_not_create_pending_preview(self):
        event = self._event({"isError": True, "content": [{"type": "text", "text": "CPA error"}]})
        self.assertEqual(target.post_tool_use(event), {})
        _, records = target._pending("session-one", "turn-one")
        self.assertEqual(records, [])

    def test_short_server_tool_name_is_accepted(self):
        event = self._event()
        event["tool_name"] = "cpa_image_gen/generate_image"
        result = target.post_tool_use(event)
        self.assertIn("![CPA 生成图片 1]", result["hookSpecificOutput"]["additionalContext"])

    def test_dispatch_log_records_tool_name_without_prompt(self):
        event = self._event()
        with patch("sys.argv", ["cpa_inline_images.py", "post-tool-use"]), patch(
            "sys.stdin"
        ) as stdin:
            stdin.read.return_value = json.dumps(event)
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

    def test_unavailable_preview_requires_truthful_final_disclosure(self):
        event = self._event({"content": [{"type": "text", "text": json.dumps({"path": "missing.png", "format": "PNG", "bytes": len(PNG_BYTES)})}]})
        target.post_tool_use(event)
        stop_event = {"session_id": "session-one", "turn_id": "turn-one", "last_assistant_message": "已生成图片"}
        blocked = target.stop(stop_event)
        self.assertEqual(blocked["decision"], "block")
        notice = "CPA 图片已生成，但自动预览失败，未能在对话中嵌入。"
        self.assertEqual(target.stop({**stop_event, "last_assistant_message": notice}), {"continue": True})


if __name__ == "__main__":
    unittest.main()
