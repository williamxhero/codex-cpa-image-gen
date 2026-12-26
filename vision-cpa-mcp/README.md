# vision-cpa

Independent MCP server for local image measurements, Windows Chinese OCR, and optional CPA visual-content analysis.

## Requirements

- Python 3.10 or newer on Windows
- Install the packages in `requirements.txt`
- Windows Simplified Chinese OCR language capability for local OCR
- `CPA_KEY` only for `mode: "full"`

Install dependencies with:

```powershell
py -3.13 -m pip install -r D:\WILL\AGENT\MCPs\vision-cpa\requirements.txt
```

## MCP server

Register this command in the MCP client:

```json
{
  "mcpServers": {
    "vision_cpa": {
      "command": "py",
      "args": [
        "-3.13",
        "-B",
        "D:\\WILL\\AGENT\\MCPs\\vision-cpa\\vision_cpa.py"
      ]
    }
  }
}
```

For full visual analysis, configure `CPA_KEY` in the MCP process environment. The default CPA URL is `http://127.0.0.1:8317`. Override it with `CPA_BASE_URL` when needed. Local mode does not read the CPA key or call CPA.

## Modes

Local measurements and OCR run with no CPA network request:

```json
{
  "mode": "local",
  "ocr": "required",
  "input_images": ["D:/images/frame.png"],
  "expected_text": "每天阅读15分钟"
}
```

Full mode sends the images and a content-analysis prompt to CPA. Local measurements and OCR candidates are attached as facts:

```json
{
  "mode": "full",
  "ocr": "auto",
  "prompt": "Describe the visible subject, composition, and readability. Return content judgments only.",
  "input_images": ["D:/images/frame.png"]
}
```

`ocr` accepts `auto`, `required`, or `off`. OCR text is a fallible candidate. The receipt preserves raw and normalized text, line boxes, image metadata, image statistics, and CPA evidence separately. Read deterministic dimensions and file facts from `input_images`, not from the model result.

## Run tests

```powershell
py -3.13 -m unittest discover -s tests -v
$env:VISION_TEST_WINDOWS_OCR = "1"
py -3.13 -m unittest discover -s tests -p "test_vision_cpa.py" -v
```

The optional Windows OCR test generates synthetic images locally and makes no CPA request.
