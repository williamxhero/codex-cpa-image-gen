# vision-cpa-mcp

Independent MCP server for local image measurements, Windows Chinese OCR, and optional CPA visual-content analysis.

## Requirements

- Python 3.10 or newer on Windows
- Install the packages in `requirements.txt`
- Windows Simplified Chinese OCR language capability for local OCR
- `CPA_KEY` only for `mode: "full"`

Install dependencies with:

```powershell
py -3.13 -m pip install -r D:\WILL\AGENT\MCPs\vision-cpa-mcp\requirements.txt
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
        "D:\\WILL\\AGENT\\MCPs\\vision-cpa-mcp\\vision_cpa.py"
      ]
    }
  }
}
```

For full visual analysis, configure `CPA_KEY` in the MCP process environment. The default CPA URL is `http://127.0.0.1:8317`. Override it with `CPA_BASE_URL` when needed. Local mode does not read the CPA key or call CPA.

Full-mode calls have no local HTTP or bridge wait deadline. The bridge waits for the MCP response and the MCP waits for CPA, leaving retry and completion timing to CPA. A user cancellation or a real transport failure can still end a call. If CPA never completes or disconnects, the caller can remain waiting indefinitely.

The `list_review_models` tool performs an authenticated live `GET /v1/models` request and returns the ordered model IDs plus the raw response. It does not substitute a configured or cached model list. The `review_text` tool accepts `model` and `prompt`, sends one isolated text-only JSON review without images or conversation history, and returns a receipt aligned with full image analysis, including prompt and request hashes and the raw provider response. Both tools require `CPA_KEY` and fail closed on transport, provider, or response errors.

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

## Technical checks in analyze_image

Use `mode: "local"` with `ocr: "off"` for deterministic measurements. No model or network call is made. The optional `checks` array is rejected in full mode before contacting CPA. The example measures a foreground change within a grayscale mask and compares the two backgrounds.

```json
{
  "mode": "local",
  "ocr": "off",
  "input_images": ["D:/frames/on.png", "D:/frames/off.png", "D:/frames/mask.png"],
  "checks": [
    {"op":"diff","image":0,"compare":1,"threshold":30,"channels":"RGB","roi":[0,0,360,640],"mask":2},
    {"op":"colors","image":0,"before":1,"palette":["red","cyan"],"min_hue_pixels":24,"threshold":30},
    {"op":"ahash","images":[0,1]}
  ]
}
```

Indices refer to `input_images` in supplied order, starting at zero. Each input records its SHA-256, decoded source mode, channel names, format, aHash and, after the first, Hamming distance to the preceding image. Geometry uses the stored pixel grid before EXIF rotation. All rectangles use [x,y,width,height] in original pixels with a top-left origin. A null bounding box means no selected change or visible support. Local checks consume decoded 8-bit RGBA. Raw RGB differences include RGB data under transparency. Legacy adjacent comparisons use a white matte.

Successful calls return ordered `result.checks` entries with the check index, request and measurements. If an operation is invalid or lacks evidence the overall call returns `status: error`, `error.code: check_failed` and top-level `checks` with individual errors and successful measurements. A completed measurement can report inequality or zero activity. No measurement grants approval or proves artistic intent.

### Inputs and measurements

The following animation measurements accept an optional ROI. All referenced images must share the original pixel grid. Neighborhoods stop at the ROI boundary. `selected_pixels` counts ROI pixels after any explicit selection mask, before applying difference or visibility tests.

- `{"op":"mask_sets","operands":[{"image":0,"compare":1},{"image":2,"mask_channel":"alpha"}],"threshold":12,"expression":[0,1,"subtract"]}` measures RGB differences or thresholded luma/alpha planes. The default threshold is 12 for differences and 1 for planes. Postfix expressions use operand indices and binary `and`, `or`, `subtract` (left minus right). Omit the expression for intersection. Results include per-mask exclusives, pairs with both overlap fractions (null for zero denominators), intersection, union and expression result. Geometry includes global centroid, bounding box, horizontal quarters and thirds, and left/right halves.
- `scene_texture` takes image and compare. It erodes RGB difference support (threshold 12) with a 5×5 rectangle and zero exterior. Within it, peak absolute RGB deviation from a 5×5 channel median must reach highpass_min (12). Returns counts and denominators for four horizontal bands, each 160 pixels high on a 640-pixel frame.
- `contrast` takes image and compare, with optional mask and mask_sets operands/expression. Within support it counts Rec.601 Pillow L increases and decreases of at least luma_min (12). Right and down neighbors with opposite qualifying changes count once when absolute contrast increases by at least edge_min (24). Both endpoints must be in support.
- `silhouette` requires alpha. It crops the alpha_min (96) support, normalizes each rotation and reflection to 32×32 with Lanczos, thresholds at 128 and hashes the lexicographically smallest packed bitmap with SHA-256. Empty support has no fingerprint.
- `distribution` returns all 12 Pillow HSV hue bins plus neutral (RGB range below 8) and five Rec.601 luminance bins for visible pixels. Optional before restricts these counts to peak RGB differences ≥ threshold (30), including same-hue changes. Optional palette reports the effect gate's saturated named families separately without changing either histogram.
- `flatness` counts selected centers whose 9×9 RGB range in every channel is at most threshold (18). A selection mask can exclude subtitles.
- `{"op":"object_metrics","image":0,"hidden":1,"frozen":2,"no_fx":3,"no_shape":4,"no_color":5,"neutral":6,"threshold":16}` returns independent body, display, motion, bidirectional Canny displacement, nearby effect, external contour, Hu I1 and same-pose color measurements. The response includes algorithm version and parameters. Shape distance is null when either contour is absent.

- `ahash` returns all pairwise distances for the supplied `images` or all inputs. Hashing composites on white, converts to grayscale, resizes to 8×8 with Lanczos, and sets row-major bits for values at or above the mean. Uniform images can collide.
- `{"op":"crop","image":0,"roi":[20,30,64,80],"compare":1}` crops in memory. It returns a size and SHA-256 of row-major RGBA bytes. Optional compare and compare_roi verify every channel including hidden RGB and alpha without resizing or exporting artwork. Mismatched dimensions block comparison.
- `diff` compares image and compare using maximum absolute channel delta ≥ threshold (1–255, default 1). Channels are RGB by default, RGBA or A. Returns count, ratio over selected pixels, mean and peak delta and change bounds.
- `{"op":"colors","image":0,"palette":["red","cyan","#ff8800"],"tolerance":5}` counts distinct visible RGB values (alpha_min defaults to 1), distinct colors with HSV saturation at least 0.55 and mean saturation on a 0 to 1 scale. For a fully selected rectangle the sampled counts also measure the raw RGB thumbnail bounded by 128x128, including hidden colors.
  - `rgb_median` reports the per-channel RGB median over visible pixels in the selected anchor region. When `before` is supplied, `before_rgb_median` reports the median from the same selected pixels in the before image. These are pixel measurements and can be used by a caller to calculate color-distance changes such as CIE76 ΔE.
  - Named bins default to red, orange, yellow, green, cyan, blue, violet and magenta. They require Pillow HSV saturation >= 80 and value >= 40. HEX hits use per-channel tolerance (default 0). Angular distances use named bin centers and non-gray HEX target hues with at least min_hue_pixels hits (default 1). Overlapping targets can match the same pixels.
  - With before, palette hits require peak RGB change >= threshold (default 30). Named bins additionally require hue shift 12 through 243 on the Pillow scale or saturation increase >= 20. chromatic_share divides requested named hits (all chromatic pixels for HEX-only) by changed pixels, or by visible pixels without before. Distinct counts and mean saturation always describe the current selection.
- `{"op":"visibility","image":0,"occluder":1,"alpha_min":96}` measures a registered object layer and optional foreground alpha layer. Remaining alpha is rounded after source-over attenuation. Reports support, area, occlusion below threshold, external contours, boundary pixels, ROI contact and Canny edge count (50/150). An opaque RGB image supplies full support. Use an object mask for flattened frames. Semantic occlusion cannot be inferred from a single flattened frame.
- `{"op":"motion","frames":[0,1,2,3],"fps":30,"threshold":12,"min_pixels":20}` reports adjacent differences, active intervals, total and longest consecutive seconds. Use either positive fps or strictly increasing timestamps in seconds, one per frame. Durations span observed transitions only, with no extrapolation beyond the last sample. Min_pixels defaults to 1. Supply consecutive frames for frame-level continuity.
- `{"op":"ink","image":0,"no_ink":1,"paper":2,"clean":3}` expects aligned normal, no-ink composition, inked paper alone and bare paper. RGB peak delta ≥ 6 (configurable threshold) defines visible and paper ink. Covered pixels use paper minus visible ≥ threshold. Strong pixels use visible ≥ 100. Extra pixels use visible minus paper ≥ 12.
- `{"op":"texture","image":0,"roi":[0,0,80,80]}` measures luminance mean, standard deviation and 5×5 Gaussian high-pass RMS within the selection. Ink analysis also returns these metrics for the clean paper. Texture metrics do not identify material or authorship.

Diff, colors, visibility, motion, ink and texture accept optional roi and mask. A mask is another full-size input index. Its luma (default) or alpha (`mask_channel: "alpha"`) selects values ≥ mask_min (default 1). Use invert_mask to select the complement. Empty selections, missing alpha for an alpha mask, and mismatched grids block the check. Supply the mask separately from the list of motion frames.
