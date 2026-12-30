# PhotoAI Workspace

Non-destructive RAW & astrophotography pipeline supporting local and cloud vision models (native Ollama, OpenAI-compatible `/chat/completions`, Anthropic `/v1/messages` via `photoai/llm_client.py`), Antigravity MCP (`photo_tools`), and VS Code Continue.

## Active Architecture
1. **Default CLI Pipeline (`photoai/pipeline.py` + `photoai/layers.py` + `photoai/rawtherapee.py`)**:
   - RawTherapee 5.13 (`WorkingProfile=ProPhoto`, matched Adobe Standard `.dcp` with embedded-DNG fallback, disposable `AsShotNeutral` patch masking DNG 1.6 tags `52529..52531`, `LcMode=metadata` for `OpcodeList3` distortion/CA + `CAAvoidColourshift` + wide-angle `Defringing`, daylight-only `FlatFieldFromMetaData` hard-blocked on astro/`be>=2.0`/`exp>=2.0s`, `HistogramMatching=false` on nightscapes).
   - Native Bayer noise check (`native_nsr`) gates denoising before routing conditional passes (`denoise_adaptive`, `defringe_ca`, `exposure_wb`, `shadow_highlight`, `clarity_sharpen`, `sky_restore` via `StarNet2 --unscreen`).
   - Linear-light layer stack (`layers.py`) with 4096-entry sRGB/linear LUT, 4x4 zone & hotspot detection, joint guided-filter masks (`sky`, `foreground`, `horizon`, `radial`, `linear_grad`, `lum_range`, `hsl_range`, opt-in `u2netp.onnx` `semantic`), luminosity-blend highlight recovery, 2D skyglow-dome subtraction, shadow magenta-floor neutralizer, and sky-only satellite/plane trail removal.
   - Proxy QA (`BEFORE | ACTIVE MASKS | AFTER`) + Best-of-N proxy exploration (`orchestrator.py`: default `3` astro, `1` normal; deterministic eval gate + blind fresh-context verifier + verbatim `--prompt` passthrough) + overlapped full-res RT/layer replay and style planning + atomic `q100 4:4:4` `RTv4_sRGB` ICC+EXIF JPEG export, optional `--save-recipes` sidecars (`reexport`), `is_valid_jpg()` resume verification, local `picker` UI, and `Siril 1.4.6` multi-frame `stack` mode.
   - Structured telemetry writes to `.photoai_runs.jsonl` (gitignored, outside output folders).
2. **Interactive MCP Server (`photoai/mcp_server.py`, `photoai/session.py`)**:
   - Exposes `photo_tools` including `photo_analyze_zones`, `photo_apply_layer`, and `Siril 1.4.6` / `StarNet2` integrations.
3. **Rule enforcement table:**
   | Rule | Enforced by |
   |---|---|
   | No hardcoded personal username or repo path in Python | `tests/test_photoai.py::test_mcp_tools_present_and_code_hygiene` |
   | No dead top-level functions or unused imports | `tests/test_photoai.py::test_mcp_tools_present_and_code_hygiene` |
   | Untrusted LLM JSON outputs validated at boundary | `pipeline.py` + `layers.py` + `test_untrusted_llm_json_guards` |
   | Atomic JPEG export (no partial corrupt outputs) | `image_io.save_jpg()` + `test_atomic_save_jpg` |
   | No personal photos, outputs, weights, or `config.json` in Git | `.gitignore` |

## Commands
```powershell
.\.venv\Scripts\python.exe photoai.py doctor
.\.venv\Scripts\python.exe photoai.py <file_or_folder> --out-dir out\results [--save-recipes]
.\.venv\Scripts\python.exe photoai.py picker out\results
.\.venv\Scripts\python.exe photoai.py stack path\to\burst --out master.fits
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
