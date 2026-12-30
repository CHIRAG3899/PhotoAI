# PhotoAI

Local, non-destructive RAW and nightscape editing pipeline combining RawTherapee 5.13, Adobe Standard DCP profiles, linear-light layer masking, StarNet2, Siril 1.4+, and **any local or cloud vision model** via standard wire protocols (native Ollama, OpenAI-compatible `/chat/completions`, or Anthropic `/v1/messages`). Defaults to local Ollama (`gemma4:e4b`) with zero cloud uploads unless you opt into a remote endpoint.

## What it does

- **Native RAW & wide-angle calibration.** Decodes camera RAWs via RawTherapee 5.13 (`WorkingProfile=ProPhoto`, matched `.dcp` profile with embedded-DNG fallback, and disposable `AsShotNeutral` patch for DNG 1.6 files storing only `AsShotWhiteXY` plus `CalibrationIlluminant3=255`). Activates embedded DNG `OpcodeList3` distortion/CA correction (`LcMode=metadata`, falling back to Lensfun `lfauto`), `CAAvoidColourshift`, and wide-angle `Defringing`, plus `OpcodeList2` `FlatFieldFromMetaData` strictly on daylight/normal frames (`baseline_ev < 2.0`, `exposure_s < 2.0s`; hard-blocked on astro so dark shadows never tint magenta). Source files are never modified.
- **Native sensor noise gating.** Measures Bayer shot/read noise and noise-to-signal ratio (`native_nsr`) directly from the raw center patch before routing denoising, so downscaled proxies do not mask grain on dark frames.
- **Linear-light layer masking.** Runs 4×4 luminance/clipping zone analysis, connected-component hotspot and shadow-pocket detection, joint guided-filter masks (`sky`, `foreground`, `horizon`, `radial`, `linear_grad`, `lum_range`, `hsl_range`, and optional `u2netp.onnx` `semantic`), luminosity-blend highlight recovery, 2D skyglow-dome subtraction, astro shadow magenta neutralization, and sky-only satellite/plane trail removal.
- **Proxy QA + Best-of-N blind verifier.** Diagnoses defects and reviews `BEFORE | ACTIVE MASKS | AFTER` strips on 960 px proxies via local Ollama (`gemma4:e4b`). `orchestrator.py` branches `N` proxy variants (`--best-of N`, default `3` on astro and `1` on normal), scores them deterministically, and sends a blind-shuffled strip plus verbatim `--prompt` to a stateless verifier call guarded against clipping, crush, and magenta regressions.
- **Overlapped full-res replay & archival exports.** Overlaps style planning with a single native-resolution RawTherapee + StarNet2 + stripwise layer replay, then writes atomic `quality=100`, `4:4:4` (`subsampling=0`), `RTv4_sRGB` ICC, EXIF-preserved JPEGs.
- **Sidecar recipes, Keeper Picker & burst stacking.** Supports `--save-recipes` + offline `reexport`, a loopback-only `picker` HTML gallery that copies favorites safely to `keepers/` without deleting originals, JPEG integrity checks on batch resume, and Siril `stack` mode.
- **Interactive MCP server.** Exposes `photo_tools` (`photoai/mcp_server.py`) for Antigravity, VS Code Continue, and other MCP clients.

## Architecture

```text
RAW / TIFF / JPG / PNG / FITS input
  -> native Bayer noise check (rawpy)
  -> RawTherapee 5.13 proxy (960 px, ProPhoto + DCP + camera WB + OpcodeList2/3 + Defringing)
  -> 4x4 zone, hotspot & skyglow scan (layers.py)
  -> Ollama vision diagnosis (gemma4:e4b)
  -> conditional passes + linear-light layer stack (+ shadow magenta neutralizer)
  -> Ollama BEFORE | MASK | AFTER QA (max 1 fix/revert round)
  -> Best-of-N proxy candidates -> deterministic eval gate + blind verifier (orchestrator.py)
  -> single full-res RawTherapee + StarNet2 + layer replay (+ sky-only trail removal on astro)
     [normal mode overlaps GPU style planning with CPU full-res render]
  -> atomic q100 4:4:4 ICC + EXIF JPEG export (+ optional 16-bit TIFF, 1:1 crops, *_recipe.json)
```

## Prerequisites

| Requirement | Required | Notes |
| --- | --- | --- |
| **Python 3.11 or 3.12** | Yes | Required by `pyproject.toml` (`>=3.11`). |
| **[RawTherapee 5.13](https://www.rawtherapee.com/)** | Yes | Headless RAW/raster engine (`rawtherapee-cli`). |
| **Vision model** (`ollama` / `openai` / `anthropic`) | Yes | Defaults to local [Ollama](https://ollama.com/) + `gemma4:e4b` (verified on an 8 GB VRAM GPU), or connect any OpenAI-compatible local/cloud endpoint or Anthropic Claude (see [Connecting local & cloud models](#connecting-local--cloud-models)). |
| **[Siril 1.4+](https://siril.org/)** | Optional | Multi-frame burst stacking (`stack`) and deep-sky linear stretches. |
| **[StarNet2 CLI](https://www.starnetastro.com/)** (v2.6+) | Optional | Star/nebula separation for Milky Way and deep-sky workflows. |
| **`u2netp.onnx`** (Apache-2.0) | Optional | Place at `tools/models/u2netp.onnx` for `kind="semantic"` subject masks (guided masks work without it). |
| **Adobe Camera Raw DCP profiles** | Optional | Auto-detected on systems with Adobe Camera Raw installed; otherwise PhotoAI falls back to embedded DNG profiles. |

## Installation

### 1. Clone and install Python dependencies

**Windows (PowerShell 5.1+):**
```powershell
git clone https://github.com/CHIRAG3899/PhotoAI.git
cd PhotoAI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS (bash):**
```bash
git clone https://github.com/CHIRAG3899/PhotoAI.git
cd PhotoAI
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

*(Note: `requirements.txt` includes optional `onnxruntime>=1.20.0` for `u2netp.onnx`. If you only want core dependencies via `pyproject.toml`, install `.` or `".[semantic]"`.)*

### 2. Pull the local Ollama vision model

```powershell
ollama pull gemma4:e4b
```

On 8 GB GPUs, enabling Flash Attention and quantized KV cache keeps `gemma4:e4b` comfortably in VRAM:
```powershell
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
```

### 3. Create local configuration

```powershell
Copy-Item config.example.json config.json
```
*(Linux/macOS: `cp config.example.json config.json`.)*

Leave entries under `"tools"` empty if RawTherapee, Siril, or StarNet2 are on `PATH` or in standard install locations; otherwise set full executable paths (or use environment variables `RAWTHERAPEE_CLI`, `SIRIL_CLI`, `STARNET_EXE`).

### 4. Verify your setup

```powershell
.\.venv\Scripts\python.exe photoai.py doctor
```

Look for `"ready_core": true` in the JSON output (confirms `rawtherapee_cli` is found, Ollama is reachable, and `default_model` is installed). Optional tools (`starnet`, `siril_cli`, `u2netp_onnx`, `adobe_dcp_dir`) report individually.

To run an end-to-end live check (RawTherapee defaults, ColorLab/LUT roundtrip, Siril if installed, and Ollama structured JSON):
```powershell
.\.venv\Scripts\python.exe photoai.py selftest
```

## Configuration reference (`config.json`)

| Key | Default | Purpose |
| --- | --- | --- |
| `provider` | `"ollama"` | Wire protocol: `"ollama"`, `"openai"` (OpenAI-compatible), or `"anthropic"`. |
| `base_url` | `""` | Endpoint URL override (falls back to `ollama_url` for `ollama`, `https://api.openai.com/v1` for `openai`, `https://api.anthropic.com` for `anthropic`). |
| `api_key_env` | `""` | Environment variable **name** holding the API key (default `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`). Never put raw API keys in `config.json`. |
| `ollama_url` | `http://127.0.0.1:11434` | Local Ollama server base URL (backward-compatible default). |
| `default_model` | `gemma4:e4b` | Default vision model name/tag (override per run with `--model`). |
| `num_ctx` | `8192` | Context window sent to Ollama (`4096`–`8192` recommended on 8 GB VRAM). |
| `num_predict` | `4096` | Max tokens for structured JSON responses. |
| `max_steps` | `7` | Step cap for the legacy `edit` tool loop. |
| `preview_max_side` | `1280` | Proxy edge length used by interactive MCP sessions. |
| `tools.*` | `""` | Optional explicit paths to `rawtherapee_cli`, `siril_cli`, `starnet`. |
| `guardrails.*` | See [config.example.json](config.example.json) | Clipping and shadow-crush bounds enforced during MCP edits. |

Precedence for model connection settings: **CLI flag → environment variable (`PHOTOAI_PROVIDER`, `PHOTOAI_BASE_URL`, `PHOTOAI_MODEL`, `PHOTOAI_API_KEY_ENV`) → `config.json` → default**. See [.env.example](.env.example) for all variables (export them in your shell; `.env` is gitignored).

Environment variable overrides (`RAWTHERAPEE_CLI`, `STARNET_EXE`, `SIRIL_CLI`) take precedence over `config.json`.

## Connecting local & cloud models

PhotoAI uses one zero-dependency adapter (`photoai/llm_client.py`) supporting three standard APIs:

| Target | `--provider` | `--base-url` | API key env var |
| --- | --- | --- | --- |
| **Ollama (native, default)** | `ollama` | `http://127.0.0.1:11434` | *(none)* |
| **Ollama (OpenAI-compat)** | `openai` | `http://127.0.0.1:11434/v1` | *(none)* |
| **LM Studio** | `openai` | `http://127.0.0.1:1234/v1` | *(none)* |
| **llama.cpp (`llama-server`)** | `openai` | `http://127.0.0.1:8080/v1` | *(none)* |
| **vLLM / LocalAI** | `openai` | `http://127.0.0.1:8000/v1` | *(none or `OPENAI_API_KEY`)* |
| **OpenAI** | `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| **Google Gemini (OpenAI-compat)** | `openai` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` *(via `--api-key-env`)* |
| **OpenRouter** | `openai` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` *(via `--api-key-env`)* |
| **Anthropic Claude** | `anthropic` | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` |

Examples (PowerShell):
```powershell
# Local LM Studio / llama.cpp (no API key required on loopback)
.\.venv\Scripts\python.exe photoai.py doctor --provider openai --base-url http://127.0.0.1:1234/v1 --model qwen2.5-vl-7b
.\.venv\Scripts\python.exe photoai.py photo.dng --provider openai --base-url http://127.0.0.1:1234/v1 --model qwen2.5-vl-7b --out-dir out\lmstudio

# Cloud OpenAI
$env:OPENAI_API_KEY = "your-key"
.\.venv\Scripts\python.exe photoai.py photo.dng --provider openai --model gpt-4o --out-dir out\cloud

# Cloud Google Gemini (OpenAI-compatible endpoint)
$env:GEMINI_API_KEY = "your-key"
.\.venv\Scripts\python.exe photoai.py photo.dng --provider openai `
  --base-url https://generativelanguage.googleapis.com/v1beta/openai `
  --api-key-env GEMINI_API_KEY --model gemini-2.5-flash --out-dir out\gemini

# Cloud Anthropic Claude (native Messages API)
$env:ANTHROPIC_API_KEY = "your-key"
.\.venv\Scripts\python.exe photoai.py photo.dng --provider anthropic --model claude-sonnet-4-20250514 --out-dir out\claude
```

*(Security note: remote non-loopback endpoints with an API key require `https://` by default, keys are redacted from error messages, and VRAM `unload_ollama()` only runs for `provider=ollama`.)*

## Usage

**Supported inputs:** `.dng`, `.arw`, `.cr2`, `.cr3`, `.nef`, `.raf`, `.orf`, `.rw2`, `.pef`, `.tif`, `.tiff`, `.jpg`, `.jpeg`, `.png` (plus `.fit`/`.fits`/`.fts` for `deep_sky` and `stack`).

**Default outputs (flat folder):**
- Normal photo: `<stem>_1_<style>.jpg` … `<stem>_5_<style>.jpg` (5 scene-grounded variants; `--styles` accepts `1`–`9`).
- Astro photo (`nightscape` / `deep_sky`): `<stem>_BEST.jpg`.
- With `--with-masters`: also writes `*_16bit.tif` and `*_1to1.jpg` crop sheets.
- With `--save-recipes`: also writes `<stem>_recipe.json` for offline re-export.

### Default adaptive pipeline (`run`)

```powershell
# Single photo or folder (auto-detects normal vs astro)
.\.venv\Scripts\python.exe photoai.py path\to\photos --out-dir out\results

# Full example with Best-of-N, custom prompt, and replayable recipe sidecars
.\.venv\Scripts\python.exe photoai.py path\to\photo.dng `
  --out-dir out\results `
  --mode auto `
  --best-of 3 `
  --prompt "Keep snow highlights crisp and sky deep blue" `
  --save-recipes
```

Key `run` flags:
- `--mode auto|normal|nightscape|deep_sky`
- `--provider ollama|openai|anthropic` (wire protocol, default `ollama`)
- `--base-url <url>` (local/cloud endpoint URL)
- `--api-key-env <VAR>` (env var name holding the API key)
- `--model <tag_or_id>` (overrides `config.json`)
- `--styles <1..9>` (normal mode variants, default `5`)
- `--best-of <N>` (proxy candidates; default `3` astro, `1` normal)
- `--prompt "<text>"` (passed verbatim to diagnosis, style planning, and verifier)
- `--stack` (marks astro input as **already** stacked; default assumes single frame)
- `--with-masters` (also save 16-bit TIFF + 1:1 crops)
- `--save-recipes` / `--recipe-dir <dir>` (save `*_recipe.json` sidecars)
- `--limit <N>` (cap batch size)
- `--no-resume` (re-process files even when valid outputs already exist)

### Offline re-export from recipe (`reexport`)

Re-render full-resolution JPEGs without calling Ollama:
```powershell
.\.venv\Scripts\python.exe photoai.py reexport out\results\photo_recipe.json `
  --out-dir out\reexport `
  --style warm `
  --ev -0.15 `
  --temp 0.05 `
  --contrast 0.03
```

### Keeper Picker UI (`picker`)

Review and compare style variants side by side and safely copy favorites into `<out_dir>/keepers/` without deleting originals:
```powershell
# Serves loopback-only UI at http://127.0.0.1:8765/ and writes picker.html
.\.venv\Scripts\python.exe photoai.py picker out\results

# Optional: --port <num>, --no-open, --write-only (HTML only, no HTTP server)
```

### Multi-frame astro burst stacking (`stack`)

Register and sigma-clip stack `>= 2` RAW, TIFF, or FITS frames via Siril 1.4+ (white balance locked to frame 0):
```powershell
.\.venv\Scripts\python.exe photoai.py stack path\to\burst --out out\master.fits
# Then develop the stacked master:
.\.venv\Scripts\python.exe photoai.py out\master.fits --mode nightscape --stack --out-dir out\results
```
Optional flags: `--limit <N>`, `--sigma-low 3.0`, `--sigma-high 3.0`, `--shift-only`.

### Legacy interactive commands

```powershell
.\.venv\Scripts\python.exe photoai.py edit path\to\photo.dng
.\.venv\Scripts\python.exe photoai.py looks path\to\photo.dng --count 4
.\.venv\Scripts\python.exe photoai.py batch path\to\folder --out-dir out\batch
```

### Common workflows (quick recipes)

| Goal | Command |
| --- | --- |
| Edit a folder of travel DNGs into 5 unique styles each | `.\.venv\Scripts\python.exe photoai.py norm --out-dir out\day --save-recipes` |
| Edit one nightscape DNG with 3 blind-verified candidates | `.\.venv\Scripts\python.exe photoai.py night.dng --mode nightscape --best-of 3 --out-dir out\astro --save-recipes` |
| Stack a tripod astro burst, then develop the linear master | `.\.venv\Scripts\python.exe photoai.py stack burst\ --out out\master.fits` then `photoai.py out\master.fits --mode nightscape --stack --out-dir out\astro` |
| Nudge exposure/warmth offline (no Ollama GPU pass) | `.\.venv\Scripts\python.exe photoai.py reexport out\day\shot_recipe.json --style warm --ev -0.15 --temp 0.05` |
| Review & copy favorite outputs safely in your browser | `.\.venv\Scripts\python.exe photoai.py picker out\day` |

## How edits are decided

PhotoAI does not stamp one fixed preset onto every photo:

1. **Neutral starting state:** `default_rt_params()` leaves exposure, contrast, black point, sharpening, denoise, and vibrance neutral, applying only objective camera calibration (matched `.dcp`, exact `AsShotNeutral`, and DNG `OpcodeList2`/`OpcodeList3` optical metadata).
2. **Per-photo diagnosis:** `gemma4:e4b` inspects the 960 px proxy alongside native Bayer noise (`native_nsr`) and 4×4 zone/hotspot telemetry to pick only the passes each image actually needs.
3. **Blind Best-of-N arbitration:** On multi-candidate runs (`--best-of N`), variants are scored deterministically for clipping, crush, chroma noise, skyglow dome, shadow magenta cast, and star retention, then shown blind (`A | B | C ...`, shuffled with no scores leaked) to a fresh-context verifier call. Automated guardrails override any pick that clips or regresses shadow magenta.

## MCP server setup (Antigravity / Continue)

Point your MCP client at `photoai/mcp_server.py` using your virtual environment Python:

```json
{
  "mcpServers": {
    "photo_tools": {
      "command": "<path-to-repo>/.venv/Scripts/python.exe",
      "args": ["<path-to-repo>/photoai/mcp_server.py", "--backend", "antigravity"]
    }
  }
}
```

- Pass `"--no-images"` in `args` for MCP clients (such as older Continue versions) that reject inline MCP image blocks.
- Key tools exposed: `photo_open`, `photo_inspect`, `photo_set_raw`, `photo_tone_eq`, `photo_local_adjust`, `photo_analyze_zones`, `photo_apply_layer`, `photo_hsl_color`, `photo_color_grade`, `photo_night_sky_stretch`, `photo_astro_process`, `photo_create_looks`, `photo_audit_look`, `photo_export_lut`, `photo_undo`, `photo_redo`, and `photo_save`.

## Troubleshooting

- **`doctor` reports `ollama.reachable: false`:** Start Ollama (`ollama serve` or launch the desktop app) and verify `ollama_url` matches (`http://127.0.0.1:11434`).
- **`doctor` reports `model_installed: false`:** Run `ollama pull gemma4:e4b` (or pass `--model <installed_tag>`).
- **`rawtherapee-cli.exe not found`:** Install RawTherapee 5.13 or set `RAWTHERAPEE_CLI` / `config.json` `tools.rawtherapee_cli`.
- **DNG 1.6 `Cannot use camera white balance.`:** Handled automatically via a disposable temp copy with `AsShotNeutral` computed from `AsShotWhiteXY`; original DNGs are untouched.
- **Purple corners on nightscapes vs daylight wide-angle:** `FlatFieldFromMetaData` (`OpcodeList2` GainMap) is enabled only on bright normal DNGs (`baseline_ev < 2.0`, `exposure_s < 2.0s`) and hard-blocked on astro because GainMap amplifies dark read-noise tint. `LcMode=metadata` and wide-angle `Defringing` remain active on both.
- **Rare Windows crash in `rawtherapee-cli 5.13`:** PhotoAI retries transient OpenMP/CRT crash codes once automatically.
- **Grainy single-frame nightscapes or corner star elongation:** Single 16s ultrawide frames pushed `+2–3 EV` hit physical shot-noise and `f/2` optical coma limits. Shoot multiple frames and use `photoai.py stack` before developing.

## Known limitations

- Polynomial DNG warps and defringing remove geometric barrel stretch and lateral purple fringing, but cannot reverse physical `f/2` ultrawide coma or direct off-axis sun flare.
- Single-frame high-EV nightscapes still retain physical photon shot noise; stacking via `photoai.py stack` is required for cleaner shadow floors.
- `rawtherapee-cli 5.13` can hit rare transient Windows OpenMP/CRT crash codes (mitigated with a 1-time automatic retry).
- `gemma4:e4b` verifier picks can vary between runs inside the automated eval guardrails.

## Development & tests

The unit suite runs completely offline (no personal photos, external CLIs, or Ollama required):

```powershell
.\.venv\Scripts\python.exe -m compileall -q photoai.py photoai tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If `ruff` is installed (`pip install ".[dev]"`):
```powershell
ruff check photoai.py photoai tests
```

## Privacy & repository hygiene

Personal photos, videos, outputs, local `config.json`, model weights (`tools/`), MCP client configs (`.agents/mcp_config.json`, `.continue/`), and runtime logs (`.photoai_runs.jsonl`, `.photoai_style_history.json`) are excluded by `.gitignore`. See [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
