"""Offline unit tests for PhotoAI (no personal photos, external CLIs, or Ollama required)."""

from __future__ import annotations

import ast
import math
import struct
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photoai import astro_engine, color_lab, config, image_io, layers, llm_client, local_ops, mcp_server, orchestrator, picker, pipeline, rawtherapee  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_load_config_falls_back_to_example(self) -> None:
        with patch.object(config, "DEFAULT_CONFIG_PATH", ROOT / "nonexistent_config.json"):
            cfg = config.load_config()
        self.assertIn("ollama_url", cfg)
        self.assertIn("default_model", cfg)

    def test_default_tool_paths_portable(self) -> None:
        user_home = Path.home().name
        with (
            patch.object(config, "_PROG_FILES", config.Path(r"C:\MockProgramFiles")),
            patch.object(config, "ROOT_DIR", config.Path(r"C:\MockRepo")),
        ):
            for key in ("rawtherapee_cli", "siril_cli", "starnet"):
                paths = config.default_tool_paths(key)
                self.assertTrue(len(paths) >= 1)
                for p in paths:
                    self.assertNotIn("C:\\Users\\", p)
                    if len(user_home) >= 3 and user_home.lower() not in {"runner", "user", "admin", "root"}:
                        self.assertNotIn(user_home, p)
            self.assertTrue(any("MockProgramFiles" in p for p in config.default_tool_paths("rawtherapee_cli")))
            self.assertTrue(any("MockRepo" in p for p in config.default_tool_paths("siril_cli")))
            self.assertTrue(any("MockRepo" in p for p in config.default_tool_paths("starnet")))


class LayersTests(unittest.TestCase):
    def test_srgb_linear_lut_accuracy(self) -> None:
        grid = np.linspace(0.0, 1.0, 10001, dtype=np.float32)
        exact_lin = np.where(grid <= 0.04045, grid / 12.92, np.power((grid + 0.055) / 1.055, 2.4)).astype(np.float32)
        exact_srgb = np.where(grid <= 0.0031308, grid * 12.92, 1.055 * np.power(np.maximum(grid, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)
        self.assertLess(float(np.max(np.abs(layers.srgb_to_linear(grid) - exact_lin))), 5e-5)
        self.assertLess(float(np.max(np.abs(layers.linear_to_srgb(grid) - exact_srgb))), 5e-5)

    def test_joint_guided_filter_snaps_edges(self) -> None:
        guide = np.zeros((64, 64), dtype=np.float32)
        guide[:, 32:] = 1.0
        rough = np.zeros((64, 64), dtype=np.float32)
        rough[:, 26:] = 1.0
        ref = layers.joint_guided_filter(rough, guide, r_sigma=6.0, eps=0.002)
        gau = image_io.gaussian_blur_2d(rough, 6.0)
        edge_jump = float(ref[:, 32].mean() - ref[:, 31].mean())
        gau_jump = float(gau[:, 32].mean() - gau[:, 31].mean())
        self.assertGreater(edge_jump, 0.30)
        self.assertGreater(edge_jump, 4.0 * max(1e-4, gau_jump))

    def test_compound_hsl_radial_mask(self) -> None:
        rgb = np.full((64, 64, 3), [0.2, 0.4, 0.9], dtype=np.float32)
        rgb[40:, :, :] = [0.2, 0.7, 0.2]
        m_int, _, _ = layers.build_mask(
            rgb,
            {
                "combine": "intersect",
                "submasks": [
                    {"kind": "hsl_range", "hue_center": 220, "hue_width": 30, "sat_min": 0.2, "refine_guided": False},
                    {"kind": "radial", "cx": 0.5, "cy": 0.2, "rx": 0.25, "ry": 0.25, "feather": 0.2},
                ],
            },
        )
        self.assertGreater(float(m_int[12, 32]), 0.8)
        self.assertLess(float(m_int[50, 32]), 0.05)

    def test_string_mask_and_tighten_layers_synthesis(self) -> None:
        nl = layers.normalize_layer({"name": "vlm_sky", "mask": "sky", "ev": -0.2})
        self.assertEqual(nl["mask"]["kind"], "sky")
        self.assertEqual(layers.tighten_layers([], "STRONGER_HL")[0]["name"], "qa_hl_recover")
        self.assertEqual(layers.tighten_layers([], "STRONGER_SH")[0]["name"], "qa_shadow_lift")
        self.assertEqual(layers.tighten_layers([], "TIGHTEN_MASK"), [])

    def test_luminosity_blend_preserves_hue(self) -> None:
        warm_hi = np.full((16, 16, 3), [0.98, 0.84, 0.62], dtype=np.float32)
        rec, _, _, _ = layers.apply_layer(
            warm_hi,
            {"name": "hl_rec", "mask": {"kind": "all"}, "ops": {"ev": -0.6, "highlights": -0.4}, "blend_mode": "luminosity", "opacity": 1.0},
        )
        self.assertLess(abs((warm_hi[0, 0, 0] / warm_hi[0, 0, 2]) - (rec[0, 0, 0] / rec[0, 0, 2])), 0.03)
        self.assertLess(float(rec.mean()), float(warm_hi.mean()))

    def test_hotspot_shadow_and_skyglow_layers(self) -> None:
        syn = np.full((128, 128, 3), 0.48, dtype=np.float32)
        syn[10:40, 10:40] = 0.99
        syn[80:115, 80:115] = 0.06
        az = layers.analyze_spatial_zones(syn, mode="normal")
        auto_l = layers.build_auto_layers(az, "normal")
        after, _, _, _ = layers.apply_layer_stack(syn, auto_l)
        self.assertLess(float(after[15:35, 15:35].mean()), float(syn[15:35, 15:35].mean()) - 0.08)
        self.assertGreater(float(after[85:110, 85:110].mean()), float(syn[85:110, 85:110].mean()) + 0.02)
        self.assertLess(abs(float(after[50:70, 50:70].mean()) - 0.48), 0.03)

        out_lo, _, _ = local_ops.apply_local_ops(syn, [{"kind": "layer_stack", "layers": auto_l}])
        self.assertEqual(out_lo.shape, syn.shape)

        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32) / 127.0
        dome = 0.18 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.35) ** 2) / 0.10)
        ast = np.stack([0.07 + dome * 1.15, 0.08 + dome * 0.85, 0.12 + dome * 1.35], axis=-1).astype(np.float32)
        ast[100:, :] = 0.01
        ast[20, 64] = [0.95, 0.95, 0.98]
        sky_m = (yy < 0.78).astype(np.float32)
        az_a = layers.analyze_spatial_zones(ast, mode="nightscape", sky_mask=sky_m)
        self.assertTrue(az_a["sky_glow"]["present"])
        ast_after, _, _, _ = layers.apply_layer_stack(ast, layers.build_auto_layers(az_a, "nightscape"), sky_mask=sky_m)
        self.assertGreater(float(ast_after[20, 64].mean()), 0.85)
        self.assertLess(float(ast_after[110, 64].mean()), 0.03)
        self.assertLess(float(ast_after[45, 64].mean()), float(ast[45, 64].mean()) - 0.06)


class PipelineTests(unittest.TestCase):
    def test_measure_metrics_tiny_image_no_nan(self) -> None:
        for sz in ((2, 2, 3), (8, 8, 3), (12, 12, 3)):
            m = pipeline._measure_metrics(np.full(sz, 0.5, dtype=np.float32))
            self.assertTrue(math.isfinite(m["hf_luma"]) and math.isfinite(m["hf_chroma"]))

    def test_exposure_wb_preserves_camera_wb_on_raw(self) -> None:
        base_raw = {"wb_mode": "Camera", "ev": 0.0, "temp_shift": 0, "tint_shift": 0.0}
        p_raw = pipeline.apply_pass("exposure_wb", base_raw, {"wb_note": "cool_green", "ev_nudge": 0.1}, {"clip_pct": 0.0}, {}, "normal", True, False)
        self.assertEqual(p_raw["wb_mode"], "Camera")
        self.assertEqual(p_raw["temp_shift"], 0)
        self.assertEqual(p_raw["wb_post_temp"], -0.04)

    def test_untrusted_llm_json_guards(self) -> None:
        with patch.object(
            pipeline,
            "_ollama_json",
            return_value={"styles": ["bad", 42, {"name": "s1", "title": "Crisp Ridge"}, {"name": "s2", "title": "Warm Peak"}, {"name": "s3", "title": "Cool Valley"}]},
        ):
            sts = pipeline.plan_unique_styles(np.full((32, 32, 3), 0.5, dtype=np.float32), {}, "peaks", "x.dng", "http://x", "gemma4:e4b", 5, deque())
        self.assertEqual(len(sts), 3)
        self.assertNotEqual(sts[0]["name"], "s1")

        with patch.object(pipeline, "_ollama_json", return_value=["not_a_dict"]):
            d = pipeline.diagnose_image(np.full((32, 32, 3), 0.5, dtype=np.float32), {"p50": 0.5, "hf_luma": 1.0}, {"native_nsr": 0.01}, {}, "normal", False, "http://x", "gemma4:e4b")
            q = pipeline.review_pass(np.full((32, 32, 3), 0.5, dtype=np.float32), np.full((32, 32, 3), 0.5, dtype=np.float32), [], {}, "normal", "http://x", "gemma4:e4b")
        self.assertIsInstance(d, dict)
        self.assertEqual(q["verdict"], "PASS")

    def test_round2_revert_and_glob_escape_resume(self) -> None:
        neutral = np.full((64, 64, 3), 0.3, dtype=np.float32)
        qa_seq = iter([{"verdict": "STRONGER_HL", "reason": "bright"}, {"verdict": "REVERT", "reason": "bad"}])
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "a.jpg"
            sf.write_bytes(b"x")
            with (
                patch.object(pipeline, "_find_rt", return_value="rt"),
                patch.object(pipeline, "extract_dng_exif_bytes", return_value=None),
                patch.object(pipeline, "detect_mode", return_value="nightscape"),
                patch.object(pipeline, "render_with_rawtherapee", return_value=neutral.copy()),
                patch.object(pipeline, "_render_stage", return_value=neutral.copy()),
                patch.object(pipeline, "diagnose_image", return_value={"scene": "sky", "passes": [], "ev_nudge": 0.0, "wb_note": "neutral", "layers": []}),
                patch.object(pipeline, "review_pass", side_effect=lambda *a, **kw: next(qa_seq)),
                patch.object(pipeline, "run_best_of_n", side_effect=AssertionError("must NOT run Best-of-N after round2 REVERT")),
                patch.object(pipeline, "save_jpg"),
            ):
                r = pipeline.run_photo_pipeline(sf, Path(td) / "out", mode="nightscape", best_of=3, final_only=True)
        self.assertEqual(r["passes"], ["reverted_to_neutral"])
        self.assertEqual(r["layers"], [])
        self.assertIsNone(r["best_of"])

        with tempfile.TemporaryDirectory() as td:
            in_d, out_d = Path(td) / "in", Path(td) / "out"
            in_d.mkdir()
            out_d.mkdir()
            (in_d / "shot[1].jpg").write_bytes(b"fake")
            good = np.random.default_rng(1).uniform(0.1, 0.9, (256, 256, 3)).astype(np.float32)
            for i in range(1, 4):
                image_io.save_jpg(good, out_d / f"shot[1]_{i}_foo.jpg", quality=98)
            with patch.object(pipeline, "run_photo_pipeline", side_effect=AssertionError("should skip")):
                res = pipeline.run_pipeline(str(in_d), str(out_d), mode="normal", n_styles=5, final_only=True, resume=True)
            self.assertEqual(res["skipped"], 1)
            self.assertEqual(res["processed"], 0)
            # Corrupt/truncated JPEG must NOT be skipped on resume
            (out_d / "shot[1]_1_foo.jpg").write_bytes(b"corrupt")
            (out_d / "shot[1]_2_foo.jpg").write_bytes(b"corrupt")
            fake_ret = {"source": "s", "mode": "normal", "passes": [], "layers": [], "elapsed_s": 0.1, "outputs": []}
            with patch.object(pipeline, "run_photo_pipeline", return_value=fake_ret):
                res2 = pipeline.run_pipeline(str(in_d), str(out_d), mode="normal", n_styles=5, final_only=True, resume=True)
            self.assertEqual(res2["repaired"], 1)
            self.assertEqual(res2["processed"], 1)

    def test_shadow_magenta_and_trail_removal(self) -> None:
        purple_sh = np.full((128, 128, 3), [0.09, 0.045, 0.13], dtype=np.float32)
        purple_sh[:40, :] = [0.45, 0.45, 0.48]
        fixed, did_fix, _ = layers.neutralize_astro_shadow_cast(purple_sh)
        self.assertTrue(did_fix)
        sh_rgb = fixed[80:110, 40:80].mean(axis=(0, 1))
        self.assertLess(float(sh_rgb[0] / sh_rgb[1]), 1.30)
        self.assertLess(float(sh_rgb[2] / sh_rgb[1]), 1.55)
        self.assertLess(abs(float(fixed[10:30, 40:80].mean() - purple_sh[10:30, 40:80].mean())), 0.01)

        syn = np.full((256, 256, 3), 0.05, dtype=np.float32)
        syn[60:62, 60:62] = 0.95
        for k in range(130):
            syn[40 + k // 3, 60 + k] = 0.88
        sky_m = np.zeros((256, 256), dtype=np.float32)
        sky_m[:180, :] = 1.0
        cleaned, nt, _ = layers.remove_sky_trails(syn, sky_m)
        self.assertEqual(nt, 1)
        self.assertGreater(float(cleaned[60, 60].mean()), 0.85)
        self.assertLess(float(cleaned[40 + 20, 60 + 60].mean()), 0.14)

    def test_picker_grouping_xss_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_arr = np.full((64, 64, 3), 0.5, dtype=np.float32)
            image_io.save_jpg(img_arr, root / "PXL_1_1_crisp_peak.jpg", quality=92)
            image_io.save_jpg(img_arr, root / "PXL_1_2_warm_ridge.jpg", quality=92)
            image_io.save_jpg(img_arr, root / "ASTRO_2_BEST.jpg", quality=92)
            groups, allow, _ = picker.scan_outputs(root)
            self.assertEqual(len(groups), 2)
            self.assertEqual(len(allow), 3)
            out_w = picker.write_picker(root)
            html_txt = Path(out_w["picker_html"]).read_text(encoding="utf-8")
            self.assertNotIn("innerHTML", html_txt)
            cp = picker.copy_keepers(root, ["PXL_1_1_crisp_peak.jpg", "../evil.jpg", r"..\x.jpg"], allow)
            self.assertEqual(cp["copied"], 1)
            self.assertEqual(len(cp["rejected"]), 2)
            self.assertTrue((root / "keepers" / "PXL_1_1_crisp_peak.jpg").is_file())
            self.assertFalse((root / "PXL_1_1_crisp_peak.jpg").is_symlink())

    def test_reexport_from_recipe_without_ollama(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "a.jpg"
            src.write_bytes(b"src")
            rp = Path(td) / "a_recipe.json"
            pipeline._write_recipe_sidecar(rp, {
                "version": 1, "source": str(src), "mode": "normal", "rt_params": {},
                "active_layers": [], "styles": [
                    {"name": "cool_slate", "title": "Cool Slate", "temp": -0.1},
                    {"name": "warm_alpine", "title": "Warm Alpine", "temp": 0.1},
                ],
            })
            base = np.full((64, 64, 3), 0.45, dtype=np.float32)
            with (
                patch.object(pipeline, "_find_rt", return_value="rt"),
                patch.object(pipeline, "extract_dng_exif_bytes", return_value=None),
                patch.object(pipeline, "_render_stage", return_value=base),
                patch.object(pipeline, "_ollama_json", side_effect=AssertionError("must not call Ollama")),
            ):
                res = pipeline.reexport_from_recipe(
                    rp, Path(td) / "re", style_filter="warm_alpine", ev_override=-0.1, temp_override=0.05, contrast_override=0.02
                )
            self.assertEqual(len(res["outputs"]), 1)
            # Preserves original style index (_2_), never renumbers filtered style to _1_!
            self.assertTrue(Path(res["outputs"][0]).name.endswith("_2_warm_alpine.jpg"))
            self.assertTrue(Path(res["outputs"][0]).is_file())

    def test_lut_tone_curve_and_sparse_bbox_accuracy(self) -> None:
        from photoai import color_lab

        rng = np.random.default_rng(42)
        img = rng.uniform(0.0, 1.0, (96, 96, 3)).astype(np.float32)
        # Verify LUT tone curve matches exact analytical formula within < 5e-4
        sh, md, hi, wb, cs, hr, bl = 0.16, 0.05, -0.05, 0.08, 0.15, 0.12, 0.01
        got = color_lab.apply_tone_curve(img, black_lift=bl, shadows=sh, midtones=md, highlights=hi, contrast_s=cs, hl_rolloff=hr, white_boost=wb)
        lum = np.clip(image_io.luma(img), 1e-4, 1.0)
        ev_s = (
            sh * np.exp(-0.5 * ((lum - 0.16) / 0.15) ** 2)
            + md * np.exp(-0.5 * ((lum - 0.48) / 0.20) ** 2)
            + hi * np.exp(-0.5 * ((lum - 0.84) / 0.16) ** 2)
            + wb * (np.clip((lum - 0.35) / 0.55, 0.0, 1.0) ** 1.15)
        )
        ref = img * np.power(2.0, np.clip(ev_s, -1.5, 1.5))[..., None]
        ref = np.where(ref <= 0.86, np.clip(ref, 0.0, 1.0), 0.86 + 0.14 * np.tanh((ref - 0.86) / 0.16))
        ref = np.clip(ref + cs * ((ref - np.sin(2.0 * math.pi * ref) / (2.0 * math.pi)) - ref), 0.0, 1.0)
        thr = 1.0 - hr * 0.65
        ref = np.where(ref <= thr, ref, thr + (1.0 - thr) * np.tanh((ref - thr) / (1.0 - thr) * 0.85))
        ref = np.clip(bl + ref * (1.0 - bl), 0.0, 1.0).astype(np.float32)
        self.assertLess(float(np.max(np.abs(got - ref))), 5e-4)

        # Verify algebraic _sky_adjust targets blue sky, leaves white clouds & purple alone
        patches = np.array([
            [[0.25, 0.48, 0.82]],  # blue sky
            [[0.92, 0.92, 0.92]],  # white cloud
            [[0.65, 0.20, 0.68]],  # purple flower
        ], dtype=np.float32)
        adj = pipeline._sky_adjust(patches, lum_drop=0.14, sat_delta=-0.10)
        self.assertLess(float(adj[0, 0].mean()), float(patches[0, 0].mean()) - 0.035)
        self.assertLess(float(np.max(np.abs(adj[1, 0] - patches[1, 0]))), 1e-4)
        self.assertLess(float(np.max(np.abs(adj[2, 0] - patches[2, 0]))), 1e-4)

        # Verify sparse bbox spatial layer produces zero spill outside its mask!
        big = np.full((256, 256, 3), 0.45, dtype=np.float32)
        big[40:80, 40:80] = 0.85
        out_sp, m_sp, _, _ = layers.apply_layer(big, {
            "name": "sparse_spot",
            "mask": {"kind": "radial", "cx": 0.23, "cy": 0.23, "rx": 0.14, "ry": 0.14, "feather": 0.4},
            "ops": {"highlights": -0.35, "clarity": 0.12},
            "blend_mode": "luminosity",
            "opacity": 0.85,
        })
        self.assertEqual(float(np.max(np.abs(out_sp[180:, 180:] - big[180:, 180:]))), 0.0)
        self.assertLess(float(out_sp[55:65, 55:65].mean()), float(big[55:65, 55:65].mean()) - 0.05)
        self.assertGreater(float(m_sp[60, 60]), 0.7)

    def test_ensure_param_diversity_skips_monochrome(self) -> None:
        styles = [
            {"monochrome": False, "ev_delta": 0.0, "temp": 0.0, "vibrance": 0.0, "contrast_s": 0.1, "hl_rolloff": 0.1},
            {"monochrome": True, "ev_delta": 0.0, "temp": 0.0, "vibrance": 0.0, "contrast_s": 0.1, "hl_rolloff": 0.1},
            {"monochrome": False, "ev_delta": 0.0, "temp": 0.0, "vibrance": 0.0, "contrast_s": 0.1, "hl_rolloff": 0.1},
            {"monochrome": False, "ev_delta": 0.0, "temp": 0.0, "vibrance": 0.0, "contrast_s": 0.1, "hl_rolloff": 0.1},
        ]
        pipeline._ensure_param_diversity(styles)
        self.assertEqual(styles[1]["temp"], 0.0)
        self.assertGreater(styles[2]["temp"], 0.0)
        self.assertLess(styles[3]["temp"], 0.0)

    def test_atomic_save_jpg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_j = Path(td) / "atomic.jpg"
            image_io.save_jpg(np.full((32, 32, 3), 0.4, dtype=np.float32), out_j, quality=98)
            self.assertTrue(out_j.exists())
            self.assertFalse(out_j.with_name(f".{out_j.name}.tmp").exists())


class OrchestratorTests(unittest.TestCase):
    def test_best_of_n_verifier_guardrail_and_verbatim_prompt(self) -> None:
        base = np.full((96, 96, 3), 0.45, dtype=np.float32)
        base[5:20, 5:20] = 0.92  # bright non-clipped hotspot so all 3 pass clip <= 1.0%
        seen_prompts: list[str] = []

        def _fake_vlm(_url: str, _model: str, prompt: str, _imgs: list[str], **_kw: object) -> dict[str, str]:
            seen_prompts.append(prompt)
            return {"winner": "B", "reason": "cleaner sky highlights"}

        res = orchestrator.run_best_of_n(
            base, [], "normal", 3,
            is_noisy=False, sky_mask=None,
            measure_fn=pipeline._measure_metrics, b64_fn=pipeline._img_to_b64,
            ollama_json_fn=_fake_vlm, ollama_url="http://x", model="gemma4:e4b",
            user_prompt="Keep alpine sky rich blue verbatim!",
        )
        self.assertEqual(len(res["eval_rows"]), 3)
        # Verifier picked slot "B" (mapped cleanly via deterministic shuffle back to one of A/B/C).
        self.assertIn(res["winner_id"], {"A", "B", "C"})
        self.assertEqual(res["winner_source"], "verifier")
        self.assertIn("Keep alpine sky rich blue verbatim!", seen_prompts[0])
        # Blind sheet: no strategy names or automated scores leaked into verifier prompt!
        self.assertNotIn("highlight_protected", seen_prompts[0])
        self.assertNotIn("score", seen_prompts[0].lower())
        # Verify base=94 prevents penalties from being masked at ceiling 100.0.
        clean_ev = orchestrator.score_candidate(np.full((64, 64, 3), 0.5, dtype=np.float32), {"clip_pct": 0.0, "crush_pct": 0.0, "hf_chroma": 0.0, "p05": 0.2, "p95": 0.8}, "normal", {"hotspots": []})
        noisy_ev = orchestrator.score_candidate(np.full((64, 64, 3), 0.5, dtype=np.float32), {"clip_pct": 0.0, "crush_pct": 0.0, "hf_chroma": 2.0, "p05": 0.2, "p95": 0.8}, "normal", {"hotspots": []})
        self.assertGreater(clean_ev["score"], noisy_ev["score"])

        # Eval guardrail must override verifier if verifier picks a clipped outlier (>12 pts worse or >1% clip).
        bad_clip = np.full((96, 96, 3), 0.999, dtype=np.float32)
        ev_bad = orchestrator.score_candidate(bad_clip, pipeline._measure_metrics(bad_clip), "normal", {"hotspots": []})
        self.assertLess(ev_bad["score"], 60.0)
        self.assertIn("clip", ev_bad["penalties"])

        # Check all slots so regardless of shuffle order, picking bad_clip triggers eval_guardrail.
        for bad_slot in ("A", "B", "C"):
            def _pick_slot(_url: str, _model: str, _prompt: str, _imgs: list[str], _s: str = bad_slot, **_kw: object) -> dict[str, str]:
                return {"winner": _s, "reason": "pick"}

            with patch.object(
                orchestrator,
                "apply_candidate",
                side_effect=lambda rt, sp, sky_mask=None: (
                    (bad_clip, np.zeros((96, 96), dtype=np.float32), sky_mask)
                    if sp["id"] == "C"
                    else (np.full((96, 96, 3), 0.45, dtype=np.float32), np.zeros((96, 96), dtype=np.float32), sky_mask)
                ),
            ):
                res_g = orchestrator.run_best_of_n(
                    base, [], "normal", 3,
                    is_noisy=False, sky_mask=None,
                    measure_fn=pipeline._measure_metrics, b64_fn=pipeline._img_to_b64,
                    ollama_json_fn=_pick_slot, ollama_url="http://x", model="gemma4:e4b",
                )
            self.assertNotEqual(res_g["winner_id"], "C")
            if res_g["verifier_pick"] == "C":
                self.assertEqual(res_g["winner_source"], "eval_guardrail")

    def test_best_of_n_astro_candidates_and_star_dim_penalty(self) -> None:
        ast = np.full((96, 96, 3), [0.06, 0.05, 0.09], dtype=np.float32)
        ast[10:12, 20:22] = 0.95
        dim = np.full((96, 96, 3), 0.04, dtype=np.float32)
        ev_dim = orchestrator.score_candidate(
            dim, pipeline._measure_metrics(dim), "nightscape", {"sky_glow": {"present": False}}, base_p99=0.45
        )
        self.assertIn("star_dim", ev_dim["penalties"])
        specs = orchestrator.build_candidate_specs([], "nightscape", 5, is_noisy=True)
        self.assertEqual([s["id"] for s in specs], ["A", "B", "C", "D", "E"])
        self.assertGreater(specs[2]["layers"][0]["ops"]["chroma_nr"], 0.0)
        # No negative black_lift on any astro candidate (prevents shadow_magenta drift).
        for sp in specs:
            self.assertGreaterEqual(float((sp.get("tone") or {}).get("black_lift", 0.0)), 0.0)


class RawTherapeeAndHygieneTests(unittest.TestCase):
    def test_patch_dng_no_duplicate_50728(self) -> None:
        def make_tiff(codes: list[int]) -> bytes:
            buf = bytearray(struct.pack("<2sHI", b"II", 42, 8))
            buf += struct.pack("<H", len(codes))
            for c in sorted(codes):
                buf += struct.pack("<HHII", c, 4, 1, 0)
            buf += struct.pack("<I", 0)
            return bytes(buf)

        def read_codes(path: Path) -> list[int]:
            d = path.read_bytes()
            ifd0 = struct.unpack_from("<I", d, 4)[0]
            n = struct.unpack_from("<H", d, ifd0)[0]
            return [struct.unpack_from("<H", d, ifd0 + 2 + i * 12)[0] for i in range(n)]

        with tempfile.TemporaryDirectory() as td:
            t1, o1 = Path(td) / "both.dng", Path(td) / "o1.dng"
            t1.write_bytes(make_tiff([50728, 50729, 52529]))
            self.assertTrue(rawtherapee.patch_dng_for_rt_camwb(t1, o1, [0.5, 1.0, 0.7]))
            self.assertEqual(read_codes(o1).count(50728), 1)
            self.assertIn(65000, read_codes(o1))

    def test_mcp_tools_present_and_code_hygiene(self) -> None:
        self.assertTrue(hasattr(mcp_server, "photo_analyze_zones"))
        self.assertTrue(hasattr(mcp_server, "photo_apply_layer"))
        py_files = [ROOT / "photoai.py"] + sorted((ROOT / "photoai").glob("*.py"))
        defs: dict[str, list[str]] = {}
        counts: dict[str, int] = {}
        unused_imports: list[str] = []
        user_home = Path.home().name
        for p in py_files:
            src = p.read_text(encoding="utf-8")
            self.assertNotIn("C:\\Users\\", src, f"Hardcoded user path leaked in {p.name}")
            if len(user_home) >= 3 and user_home.lower() not in {"runner", "user", "admin", "root"}:
                self.assertNotIn(user_home, src, f"Local username leaked in {p.name}")
            tree = ast.parse(src, str(p))
            loc: set[str] = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Name):
                    counts[n.id] = counts.get(n.id, 0) + 1
                    loc.add(n.id)
                elif isinstance(n, ast.Attribute):
                    counts[n.attr] = counts.get(n.attr, 0) + 1
                    loc.add(n.attr)
                elif isinstance(n, ast.alias):
                    counts[n.name] = counts.get(n.name, 0) + 1
            for n in tree.body:
                if isinstance(n, ast.FunctionDef) and not n.name.startswith("__"):
                    defs.setdefault(n.name, []).append(f"{p.name}:{n.lineno}")
                elif isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"):
                    for al in n.names:
                        nm = al.asname or al.name.split(".")[0]
                        if nm != "*" and nm not in loc:
                            unused_imports.append(f"{p.name}:{n.lineno}:{nm}")
        unused_defs = {k: v for k, v in defs.items() if counts.get(k, 0) == 0 and not k.startswith("photo_")}
        self.assertEqual(unused_defs, {})
        self.assertEqual(unused_imports, [])


class StressAndEdgeCaseTests(unittest.TestCase):
    def test_config_rejects_corrupt_and_non_dict_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_json = Path(td) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_config(bad_json)
            arr_json = Path(td) / "arr.json"
            arr_json.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_config(arr_json)

    def test_degenerate_and_nan_inputs_stay_finite(self) -> None:
        cases = [
            np.zeros((16, 16, 3), dtype=np.float32),
            np.ones((16, 16, 3), dtype=np.float32),
            np.full((32, 32, 3), 0.5, dtype=np.float32),
            np.zeros((64, 64, 3), dtype=np.float32),
            np.ones((64, 64, 3), dtype=np.float32),
        ]
        nan_img = np.full((64, 64, 3), 0.4, dtype=np.float32)
        nan_img[5:15, 5:15] = np.nan
        nan_img[20:30, 20:30] = np.inf
        nan_img[35:45, 35:45] = -np.inf
        cases.append(nan_img)

        for img in cases:
            finite = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
            sm, _, _ = image_io.build_sky_mask(finite, is_linear=False, force=True)
            if sm is not None:
                self.assertTrue(bool(np.all(np.isfinite(sm))))
            az = layers.analyze_spatial_zones(finite, mode="normal")
            self.assertIn("hotspots", az)
            auto_l = layers.build_auto_layers(az, "normal")
            out_l, _, _, _ = layers.apply_layer_stack(finite, auto_l)
            self.assertTrue(bool(np.all(np.isfinite(out_l))))
            out_sh, _, _ = layers.neutralize_astro_shadow_cast(finite)
            self.assertTrue(bool(np.all(np.isfinite(out_sh))))
            out_tr, _, _ = layers.remove_sky_trails(finite, sm)
            self.assertTrue(bool(np.all(np.isfinite(out_tr))))
            m = pipeline._measure_metrics(finite)
            for v in m.values():
                if isinstance(v, list):
                    self.assertTrue(all(math.isfinite(float(x)) for x in v))
                else:
                    self.assertTrue(math.isfinite(float(v)))
            sc = orchestrator.score_candidate(finite, m, "normal", az)
            self.assertTrue(math.isfinite(float(sc["score"])))
            tc = color_lab.apply_tone_curve(finite, black_lift=0.01, shadows=0.1, midtones=0.05, highlights=-0.1, contrast_s=0.15, hl_rolloff=0.1, white_boost=0.05)
            self.assertTrue(bool(np.all(np.isfinite(tc))))
            cl = color_lab.apply_creative_look(finite, {"name": "edge", "contrast_s": 0.1, "clarity": 0.1, "grain": 0.002})
            self.assertTrue(bool(np.all(np.isfinite(cl))))

    def test_rawtherapee_and_local_ops_edge_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.dng"
            corrupt.write_bytes(b"NOT_A_TIFF_AT_ALL")
            self.assertIsNone(rawtherapee.dng_as_shot_neutral(corrupt))
            self.assertFalse(rawtherapee.patch_dng_for_rt_camwb(corrupt, Path(td) / "out.dng", [0.5, 1.0, 0.7]))
            # Valid header with 50729 tag but too-short asn list must return False cleanly
            buf = bytearray(struct.pack("<2sHIH", b"II", 42, 8, 1))
            buf += struct.pack("<HHII", 50729, 5, 3, 0)
            buf += struct.pack("<I", 0)
            short_dng = Path(td) / "short.dng"
            short_dng.write_bytes(bytes(buf))
            self.assertFalse(rawtherapee.patch_dng_for_rt_camwb(short_dng, Path(td) / "o.dng", [0.5, 1.0]))

        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        with self.assertRaises(ValueError):
            local_ops.apply_local_ops(img, [{"kind": "apply_lut", "lut_path": ""}])
        with self.assertRaises((ValueError, FileNotFoundError)):
            local_ops.apply_local_ops(img, [{"kind": "apply_lut", "lut_path": "nonexistent_lut_xyz.cube"}])
        # Batch path with empty lut_path also raises ValueError
        with self.assertRaises(ValueError):
            local_ops.apply_local_ops(img, [{"kind": "wb_adjust", "temp": 0.1}, {"kind": "apply_lut", "lut_path": "   "}])

    def test_reexport_and_is_valid_jpg_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            empty = d / "empty.jpg"
            empty.write_bytes(b"")
            self.assertFalse(image_io.is_valid_jpg(empty))
            trunc = d / "trunc.jpg"
            trunc.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF")
            self.assertFalse(image_io.is_valid_jpg(trunc))
            tiny = d / "tiny.jpg"
            image_io.save_jpg(np.full((64, 64, 3), 0.5, dtype=np.float32), tiny, quality=95)
            self.assertFalse(image_io.is_valid_jpg(tiny))
            self.assertTrue(image_io.is_valid_jpg(tiny, min_bytes=100))
            good = d / "good.jpg"
            tex = np.random.default_rng(7).uniform(0.0, 1.0, (256, 256, 3)).astype(np.float32)
            image_io.save_jpg(tex, good, quality=98)
            self.assertTrue(image_io.is_valid_jpg(good))

            bad_r = d / "bad_recipe.json"
            bad_r.write_text("{broken", encoding="utf-8")
            with patch.object(pipeline, "_find_rt", return_value="rt"), self.assertRaises(ValueError):
                pipeline.reexport_from_recipe(bad_r)

            miss_r = d / "miss_recipe.json"
            pipeline._write_recipe_sidecar(miss_r, {"version": 1, "source": str(d / "no_such_file.dng"), "mode": "normal"})
            with patch.object(pipeline, "_find_rt", return_value="rt"), self.assertRaises(FileNotFoundError):
                pipeline.reexport_from_recipe(miss_r)

            src = d / "a.jpg"
            src.write_bytes(b"x")
            flt_r = d / "flt_recipe.json"
            pipeline._write_recipe_sidecar(flt_r, {
                "version": 1, "source": str(src), "mode": "normal", "rt_params": {},
                "active_layers": [], "styles": [{"name": "alpine_blue", "title": "Alpine Blue"}],
            })
            with (
                patch.object(pipeline, "_find_rt", return_value="rt"),
                patch.object(pipeline, "extract_dng_exif_bytes", return_value=None),
                patch.object(pipeline, "_render_stage", return_value=np.full((32, 32, 3), 0.4, dtype=np.float32)),
            ):
                res = pipeline.reexport_from_recipe(flt_r, d / "re", style_filter="nonexistent_style")
            self.assertEqual(res["outputs"], [])

    def test_stack_nightscape_burst_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with patch.object(astro_engine, "find_exe", return_value="siril-cli.exe"):
                with self.assertRaises(FileNotFoundError):
                    astro_engine.stack_nightscape_burst({}, d / "missing_dir", d / "out.fit")
                one = d / "f1.tif"
                image_io.save_tiff_16bit(np.full((32, 32, 3), 0.1, dtype=np.float32), one)
                with self.assertRaises(ValueError):
                    astro_engine.stack_nightscape_burst({}, [one], d / "out.fit")
                two = d / "f2.tif"
                image_io.save_tiff_16bit(np.full((48, 48, 3), 0.1, dtype=np.float32), two)
                with self.assertRaises(ValueError):
                    astro_engine.stack_nightscape_burst({}, [one, two], d / "out.fit")

    def test_picker_http_concurrency_and_security(self) -> None:
        import http.client
        import http.server
        import threading

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arr = np.full((64, 64, 3), 0.5, dtype=np.float32)
            image_io.save_jpg(arr, root / "PXL_1_1_alpha.jpg", quality=92)
            image_io.save_jpg(arr, root / "PXL_1_2_beta.jpg", quality=92)
            _, allow, _ = picker.scan_outputs(root)
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), picker._make_handler(root, 0, allow))
            port = int(srv.server_address[1])
            srv.RequestHandlerClass = picker._make_handler(root, port, allow)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # Security gates
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/img/..%2Fsecret.jpg")
                self.assertEqual(c.getresponse().status, 404)
                c.close()

                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("POST", "/api/keep", body=b'{"keep":[]}', headers={"Content-Type": "application/json"})
                self.assertEqual(c.getresponse().status, 403)
                c.close()

                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("POST", "/api/keep", body=b"{bad", headers={"Content-Type": "application/json", "X-PhotoAI-Picker": "1"})
                self.assertEqual(c.getresponse().status, 400)
                c.close()

                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("POST", "/api/keep", body=b'{"keep":"nope"}', headers={"Content-Type": "application/json", "X-PhotoAI-Picker": "1"})
                self.assertEqual(c.getresponse().status, 422)
                c.close()

                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("POST", "/api/keep", body=b"x" * 270000, headers={"Content-Type": "application/json", "X-PhotoAI-Picker": "1"})
                self.assertEqual(c.getresponse().status, 413)
                c.close()

                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/", headers={"Host": "evil.example"})
                self.assertEqual(c.getresponse().status, 403)
                c.close()

                # Concurrent refresh GET / alongside GET /img/ must never 404 or 500
                errors: list[int] = []

                def _worker(kind: str) -> None:
                    for _ in range(12):
                        cc = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        cc.request("GET", "/" if kind == "root" else "/img/PXL_1_1_alpha.jpg")
                        resp = cc.getresponse()
                        resp.read()
                        if resp.status != 200:
                            errors.append(resp.status)
                        cc.close()

                threads = [threading.Thread(target=_worker, args=("root" if i % 2 == 0 else "img",)) for i in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])

                # File deleted after scan must return 404 cleanly (not 500)
                (root / "PXL_1_2_beta.jpg").unlink()
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/img/PXL_1_2_beta.jpg")
                self.assertEqual(c.getresponse().status, 404)
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_mcp_no_dead_tools(self) -> None:
        src = (ROOT / "photoai" / "mcp_server.py").read_text(encoding="utf-8").lower()
        for dead in ("darktable", "graxpert", "setiastro", "skill"):
            self.assertNotIn(dead, src)

    def test_wide_angle_opcode_and_pp3_safety(self) -> None:
        mock_meta = {
            "make": "Google",
            "model": "Pixel 8 Pro",
            "lens_model": "Pixel 8 Pro back camera 2.23mm f/2",
            "focal_35": 12.0,
            "iso": 200,
            "exposure_s": 0.01,
            "bayer_green_split": 100,
            "noise_profile": None,
            "missing_cam_wb": False,
            "has_as_shot_white_xy": False,
            "has_as_shot_neutral": True,
            "has_ci3_255": False,
            "has_opcode2": True,
            "has_opcode3": True,
        }
        with (
            patch.object(rawtherapee, "is_raw_file", return_value=True),
            patch.object(rawtherapee, "dng_as_shot_wb", return_value=(5200, 1.0, None)),
            patch.object(rawtherapee, "dng_as_shot_neutral", return_value=[0.5, 1.0, 0.7]),
            patch.object(rawtherapee, "dng_baseline_exposure", return_value=0.0),
            patch.object(rawtherapee, "_dng_meta", return_value=mock_meta),
            patch.object(rawtherapee, "find_adobe_dcp", return_value=None),
            patch.object(rawtherapee, "_has_lensfun_profile", return_value=False),
        ):
            p_norm = rawtherapee.default_rt_params(Path("uw.dng"), mode="normal")
            p_astro = rawtherapee.default_rt_params(Path("uw.dng"), mode="nightscape")

        self.assertEqual(p_norm["lc_mode"], "metadata")
        self.assertTrue(p_norm["use_lens_correction"])
        self.assertTrue(p_norm["use_ca"])
        self.assertTrue(p_norm["defringe"])
        self.assertTrue(p_norm["flatfield_from_metadata"])

        self.assertEqual(p_astro["lc_mode"], "metadata")
        self.assertTrue(p_astro["defringe"])
        self.assertFalse(p_astro["flatfield_from_metadata"])

        # Dark/pushed normal DNGs (be >= 2.0) and long exposures (>= 2.0s) also keep GainMap off.
        dark_meta = dict(mock_meta, exposure_s=0.04)
        long_meta = dict(mock_meta, exposure_s=16.0)
        with (
            patch.object(rawtherapee, "is_raw_file", return_value=True),
            patch.object(rawtherapee, "dng_as_shot_wb", return_value=(4200, 1.0, None)),
            patch.object(rawtherapee, "dng_as_shot_neutral", return_value=[0.5, 1.0, 0.7]),
            patch.object(rawtherapee, "find_adobe_dcp", return_value=None),
            patch.object(rawtherapee, "_has_lensfun_profile", return_value=False),
        ):
            with patch.object(rawtherapee, "dng_baseline_exposure", return_value=2.9), patch.object(rawtherapee, "_dng_meta", return_value=dark_meta):
                self.assertFalse(rawtherapee.default_rt_params(Path("dark.dng"), mode="normal")["flatfield_from_metadata"])
            with patch.object(rawtherapee, "dng_baseline_exposure", return_value=1.2), patch.object(rawtherapee, "_dng_meta", return_value=long_meta):
                self.assertFalse(rawtherapee.default_rt_params(Path("long.dng"), mode="normal")["flatfield_from_metadata"])

        pp3_norm = rawtherapee.build_pp3_bytes(p_norm, max_side=None).decode("utf-8")
        self.assertIn("LcMode=metadata", pp3_norm)
        self.assertIn("UseDistortion=true", pp3_norm)
        self.assertIn("UseCA=true", pp3_norm)
        self.assertIn("CAAvoidColourshift=true", pp3_norm)
        self.assertIn("FlatFieldFromMetaData=true", pp3_norm)
        self.assertIn("[Defringing]\nEnabled=true", pp3_norm)

        # Astro mode hard-blocks GainMap FlatFieldFromMetaData even if caller forces True!
        forced = dict(p_astro, flatfield_from_metadata=True, lc_mode="metadata\nEvil=1")
        pp3_astro = rawtherapee.build_pp3_bytes(forced, max_side=None).decode("utf-8")
        self.assertIn("FlatFieldFromMetaData=false", pp3_astro)
        self.assertNotIn("Evil=1", pp3_astro)
        self.assertIn("LcMode=lfauto", pp3_astro)

        # Legacy recipes with use_lens_correction=True and no lc_mode still emit lfauto.
        leg = {"is_raw": True, "mode": "normal", "use_lens_correction": True}
        self.assertIn("LcMode=lfauto", rawtherapee.build_pp3_bytes(leg).decode("utf-8"))

    def test_cube_lut_validation_and_looks_gallery_no_xss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bad_sz = d / "bad_sz.cube"
            bad_sz.write_text("LUT_3D_SIZE 999\n0 0 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                color_lab.load_cube_lut(bad_sz)

            bad_tok = d / "bad_tok.cube"
            bad_tok.write_text("LUT_3D_SIZE abc\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                color_lab.load_cube_lut(bad_tok)

            nan_lut = d / "nan.cube"
            rows = ["LUT_3D_SIZE 2"] + ["0.0 0.0 0.0"] * 7 + ["nan 0.0 1.0"]
            nan_lut.write_text("\n".join(rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                color_lab.load_cube_lut(nan_lut)

            bad_row = d / "bad_row.cube"
            bad_row.write_text("LUT_3D_SIZE 2\nfoo bar baz\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                color_lab.load_cube_lut(bad_row)

            # Looks gallery must not interpolate look names into inline onclick JS
            gal = color_lab.write_looks_gallery(
                d, "src.dng", "normal", "base.jpg",
                [{"name": "Bob');alert(1)//", "jpg_file": "a.jpg", "preview_file": "a.jpg", "cube_file": "a.cube", "stats": {}}],
            )
            txt = gal.read_text(encoding="utf-8")
            self.assertNotIn("onclick=", txt)
            self.assertNotIn("Bob');alert(1)//", txt)
            self.assertIn("data-title=", txt)
            self.assertIn("addEventListener('click'", txt)

    def test_resume_matches_styles_6_to_9(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_d, out_d = Path(td) / "in", Path(td) / "out"
            in_d.mkdir()
            out_d.mkdir()
            (in_d / "shot.jpg").write_bytes(b"fake")
            tex = np.random.default_rng(3).uniform(0.0, 1.0, (256, 256, 3)).astype(np.float32)
            for idx in (6, 7, 8):
                image_io.save_jpg(tex, out_d / f"shot_{idx}_look.jpg", quality=98)
            with patch.object(pipeline, "run_photo_pipeline", side_effect=AssertionError("should skip via _[1-9]_")):
                res = pipeline.run_pipeline(str(in_d), str(out_d), mode="normal", n_styles=8, final_only=True, resume=True)
            self.assertEqual(res["skipped"], 1)

    def test_session_export_lut_creates_parent_atomically(self) -> None:
        from photoai.session import PhotoSession

        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sess"
            sdir.mkdir()
            (sdir / "recipe.json").write_text(
                '{"session_id":"s1","mode":"normal","local_ops":[{"kind":"wb_adjust","temp":0.1}]}',
                encoding="utf-8",
            )
            sess = PhotoSession(sdir, cfg={})
            out_cube = Path(td) / "nested" / "sub" / "grade.cube"
            res = sess.export_lut(str(out_cube), title="Test")
            self.assertTrue(out_cube.is_file())
            self.assertFalse(out_cube.with_name(".grade.cube.tmp").exists())
            self.assertEqual(res["ops_baked"], 1)

    def test_hsl_non_dict_local_ops_and_thin_sky_mask_guards(self) -> None:
        img = np.full((64, 64, 3), 0.35, dtype=np.float32)
        self.assertEqual(color_lab.apply_color_only_grade(img, {"hsl": "none"}).shape, img.shape)
        self.assertEqual(color_lab.apply_color_only_grade(img, {"hsl": ["bad", 42, {"band": "blues", "sat_delta": 0.1}]}).shape, img.shape)

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                local_ops.apply_local_ops(img, [{"kind": "match_reference", "ref_path": td}])
        with self.assertRaises(ValueError):
            local_ops.apply_local_ops(img, ["not_a_dict"])  # type: ignore[list-item]

        # Thin 1-row sky mask (empty at strided sampling) must stay finite without NaN!
        thin_sky = np.zeros((128, 128), dtype=np.float32)
        thin_sky[1, 10:20] = 1.0
        ast = np.full((128, 128, 3), 0.08, dtype=np.float32)
        with patch.object(color_lab, "_cached_starnet_starless", return_value=ast * 0.5):
            out_ast = color_lab.apply_night_sky_stretch(ast, sky_mask=thin_sky, star_sigma_thr=1.5)
        self.assertTrue(bool(np.all(np.isfinite(out_ast))))


class LLMClientTests(unittest.TestCase):
    def test_resolve_provider_precedence_and_security(self) -> None:
        with patch.dict("os.environ", {"PHOTOAI_PROVIDER": "openai", "PHOTOAI_MODEL": "gpt-4o", "OPENAI_API_KEY": "sk-test-secret"}, clear=False):
            spec = llm_client.resolve_provider({"provider": "ollama", "default_model": "gemma4:e4b"})
            self.assertEqual(spec["provider"], "openai")
            self.assertEqual(spec["model"], "gpt-4o")
            self.assertEqual(spec["api_key"], "sk-test-secret")
            # Explicit arg overrides env
            sp2 = llm_client.resolve_provider({"provider": "ollama"}, provider="ollama", model="local-m")
            self.assertEqual(sp2["provider"], "ollama")
            self.assertEqual(sp2["model"], "local-m")

        with self.assertRaises(ValueError):
            llm_client.resolve_provider({"provider": "bogus"})
        with self.assertRaises(ValueError):
            llm_client.resolve_provider({"provider": "openai", "base_url": "ftp://example.com"})
        # Refuse plaintext HTTP credential transmission to non-loopback host by default
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-leak", "PHOTOAI_ALLOW_INSECURE_HTTP": ""}, clear=False):
            with self.assertRaises(ValueError):
                llm_client.resolve_provider({"provider": "openai", "base_url": "http://api.example.com/v1", "default_model": "m"})
        # Loopback OpenAI-compat (e.g. LM Studio) works cleanly without an API key
        with patch.dict("os.environ", {"OPENAI_API_KEY": "", "PHOTOAI_API_KEY": ""}, clear=False):
            local = llm_client.resolve_provider({"provider": "openai", "base_url": "http://127.0.0.1:1234/v1", "default_model": "qwen-vl"})
            self.assertTrue(local["is_loopback"])
            self.assertEqual(local["api_key"], "")

    def test_chat_json_ollama_openai_and_anthropic(self) -> None:
        class _Resp:
            def __init__(self, status: int, data: dict[str, object] | None = None, text: str = "") -> None:
                self.status_code = status
                self.ok = 200 <= status < 300
                self._data = data or {}
                self.text = text

            def json(self) -> dict[str, object]:
                return self._data

        # 1) Ollama: rejects think -> retries without think cleanly
        calls_ol: list[dict[str, object]] = []

        def _post_ol(url: str, json: dict[str, object], timeout: int) -> _Resp:
            calls_ol.append({"url": url, "json": json})
            if len(calls_ol) == 1:
                return _Resp(400, text="unknown field: think")
            return _Resp(200, {"message": {"content": '{"verdict":"PASS"}'}})

        with patch.object(llm_client.requests, "post", side_effect=_post_ol):
            out_ol = llm_client.chat_json({"provider": "ollama", "ollama_url": "http://127.0.0.1:11434", "default_model": "gemma4:e4b"}, [{"role": "user", "content": "hi", "images": ["AAAA"]}], schema={"type": "object"})
        self.assertEqual(out_ol, {"verdict": "PASS"})
        self.assertTrue(str(calls_ol[0]["url"]).endswith("/api/chat"))
        self.assertNotIn("think", calls_ol[1]["json"])  # type: ignore[operator]

        # 2) OpenAI-compatible: json_schema rejected -> falls back to json_object, sends Bearer + data URI
        calls_oa: list[dict[str, object]] = []

        def _post_oa(url: str, json: dict[str, object], headers: dict[str, str], timeout: int) -> _Resp:
            calls_oa.append({"url": url, "json": dict(json), "headers": dict(headers)})
            if len(calls_oa) == 1:
                return _Resp(400, text="unknown field: reasoning_effort")
            if len(calls_oa) == 2:
                return _Resp(400, text="json_schema response_format not supported")
            return _Resp(200, {"choices": [{"message": {"content": [{"type": "text", "text": '{"ok": true}'}]}}]})

        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-secret-xyz"}, clear=False), patch.object(llm_client.requests, "post", side_effect=_post_oa):
            out_oa = llm_client.chat_json({"provider": "openai", "base_url": "https://api.example.com/v1", "default_model": "vision-1"}, [{"role": "user", "content": "check", "images": ["BBBB"]}], schema={"type": "object"})
        self.assertEqual(out_oa, {"ok": True})
        self.assertEqual(calls_oa[0]["headers"]["Authorization"], "Bearer sk-secret-xyz")  # type: ignore[index]
        self.assertEqual(calls_oa[0]["json"]["reasoning_effort"], "none")  # type: ignore[index]
        self.assertNotIn("reasoning_effort", calls_oa[1]["json"])  # type: ignore[operator]
        self.assertEqual(calls_oa[2]["json"]["response_format"], {"type": "json_object"})  # type: ignore[index]
        self.assertEqual(calls_oa[0]["json"]["messages"][0]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,BBBB")  # type: ignore[index]

        # Redaction on remote HTTP error (never leaks API key)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-top-secret-999"}, clear=False), patch.object(llm_client.requests, "post", return_value=_Resp(401, text="bad key sk-top-secret-999")):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client.chat_json({"provider": "openai", "base_url": "https://api.example.com/v1", "default_model": "m"}, [{"role": "user", "content": "hi"}], retries=1)
        self.assertNotIn("sk-top-secret-999", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

        # 3) Anthropic: native /v1/messages, system extracted, base64 image block, fenced JSON parsed
        calls_an: list[dict[str, object]] = []

        def _post_an(url: str, json: dict[str, object], headers: dict[str, str], timeout: int) -> _Resp:
            calls_an.append({"url": url, "json": json, "headers": headers})
            return _Resp(200, {"content": [{"type": "text", "text": '```json\n{"winner":"B"}\n```'}]})

        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-123"}, clear=False), patch.object(llm_client.requests, "post", side_effect=_post_an):
            out_an = llm_client.chat_json(
                {"provider": "anthropic", "default_model": "claude-sonnet-4-20250514"},
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick", "images": ["CCCC"]}],
                schema={"type": "object"},
            )
        self.assertEqual(out_an, {"winner": "B"})
        self.assertTrue(str(calls_an[0]["url"]).endswith("/v1/messages"))
        self.assertEqual(calls_an[0]["headers"]["x-api-key"], "sk-ant-123")  # type: ignore[index]
        self.assertEqual(calls_an[0]["json"]["system"], "sys")  # type: ignore[index]
        self.assertEqual(calls_an[0]["json"]["messages"][0]["content"][0]["source"]["data"], "CCCC")  # type: ignore[index]

    def test_provider_health_and_env_example(self) -> None:
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k"}, clear=False):
            h = llm_client.check_provider_health({"provider": "anthropic", "default_model": "claude-sonnet-4-20250514"})
            self.assertTrue(h["ready"])
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "", "PHOTOAI_API_KEY": ""}, clear=False):
            h2 = llm_client.check_provider_health({"provider": "anthropic", "default_model": "claude-sonnet-4-20250514"})
            self.assertFalse(h2["ready"])
        self.assertTrue((ROOT / ".env.example").is_file())


if __name__ == "__main__":
    unittest.main()
