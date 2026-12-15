import importlib.util
import math
import pathlib
import sys
import types
import unittest
import unittest.mock

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location("anchors", pathlib.Path(__file__).resolve().parents[1] / "anchors.py")
anchors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(anchors)


def core_vision_runs(pixel_frames):
    n = pixel_frames
    while n % 17 != 5:
        n -= 1
    qwen = len(range(0, n, 24 // 2))
    qwen += qwen % 2
    return qwen // 2


def spec(**overrides):
    base = {"reference": "Picture", "index": 1, "strength": 1.0, "late_strength": 1.0, "binding": 1.0,
            "body": "both", "clip_start": 0.0, "clip_end": 1.0, "outside_strength": 1.0, "mask": None}
    base.update(overrides)
    return base


def layout_fixture():
    text_tags = torch.tensor([1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    text_len = text_tags.numel()
    segments = [(0, text_len, "text"),
                (text_len, text_len + 6, "ref_img"),
                (text_len + 6, text_len + 10, "ref_audio"),
                (text_len + 10, text_len + 22, "ref_img"),
                (text_len + 22, text_len + 30, "audio"),
                (text_len + 30, text_len + 30 + 2 * 4, "video")]
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6},
            {"kind": "video_audio", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 2}]
    signature = (text_len, 2, 4, 4, 4)
    return segments, refs, text_tags, signature


class VideoFrames(unittest.TestCase):
    def test_vision_runs_match_core_presentation(self):
        for m in range(12):
            latent_t = 5 * m + 2
            frames = anchors.video_pixel_frames(latent_t)
            self.assertEqual(frames, 17 * m + 5)
            self.assertEqual(anchors.video_vision_runs(latent_t), core_vision_runs(frames))


class Groups(unittest.TestCase):
    def test_tags_and_segments_map_to_reference_numbering(self):
        segments, refs, tags, _ = layout_fixture()
        groups, vision_ok = anchors.reference_groups(segments, refs, tags)
        self.assertTrue(vision_ok)
        self.assertEqual(groups[("Picture", 1)], {"latent": [(16, 22)], "vision": [(2, 5)]})
        self.assertEqual(groups[("Audio", 1)], {"latent": [(22, 26)], "vision": []})
        self.assertEqual(groups[("Video", 1)], {"latent": [(26, 38)], "vision": [(7, 9)]})

    def test_unmatched_vision_runs_fall_back_to_latents(self):
        segments, refs, tags, _ = layout_fixture()
        tags = tags.clone()
        tags[11:13] = 0
        groups, vision_ok = anchors.reference_groups(segments, refs, tags)
        self.assertFalse(vision_ok)
        self.assertEqual(groups[("Picture", 1)]["vision"], [])

    def test_missing_reference_rows_refuse(self):
        segments, refs, tags, _ = layout_fixture()
        with self.assertRaises(anchors.AnchorLayoutError):
            anchors.reference_groups(segments, refs + [{"kind": "image"}], tags)


class Bias(unittest.TestCase):
    def test_neutral_anchors_build_nothing(self):
        segments, refs, tags, signature = layout_fixture()
        groups, ok = anchors.reference_groups(segments, refs, tags)
        self.assertIsNone(anchors.build_bias(segments, signature, groups, ok, tags, [spec()], 0.0, False))

    def test_strength_lands_on_target_rows_and_binding_on_prompt_rows(self):
        segments, refs, tags, signature = layout_fixture()
        groups, ok = anchors.reference_groups(segments, refs, tags)
        qx, kx = anchors.build_bias(segments, signature, groups, ok, tags,
                                    [spec(strength=2.0, binding=0.25)], 0.0, False)
        self.assertEqual(kx[:, 0].nonzero().flatten().tolist(), [2, 3, 4] + list(range(16, 22)))
        self.assertTrue(torch.allclose(qx[46:54, 0], torch.full((8,), math.log(2.0))))
        self.assertTrue(torch.allclose(qx[38:46, 0], torch.full((8,), math.log(2.0))))
        self.assertAlmostEqual(float(qx[0, 0]), math.log(0.5), places=6)
        self.assertEqual(float(qx[2, 0]), 0.0)
        self.assertEqual(float(qx[16, 0]), 0.0)

    def test_binding_follows_strength(self):
        segments, refs, tags, signature = layout_fixture()
        groups, ok = anchors.reference_groups(segments, refs, tags)
        qx, _ = anchors.build_bias(segments, signature, groups, ok, tags, [spec(strength=0.0)], 0.0, False)
        self.assertEqual(float(qx[0, 0]), anchors.MIN_LOG_STRENGTH)
        self.assertEqual(float(qx[46, 0]), anchors.MIN_LOG_STRENGTH)
        qx, _ = anchors.build_bias(segments, signature, groups, ok, tags, [spec(binding=0.0)], 0.0, False)
        self.assertEqual(float(qx[0, 0]), anchors.MIN_LOG_STRENGTH)
        self.assertEqual(float(qx[46, 0]), 0.0)

    def test_full_at_spreads_strengths_below_one(self):
        segments, refs, tags, signature = layout_fixture()
        groups, ok = anchors.reference_groups(segments, refs, tags)
        qx, _ = anchors.build_bias(segments, signature, groups, ok, tags,
                                   [spec(strength=0.5, binding=0.8)], 0.0, False, full_at=0.25)
        self.assertAlmostEqual(float(qx[46, 0]), math.log(0.125), places=6)
        self.assertAlmostEqual(float(qx[0, 0]), math.log(0.4), places=6)
        qx, _ = anchors.build_bias(segments, signature, groups, ok, tags,
                                   [spec(strength=2.0)], 0.0, False, full_at=0.25)
        self.assertAlmostEqual(float(qx[46, 0]), math.log(2.0), places=6)
        self.assertIsNone(anchors.build_bias(segments, signature, groups, ok, tags, [spec()], 0.0, False, full_at=0.25))

    def test_late_strength_and_clip_window(self):
        segments, refs, tags, signature = layout_fixture()
        groups, ok = anchors.reference_groups(segments, refs, tags)
        qx, _ = anchors.build_bias(segments, signature, groups, ok, tags,
                                   [spec(strength=4.0, late_strength=2.0, clip_start=0.5, outside_strength=0.5)],
                                   0.5, False)
        video = qx[46:54, 0]
        self.assertTrue(torch.allclose(video[:4], torch.full((4,), math.log(0.5))))
        self.assertTrue(torch.allclose(video[4:], torch.full((4,), math.log(3.0))))

    def test_positive_only_skips_negative_branch(self):
        segments, refs, tags, signature = layout_fixture()
        groups, ok = anchors.reference_groups(segments, refs, tags)
        anchor = spec(strength=2.0, branches="positive")
        self.assertIsNone(anchors.build_bias(segments, signature, groups, ok, tags, [anchor], 0.0, True))
        self.assertIsNotNone(anchors.build_bias(segments, signature, groups, ok, tags, [anchor], 0.0, False))

    def test_mask_weights_rows(self):
        mask = torch.zeros(1, 64, 64)
        mask[:, :, :32] = 1.0
        region = anchors.video_region(2, 4, 4, 0.0, 1.0, mask)
        self.assertEqual(region.tolist(), [1.0, 0.0, 1.0, 0.0] * 2)


def dense(q, k, v, qx, kx):
    b, h, s, d = q.shape
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=(qx @ kx.T).to(q.dtype))
    return out.transpose(1, 2).reshape(b, s, h * d)


def comfy_like(q, k, v, heads, skip_reshape=False, skip_output_reshape=False, scale=None, **kwargs):
    assert skip_reshape and skip_output_reshape and q.shape[1] == heads
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


class Attention(unittest.TestCase):
    def setUp(self):
        anchors._disabled.clear()

    def test_both_paths_match_dense_additive_bias(self):
        torch.manual_seed(0)
        b, h, s, d, r = 1, 5, 37, 16, 3
        q, k, v = (torch.randn(b, h, s, d, dtype=torch.float64) for _ in range(3))
        qx = torch.randn(s, r, dtype=torch.float64)
        kx = (torch.rand(s, r) > 0.6).to(torch.float64)
        expected = dense(q, k, v, qx, kx)
        scale = d ** -0.5
        self.assertTrue(torch.allclose(anchors.partitioned_attention(q, k, v, anchors.prepare(qx, kx, q.device), scale), expected, atol=1e-10))
        self.assertTrue(torch.allclose(anchors.widened_attention(q, k, v, anchors.prepare(qx, kx, q.device), scale), expected, atol=1e-10))

    def test_fused_cpu_kernel_path(self):
        torch.manual_seed(3)
        q, k, v = (torch.randn(1, 4, 50, 16) for _ in range(3))
        qx = torch.randn(50, 2)
        kx = (torch.rand(50, 2) > 0.5).float()
        plan = anchors.prepare(qx, kx, q.device)
        out = anchors.biased_attention(q, k, v, plan)
        self.assertEqual(plan["path"], "efficient")
        self.assertTrue(torch.allclose(out, dense(q, k, v, qx, kx), atol=1e-5))

    def test_strength_zero_removes_keys(self):
        torch.manual_seed(4)
        q, k, v = (torch.randn(1, 3, 20, 8, dtype=torch.float64) for _ in range(3))
        qx = torch.full((20, 1), anchors.MIN_LOG_STRENGTH, dtype=torch.float64)
        kx = torch.zeros(20, 1, dtype=torch.float64)
        kx[5:9] = 1.0
        out = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device))
        keep = torch.cat([torch.arange(0, 5), torch.arange(9, 20)])
        removed = F.scaled_dot_product_attention(q, k[:, :, keep], v[:, :, keep])
        self.assertTrue(torch.allclose(out, removed.transpose(1, 2).reshape(1, 20, 24), atol=1e-9))

    def test_integer_strength_equals_duplicated_tokens(self):
        torch.manual_seed(1)
        b, h, s, d = 1, 2, 9, 8
        q, k, v = (torch.randn(b, h, s, d, dtype=torch.float64) for _ in range(3))
        anchored = torch.tensor([6, 7])
        qx = torch.full((s, 1), math.log(3.0), dtype=torch.float64)
        kx = torch.zeros(s, 1, dtype=torch.float64)
        kx[anchored] = 1.0
        out = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device))
        k3 = torch.cat([k] + [k[:, :, anchored]] * 2, dim=2)
        v3 = torch.cat([v] + [v[:, :, anchored]] * 2, dim=2)
        dup = F.scaled_dot_product_attention(q, k3, v3)
        self.assertTrue(torch.allclose(out, dup.transpose(1, 2).reshape(b, s, h * d), atol=1e-10))

    def test_share_keeps_strength_times_natural_share(self):
        torch.manual_seed(5)
        b, h, s, d, t = 1, 3, 24, 8, 0.3
        q, k, v = (torch.randn(b, h, s, d, dtype=torch.float64) for _ in range(3))
        anchored = torch.zeros(s, dtype=torch.bool)
        anchored[4:11] = True
        qx = torch.full((s, 1), math.log(t), dtype=torch.float64)
        kx = anchored.to(torch.float64).unsqueeze(1)
        out = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device, share=True))
        probs = torch.softmax((q @ k.transpose(-1, -2)) * d ** -0.5, dim=-1)
        p = probs[..., anchored].sum(-1, keepdim=True)
        inside = (probs * anchored) @ v / p
        outside = (probs * ~anchored) @ v / (1 - p)
        expected = t * p * inside + (1 - t * p) * outside
        self.assertTrue(torch.allclose(out, expected.transpose(1, 2).reshape(b, s, h * d), atol=1e-10))

    def test_share_matches_multiplier_at_zero_and_above_one(self):
        torch.manual_seed(6)
        q, k, v = (torch.randn(1, 2, 18, 8, dtype=torch.float64) for _ in range(3))
        kx = torch.zeros(18, 1, dtype=torch.float64)
        kx[3:8] = 1.0
        for strength in (0.0, 1.0, 2.5):
            qx = torch.full((18, 1), math.log(max(strength, math.exp(anchors.MIN_LOG_STRENGTH))), dtype=torch.float64)
            share = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device, share=True))
            multiplier = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device))
            self.assertTrue(torch.allclose(share, multiplier, atol=1e-9), strength)

    def test_share_weights_sum_to_one(self):
        torch.manual_seed(7)
        lse = torch.randn(4, 1, 30, 2, dtype=torch.float64)
        bias = torch.log(torch.tensor([1.0, 0.2, 3.0, 0.05], dtype=torch.float64)).view(4, 1, 1, 1).expand(4, 1, 30, 1)
        weights = anchors.merge_weights(lse, bias, True)
        self.assertTrue(torch.allclose(weights.sum(0), torch.ones(1, 30, 2, dtype=torch.float64)))
        natural = torch.softmax(lse, dim=0)
        self.assertTrue(torch.allclose(weights[1], 0.2 * natural[1]))
        self.assertTrue(torch.allclose(weights[3], 0.05 * natural[3]))

    def test_chunked_heads_match_single_pass(self):
        torch.manual_seed(2)
        q, k, v = (torch.randn(1, 6, 21, 16) for _ in range(3))
        qx = torch.randn(21, 2)
        kx = (torch.rand(21, 2) > 0.5).float()
        whole = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device))
        saved = anchors.CHUNK_BYTES
        anchors.CHUNK_BYTES = 1
        try:
            chunked = anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device))
        finally:
            anchors.CHUNK_BYTES = saved
        self.assertTrue(torch.allclose(whole, chunked, atol=1e-6))


    def test_native_decomposition_matches_partition(self):
        torch.manual_seed(8)
        b, h, s, d = 1, 4, 40, 16
        q, k, v = (torch.randn(b, h, s, d, dtype=torch.float64) for _ in range(3))
        kx = torch.zeros(s, 3, dtype=torch.float64)
        kx[3:9, 0] = 1.0
        kx[12:15, 1] = 1.0
        kx[12:15, 2] = 1.0
        kx[20:24, 2] = 1.0
        qx = torch.log(torch.rand(s, 3, dtype=torch.float64) * 3.0)
        qx[:6] = 0.0
        qx[30:33] = 0.0
        scale = d ** -0.5
        for share in (False, True):
            plan = anchors.prepare(qx, kx, q.device, share=share)
            expected = anchors.partitioned_attention(q, k, v, plan, scale)
            out = anchors.decomposed_attention(q, k, v, plan, scale, comfy_like)
            self.assertTrue(torch.allclose(out, expected, atol=1e-10), share)
        self.assertTrue(torch.allclose(anchors.decomposed_attention(q, k, v, anchors.prepare(qx, kx, q.device), scale, comfy_like),
                                       dense(q, k, v, qx, kx), atol=1e-10))

    def test_native_decomposition_chunks_heads(self):
        torch.manual_seed(9)
        q, k, v = (torch.randn(1, 6, 21, 16, dtype=torch.float64) for _ in range(3))
        qx = torch.randn(21, 2, dtype=torch.float64)
        kx = (torch.rand(21, 2) > 0.5).to(torch.float64)
        plan = anchors.prepare(qx, kx, q.device, share=True)
        whole = anchors.decomposed_attention(q, k, v, plan, 0.25, comfy_like)
        saved = anchors.CHUNK_BYTES
        anchors.CHUNK_BYTES = 1
        try:
            chunked = anchors.decomposed_attention(q, k, v, plan, 0.25, comfy_like)
        finally:
            anchors.CHUNK_BYTES = saved
        self.assertTrue(torch.allclose(whole, chunked, atol=1e-12))

    def test_native_decomposition_keeps_half_precision_and_short_key_refusals(self):
        torch.manual_seed(11)
        q, k, v = (torch.randn(1, 2, 30, 16, dtype=torch.bfloat16) for _ in range(3))
        qx = torch.zeros(30, 1)
        qx[12:] = math.log(0.2)
        kx = torch.zeros(30, 1)
        kx[3:7] = 1.0
        calls = []

        def attention_long_keys_only(q, k, v, heads, **kwargs):
            calls.append(k.shape[2])
            if k.shape[2] < q.shape[2]:
                raise ValueError("k needs at least as many rows as q")
            return comfy_like(q, k, v, heads, **kwargs)

        anchors._short_keys_refused.clear()
        plan = anchors.prepare(qx, kx, q.device, share=True)
        out = anchors.decomposed_attention(q, k, v, plan, 0.25, attention_long_keys_only)
        expected = anchors.decomposed_attention(q, k, v, plan, 0.25, comfy_like)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(out.float(), expected.float(), atol=1e-2))
        self.assertIn("attention_long_keys_only", anchors._short_keys_refused)
        before = len(calls)
        anchors.decomposed_attention(q, k, v, plan, 0.25, attention_long_keys_only)
        self.assertTrue(all(n >= 18 for n in calls[before:]))

    def test_backend_kinds(self):
        import functools

        def attention_comfy_kitchen_int8():
            pass

        def attention_comfy_kitchen_sol(tau=1.0):
            pass

        def attention_pytorch():
            pass

        self.assertEqual(anchors.backend_kind(attention_comfy_kitchen_int8), "int8")
        self.assertEqual(anchors.backend_kind(functools.partial(attention_comfy_kitchen_sol, tau=0.5)), "sparse")
        self.assertEqual(anchors.backend_kind(lambda: None), "unknown")
        self.assertEqual(anchors.backend_kind(attention_pytorch), "exact")
        self.assertEqual(anchors.backend_kind(None), "exact")
        self.assertNotEqual(anchors.backend_id(functools.partial(attention_comfy_kitchen_sol, tau=0.5)),
                            anchors.backend_id(functools.partial(attention_comfy_kitchen_sol, tau=1.0)))

    def test_native_backend_runs_on_cpu_and_failure_falls_back(self):
        torch.manual_seed(10)
        q, k, v = (torch.randn(1, 2, 16, 8, dtype=torch.float64) for _ in range(3))
        qx = torch.randn(16, 1, dtype=torch.float64)
        kx = torch.zeros(16, 1, dtype=torch.float64)
        kx[4:8] = 1.0
        plan = anchors.prepare(qx, kx, q.device)
        out = anchors.biased_attention(q, k, v, plan, native=comfy_like, kind="int8")
        self.assertEqual(plan["path"], "native")
        self.assertTrue(torch.allclose(out, dense(q, k, v, qx, kx), atol=1e-10))

        def broken(*args, **kwargs):
            raise RuntimeError("unsupported")

        plan = anchors.prepare(qx, kx, q.device)
        out = anchors.biased_attention(q, k, v, plan, native=broken, kind="int8")
        self.assertEqual(plan["path"], "efficient")
        self.assertIn("native broken", anchors._disabled)
        plan = anchors.prepare(qx, kx, q.device)
        anchors.biased_attention(q, k, v, plan, native=comfy_like, kind="int8")
        self.assertEqual(plan["path"], "native")
        self.assertTrue(torch.allclose(out, dense(q, k, v, qx, kx), atol=1e-10))

    def test_conditioning_rows_end_at_the_target(self):
        segments = [(0, 10, "text"), (10, 30, "ref_img"), (30, 34, "ref_audio"), (34, 40, "audio"), (40, 90, "video")]
        self.assertEqual(anchors.conditioning_rows(segments), 34)
        self.assertEqual(anchors.conditioning_rows(segments[:3] + segments[4:]), 40)

    def test_device_fault_is_raised_and_disables_nothing(self):
        q, k, v = (torch.randn(1, 2, 16, 8, dtype=torch.float64) for _ in range(3))
        qx = torch.randn(16, 1, dtype=torch.float64)
        kx = torch.zeros(16, 1, dtype=torch.float64)
        kx[4:8] = 1.0

        def faulted(*args, **kwargs):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

        with self.assertRaises(RuntimeError):
            anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device), native=faulted, kind="int8")
        self.assertEqual(anchors._disabled, set())

        def triton_faulted(*args, **kwargs):
            raise RuntimeError("Triton Error [CUDA]: an illegal memory access was encountered")

        with self.assertRaises(RuntimeError):
            anchors.biased_attention(q, k, v, anchors.prepare(qx, kx, q.device), native=triton_faulted, kind="int8")
        self.assertEqual(anchors._disabled, set())

    def corrected_case(self, seed, share):
        torch.manual_seed(seed)
        q, k, v = (torch.randn(1, 3, 24, 8, dtype=torch.float64) for _ in range(3))
        qx = torch.randn(24, 2, dtype=torch.float64) * 1.5
        qx[18:] = 0.0
        qx[2, 0] = anchors.MIN_LOG_STRENGTH
        kx = torch.zeros(24, 2, dtype=torch.float64)
        kx[3:8, 0] = 1.0
        kx[10:15, 1] = 1.0
        kx[12:14, 0] = 1.0
        return q, k, v, anchors.prepare(qx, kx, q.device, share=share)

    def test_corrected_path_matches_partition(self):
        def stock(qc, kc, vc, scale):
            return F.scaled_dot_product_attention(qc, kc, vc, scale=scale)

        for seed, share in ((21, False), (22, True), (23, True)):
            q, k, v, plan = self.corrected_case(seed, share)
            scale = q.shape[-1] ** -0.5
            expected = anchors.partitioned_attention(q, k, v, plan, scale)
            self.assertTrue(torch.allclose(anchors.corrected_attention(q, k, v, plan, scale, stock), expected, atol=1e-10))
            plain = stock(q, k, v, scale).transpose(1, 2).reshape(1, 24, -1)
            self.assertTrue(torch.allclose(anchors.corrected_attention(q, k, v, plan, scale, stock)[:, 18:], plain[:, 18:], atol=1e-10))

    def test_patch_runs_first_and_its_failure_falls_back(self):
        q, k, v, plan = self.corrected_case(24, True)
        calls = []

        def stock(qc, kc, vc, scale):
            calls.append(1)
            return F.scaled_dot_product_attention(qc, kc, vc, scale=scale)

        out = anchors.biased_attention(q, k, v, plan, patch=stock)
        self.assertEqual(plan["path"], "patch")
        self.assertTrue(calls)
        self.assertTrue(torch.allclose(out, anchors.partitioned_attention(q, k, v, plan, q.shape[-1] ** -0.5), atol=1e-10))

        def refuses(*args):
            raise ValueError("shape")

        anchors.biased_attention(q, k, v, plan, patch=refuses)
        self.assertEqual(plan["path"], "efficient")

    def spark_case(self, strengths, share, uniform, rows=40, late_key=None):
        torch.manual_seed(31)
        q, k, v = (torch.randn(1, 2, rows, 8, dtype=torch.float64) for _ in range(3))
        qx = torch.zeros(rows, 2, dtype=torch.float64)
        qx[2:6] = 0.4
        qx[12:] = torch.tensor([math.log(s) if s > 0 else anchors.MIN_LOG_STRENGTH for s in strengths], dtype=torch.float64)
        if not uniform:
            qx[30:, 0] = 0.0
        kx = torch.zeros(rows, 2, dtype=torch.float64)
        kx[4:8, 0] = 1.0
        kx[8:12, 1] = 1.0
        if late_key is not None:
            kx[late_key, 1] = 1.0
        return q, k, v, anchors.prepare(qx, kx, q.device, share=share)

    def test_spark_carries_the_bias_as_head_dimensions_in_one_call(self):
        widths = []

        def sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None, topk_ratio=0.0, key_order_from=None):
            widths.append(q.shape[-1])
            return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale).transpose(1, 2)

        anchors._disabled.difference_update({"patch", "widened"})
        cases = (((3.0, 2.0), False, True, {}, "widened"), ((3.0, 0.5), False, True, {}, "widened"), ((3.0, 0.0), False, True, {}, "widened"),
                 ((3.0, 2.0), True, True, {}, "widened"), ((3.0, 2.0), False, False, {}, "widened"),
                 ((3.0, 0.5), True, True, {}, "patch"), ((3.0, 2.0), False, True, {"rows": 200, "late_key": 100}, "patch"))
        with unittest.mock.patch.dict(sys.modules, {"comfy_kitchen": types.SimpleNamespace(sol_attn=sol_attn)}),                 unittest.mock.patch.object(anchors, "spark_available", lambda device, head_dim=128: True):
            stock = anchors.spark_attention(12)
            for strengths, share, uniform, shape, path in cases:
                q, k, v, plan = self.spark_case(strengths, share, uniform, **shape)
                widths.clear()
                out = anchors.biased_attention(q, k, v, plan, patch=stock)
                self.assertEqual(plan["path"], path)
                self.assertTrue(torch.allclose(out, anchors.partitioned_attention(q, k, v, plan, q.shape[-1] ** -0.5), atol=1e-9))
                if path == "widened":
                    self.assertEqual(widths, [64])

    def test_fast_spark_carries_the_bias_as_a_key_bias_at_the_kernel_width(self):
        calls = []

        def sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None, key_bias=None, topk_ratio=0.0, key_order_from=None):
            calls.append((q.shape[-1], key_bias is not None, key_order_from))
            mask = None if key_bias is None else key_bias.to(q.dtype).view(1, 1, 1, -1)
            return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=scale).transpose(1, 2)

        anchors._disabled.difference_update({"patch", "widened", "key bias"})
        cases = (((3.0, 2.0), False, True, "key bias"), ((3.0, 0.5), False, True, "key bias"), ((3.0, 2.0), True, True, "key bias"),
                 ((3.0, 2.0), False, False, "widened"), ((3.0, 0.5), True, True, "patch"))
        kitchen = unittest.mock.patch.dict(sys.modules, {"comfy_kitchen": types.SimpleNamespace(sol_attn=sol_attn)})
        with kitchen, unittest.mock.patch.object(anchors, "spark_available", lambda device, head_dim=128: True):
            stock = anchors.spark_attention(12)
            for strengths, share, uniform, path in cases:
                q, k, v, plan = self.spark_case(strengths, share, uniform)
                calls.clear()
                out = anchors.biased_attention(q, k, v, plan, patch=stock, fast=True)
                self.assertEqual(plan["path"], path)
                self.assertTrue(torch.allclose(out, anchors.partitioned_attention(q, k, v, plan, q.shape[-1] ** -0.5), atol=1e-9))
                if path == "key bias":
                    self.assertEqual(calls, [(8, True, None)])
            q, k, v, plan = self.spark_case((3.0, 2.0), False, True)
            anchors.biased_attention(q, k, v, plan, patch=stock)
            self.assertEqual(plan["path"], "widened")

    def test_spark_keeps_the_kernel_width_where_no_wider_one_fits(self):
        def sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None, topk_ratio=0.0, key_order_from=None):
            self.assertEqual(q.shape[-1], 8)
            return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale).transpose(1, 2)

        anchors._disabled.difference_update({"patch", "widened"})
        with unittest.mock.patch.dict(sys.modules, {"comfy_kitchen": types.SimpleNamespace(sol_attn=sol_attn)}),                 unittest.mock.patch.object(anchors, "spark_available", lambda device, head_dim=128: False):
            q, k, v, plan = self.spark_case((3.0, 2.0), False, True)
            out = anchors.biased_attention(q, k, v, plan, patch=anchors.spark_attention(12))
            self.assertEqual(plan["path"], "patch")
            self.assertTrue(torch.allclose(out, anchors.partitioned_attention(q, k, v, plan, q.shape[-1] ** -0.5), atol=1e-9))

    def test_views_past_int32_offsets_are_copied_for_kernels(self):
        wide = torch.empty_strided((1, 1, 120000, 128), (0, 128, 18432, 1), device="meta")
        self.assertTrue(anchors._kernel_safe(wide).is_contiguous())
        narrow = torch.empty_strided((1, 1, 60000, 128), (0, 128, 18432, 1), device="meta")
        self.assertIs(anchors._kernel_safe(narrow), narrow)


if __name__ == "__main__":
    unittest.main()
