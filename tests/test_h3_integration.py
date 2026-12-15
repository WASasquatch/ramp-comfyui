import importlib
import os
import pathlib
import sys
import types
import unittest
import unittest.mock

import torch
import torch.nn.functional as F

COMFYUI_PATH = os.environ.get("COMFYUI_PATH")
REPO = pathlib.Path(__file__).resolve().parents[1]

if COMFYUI_PATH:
    sys.path.insert(0, COMFYUI_PATH)
    sys.path.insert(0, str(REPO.parent))
    import comfy.model_patcher
    import comfy.ops
    import comfy.patcher_extension
    import comfy.ldm.minimax.model as h3
    from comfy.ldm.minimax.model import MiniMaxH3Model
    package = importlib.import_module(REPO.name)
    nodes = importlib.import_module(REPO.name + ".nodes")


def tiny_model(kind=None, **extra):
    torch.manual_seed(0)
    model = (kind or MiniMaxH3Model)(**extra, hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=4,
                           attention_head_dim=16, ffn_hidden_size=96, text_dim=64, timestep_input_dim=32,
                           time_embed_hidden_size=64, time_embed_dim=32, rope_inv_freq_len=2,
                           dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init)
    for name, p in model.named_parameters():
        if p.dim() == 1 and "norm" in name:
            p.data.fill_(1.0)
        else:
            p.data.normal_(0.0, 0.08)
    model.rope.inv_freq.copy_(torch.tensor([1.0, 0.1]))
    return model.eval().requires_grad_(False)


def inputs():
    g = torch.Generator().manual_seed(1)
    tags = torch.tensor([1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1])
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 4},
            {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0}]
    payload = {"refs": refs, "text_token_tags": tags, "seed": 0, "audio_scale": 1.0,
               "cond_video_latents": [torch.randn(1, 24, 1, 4, 4, generator=g), torch.randn(1, 24, 2, 4, 4, generator=g)]}
    x = [torch.randn(1, 24, 2, 4, 4, generator=g), torch.randn(1, 32, 2, 3, generator=g)]
    context = torch.randn(1, tags.numel(), 64, generator=g)
    return x, context, payload


def image_inputs():
    g = torch.Generator().manual_seed(2)
    tags = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1])
    payload = {"refs": [{"kind": "image", "latent_h": 4, "latent_w": 4}], "text_token_tags": tags, "seed": 0,
               "cond_video_latents": [torch.randn(1, 24, 1, 4, 4, generator=g)]}
    return torch.randn(1, 24, 1, 4, 4, generator=g), torch.randn(1, tags.numel(), 64, generator=g), payload


def spec(**overrides):
    base = {"reference": "Picture", "index": 1, "strength": 1.0, "late_strength": 1.0, "binding": 1.0,
            "body": "both", "clip_start": 0.0, "clip_end": 1.0, "outside_strength": 1.0, "mask": None}
    base.update(overrides)
    return base


if COMFYUI_PATH:
    class DenseBias(nodes.AnchorAttention):
        def container_function(self, *args, **kwargs):
            q = args[0].peek()
            bias = self._plan(kwargs["transformer_options"], q.shape[-2], q.device)
            if bias is None:
                return self._passthrough(args, kwargs)
            q, k, v = (c.take() for c in args[:3])
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=(bias["qx"] @ bias["kx"].T).to(q.dtype))
            return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


@unittest.skipUnless(COMFYUI_PATH, "set COMFYUI_PATH to a ComfyUI checkout with MiniMax H3")
class H3Forward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        holder = torch.nn.Module()
        holder.diffusion_model = cls.model
        cls.patcher = comfy.model_patcher.ModelPatcher(holder, torch.device("cpu"), torch.device("cpu"))

    def run_model(self, anchors=None, branches="both", override=None, cond_or_uncond=(0,), scale="share", later=None, blocks_replace=None, sparse="accurate"):
        x, context, payload = inputs()
        transformer_options = {"cond_or_uncond": list(cond_or_uncond)}
        if blocks_replace is not None:
            transformer_options["patches_replace"] = {"dit": dict(blocks_replace)}
        if anchors is not None:
            patched = nodes.WASApplyRamp().apply(self.patcher, anchors, branches, scale, 0.25, sparse)[0]
            transformer_options.update(patched.model_options["transformer_options"])
            transformer_options["wrappers"] = patched.wrappers
            if override is not None:
                current = transformer_options["optimized_attention_override"]
                replacement = override(current.anchors, scale=current.scale, full_at=current.full_at)
                transformer_options["optimized_attention_override"] = replacement
                kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
                transformer_options["wrappers"] = {**patched.wrappers, kind: {nodes.WRAPPER_KEY: [replacement.wrapper]}}
        if later is not None:
            transformer_options["optimized_attention_override"] = later
        with torch.inference_mode():
            return self.model(x, torch.tensor([500.0]), context, transformer_options=transformer_options,
                              minimax_payload=payload)

    def assertSame(self, a, b):
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(a, b)))

    def assertClose(self, a, b, atol=1e-5):
        self.assertTrue(all(torch.allclose(p, q, atol=atol) for p, q in zip(a, b)))

    def assertDiffers(self, a, b):
        self.assertTrue(any((p - q).abs().max() > 1e-4 for p, q in zip(a, b)))

    def test_neutral_anchors_are_bit_identical_to_stock(self):
        self.assertSame(self.run_model(), self.run_model([spec()]))

    def test_active_anchors_match_dense_bias_reference(self):
        anchors = [spec(reference="Video", strength=2.5, binding=0.4), spec(strength=0.3, body="latent")]
        self.assertClose(self.run_model(anchors, scale="multiplier"), self.run_model(anchors, override=DenseBias))

    def test_share_scale_differs_from_multiplier_below_one(self):
        anchors = [spec(strength=0.3)]
        self.assertDiffers(self.run_model(anchors), self.run_model(anchors, scale="multiplier"))
        boosted = [spec(strength=2.5)]
        self.assertClose(self.run_model(boosted), self.run_model(boosted, scale="multiplier"))

    def test_sparse_mode_reaches_the_attention_and_leaves_dense_steps_alone(self):
        boosted = [spec(strength=2.5)]
        self.assertClose(self.run_model(boosted), self.run_model(boosted, sparse="fast"))
        fast = nodes.WASApplyRamp().apply(self.patcher, boosted, "both", "share", 0.25, "fast")[0]
        self.assertTrue(fast.model_options["transformer_options"]["optimized_attention_override"].fast)
        plain = nodes.WASApplyRamp().apply(self.patcher, boosted, "both")[0]
        self.assertFalse(plain.model_options["transformer_options"]["optimized_attention_override"].fast)
        self.assertEqual(nodes.WASApplyRamp.INPUT_TYPES()["optional"]["sparse"][0], ["accurate", "fast"])

    def test_strength_changes_the_prediction(self):
        self.assertDiffers(self.run_model(), self.run_model([spec(strength=0.0)]))
        self.assertDiffers(self.run_model(), self.run_model([spec(reference="Video", binding=3.0)]))

    def test_positive_only_leaves_negative_branch_stock(self):
        negative = self.run_model([spec(strength=3.0)], branches="positive", cond_or_uncond=(1,))
        self.assertSame(self.run_model(cond_or_uncond=(1,)), negative)

    def test_unattached_reference_is_skipped(self):
        self.assertSame(self.run_model(), self.run_model([spec(index=4, strength=3.0)]))

    def zero_attention(self, h, rope_freqs=None, transformer_options={}):
        if isinstance(h, list):
            h = h.pop()
        return torch.zeros_like(h)

    def spark_like_blocks(self):
        def patch(args, extra):
            return extra["original_block"]({**args, "attention": self.zero_attention})
        return {("double_block", i): patch for i in range(len(self.model.blocks))}

    def test_block_patch_attention_steps_aside_on_anchored_steps(self):
        anchors = [spec(strength=0.3)]
        self.assertClose(self.run_model(anchors), self.run_model(anchors, blocks_replace=self.spark_like_blocks()))
        self.assertSame(self.run_model(blocks_replace=self.spark_like_blocks()),
                        self.run_model([spec()], blocks_replace=self.spark_like_blocks()))
        self.assertDiffers(self.run_model(), self.run_model(blocks_replace=self.spark_like_blocks()))

    def fake_spark(self, prefixes):
        def spark(prefix):
            prefixes.append(prefix)

            def stock(q, k, v, scale):
                return F.scaled_dot_product_attention(q, k, v, scale=scale)

            stock.label = "fake spark"
            return stock

        return spark

    def test_block_patch_attention_runs_spark_on_long_sequences(self):
        prefixes = []
        anchors = [spec(strength=0.3)]
        expected = self.run_model(anchors)
        with unittest.mock.patch.object(nodes, "spark_available", lambda device, head_dim=128: True),                 unittest.mock.patch.object(nodes, "spark_attention", self.fake_spark(prefixes)):
            self.assertClose(expected, self.run_model(anchors, blocks_replace=self.spark_like_blocks()))
            self.assertFalse(prefixes)
            with unittest.mock.patch.object(nodes, "SPARK_MIN_TOKENS", 1):
                self.assertClose(expected, self.run_model(anchors, blocks_replace=self.spark_like_blocks()))
                self.assertTrue(prefixes)
                self.assertEqual(len(set(prefixes)), 1)
                prefixes.clear()
                self.assertSame(self.run_model(blocks_replace=self.spark_like_blocks()),
                                self.run_model([spec()], blocks_replace=self.spark_like_blocks()))
                self.assertFalse(prefixes)

    def test_attention_patch_alone_steps_aside_on_anchored_steps(self):
        prefixes, calls = [], []

        def later(func, *args, **kwargs):
            calls.append(1)
            return func(*args, **kwargs)

        anchors = [spec(strength=0.3)]
        expected = self.run_model(anchors)
        with unittest.mock.patch.object(nodes, "SPARK_MIN_TOKENS", 1),                 unittest.mock.patch.object(nodes, "spark_available", lambda device, head_dim=128: True),                 unittest.mock.patch.object(nodes, "spark_attention", self.fake_spark(prefixes)):
            self.assertClose(expected, self.run_model(anchors, later=later))
        self.assertFalse(prefixes)
        self.assertFalse(calls)

    def test_spark_runs_only_for_sparse_attention_on_long_sequences(self):
        def attention_comfy_kitchen_sol():
            pass

        def attention_pytorch():
            pass

        attention = nodes.AnchorAttention([spec(strength=2.0)])
        layout = types.SimpleNamespace(segments=[(0, 10, "text"), (10, 20, "ref_img"), (20, 30000, "video")])
        long, short = torch.empty(1, 1, 30000, 8, device="meta"), torch.empty(1, 1, 300, 8, device="meta")
        block = {"transformer_options": {"minimax_h3_layout": layout, nodes.SPARSE_KEY: True}}
        plain = {"transformer_options": {"minimax_h3_layout": layout}}
        with unittest.mock.patch.object(nodes, "spark_attention", lambda prefix: prefix):
            with unittest.mock.patch.object(nodes, "spark_available", lambda device, head_dim=128: True):
                self.assertEqual(attention._spark(attention_pytorch, block, long), 20)
                self.assertIsNone(attention._spark(attention_pytorch, block, short))
                self.assertIsNone(attention._spark(attention_pytorch, plain, long))
                self.assertEqual(attention._spark(attention_comfy_kitchen_sol, plain, long), 20)
                self.assertIsNone(attention._spark(attention_comfy_kitchen_sol, {"transformer_options": {}}, long))
            with unittest.mock.patch.object(nodes, "spark_available", lambda device, head_dim=128: False):
                self.assertIsNone(attention._spark(attention_pytorch, block, long))

    def patch_forwards(self, forward):
        for block in self.model.blocks:
            block.attn.forward = types.MethodType(forward, block.attn)

    def unpatch_forwards(self):
        for block in self.model.blocks:
            vars(block.attn).pop("forward", None)

    def test_own_attention_forward_steps_aside_on_anchored_steps(self):
        anchors = [spec(strength=0.3)]
        expected = self.run_model(anchors)
        self.addCleanup(self.unpatch_forwards)
        self.patch_forwards(lambda attn, h, rope_freqs=None, transformer_options={}: self.zero_attention(h))
        self.assertClose(expected, self.run_model(anchors))
        self.assertSame(self.run_model(), self.run_model([spec()]))
        self.assertDiffers(expected, self.run_model([spec()]))

    def test_forward_through_comfy_attention_is_kept(self):
        calls = []
        stock = type(self.model.blocks[0].attn).forward

        def forward(attn, h, rope_freqs=None, transformer_options={}):
            calls.append(1)
            return stock(attn, h, rope_freqs=rope_freqs, transformer_options=transformer_options)

        forward._uses_optimized_attention = True
        anchors = [spec(strength=0.3)]
        expected = self.run_model(anchors)
        self.addCleanup(self.unpatch_forwards)
        self.patch_forwards(forward)
        self.assertClose(expected, self.run_model(anchors))
        self.assertTrue(calls)

    def test_override_set_after_apply_runs_behind_ramp(self):
        calls = []

        def later(func, *args, **kwargs):
            calls.append(1)
            return func(*args, **kwargs)

        anchors = [spec(strength=0.3)]
        self.assertClose(self.run_model(anchors), self.run_model(anchors, later=later))
        self.assertSame(self.run_model(), self.run_model([spec()], later=later))
        self.assertTrue(calls)

    def test_rejects_other_models(self):
        holder = torch.nn.Module()
        holder.diffusion_model = torch.nn.Linear(2, 2)
        other = comfy.model_patcher.ModelPatcher(holder, torch.device("cpu"), torch.device("cpu"))
        with self.assertRaises(ValueError):
            nodes.WASApplyRamp().apply(other, [spec()], "both")


@unittest.skipUnless(COMFYUI_PATH and hasattr(h3, "MiniMaxH3ImageModel"), "needs a ComfyUI with the MiniMax H3 image model")
class H3ImageForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model(h3.MiniMaxH3ImageModel, pdd_sigmas=[1.0, 0.0])
        holder = torch.nn.Module()
        holder.diffusion_model = cls.model
        cls.patcher = comfy.model_patcher.ModelPatcher(holder, torch.device("cpu"), torch.device("cpu"))

    def run_model(self, anchors=None, dense=False):
        x, context, payload = image_inputs()
        transformer_options = {"cond_or_uncond": [0]}
        if anchors is not None:
            patched = nodes.WASApplyRamp().apply(self.patcher, anchors, "both", "multiplier")[0]
            transformer_options.update(patched.model_options["transformer_options"])
            transformer_options["wrappers"] = patched.wrappers
            if dense:
                current = transformer_options["optimized_attention_override"]
                replacement = DenseBias(current.anchors, scale=current.scale, full_at=current.full_at)
                transformer_options["optimized_attention_override"] = replacement
                kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
                transformer_options["wrappers"] = {**patched.wrappers, kind: {nodes.WRAPPER_KEY: [replacement.wrapper]}}
        with torch.inference_mode():
            return self.model(x, torch.tensor([500.0]), context, transformer_options=transformer_options, minimax_payload=payload)

    def test_the_image_model_is_anchored_like_the_video_model(self):
        stock = self.run_model()
        self.assertTrue(torch.equal(stock, self.run_model([spec()])))
        anchors = [spec(strength=2.5, binding=0.4)]
        anchored = self.run_model(anchors)
        self.assertGreater(float((anchored - stock).abs().max()), 1e-4)
        self.assertTrue(torch.allclose(anchored, self.run_model(anchors, dense=True), atol=1e-5))
        self.assertGreater(float((self.run_model([spec(strength=0.0)]) - stock).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
