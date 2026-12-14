import contextlib
import logging

import comfy.ldm.modules.attention as comfy_attention
import comfy.patcher_extension

from .anchors import (
    BODIES,
    BRANCHES,
    REFERENCE_KINDS,
    SCALES,
    SPARK_KEEP,
    SPARK_MIN_TOKENS,
    AnchorLayoutError,
    backend_id,
    backend_kind,
    biased_attention,
    build_bias,
    conditioning_rows,
    prepare,
    reference_groups,
    sampling_progress,
    spark_attention,
    spark_available,
    spark_key_bias,
)

CONTEXT_KEY = "was_ramp"
WRAPPER_KEY = "was_ramp"
SPARSE_KEY = "was_ramp_sparse_block"
RAMP_TYPE = "RAMP_REFERENCES"

log = logging.getLogger("was_ramp")


def _outside_allocation_graph():
    try:
        import comfy.model_prefetch
        return comfy.model_prefetch.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def _is_h3(model):
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError:
        return False
    return isinstance(getattr(model.model, "diffusion_model", None), MiniMaxH3Model)


def _computes_own_attention(attn):
    forward = vars(attn).get("forward")
    return forward is not None and not getattr(forward, "_uses_optimized_attention", False)


def _stock_attention(attn):
    forward = type(attn).forward

    def run(h, rope_freqs=None, transformer_options={}):
        if isinstance(h, list):
            h = h.pop()
        return forward(attn, h, rope_freqs=rope_freqs, transformer_options=transformer_options)

    return run


class AnchorAttention:
    def __init__(self, anchors, previous=None, scale="share", full_at=1.0):
        self.anchors = list(anchors)
        self.previous = previous
        self.scale = scale
        self.full_at = float(full_at)
        self._reported = set()

    def _report(self, key, message, *fmt):
        if key not in self._reported:
            self._reported.add(key)
            log.warning(message, *fmt)

    def wrapper(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        model = executor.class_obj
        state = {"payload": kwargs.get("minimax_payload") or {}, "model": model}
        saved = {key: transformer_options[key] for key in ("optimized_attention_override", "patches_replace") if key in transformer_options}
        override = transformer_options.get("optimized_attention_override")
        if override is not self:
            if override is not None and getattr(override, "previous", None) is not self:
                state["previous"] = override
                self._report(("override",), "RAMP: a node after Apply RAMP replaced the attention patch; RAMP runs in front of it.")
            transformer_options["optimized_attention_override"] = self
        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            replace = dict(transformer_options.get("patches_replace") or {})
            dit = dict(replace.get("dit") or {})
            for index, block in enumerate(blocks):
                dit[("double_block", index)] = self._block_patch(block, dit.get(("double_block", index)))
            replace["dit"] = dit
            transformer_options["patches_replace"] = replace
        transformer_options[CONTEXT_KEY] = state
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            for key in ("optimized_attention_override", "patches_replace"):
                if key in saved:
                    transformer_options[key] = saved[key]
                else:
                    transformer_options.pop(key, None)
            state = transformer_options.pop(CONTEXT_KEY, None)
            if state is not None:
                with _outside_allocation_graph():
                    state.clear()
                    del state

    def _block_patch(self, block, previous):
        def patch(args, extra):
            options = args.get("transformer_options") or {}
            layout = args.get("layout") or options.get("minimax_h3_layout")
            if layout is None or self._plan(options, layout.seq_len, args["img"].device) is None:
                return previous(args, extra) if previous is not None else extra["original_block"](args)
            attention = None
            if _computes_own_attention(block.attn):
                attention = _stock_attention(block.attn)
                self._report(("own attention",), "RAMP: an attention patch computes attention itself; anchored steps run the model's own attention.")
            original = extra["original_block"]

            def run(inner):
                if inner.get("attention") is not None:
                    inner = {**inner, "transformer_options": {**(inner.get("transformer_options") or {}), SPARSE_KEY: True}}
                    if spark_available(args["img"].device):
                        self._report(("block attention",), "RAMP: a block patch brings its own attention; anchored steps run Spark-Attn through comfy-kitchen, %d%% of key blocks exact.", round(SPARK_KEEP * 100))
                    else:
                        self._report(("block attention",), "RAMP: a block patch brings its own attention; anchored steps run the model's own attention.")
                return original({**inner, "attention": attention})

            return previous(args, {**extra, "original_block": run}) if previous is not None else run(args)

        return patch

    def _previous(self, kwargs):
        context = (kwargs.get("transformer_options") or {}).get(CONTEXT_KEY)
        if context is not None and "previous" in context:
            return context["previous"]
        return self.previous

    def _plan(self, transformer_options, seq_len, device):
        context = transformer_options.get(CONTEXT_KEY)
        layout = transformer_options.get("minimax_h3_layout")
        if context is not None and layout is None:
            self._report(("no layout",), "RAMP: this ComfyUI does not share H3's sequence layout with attention patches; update to v0.35.0 or newer. Anchors skipped.")
        if context is None or layout is None or layout.seq_len != seq_len:
            return None
        cache = context.setdefault("plans", {})
        uncond = 1 in (transformer_options.get("cond_or_uncond") or ())
        progress = sampling_progress(transformer_options)
        key = (id(layout), progress, uncond)
        if key in cache:
            return cache[key]
        payload = context["payload"]
        tags = payload.get("text_token_tags")
        try:
            groups, vision_ok = reference_groups(layout.segments, payload.get("refs"), tags)
        except AnchorLayoutError as error:
            self._report(("layout", layout.signature), "RAMP: %s; anchors skipped.", error)
            cache[key] = None
            return None
        for spec in self.anchors:
            if (spec["reference"], spec["index"]) not in groups:
                self._report(("missing", spec["reference"], spec["index"]),
                             "RAMP: <%s %d> is not attached; that anchor is skipped.",
                             spec["reference"], spec["index"])
        if not vision_ok and any(spec["body"] != "latent" for spec in self.anchors):
            self._report(("vision", layout.signature),
                         "RAMP: the prompt's vision tokens could not be matched to references; anchors act on reference latents only.")
        bias = build_bias(layout.segments, layout.signature, groups, vision_ok, tags, self.anchors, progress, uncond, self.full_at)
        plan = None
        if bias is not None:
            with _outside_allocation_graph():
                plan = prepare(bias[0], bias[1], device, share=self.scale == "share")
                spark_key_bias(plan, conditioning_rows(layout.segments))
        cache[key] = plan
        return plan

    def _preferred(self, transformer_options):
        context = transformer_options.get(CONTEXT_KEY)
        index = transformer_options.get("block_index")
        if context is None or index is None:
            return None
        blocks = getattr(context["model"], "blocks", None)
        if blocks is None or index >= len(blocks):
            return None
        preferred = getattr(getattr(blocks[index], "attn", None), "comfy_attention", None)
        return getattr(preferred, "function", None)

    def _passthrough(self, args, kwargs):
        previous = self._previous(kwargs)
        if previous is not None:
            if hasattr(previous, "container_function"):
                return previous.container_function(*args, **kwargs)
            tensors = tuple(c.take() for c in args[:3]) + tuple(args[3:])
            return previous(comfy_attention.optimized_attention, *tensors, **kwargs)
        preferred = self._preferred(kwargs.get("transformer_options") or {})
        if preferred is not None:
            return preferred(*args, **kwargs)
        return comfy_attention.optimized_attention(*args, **kwargs)

    def _active_plan(self, q, kwargs):
        if q.dim() != 4 or not kwargs.get("skip_reshape") or kwargs.get("mask") is not None:
            return None
        return self._plan(kwargs.get("transformer_options") or {}, q.shape[-2], q.device)

    def _patch(self, native, kwargs, q):
        previous = self._previous(kwargs)
        options = kwargs.get("transformer_options") or {}
        layout = options.get("minimax_h3_layout")
        long = q.shape[2] >= SPARK_MIN_TOKENS
        if layout is not None and (options.get(SPARSE_KEY) or (previous is not None and long)) and spark_available(q.device, q.shape[-1]):
            return spark_attention(conditioning_rows(layout.segments))
        if previous is None or not long:
            return None

        def call(q, k, v, scale):
            extra = {"skip_reshape": True, "skip_output_reshape": True, "transformer_options": options, "scale": scale, "_inside_attn_wrapper": True}
            if hasattr(previous, "container_function"):
                container = comfy_attention.AttentionTensorContainer
                return previous.container_function(container(q), container(k), container(v), q.shape[1], **extra)
            return previous(native, q, k, v, q.shape[1], **extra)

        return call

    def _biased(self, q, k, v, plan, native, kwargs):
        patch = self._patch(native, kwargs, q)
        out = biased_attention(q, k, v, plan, native=native, kind=backend_kind(native), patch=patch)
        through = plan.get("path")
        if through in ("patch", "key bias"):
            through = getattr(patch, "label", "the attention patch's own kernel") + (", anchors as a key bias" if through == "key bias" else "")
        report = ("path", through, backend_id(native))
        if report not in self._reported:
            self._reported.add(report)
            log.info("RAMP: attention through %s, ComfyUI's attention %s.", through, report[2])
        return out

    def container_function(self, *args, **kwargs):
        plan = self._active_plan(args[0].peek(), kwargs)
        if plan is None:
            return self._passthrough(args, kwargs)
        q, k, v = (c.take() for c in args[:3])
        native = self._preferred(kwargs.get("transformer_options") or {}) or comfy_attention.optimized_attention
        return self._biased(q, k, v, plan, native, kwargs)

    def __call__(self, func, *args, **kwargs):
        plan = self._active_plan(args[0], kwargs)
        if plan is None:
            previous = self._previous(kwargs)
            if previous is not None:
                return previous(func, *args, **kwargs)
            return func(*args, **kwargs)
        return self._biased(args[0], args[1], args[2], plan, func, kwargs)


class WASRampReference:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference": (list(REFERENCE_KINDS), {"tooltip": "The tag the References node gives it: <Picture i>, <Video k> or <Audio j>."}),
                "index": ("INT", {"default": 1, "min": 1, "max": 16}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.01,
                                       "tooltip": "How much the generated video attends to this reference. 2.0 counts its tokens twice, 0.0 hides it."}),
                "late_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.01,
                                            "tooltip": "Strength on the last step, blended linearly from strength over sampling."}),
                "binding": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.01,
                                      "tooltip": "How much the prompt's words attend to this reference, relative to strength. 1 follows strength, 0 cuts the prompt's link to it."}),
                "body": (list(BODIES), {"tooltip": "latent: the VAE-encoded reference rows. vision: the reference as the text encoder saw it."}),
                "clip_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "clip_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "outside_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.01,
                                               "tooltip": "Strength outside the clip window and the mask."}),
            },
            "optional": {
                "ramp": (RAMP_TYPE,),
                "mask": ("MASK", {"tooltip": "Where in the frame strength applies. A batch spreads over the clip."}),
            },
        }

    RETURN_TYPES = (RAMP_TYPE,)
    RETURN_NAMES = ("ramp",)
    FUNCTION = "anchor"
    CATEGORY = "WAS RAMP"

    def anchor(self, reference, index, strength, late_strength, binding, body, clip_start, clip_end,
               outside_strength, ramp=None, mask=None):
        spec = {
            "reference": reference,
            "index": int(index),
            "strength": float(strength),
            "late_strength": float(late_strength),
            "binding": float(binding),
            "body": body,
            "clip_start": float(min(clip_start, clip_end)),
            "clip_end": float(max(clip_start, clip_end)),
            "outside_strength": float(outside_strength),
            "mask": None if mask is None else mask.detach().cpu(),
        }
        return (list(ramp or []) + [spec],)


class WASApplyRamp:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "ramp": (RAMP_TYPE,),
                "branches": (list(BRANCHES), {"tooltip": "positive leaves the negative prompt's references untouched."}),
                "scale": (list(SCALES), {"tooltip": "share: strength below 1 is the fraction of the reference's own attention kept. multiplier: strength multiplies its attention weight, like repeating its tokens."}),
                "full_at": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01,
                                      "tooltip": "Where a reference reads as fully present. Strengths below 1 spread over 0 to this value; 1 is stock."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "WAS RAMP"

    def apply(self, model, ramp, branches, scale="share", full_at=0.25):
        if not _is_h3(model):
            raise ValueError("Apply RAMP needs a MiniMax H3 model.")
        specs = [dict(spec, branches=branches) for spec in ramp]
        patched = model.clone()
        transformer_options = dict(patched.model_options.get("transformer_options", {}))
        previous = transformer_options.get("optimized_attention_override")
        if isinstance(previous, AnchorAttention):
            specs = previous.anchors + specs
            previous = previous.previous
        attention = AnchorAttention(specs, previous, scale, full_at)
        transformer_options["optimized_attention_override"] = attention
        patched.model_options["transformer_options"] = transformer_options
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, attention.wrapper)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "WASRampReference": WASRampReference,
    "WASApplyRamp": WASApplyRamp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WASRampReference": "RAMP Reference (H3)",
    "WASApplyRamp": "Apply RAMP (H3)",
}
