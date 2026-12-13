import contextlib
import logging

import comfy.ldm.modules.attention as comfy_attention
import comfy.patcher_extension

from .anchors import (
    BODIES,
    BRANCHES,
    REFERENCE_KINDS,
    SCALES,
    AnchorLayoutError,
    backend_id,
    backend_kind,
    biased_attention,
    build_bias,
    prepare,
    reference_groups,
    sampling_progress,
)

CONTEXT_KEY = "was_ramp"
WRAPPER_KEY = "was_ramp"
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


def _payload_wrapper(executor, x, timestep, context, transformer_options, *args, **kwargs):
    transformer_options[CONTEXT_KEY] = {
        "payload": kwargs.get("minimax_payload") or {},
        "model": executor.class_obj,
    }
    try:
        return executor(x, timestep, context, transformer_options, *args, **kwargs)
    finally:
        state = transformer_options.pop(CONTEXT_KEY, None)
        if state is not None:
            with _outside_allocation_graph():
                state.clear()
                del state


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

    def _plan(self, transformer_options, seq_len, device):
        context = transformer_options.get(CONTEXT_KEY)
        layout = transformer_options.get("minimax_h3_layout")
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
        if self.previous is not None:
            if hasattr(self.previous, "container_function"):
                return self.previous.container_function(*args, **kwargs)
            tensors = tuple(c.take() for c in args[:3]) + tuple(args[3:])
            return self.previous(comfy_attention.optimized_attention, *tensors, **kwargs)
        preferred = self._preferred(kwargs.get("transformer_options") or {})
        if preferred is not None:
            return preferred(*args, **kwargs)
        return comfy_attention.optimized_attention(*args, **kwargs)

    def _active_plan(self, q, kwargs):
        if q.dim() != 4 or not kwargs.get("skip_reshape") or kwargs.get("mask") is not None:
            return None
        return self._plan(kwargs.get("transformer_options") or {}, q.shape[-2], q.device)

    def _biased(self, q, k, v, plan, native):
        out = biased_attention(q, k, v, plan, native=native, kind=backend_kind(native))
        report = ("path", plan.get("path"), backend_id(native))
        if report not in self._reported:
            self._reported.add(report)
            log.info("RAMP: attention through %s, ComfyUI's attention %s.", report[1], report[2])
        return out

    def container_function(self, *args, **kwargs):
        plan = self._active_plan(args[0].peek(), kwargs)
        if plan is None:
            return self._passthrough(args, kwargs)
        q, k, v = (c.take() for c in args[:3])
        native = self._preferred(kwargs.get("transformer_options") or {}) or comfy_attention.optimized_attention
        return self._biased(q, k, v, plan, native)

    def __call__(self, func, *args, **kwargs):
        plan = self._active_plan(args[0], kwargs)
        if plan is None:
            if self.previous is not None:
                return self.previous(func, *args, **kwargs)
            return func(*args, **kwargs)
        return self._biased(args[0], args[1], args[2], plan, func)


class WASRampReference:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference": (list(REFERENCE_KINDS), {"tooltip": "The tag the References node gives it: <Picture i>, <Video k> or <Audio j>."}),
                "index": ("INT", {"default": 1, "min": 1, "max": 16}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.01,
                                       "tooltip": "How much the generated video attends to this reference. 2.0 counts its tokens twice, 0.0 hides it."}),
                "late_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.01,
                                            "tooltip": "Strength on the last step, blended linearly from strength over sampling."}),
                "binding": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.01,
                                      "tooltip": "How much the prompt's words attend to this reference, relative to strength. 1 follows strength, 0 cuts the prompt's link to it."}),
                "body": (list(BODIES), {"tooltip": "latent: the VAE-encoded reference rows. vision: the reference as the text encoder saw it."}),
                "clip_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "clip_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "outside_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.01,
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
        transformer_options["optimized_attention_override"] = AnchorAttention(specs, previous, scale, full_at)
        patched.model_options["transformer_options"] = transformer_options
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _payload_wrapper)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "WASRampReference": WASRampReference,
    "WASApplyRamp": WASApplyRamp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WASRampReference": "RAMP Reference (H3)",
    "WASApplyRamp": "Apply RAMP (H3)",
}
