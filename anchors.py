import functools
import importlib.util
import logging
import math

import torch
import torch.nn.functional as F

log = logging.getLogger("was_ramp")

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
QWEN_FRAME_STRIDE = 12
MIN_LOG_STRENGTH = -30.0
REFERENCE_KINDS = ("Picture", "Video", "Audio")
BODIES = ("both", "latent", "vision")
BRANCHES = ("both", "positive")
SCALES = ("share", "multiplier")
SPARSE_MODES = ("accurate", "fast")
CHUNK_BYTES = 512 * 1024 * 1024
INT32_SPAN = 2 ** 31 - 1
PATCH_CHUNK_BYTES = 4 * CHUNK_BYTES
SPARK_KEEP = 0.2
SPARK_BLOCK = 64
SPARK_MIN_TOKENS = 12288
SPARK_WIDTHS = (64, 96, 128, 256)
TARGET_KINDS = ("audio", "video")


class AnchorLayoutError(ValueError):
    pass


def video_pixel_frames(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def video_vision_runs(latent_t):
    qwen_frames = -(-video_pixel_frames(latent_t) // QWEN_FRAME_STRIDE)
    return -(-qwen_frames // 2)


def vision_runs(tags, text_len):
    if tags is None:
        return []
    values = tags.reshape(-1)[:text_len].tolist()
    runs = []
    start = None
    for i, value in enumerate(values):
        if value == 0 and start is None:
            start = i
        elif value != 0 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def text_query_rows(tags, text_len):
    if tags is None:
        return torch.ones(text_len, dtype=torch.bool)
    flat = tags.reshape(-1)[:text_len]
    rows = torch.zeros(text_len, dtype=torch.bool)
    rows[:flat.shape[0]] = flat != 0
    return rows


def reference_groups(segments, refs, tags):
    """(kind, ordinal) -> {"latent": [(start, stop)], "vision": [(start, stop)]}, in the numbering the References node prints as <Picture i>, <Video k>, <Audio j>."""
    text_len = next((b - a for a, b, kind in segments if kind == "text"), 0)
    ref_segments = [(a, b, kind) for a, b, kind in segments if kind in ("ref_img", "ref_audio")]
    groups = {}
    expected = []
    counters = {kind: 0 for kind in REFERENCE_KINDS}
    cursor = 0

    def take(kind):
        nonlocal cursor
        if cursor >= len(ref_segments) or ref_segments[cursor][2] != kind:
            raise AnchorLayoutError("reference rows do not match the conditioning's references")
        a, b, _ = ref_segments[cursor]
        cursor += 1
        return (a, b)

    def add(kind):
        counters[kind] += 1
        key = (kind, counters[kind])
        groups[key] = {"latent": [], "vision": []}
        return key

    for blk in refs or ():
        kind = blk.get("kind")
        audio_t = int(blk.get("ref_audio_t", 0) or 0)
        if kind == "image":
            key = add("Picture")
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, 1))
        elif kind == "audio":
            key = add("Audio")
            if audio_t > 0:
                groups[key]["latent"].append(take("ref_audio"))
        elif kind in ("video", "video_audio"):
            if audio_t > 0:
                key = add("Audio")
                groups[key]["latent"].append(take("ref_audio"))
            key = add("Video")
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, video_vision_runs(int(blk["latent_t"]))))
        else:
            raise AnchorLayoutError(f"unknown reference kind {kind!r}")
    if cursor != len(ref_segments):
        raise AnchorLayoutError("reference rows do not match the conditioning's references")

    runs = vision_runs(tags, text_len)
    vision_ok = len(runs) == sum(n for _, n in expected)
    if vision_ok:
        i = 0
        for key, n in expected:
            groups[key]["vision"].extend(runs[i:i + n])
            i += n
    return groups, vision_ok


def target_segment(segments, kind):
    return next(((a, b) for a, b, k in segments if k == kind), None)


def _frame_fractions(latent_t):
    spans = torch.tensor([FRAME_PER_TOKEN[k % 5] for k in range(latent_t)], dtype=torch.float32)
    starts = torch.cat([torch.zeros(1), spans.cumsum(0)[:-1]])
    return (starts + spans / 2.0) / spans.sum()


def _window(fractions, start, stop):
    return ((fractions >= start) & (fractions <= stop)).to(torch.float32)


def video_region(latent_t, lat_h, lat_w, clip_start, clip_end, mask):
    grid_h, grid_w = lat_h // 2, lat_w // 2
    fractions = _frame_fractions(latent_t)
    window = _window(fractions, clip_start, clip_end)
    if mask is None:
        return window[:, None].expand(latent_t, grid_h * grid_w).reshape(-1)
    m = mask.to(torch.float32)
    if m.dim() == 2:
        m = m[None]
    m = F.interpolate(m[:, None], size=(grid_h, grid_w), mode="area")[:, 0]
    frame_idx = (fractions * (m.shape[0] - 1)).round().long().clamp(0, m.shape[0] - 1)
    m = m[frame_idx].reshape(latent_t, grid_h * grid_w)
    return (window[:, None] * m).reshape(-1)


def audio_region(audio_t, clip_start, clip_end):
    fractions = (torch.arange(audio_t, dtype=torch.float32) + 0.5) / max(1, audio_t)
    return _window(fractions, clip_start, clip_end).repeat(2)


def sampling_progress(transformer_options):
    sample_sigmas = transformer_options.get("sample_sigmas")
    sigmas = transformer_options.get("sigmas")
    if sample_sigmas is None or sigmas is None:
        return 0.0
    schedule = sample_sigmas.flatten().float().cpu()
    current = float(sigmas.flatten()[0])
    i = int((schedule - current).abs().argmin())
    return min(1.0, i / max(1, schedule.numel() - 2))


def _log_strength(values, full_at=1.0):
    values = torch.as_tensor(values, dtype=torch.float32)
    values = torch.where(values < 1.0, values * full_at, values)
    return torch.log(values.clamp_min(math.exp(MIN_LOG_STRENGTH)))


def anchor_strength(spec, progress):
    return spec["strength"] + (spec["late_strength"] - spec["strength"]) * progress


def is_neutral(spec, progress):
    return anchor_strength(spec, progress) == 1.0 and spec["outside_strength"] == 1.0 and spec["binding"] == 1.0


def build_bias(segments, signature, groups, vision_ok, tags, anchors, progress, uncond, full_at=1.0):
    """Per-query and per-key coordinates whose product is each anchor's attention logit bias: query rows carry log strength, key rows carry 1 on the anchored reference."""
    seq_len = segments[-1][1]
    text_len, latent_t, lat_h, lat_w, audio_t = signature
    columns = []
    for spec in anchors:
        if uncond and spec.get("branches", "both") == "positive":
            continue
        group = groups.get((spec["reference"], spec["index"]))
        if group is None or is_neutral(spec, progress):
            continue
        keys = []
        if spec["body"] in ("both", "latent"):
            keys += group["latent"]
        if spec["body"] in ("both", "vision") and vision_ok:
            keys += group["vision"]
        if keys:
            columns.append((spec, keys))
    if not columns:
        return None

    qx = torch.zeros(seq_len, len(columns), dtype=torch.float32)
    kx = torch.zeros(seq_len, len(columns), dtype=torch.float32)
    text_rows = text_query_rows(tags, text_len)
    video = target_segment(segments, "video")
    audio = target_segment(segments, "audio")
    for r, (spec, keys) in enumerate(columns):
        for a, b in keys:
            kx[a:b, r] = 1.0
        inside = anchor_strength(spec, progress)
        binding = float(spec["binding"]) * inside
        if binding != 1.0:
            qx[:text_len, r][text_rows] = _log_strength(binding)
        outside = float(spec["outside_strength"])
        if video is not None:
            m = video_region(latent_t, lat_h, lat_w, spec["clip_start"], spec["clip_end"], spec.get("mask"))
            qx[video[0]:video[1], r] = _log_strength(m * inside + (1.0 - m) * outside, full_at)
        if audio is not None and audio_t:
            m = audio_region(audio_t, spec["clip_start"], spec["clip_end"])
            qx[audio[0]:audio[1], r] = _log_strength(m * inside + (1.0 - m) * outside, full_at)
    return qx, kx


INT8_BACKENDS = ("attention_comfy_kitchen_int8", "attention_sage", "attention3_sage")
EXACT_BACKENDS = ("attention_pytorch", "attention_flash", "attention_xformers", "attention_basic",
                  "attention_sub_quad", "attention_split")
SPARSE_BACKENDS = ("attention_comfy_kitchen_sol",)
_disabled = set()


def backend_id(fn):
    base = getattr(fn, "func", fn)
    keywords = sorted(getattr(fn, "keywords", {}).items())
    return getattr(base, "__name__", repr(base)) + "".join(f" {k}={v}" for k, v in keywords)


def backend_kind(fn):
    """int8: quantized exact softmax, which the native decomposition can run through. exact: full precision. sparse: picks its own keys and holds no reference exact. unknown: anything else."""
    name = getattr(getattr(fn, "func", fn), "__name__", "")
    if name in INT8_BACKENDS:
        return "int8"
    if name in EXACT_BACKENDS or fn is None:
        return "exact"
    return "sparse" if name in SPARSE_BACKENDS else "unknown"


def prepare(qx, kx, device, share=False):
    """Anchor coordinates moved to the device once per forward, with keys grouped by the anchors they belong to."""
    patterns, inverse = torch.unique(kx, dim=0, return_inverse=True)
    groups = [(inverse == p).nonzero().flatten().to(device) for p in range(patterns.shape[0])]
    active = (qx != 0).any(dim=1)
    biases = (qx @ patterns.to(qx.dtype).T).T.contiguous()
    anchored = kx.any(dim=1).nonzero()
    return {
        "qx": qx.to(device),
        "kx": kx.to(device),
        "groups": groups,
        "free": next((p for p in range(patterns.shape[0]) if not patterns[p].any()), None),
        "active": active.nonzero().flatten().to(device),
        "plain": (~active).nonzero().flatten().to(device),
        "biases": biases.to(device),
        "share": bool(share),
        "pure": not share or not bool((biases < 0).any()),
        "reach": int(anchored.max()) + 1 if anchored.numel() else 0,
    }


def merge_weights(lse, bias, share):
    """Per-group mixing weights from each group's log-sum-exp [G, ...] and log strength.

    multiplier: softmax(lse + bias), equal to repeating a group's keys strength times.
    share: a group below strength 1 gets strength times its unbiased share; the other groups split the rest by strength times share.
    """
    if not share:
        return torch.softmax(lse + bias, dim=0)
    natural = torch.softmax(lse, dim=0)
    weighted = natural * bias.exp()
    held_mask = bias < 0
    held = torch.where(held_mask, weighted, torch.zeros_like(weighted))
    free = weighted - held
    room = (1.0 - held.sum(0, keepdim=True)).clamp_min(0.0)
    free_total = free.sum(0, keepdim=True)
    tiny = torch.finfo(lse.dtype).tiny
    spread = held + free * (room / free_total.clamp_min(tiny))
    only_held = held / held.sum(0, keepdim=True).clamp_min(tiny)
    return torch.where(free_total > 0, spread, only_held)


def _sage_installed():
    return importlib.util.find_spec("sageattention") is not None


def attention_paths(q, native, kind, patched=False):
    """The paths to try in order for this backend, fastest first; the widened form is the last resort."""
    low = q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
    paths = []
    if patched:
        paths.append("patch")
    if kind != "exact" and low and _sage_installed():
        paths.append("sage")
    if kind == "int8" and native is not None and "native " + backend_id(native) not in _disabled:
        paths.append("native")
    if low:
        paths.append("cudnn")
    paths.append("efficient")
    return [p for p in paths if p not in _disabled]


def _device_fault(error):
    accelerator = getattr(torch, "AcceleratorError", None)
    message = str(error)
    return (accelerator is not None and isinstance(error, accelerator)) or "CUDA error" in message or "illegal memory access" in message


PATH_ERRORS = (RuntimeError, NotImplementedError, AttributeError, TypeError, ValueError, ImportError)


def _disable(name, error):
    _disabled.add(name)
    log.warning("RAMP: the %s path failed and is off for this session (%s: %s).", name, type(error).__name__, str(error).splitlines()[0][:200] if str(error) else "")


def biased_attention(q, k, v, plan, scale=None, native=None, kind="exact", patch=None, fast=False):
    """Exact softmax attention with logit bias qx @ kx.T on [B, H, S, D] heads, returned as [B, S, H * D]."""
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    subset = None if native is None or kind in ("sparse", "unknown") else lambda qc, kc, vc, sc: _native_call(native, qc, kc, vc, sc)
    for path in attention_paths(q, native, kind, patched=patch is not None):
        try:
            if path == "patch":
                out = None
                routes = []
                if fast and hasattr(patch, "keyed"):
                    routes.append(("key bias", lambda: patch.keyed(q, k, v, plan, scale, lambda rows: biased_attention(
                        q[:, :, :rows], k, v, leading_rows(plan, rows), scale, native, kind))))
                if hasattr(patch, "widened"):
                    routes.append(("widened", lambda: patch.widened(q, k, v, plan, scale)))
                for name, route in routes:
                    if name in _disabled:
                        continue
                    try:
                        out = route()
                    except PATH_ERRORS as error:
                        if _device_fault(error):
                            raise
                        _disable(name, error)
                    if out is not None:
                        path = name
                        break
                if out is None:
                    out = corrected_attention(q, k, v, plan, scale, patch, subset)
            elif path == "native":
                out = decomposed_attention(q, k, v, plan, scale, native)
            else:
                out = partitioned_attention(q, k, v, plan, scale, LSE_KERNELS[path])
            plan["path"] = path
            return out
        except torch.OutOfMemoryError:
            raise
        except PATH_ERRORS as error:
            if _device_fault(error):
                raise
            _disable(path + " " + backend_id(native) if path == "native" else path, error)
    plan["path"] = "widened"
    return widened_attention(q, k, v, plan, scale)


def _math_lse_attention(q, k, v, scale):
    work = torch.promote_types(q.dtype, torch.float32)
    logits = (q.to(work) @ k.to(work).transpose(-1, -2)) * scale
    lse = torch.logsumexp(logits, dim=-1)
    return (torch.softmax(logits, dim=-1) @ v.to(work)).to(v.dtype), lse


def lse_attention(q, k, v, scale):
    if q.is_cuda:
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, scale=scale)[:2]
        return out, lse[..., :q.shape[-2]]
    if q.dtype in (torch.float32, torch.bfloat16, torch.float16):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, scale=scale)[:2]
        return out, lse
    return _math_lse_attention(q, k, v, scale)


def cudnn_lse_attention(q, k, v, scale):
    out, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False, False, scale=scale)[:2]
    return out, lse.reshape(out.shape[:3])


def sage_lse_attention(q, k, v, scale):
    from sageattention import sageattn
    return sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale, return_lse=True)


LSE_KERNELS = {"sage": sage_lse_attention, "cudnn": cudnn_lse_attention, "efficient": lse_attention}


def _kernel_safe(t):
    span = 1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return t.contiguous() if span > INT32_SPAN else t


def _head_chunk(heads, per_head):
    return max(1, min(heads, CHUNK_BYTES // max(1, per_head)))


def _mix(parts, levels, bias, share, work):
    weights = merge_weights(torch.stack(levels), bias, share).unsqueeze(-1)
    acc = parts[0].to(work) * weights[0]
    for part, weight in zip(parts[1:], weights[1:]):
        acc.addcmul_(part, weight)
    return acc


def partitioned_attention(q, k, v, plan, scale, kernel=lse_attention):
    """One attention per group of keys sharing an anchor pattern, merged through each group's log-sum-exp plus the per-query bias."""
    b, heads, seq, dim = q.shape
    work = torch.promote_types(v.dtype, torch.float32)
    groups, biases = plan["groups"], plan["biases"]
    chunk = _head_chunk(heads, b * seq * dim * (v.element_size() * (len(groups) + 3) + 2 * torch.finfo(work).bits // 8))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    bias = biases.to(work).view(len(groups), 1, seq, 1)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        parts, levels = [], []
        qc = _kernel_safe(q[:, h0:h1])
        for idx in groups:
            if idx.numel() == seq:
                kp, vp = _kernel_safe(k[:, h0:h1]), _kernel_safe(v[:, h0:h1])
            else:
                kp, vp = k[:, h0:h1].index_select(2, idx), v[:, h0:h1].index_select(2, idx)
            o, lse = kernel(qc, kp, vp, scale)
            parts.append(o.transpose(1, 2))
            levels.append(lse.to(work).transpose(1, 2))
            del kp, vp, o, lse
        out[:, :, h0:h1] = _mix(parts, levels, bias, plan.get("share", False), work)
        del parts, levels, qc
    return out.reshape(b, seq, heads * dim)


def corrected_attention(q, k, v, plan, scale, stock, subset=None):
    """The merge built on the attention in use: its own output over all keys, each anchored group's share from one call with an indicator in place of V, and each anchored group's output over its own keys."""
    b, heads, seq, dim = q.shape
    anchored = [g for g in range(len(plan["groups"])) if g != plan["free"]]
    if not anchored:
        return stock(q, k, v, scale).transpose(1, 2).reshape(b, seq, heads * dim)
    if len(anchored) > dim:
        raise ValueError("more anchored key groups than head width")
    work = torch.promote_types(v.dtype, torch.float32)
    width = torch.finfo(work).bits // 8
    chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * (4 * v.element_size() + 3 * width))))
    bias = plan["biases"][anchored].to(work).T.reshape(1, 1, seq, len(anchored))
    gain = bias.exp()
    held_mask = bias < 0
    tiny = torch.finfo(work).tiny
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        qc, kc, vc = _kernel_safe(q[:, h0:h1]), _kernel_safe(k[:, h0:h1]), _kernel_safe(v[:, h0:h1])
        indicator = torch.zeros_like(vc)
        for j, g in enumerate(anchored):
            indicator[..., j].index_fill_(2, plan["groups"][g], 1.0)
        shares = stock(qc, kc, indicator, scale)[..., :len(anchored)].to(work).clamp_(0.0, 1.0)
        del indicator
        if plan.get("share", False):
            held = (shares * gain * held_mask).sum(-1, keepdim=True)
            free_total = 1.0 - (shares * held_mask).sum(-1, keepdim=True) + (shares * (gain - 1.0) * ~held_mask).sum(-1, keepdim=True)
            only_held = free_total <= tiny
            factor = torch.where(only_held, torch.zeros_like(free_total), (1.0 - held).clamp_min(0.0) / free_total.clamp_min(tiny))
            coef = torch.where(held_mask, torch.where(only_held, gain * shares / held.clamp_min(tiny), (gain - factor) * shares), factor * shares * (gain - 1.0))
        else:
            norm = 1.0 + (shares * (gain - 1.0)).sum(-1, keepdim=True)
            factor = 1.0 / norm
            coef = shares * (gain - 1.0) / norm
        del shares
        acc = stock(qc, kc, vc, scale).to(work).mul_(factor)
        for j, g in enumerate(anchored):
            idx = plan["groups"][g]
            kg, vg = kc.index_select(2, idx), vc.index_select(2, idx)
            group_out = subset(qc, kg, vg, scale) if subset is not None else F.scaled_dot_product_attention(qc, kg, vg, scale=scale)
            del kg, vg
            acc.addcmul_(group_out, coef[..., j:j + 1])
            del group_out
        out[:, :, h0:h1] = acc.transpose(1, 2)
        del acc, coef, factor, qc, kc, vc
    return out.reshape(b, seq, heads * dim)


def conditioning_rows(segments):
    """Rows ahead of the target audio and video: text and every reference or keyframe."""
    return min((a for a, _, kind in segments if kind in TARGET_KINDS), default=0)


def spark_available(device, head_dim=128):
    return _spark_available(str(device), head_dim)


@functools.lru_cache(maxsize=None)
def _spark_available(device, head_dim):
    try:
        import inspect

        import comfy_kitchen as ck
    except ImportError:
        return False
    check = getattr(ck, "sol_attn_is_available", None)
    if check is None or "key_order_from" not in inspect.signature(ck.sol_attn).parameters:
        return False
    try:
        return bool(check(torch.device(device), head_dim=head_dim))
    except TypeError:
        return head_dim == 128 and bool(check(torch.device(device)))


def spark_attention(prefix, keep=SPARK_KEEP):
    """Spark-Attn through comfy-kitchen on [B, H, S, D] heads: the conditioning rows read exactly, the target rows regrouped by key, keep of the key blocks exact per query block."""
    import comfy_kitchen as ck

    def sinks(seq):
        blocks = min(-(-prefix // SPARK_BLOCK), -(-seq // SPARK_BLOCK))
        return blocks, blocks * SPARK_BLOCK

    def run(qs, ks, vs, scale):
        seq = qs.shape[1]
        blocks, start = sinks(seq)
        return ck.sol_attn(qs, ks, vs, tau=1.3, scale=scale, sink_blocks=[0, blocks], sink_q=[0, blocks],
                           topk_ratio=keep, key_order_from=start if start < seq else None)

    def stock(q, k, v, scale):
        return run(*(_kernel_safe(t).transpose(1, 2) for t in (q, k, v)), scale).transpose(1, 2)

    def widened(q, k, v, plan, scale):
        """One call with the bias as extra head dimensions: query rows carry log strength, anchored key rows carry 1 / scale. Exact on the conditioning blocks for every row pattern. None where share holds a group below 1, an anchored key sits past those blocks, or no kernel width fits."""
        b, heads, seq, dim = q.shape
        columns = plan["qx"].shape[1]
        width = next((w for w in SPARK_WIDTHS if w >= dim + columns and spark_available(q.device, w)), None)
        if width is None or not plan["pure"] or plan["reach"] > sinks(seq)[1]:
            return None
        extra = width - dim
        qe = torch.zeros(seq, extra, dtype=q.dtype, device=q.device)
        ke = torch.zeros(seq, extra, dtype=k.dtype, device=k.device)
        qe[:, :columns] = plan["qx"]
        ke[:, :columns] = plan["kx"] / scale
        chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * width * 4 * q.element_size())))
        out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            n = h1 - h0
            qs = torch.cat([q[:, h0:h1], qe.expand(b, n, seq, extra)], dim=-1).transpose(1, 2)
            ks = torch.cat([k[:, h0:h1], ke.expand(b, n, seq, extra)], dim=-1).transpose(1, 2)
            vs = F.pad(v[:, h0:h1], (0, extra)).transpose(1, 2)
            out[:, :, h0:h1] = run(qs, ks, vs, scale)[..., :dim]
            del qs, ks, vs
        return out.view(b, seq, heads * dim)

    def keyed(q, k, v, plan, scale, leading):
        """One call at the kernel's own width with the anchors as a per-key bias on the exact conditioning blocks, the target rows in the clip's own order. Every target row carries the same bias; the conditioning rows come from leading. None where that does not hold."""
        b, heads, seq, dim = q.shape
        key_bias = spark_key_bias(plan, prefix)
        if key_bias is None:
            return None
        blocks = sinks(seq)[0]
        chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * 9 * q.element_size())))
        out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            qs, ks, vs = (_kernel_safe(t[:, h0:h1]).transpose(1, 2) for t in (q, k, v))
            out[:, :, h0:h1] = ck.sol_attn(qs, ks, vs, tau=1.3, scale=scale, sink_blocks=[0, blocks], sink_q=[0, blocks],
                                           key_bias=key_bias, topk_ratio=keep)
            del qs, ks, vs
        out = out.view(b, seq, heads * dim)
        out[:, :prefix] = leading(prefix)
        return out

    stock.label = "Spark-Attn on comfy-kitchen"
    stock.widened = widened
    stock.keyed = keyed
    return stock


def spark_key_bias(plan, prefix):
    """The anchors as one bias per key, where every row from prefix on carries the same bias and every anchored key sits in the exact conditioning blocks; share holds no group below 1 there. Kept on the plan."""
    if "spark_key_bias" in plan:
        return plan["spark_key_bias"]
    plan["spark_key_bias"] = None
    biases = plan["biases"]
    seq = biases.shape[1]
    if not 0 < prefix < seq or not plan["pure"]:
        return None
    level = biases[:, prefix:prefix + 1]
    if not torch.equal(biases[:, prefix:], level.expand(-1, seq - prefix)):
        return None
    if plan["reach"] > min(-(-prefix // SPARK_BLOCK), -(-seq // SPARK_BLOCK)) * SPARK_BLOCK:
        return None
    key_bias = torch.zeros(seq, dtype=torch.float32, device=biases.device)
    for g, idx in enumerate(plan["groups"]):
        if g != plan["free"] and idx.numel():
            key_bias.index_fill_(0, idx, float(level[g, 0]))
    plan["spark_key_bias"] = key_bias
    return key_bias


def leading_rows(plan, stop):
    """The plan for the first stop query rows."""
    active, plain = plan["active"], plan["plain"]
    return {**plan, "qx": plan["qx"][:stop], "biases": plan["biases"][:, :stop],
            "active": active[active < stop], "plain": plain[plain < stop]}


_short_keys_refused = set()


def _native_call(native, q, k, v, scale):
    """The backend ComfyUI chose; a call with fewer keys than queries goes to SDPA once the backend refuses one (sol, spark)."""
    name = backend_id(native)
    short = k.shape[2] < q.shape[2]
    if short and name in _short_keys_refused:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    try:
        return native(q, k, v, q.shape[1], skip_reshape=True, skip_output_reshape=True, scale=scale)
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        if not short or _device_fault(error):
            raise
        _short_keys_refused.add(name)
        return F.scaled_dot_product_attention(q, k, v, scale=scale)


def decomposed_attention(q, k, v, plan, scale, native):
    """The same merge from plain calls to the backend ComfyUI chose: each group's natural share comes from attending to an indicator of its keys in place of V."""
    b, heads, seq, dim = q.shape
    work = torch.promote_types(v.dtype, torch.float32)
    groups, biases, free = plan["groups"], plan["biases"], plan["free"]
    anchored = [g for g in range(len(groups)) if g != free]
    if len(anchored) > dim:
        raise ValueError("more anchor groups than head dimensions")
    active, plain = plan["active"], plan["plain"]
    rows = active.numel()
    chunk = _head_chunk(heads, b * dim * (seq * v.element_size() * 4 + rows * (v.element_size() * (len(groups) + 3) + 2 * torch.finfo(work).bits // 8)))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    bias = biases.index_select(1, active).to(work).view(len(groups), 1, rows, 1)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        qh, kh, vh = q[:, h0:h1], k[:, h0:h1], v[:, h0:h1]
        if plain.numel():
            out[:, plain, h0:h1] = _native_call(native, qh.index_select(2, plain), kh, vh, scale).transpose(1, 2).to(out.dtype)
        if not rows:
            continue
        qa = qh if rows == seq else qh.index_select(2, active)
        indicator = torch.zeros(b, h1 - h0, seq, dim, dtype=v.dtype, device=v.device)
        for j, g in enumerate(anchored):
            indicator[:, :, groups[g], j] = 1.0
        shares = _native_call(native, qa, kh, indicator, scale)[..., :len(anchored)].to(work).clamp_min(0.0)
        del indicator
        parts, levels = [None] * len(groups), [None] * len(groups)
        for j, g in enumerate(anchored):
            idx = groups[g]
            parts[g] = _native_call(native, qa, kh.index_select(2, idx), vh.index_select(2, idx), scale).transpose(1, 2)
            levels[g] = shares[..., j].log().transpose(1, 2)
        if free is not None:
            idx = groups[free]
            parts[free] = _native_call(native, qa, kh.index_select(2, idx), vh.index_select(2, idx), scale).transpose(1, 2)
            levels[free] = (1.0 - shares.sum(-1)).clamp_min(0.0).log().transpose(1, 2)
        out[:, active, h0:h1] = _mix(parts, levels, bias, plan.get("share", False), work).to(out.dtype)
        del parts, levels, shares
    return out.reshape(b, seq, heads * dim)


def widened_attention(q, k, v, plan, scale):
    """The bias as extra head dimensions: query rows carry log strength, key rows carry 1 / scale on anchored keys."""
    qx, kx = plan["qx"], plan["kx"]
    b, heads, seq, dim = q.shape
    r = qx.shape[1]
    extra = r + (-(dim + r)) % 8
    qe = torch.zeros(seq, extra, dtype=q.dtype, device=q.device)
    ke = torch.zeros(seq, extra, dtype=k.dtype, device=k.device)
    qe[:, :r] = qx.to(device=q.device, dtype=q.dtype)
    ke[:, :r] = (kx / scale).to(device=k.device, dtype=k.dtype)
    width = dim + extra
    chunk = max(1, min(heads, CHUNK_BYTES // max(1, b * seq * width * q.element_size() * 4)))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        n = h1 - h0
        qc = torch.cat([q[:, h0:h1], qe.expand(b, n, seq, extra)], dim=-1)
        kc = torch.cat([k[:, h0:h1], ke.expand(b, n, seq, extra)], dim=-1)
        vc = F.pad(v[:, h0:h1], (0, extra))
        o = F.scaled_dot_product_attention(qc, kc, vc, scale=scale)
        out[:, :, h0:h1] = o[..., :dim].transpose(1, 2)
        del qc, kc, vc, o
    return out.reshape(b, seq, heads * dim)
