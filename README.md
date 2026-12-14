# RAMP: Reference Attention Mass Partitioning

Per-reference strength for MiniMax H3 in ComfyUI.

Research carried out for the [Banodoco](https://banodoco.ai) community, from [a request](https://discord.com/channels/1076117621407223829/1532625331960152124/1581489529242783979) for a way to dial down one reference and [the thread](https://discord.com/channels/1076117621407223829/1581486866375639151) that followed. Its hypothesis, that a reference acts through its link to the prompt, held up: that link carries identity (Fig. 3).

**Abstract.** MiniMax H3 packs every reference into one sequence and attends to all of them alike, so it offers no strength per reference. RAMP sets the share of attention each reference receives, for the generated video and audio and, separately, for the prompt words that name it. The share is applied exactly by splitting attention into groups of keys and merging them through their log-sum-exp. A reference then ramps from absent at `0.0`, where the model generates something unrelated, to stock at `1.0`, which is bit-identical to running without the nodes. Picture references hand over identity first and surface detail last. A video reference hands over identity, then wardrobe and place, then framing and camera motion.

## 1. Problem

H3 runs one stream of full self-attention over `[prompt | references | target audio | target video]`. Each reference appears twice: as VAE latent rows, and as vision tokens that the text encoder placed inside the prompt. Nothing in the model weighs one reference against another. The usual workarounds (fewer references, downscaling one, compositing several into a sheet) change the reference itself and cannot reach zero cleanly.

## 2. Method

**2.1 Groups.** For each reference, RAMP finds its latent rows from H3's packed layout and its vision tokens from the text encoder's token tags. Queries are split the same way: target queries (video and audio) and prompt-word queries.

**2.2 Exact partitioned attention.** Keys are grouped by the set of references they belong to. Each group runs through an attention kernel that also returns its log-sum-exp $\ell_g$. A query's unbiased share of group $g$ is $p_g = \mathrm{softmax}_g(\ell_g)$, and the output is the per-group outputs $O_g$ mixed by new weights $w_g$. This is exact softmax attention with a per-query weight on each group, at the cost of one kernel call per group.

Where the kernel returns no log-sum-exp, $p_g$ comes from one more attention call with V replaced by an indicator of each group's keys: its output column $g$ is $\sum_{k \in g} \mathrm{softmax}(q \cdot k) = p_g$. Each $O_g$ is a call over that group's keys. The merge is the same, built from plain calls to any softmax attention.

**2.3 Mass scaling.** Plain logit bias, $\log s$ added to a reference's keys, is the same as repeating its tokens $s$ times. It leaves the reference a share of $\frac{s\,p}{s\,p + 1 - p}$, so a reference that a query leans on ($p = 0.9$) still holds 47% at $s = 0.1$, and the character jumps in between $0.05$ and $0.1$ (Fig. 1). RAMP instead fixes the mass directly:

$$w_r = s\,p_r \quad (s < 1)$$

The other groups split $1 - \sum w_r$ in their own proportions. Above $1$, RAMP uses the logit bias. Two more rules make the slider usable:

- **`full_at`** maps $s$ to $s \cdot$ `full_at` for target queries. A character reference reads as fully present at about a quarter of its own attention, so `0.25` spreads that fade over the whole slider. A video reference needs its full mass, `1.0`.
- **The prompt link follows strength.** Prompt-word queries get $s \times$ `binding`, not mapped by `full_at`. When the prompt's words point at a reference, little direct attention is needed to copy it. Holding the link at 1 brings the character in nearly whole by `0.25`. Squeezing it with `full_at` keeps the character out at `0.5` (Fig. 3).

A step on which every reference has `strength`, `outside_strength` and `binding` at `1.0` skips RAMP and runs the model's own attention.

**2.4 Backends.** RAMP follows the attention ComfyUI chose for the model:

| ComfyUI attention | RAMP steps run through |
| --- | --- |
| comfy-kitchen int8, Sage, Sage 3 | Sage with log-sum-exp if SageAttention is installed, else the indicator form through the chosen attention |
| PyTorch, flash, xformers, split, sub-quadratic | cuDNN with log-sum-exp, else PyTorch's memory-efficient kernel |
| sol, spark and unrecognized attention | the chosen attention, corrected by each reference's share; else Sage, else cuDNN |

sol and spark choose which keys count from the keys they are given, so calls over key subsets do not combine. RAMP runs them over all keys, reads each reference's share from a second call with an indicator in place of V, and moves that share with one short call over each reference's keys. A path that fails once is dropped for the session and the next one runs.

Nodes that patch attention themselves work before or after Apply RAMP:

- **Attention patches** that replace ComfyUI's attention function, such as [ComfyUI-UtilsCollection](https://github.com/silveroxides/ComfyUI-UtilsCollection)'s Unified Attention Patcher (Spark-Attn, SLA, Sol, Flash, Sage) or KJNodes' MiniMax H3 Low VRAM Attention: anchored steps of 12,288 tokens or more run RAMP's Spark-Attn as under block patches, and shorter ones run RAMP's own exact attention. A sparse patch that does not hold the references exact reads them loosely, which weakens every strength. Without comfy-kitchen's Spark-Attn, the long steps run through the patch, corrected as above.
- **Block patches** that bring their own attention, such as the WAS Node Suite's H3 Sparse Attention: anchored steps run Spark-Attn through comfy-kitchen, with the conditioning rows exact and 20% of the other key blocks exact. Where every target row carries the same strength, the anchors go in as a per-key bias on the exact blocks, one Spark call per attention. Without comfy-kitchen's Spark-Attn, these steps run the model's own attention.
- **Attention forward patches** that compute attention without ComfyUI's attention function, such as UtilsCollection's Radial, or its Sage with H3 memory optimizations: anchored steps run the model's own attention.

RAMP logs the route once. Steps where every reference is at `1.0` keep the patch.

## 3. Results

MiniMax H3 hybrid ref2va, 8-step turbo LoRA, euler, seed 42, 896×512, 73 frames, comfy-kitchen int8 attention with RAMP steps through Sage. Prompts name the subject by its reference tag and describe no appearance. Four frames per row, from the start of the clip to its end.

**Fig. 1. `scale` = `multiplier`** (logit bias), `full_at` 1.0. Nothing of the character shows through `0.05`. Hair and outfit arrive together at `0.10`, and the character is complete by `0.50`.

![Multiplier sweep](docs/figures/multiplier.jpg)

**Fig. 2. `scale` = `share`** (RAMP), `full_at` 0.25, on two picture references. From an unrelated person at `0.00`, through the red outfit at `0.25`, the copper hair at `0.50` and the pale skin at `0.75`, to nearly the full character at `0.90`.

![RAMP picture sweep](docs/figures/ramp-picture.jpg)

**Fig. 3. The prompt link.** Held at 1, the link brings the character in nearly whole at `0.25` and whole at `0.50`. Squeezed by `full_at`, it loses the character at `0.50`. A link that follows strength sits between.

![Prompt link ablation](docs/figures/prompt-link.jpg)

**Fig. 4. RAMP on a video reference,** `full_at` 1.0, prompt "A video based on `<Video 1>`". `0.00` is unrelated. The person arrives by `0.25`, her clothes and the street by `0.50`, and the framing and walk toward the camera by `0.90`. The reference acts as a control.

![RAMP video sweep](docs/figures/ramp-video.jpg)

**Fig. 5. Above 1.** The reference wins over the scene: it keeps its own lighting against the prompt's neon, and the scene drifts. The output stays coherent up to `4.0`.

![Boost sweep](docs/figures/boost.jpg)

**Fig. 6. The example workflow,** two picture references, the hero at `1.00` and the kaiju swept. 4-step turbo LoRA, res_multistep, seed 42, 1344×768, 124 frames. At `0.00` the model invents a white robot. At `0.50` the robot takes on the kaiju's red glow. At `2.00` the kaiju's black armour, spines and pose take over, and the clip ends on the reference itself.

![Example workflow sweep](docs/figures/example.jpg)

Videos with sound: [`0.00`](docs/videos/kaiju-0.00.mp4), [`0.50`](docs/videos/kaiju-0.50.mp4), [`2.00`](docs/videos/kaiju-2.00.mp4).

## 4. Nodes

**RAMP Reference (H3)** describes one reference. Chain several through `ramp`.

| Input | |
| --- | --- |
| `reference`, `index` | The reference by its prompt tag: `<Picture 1>`, `<Video 2>`, `<Audio 1>`. |
| `strength` | `0.0` absent, `1.0` stock, above `1.0` boosted. |
| `late_strength` | Strength on the last step; strength moves linearly from `strength` to it over sampling. |
| `binding` | The prompt link, relative to `strength`. `1.0` follows it, `0.0` cuts the link at any strength. |
| `body` | `latent` rows, `vision` tokens, or `both`. |
| `clip_start`, `clip_end` | The part of the clip, 0 to 1, where `strength` applies. |
| `outside_strength` | Strength outside the clip window and the mask. |
| `mask` | Optional. Where in the frame `strength` applies; a batch spreads over the clip. |

**Apply RAMP (H3)** patches the model. Place it between the model loader and the sampler.

| Input | |
| --- | --- |
| `branches` | `both`, or `positive` to leave the negative pass stock. |
| `scale` | `share` (RAMP) or `multiplier` (logit bias, equal to repeating tokens). |
| `full_at` | The share at which a reference reads as fully present. `0.25` for characters, `1.0` for video. |

The conditioning is built as usual. RAMP changes only the model's attention, and finds each reference in the packed sequence by its tag at every step.

```mermaid
flowchart LR
    subgraph cond["Conditioning: unchanged"]
        direction LR
        img1["Load Image"] -- "Picture 1" --> refs
        img2["Load Image"] -- "Picture 2" --> refs
        clip["Load CLIP"] --> refs
        vae["Load VAE"] --> refs
        refs["MiniMax H3 Reference To Video<br/>prompt names Picture 1 and Picture 2"]
    end
    subgraph model["Model: RAMP patches attention"]
        direction LR
        r1["RAMP Reference (H3)<br/>Picture 1, strength 0.5"] -- "ramp" --> r2["RAMP Reference (H3)<br/>Picture 2, strength 0.5"]
        r2 -- "ramp" --> apply["Apply RAMP (H3)"]
        unet["Load Diffusion Model"] -- "model" --> apply
    end
    refs -- "positive" --> guider["Guider"]
    apply -- "model" --> guider
    refs -- "latent" --> sampler["Sampler"]
    guider --> sampler
```

**Example.** [example_workflows/ramp_h3_two_references.json](example_workflows/ramp_h3_two_references.json), also listed under this pack in ComfyUI's template browser: two picture references with the second at `0.5` (Fig. 6), grouped by stage, with notes on every input and links to the models.

## 5. Limitations

- An anchored step takes about 25% longer than stock under comfy-kitchen int8 attention with SageAttention installed (RTX 4090, 896×512, 73 frames). Per attention call at 28k tokens, against the backend's own stock call: the Sage path 1.2 to 1.3×, the indicator form through comfy-kitchen alone 2.2 to 2.8×, cuDNN under PyTorch attention 0.7 to 1.05×.
- Qwen3-VL encodes causally, so prompt tokens after a reference already carry some of it. Cutting the link removes nearly all of a reference, but not that part.
- `full_at` is one value per model. A second Apply RAMP merges its references into the first, and its `scale` and `full_at` then apply to all of them, so a picture and a video reference cannot yet use different values.
- If every path fails, RAMP falls back to a widened-head form that supports `multiplier` only.
- Under an attention patch or a block patch, anchored steps run RAMP's Spark-Attn at its own settings, not the patch's. Without comfy-kitchen's Spark-Attn, an attention patch runs its own kernel on long anchored steps, at two of its calls plus one short call per reference, and a sparse one weakens the references.
- Needs ComfyUI v0.35.0 or newer, the first to share H3's sequence layout with attention patches. Older versions run H3 with the anchors skipped, and RAMP logs it once.
- Tested on core `MiniMax H3 Reference To Video`. Other packs work if they attach references in core's order; otherwise the vision tokens cannot be located, the node logs it once, and only the latent rows are scaled.

## Install

Clone into `ComfyUI/custom_nodes` and restart. No dependencies beyond ComfyUI.

```sh
git clone https://github.com/WASasquatch/ramp-comfyui
```

Tests:

```sh
python tests/test_anchors.py
COMFYUI_PATH=/path/to/ComfyUI python tests/test_h3_integration.py
```

The second test runs a small random H3 model through ComfyUI's own H3 code and checks that neutral settings are bit-identical to stock and that active ones match a dense-mask reference.

## Further research

1. **Binding on an unmentioned reference.** A reference left out of the prompt often plays no role. Does `binding` 2 to 4 at `strength` 1 bring it in?
2. **`full_at` across reference kinds.** Characters saturate near 0.25 and video near 1.0. Style, background and audio references are untested.
3. **Body split.** `body` latent against vision at `strength` 0 and 2, to see which copy carries identity and which carries meaning.
4. **Blockout schedule.** The thread's case: a blockout video with `late_strength` 0.1 to 0.3, against the usual trick of downscaling the reference to 0.25.
5. **Locality.** A mask or clip window against hard attention masks over the reference latent, which [leave seams in the masked area](https://discord.com/channels/1076117621407223829/1532625331960152124/1555328861745713205). A soft `outside_strength` may do better.

Related: [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) `H3 Cond Strength` adds noise to a reference's conditioning, which degrades its content rather than its attention. The two combine.

## License

MIT.
