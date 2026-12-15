# Lesson 6 — Serve the mixture  (tab: "Serve the mix")

**Promise:** Cache only shared attention, batch to fill expert stacks, scale up to real 8x7B numbers, and fold it all onto one page.

**Story:** After training, the mixture has to be served. First, find out what generation must remember: only the shared attention layers keep a KV cache, never the experts (6.0). Next, batch tokens so expert stacks get enough rows to do real work, and read the busiest queue honestly (6.1). Then turn every dimension up from Tiny Mixtral to the released Mixtral 8x7B and watch the installed total and the one-token active count separate as the k bookmark moves (6.2). Finally fold the whole switchboard — token ticket to next-station odds, training blame to serving memory — onto one fold-out field guide and a ten-line NumPy recap (6.3).

**Visual world:** "The signal-box bench." Four serving objects on the same paper-and-ink desk, never the same composition twice: (6.0) a bench of 32 cable spools paying K/V wire onto one measuring tape beside unit-labelled readouts; (6.1) eight supermarket checkouts with queues of hand baskets and a stopwatch over the busiest lane; (6.2) a giant two-column hand-ruled tally sheet with a red k bookmark among eight expert-stack slots; (6.3) a fold-out signal-box wiring field guide — one continuous pen-blue cord that forks at the router into 2 of 8 SwiGLU benches and returns as a dashed red blame wire, with tape corners, dashed `fold here` creases and a pencil margin of real numbers. Palette: `paper #fbf7ee`, `paper-2 #f4eee0`, `ink #23201c`, `pencil #6e675e`, `pen-blue #2f5d8c`, `marker-red #c8462f`, `highlight #f6d64a`, `mint #bfe3c6`. Roles recur: yellow highlight = chosen / awake / current; pen-blue = cord, live values, tape; marker-red = flag, bookmark, stamp, blame wire; mint = ticks and confirmations. No emoji; no box-inside-box.

**Code thread:** Four tested serving snippets, each shown in `CodeBlock` with its verified output caption:
- S6.0 `memory.py` — bf16 weights, KV per token and at 32k, total printed in GB and GiB from one byte sum.
- S6.1 `batching.py` — seeded 16-token top-2 pairs, `bincount` queue lengths, honest tie `[2, 7]`, batch-8 prefix.
- S6.2 `moe_params.py` — `total` invariant in k, `active` grows with k; Tiny 255,296 / 107,840 and 8x7B 46,702,792,704 / 12,879,925,248; k=3 adds `+5.64B`.
- S6.3 `one_page.py` — 10-line whole-model recap: parameter sums and the shape chain from `ids (2,5)` to `logits (2,5,256)` and softmax.

Carried forward and imported from `../../data` (never retyped): `CANONICAL`, `ROUTER`, `TINY`, `MIXTRAL_8X7B`, `softmax`, `softmaxAt`; names `ids (B, T)`, `x (B, T, d)`, `top2`, `gates`, `y`, `E` = 8 experts, `k` = top-k, `Wr`, `Wgu`, `Wd`. Builder filenames (BUILD.md): `src/mixtral/chapters/lesson6/Ch6_0KvCache.tsx`, `Ch6_1Batching.tsx`, `Ch6_2Scale.tsx`, `Ch6_3OnePage.tsx`, plus `lesson.css` with every class and keyframe scoped `.mx6-` / `mx6-`.

**Real result by the end:** A learner who can compute Mixtral 8x7B's serving memory from bytes (128 KiB KV per token, 4.0 GiB at 32k, 97.7 GB / 91.0 GiB total), explain why batching helps sparse experts and where the tie hides, count total vs active parameters for any k from 1 to 4, and walk the whole Mixtral forward pass, blame path and serving numbers from one fold-out sheet — with four runnable snippets producing verified outputs.

---

## 6.0 — KV cache · "Only the shared part gets cached."

- **Intro (one line, shown under the title):** `Experts never get their own KV cache. Shared attention costs 128 KiB per token across all 32 layers.`
- **Why this, now:** After training, the mixture answers one token at a time. Attention needs every earlier token's K and V; only the shared attention layers hold them. Find out what the cache costs before batching tokens (6.1) and scaling every number up (6.2).
- **Main visual:** **The spool bench and measuring tape** — open-paper scene, ~400px tall at 608px, no frame and no UI panel; one torn expert strip is the only paper object.
  - *Spool bench (left, 4 columns × 8 rows = 32 spools):* 32 wooden cable spools drawn in ink on a sketched bench plank, each with two flanges and wound K/V wire; not individually numbered. Spool 0 carries a tied tag `each spool 4,096 B/token` (one layer = K + V, 8 KV heads × 128 dims × 2 bytes × 2). A pencil bracket over the bench reads `32 shared attention layers`. Wires from all spools gather into one bundle that enters the tape payout head.
  - *Measuring tape (vertical beside the spools at 608: ~52px wide × 320px tall; horizontal at 350/280):* a yellow cloth measuring tape with pencil quarter ticks `0`, `8k`, `16k`, `24k`, `32,768 tokens` (0, 8,192, 16,384, 24,576, 32,768). A torn red flag clipped at `ctx` reads `{ctx:,} tokens`; yellow highlighter fill runs from 0 to the flag. Pencil label at the tape foot: `at 32,768: 4.0 GiB` (bf16) / `2.0 GiB` (int8) / `1.0 GiB` (int4).
  - *Readout column (right, ~300px):* four ruled rows with large hand numerals (`tabular-nums`), each unit always written:
    1. `KV / token` — `128 KiB`, sub `131,072 B` (int8 `64 KiB` / `65,536 B`; int4 `32 KiB` / `32,768 B`).
    2. `Total KV` — binary with decimal sub: `4.0 GiB`, sub `4.295 GB` at full bf16 (live values from the table in Numbers).
    3. `Weights` — `93.4 GB`, sub `86.99 GiB` in bf16; `≈46.7 GB` / `43.50 GiB` in int8; `≈23.4 GB` / `21.75 GiB` in int4.
    4. `Total` — `97.7 GB`, sub `91.0 GiB` at full bf16; always one byte sum (`totalBytes = weightBytes + kvBytes`) converted twice: GB = bytes / 1e9, GiB = bytes / 1024³. Never add a GB figure to a GiB figure.
    A small pencil note under `Total`: `same bytes, two units`.
  - *Expert strip (full width under the scene):* torn paper strip taped under the bench reading `Experts: 0 extra cache — attention is shared.` with an ink stamp `experts: no cache` and eight tiny pencil bench icons each tagged `0 B`.
  - *Controls (full width below):* `Context` slider 0–32,768 step 256 (default 32,768), value output `32,768 tokens`, tick labels `0` / `32,768`; preset chips `0` `1k` `8k` `32k` (0, 1,024, 8,192, 32,768) with small note `1k = 1,024 tokens`; `Precision` single-select chips `bf16` `int8` `int4` with note `same precision for weights and KV · approx (ignores scales/activations)`.
  - *Margin arithmetic (≥350px, beside readouts):* pencil `93.4 GB + 4.3 GB = 97.7 GB`; separately in pen-blue a circled `91.0 GiB` with tiny note `from bytes, never added to GB`.
  - **480px:** same three columns with tighter gaps (spools 4×8 at ~34px, vertical tape ~44px, readout values one step smaller); controls wrap naturally: slider full width, presets and precision chips on the next row (wrap if needed).
  - **350px:** spools become an 8×4 mini grid full width; tape lies horizontally (~96px tall) with ticks `0` `8k` `16k` `24k` `32,768`; readouts become a 2×2 key/value grid with sublabels beneath each value; controls stack full width (slider, presets row, precision chips row); expert strip wraps to two lines; arithmetic moves under readouts; the spool-tag check stays in flow under the strip.
  - **280px:** spool grid 8×4 mini (28px spools, 4px gaps, fits 252px); horizontal tape full width with only `0` and `32k` ticks plus the dynamic flag label; readouts single-column table (four rows, label left, value + unit right); preset chips 4 × 40px; precision chips 3 × 40px; expert strip stacks; no horizontal page scroll (only `CodeBlock` scrolls).
  - **Animates (no-preference only):** tape flag and highlighter fill ease to the new position ≤300ms ease-out; readout numbers swap instantly (no count-up tween, so dragging never lags). No ambient loop.
  - **Static reduced-motion pose:** default `ctx = 32,768`, `precision = bf16` loaded in full: flag at 32,768, tape highlighted end to end; readouts `KV / token 128 KiB (131,072 B)`, `Total KV 4.0 GiB (4.295 GB)`, `Weights 93.4 GB (86.99 GiB)`, `Total 97.7 GB (91.0 GiB)`; expert strip and spool tags visible. Every control works with instant swaps, no ease or fade.

- **Interaction:**
  - **State:** `ctx` (0–32,768, default 32,768), `precision` (`"bf16" | "int8" | "int4"`, default `"bf16"`). Check state separate: `pick` (`"no" | "yes" | null`), `showAnswer` (boolean).
  - **Derivation (one byte source of truth):** `bpe = precision === "bf16" ? 2 : precision === "int8" ? 1 : 0.5`; `perLayerPerToken = 2 * 8 * 128 * bpe` (4,096 / 2,048 / 1,024 B); `kvPerToken = 32 * perLayerPerToken` (131,072 / 65,536 / 32,768 B); `kvBytes = kvPerToken * ctx`; `weightBytes = 46_702_792_704 * bpe`; `totalBytes = weightBytes + kvBytes`. Use `MIXTRAL_8X7B` fields (`layers`, `kvHeads`, `headDim`, `params`) from `../../data`. Formatting: `KV / token` = integer KiB + `({kvPerToken:,} B)` (force integer so int4 shows `32 KiB`, `32,768 B`); `Total KV` binary = `kvBytes === 0 ? "0 B" : kvBytes >= 1024**3 ? (kvBytes / 1024**3).toFixed(1) + " GiB" : Math.round(kvBytes / 1024**2) + " MiB"`, decimal sub = `kvBytes === 0 ? "0 GB" : (kvBytes / 1e9).toFixed(3) + " GB"`; `Weights` decimal 1 dp + `≈` prefix when quantized, binary 2 dp GiB; `Total` decimal 1 dp + `≈` prefix when quantized, binary 1 dp GiB. Both totals are `toFixed` on the same `totalBytes`; no code path adds GB to GiB.
  - **Controls:**
    - `Context` native range: `min 0`, `max 32768`, `step 256`, `aria-valuetext` like `32,768 tokens`; Arrow keys ±256, Home → 0, End → 32,768; dragging updates live.
    - Preset buttons `0` / `1k` / `8k` / `32k` set `ctx` to 0 / 1024 / 8192 / 32768; `aria-pressed={ctx === value}`; none pressed between presets.
    - Precision buttons `bf16` / `int8` / `int4` in a `role="group" aria-label="Precision"`; single-select with `aria-pressed`; pressing the active chip keeps it active; Enter/Space activate.
  - **Live region (`aria-live="polite"`, one region, updates on every change):** `{precision}, {ctxLabel}: {kvPerToken:,} B per token; total {about}{totalGB} GB, {totalGiB} GiB` where `ctxLabel` is `0 tokens` / `1k` / `8k` / `32k` / `{ctx:,} tokens`, and `about` is `about ` only for int8/int4. Examples: `bf16, 32k: 131,072 B per token; total 97.7 GB, 91.0 GiB`; `int8, 32k: 65,536 B per token; total about 48.9 GB, 45.5 GiB`.
  - **Check inputs:** see Check yourself. Selecting a tag sets `pick`; tags remain enabled for retries; one `aria-live="polite"` status region below the tags carries tick/success/nudge/reveal; `Show answer` reveals the reveal copy at any time.
  - **Keyboard:** Tab order = context slider → four preset buttons → three precision chips → tag `No — attention is shared` → tag `Yes — 8 caches` → `Show answer`; visible focus ring (global dashed pen-blue outline, never removed); Enter/Space activate every button.
  - **Tap:** slider track 44px tall with 28px thumb; presets, precision chips and tags ≥ 40px tall at 608 (≥ 36px at 280), 8px gaps; no hover-only facts; no drag-only actions.

- **Copy:**
  - Heading (shell; do not repeat in component): `Only the shared part gets cached.`
  - Intro (shell; do not repeat in component): `Experts never get their own KV cache. Shared attention costs 128 KiB per token across all 32 layers.`
  - Paragraph above the spools: `During generation, attention needs every earlier token's K and V. The cache keeps them, so nothing earlier is recomputed; it lives only in the shared attention layers, never in the experts.`
  - Paragraph under the controls: `At bf16, each token adds 4,096 bytes per layer across 32 layers. Slide the context, or change precision, and watch the tape pay out.`
  - Scene labels and arrow notes: `32 shared attention layers`; `each spool 4,096 B/token`; `4 KiB × 32 = 128 KiB`; `0`, `8k`, `16k`, `24k`, `32,768 tokens`; `at 32,768: 4.0 GiB`; `KV / token`; `Total KV`; `Weights`; `Total`; `same bytes, two units`; `Experts: 0 extra cache — attention is shared.`; `experts: no cache`; `0 B`; `Context`; `32,768 tokens`; `0`, `1k`, `8k`, `32k`; `1k = 1,024 tokens`; `Precision`; `bf16`, `int8`, `int4`; `same precision for weights and KV · approx (ignores scales/activations)`; `93.4 GB + 4.3 GB = 97.7 GB`; `91.0 GiB`; `from bytes, never added to GB`; link `Show answer`.
  - Check copy: exact prompt, tags, nudges, success and reveal under Check yourself.
  - Caption/bridge: `Cache only the shared road. Next: why a batch of tokens keeps every expert bench busy.`
  - *(Prose count: heading 6 + intro 18 + paragraph above 31 + paragraph under 24 + bridge 16 = 95 words, excluding labels, diagram text and feedback strings.)*

- **Check yourself:** Format: **spool-tag two-chip claim** — two paper tags tied with string to the spool bundle, sitting in page flow directly under the expert strip (no card, no border; they are the spools' own tags).
  - Prompt (single pencil prompt line above the tags): `Does each of Mixtral's 8 experts keep its own KV cache?`
  - Tags (real `<button>`s, `aria-pressed`): `No — attention is shared` (correct) · `Yes — 8 caches`.
  - On `No — attention is shared`: mint hand-drawn tick (SVG, not a font glyph) + yellow highlighter swipe on the tag; success line `Right — no expert cache.`; reveal line: `No — attention is shared. The cache lives in the 32 shared attention layers: 128 KiB per token in bf16, 4.0 GiB at 32k context.`
  - On `Yes — 8 caches`: pencil ring on the chosen tag + gentle nudge (no red X, never "Wrong"): `Only attention reads the past; experts edit the current token's row, so they never store K or V.` The tag stays selectable; the learner can retry or press `Show answer`.
  - `Show answer`: always-visible underlined text button; reveals the reveal line in the same polite live region (never locks retries).
  - Keyboard/tap: tags are buttons in DOM order, Enter/Space activate, focus stays on the chosen tag; result + reveal share one `role="status" aria-live="polite"` element so each outcome is announced once. Reduced motion: tick, ring and swipe appear instantly with no tilt or wiggle.

- **Python snippet:** S6.0 `memory.py` — tested with `python3` (stdlib only; NumPy not needed).

```python
params, layers, n_kv, hd, ctx = 46_702_792_704, 32, 8, 128, 32_768
w_bytes = params * 2                                      # bf16: 2 bytes per weight
kv_tok = 2 * layers * n_kv * hd * 2                       # K and V, bf16: 131,072 B
kv_bytes = kv_tok * ctx
print(f"{params / 1e9:.1f}B params")
print(f"weights bf16: {w_bytes / 1e9:.1f} GB")
print(f"KV/token: {kv_tok:,} B = {kv_tok // 1024} KiB; 32k context: {kv_bytes / 1024**3:.1f} GiB")
total = w_bytes + kv_bytes
print(f"total: {total / 1e9:.1f} GB ({total / 1024**3:.1f} GiB)")
```

  - Expected output (verified with `python3`; this snippet uses only the standard library):
    ```text
    46.7B params
    weights bf16: 93.4 GB
    KV/token: 131,072 B = 128 KiB; 32k context: 4.0 GiB
    total: 97.7 GB (91.0 GiB)
    ```
  - Point at: `kv_tok = 2 * layers * n_kv * hd * 2  # K and V, bf16: 131,072 B` — K and V across all 32 shared attention layers, 8 KV heads (GQA, not 32 query heads), 128 dims, 2 bytes; `total = w_bytes + kv_bytes` — one byte sum printed twice: `/ 1e9` for decimal GB, `/ 1024**3` for binary GiB, never one added to the other. Render in `CodeBlock` with the exact output caption; no step controls.

- **Numbers:** all arithmetic verified with `python3`.
  - Provenance: HF `mistralai/Mixtral-8x7B-v0.1/config.json` — hidden_size 4096, intermediate_size 14336, num_hidden_layers 32, num_attention_heads 32, num_key_value_heads 8, vocab_size 32000, num_local_experts 8, num_experts_per_tok 2; params 46,702,792,704 (S4.2/S6.2 arithmetic).
  - Per layer per token bf16: `2 × 8 × 128 × 2 = 4,096 B`; × 32 layers = `131,072 B = 128 KiB` per token; per layer at 32k = `4,096 × 32,768 = 134,217,728 B = 128 MiB`.
  - bf16 weights: `46,702,792,704 × 2 = 93,405,585,408 B = 93.406 GB (93.4 GB) = 86.99 GiB`.
  - bf16 KV at 32,768: `131,072 × 32,768 = 4,294,967,296 B = 4.0 GiB = 4.295 GB`.
  - bf16 total: `93,405,585,408 + 4,294,967,296 = 97,700,552,704 B = 97.7006 GB (97.7 GB) = 90.9907 GiB (91.0 GiB)`. Never write "97.4 GB".
  - Full readout table (computed from bytes; `≈` prefix on Weights and Total for int8/int4; weights GiB 2 dp, total GiB 1 dp):

    | Precision | Context | KV / token | Total KV | Weights | Total |
    | --- | --- | --- | --- | --- | --- |
    | bf16 | 0 | 128 KiB (131,072 B) | 0 B (0 GB) | 93.4 GB (86.99 GiB) | 93.4 GB (87.0 GiB) |
    | bf16 | 1,024 | 128 KiB (131,072 B) | 128 MiB (0.134 GB) | 93.4 GB (86.99 GiB) | 93.5 GB (87.1 GiB) |
    | bf16 | 8,192 | 128 KiB (131,072 B) | 1.0 GiB (1.074 GB) | 93.4 GB (86.99 GiB) | 94.5 GB (88.0 GiB) |
    | bf16 | 32,768 | 128 KiB (131,072 B) | 4.0 GiB (4.295 GB) | 93.4 GB (86.99 GiB) | 97.7 GB (91.0 GiB) |
    | int8 | 0 | 64 KiB (65,536 B) | 0 B (0 GB) | ≈46.7 GB (43.50 GiB) | ≈46.7 GB (43.5 GiB) |
    | int8 | 1,024 | 64 KiB (65,536 B) | 64 MiB (0.067 GB) | ≈46.7 GB (43.50 GiB) | ≈46.8 GB (43.6 GiB) |
    | int8 | 8,192 | 64 KiB (65,536 B) | 512 MiB (0.537 GB) | ≈46.7 GB (43.50 GiB) | ≈47.2 GB (44.0 GiB) |
    | int8 | 32,768 | 64 KiB (65,536 B) | 2.0 GiB (2.147 GB) | ≈46.7 GB (43.50 GiB) | ≈48.9 GB (45.5 GiB) |
    | int4 | 0 | 32 KiB (32,768 B) | 0 B (0 GB) | ≈23.4 GB (21.75 GiB) | ≈23.4 GB (21.7 GiB) |
    | int4 | 1,024 | 32 KiB (32,768 B) | 32 MiB (0.034 GB) | ≈23.4 GB (21.75 GiB) | ≈23.4 GB (21.8 GiB) |
    | int4 | 8,192 | 32 KiB (32,768 B) | 256 MiB (0.268 GB) | ≈23.4 GB (21.75 GiB) | ≈23.6 GB (22.0 GiB) |
    | int4 | 32,768 | 32 KiB (32,768 B) | 1.0 GiB (1.074 GB) | ≈23.4 GB (21.75 GiB) | ≈24.4 GB (22.7 GiB) |

  - Exact quantized bytes: int8 weights 46,702,792,704 B, KV at 32k 2,147,483,648 B, total 48,850,276,352 B = 48.9 GB (45.5 GiB); int4 weights 23,351,396,352 B (23.35 GB → 23.4 GB), KV at 32k 1,073,741,824 B, total 24,425,138,176 B = 24.4 GB (22.7 GiB). Quantization ignores scales and activations — say "approx". The 1 dp total GiB at int4 ctx 0 (21.7) vs 2 dp weights GiB (21.75) is only rounding of the same bytes.
  - Check values: 8 experts, 0 extra cache; 32 shared attention layers; 128 KiB per token bf16; 4.0 GiB at 32k.
  - Tiny contrast (not on screen): Tiny Mixtral's KV per token at bf16 would be `2 × 2 layers × 2 KV heads × 16 dims × 2 B = 256 B`; not required in copy.

- **Hand-drawn details:**
  1. Spool 0 has a tied paper tag `4 KiB × 32 = 128 KiB` with a pencil arrow to the wire bundle entering the tape head — per-layer cost × layers on one tag.
  2. A torn red flag clipped to the tape at the current context (`32,768 tokens` by default) with pencil note `at 32,768: 4.0 GiB` at the tape foot.
  3. Margin arithmetic in pencil `93.4 GB + 4.3 GB = 97.7 GB`, then separately in pen-blue a circle around `91.0 GiB` with `from bytes, never added to GB` — the unit rule is drawn, not just stated.
  4. The taped expert strip `Experts: 0 extra cache — attention is shared.` with an ink stamp `experts: no cache` and eight tiny pencil benches each labelled `0 B`.

- **Avoid:** hold shelf / memory tray (GPT-2), pallet rack (Llama 3), bookmark pairs (BERT); drawing or naming a shelf/rack for the spools; adding a decimal GB figure to a GiB figure (no "97.4 GB"); saying only some layers cache K/V (all 32 shared attention layers do); implying experts cache anything; presenting quantized totals as exact (mark approx); a bordered quiz card for the tags; colour-only feedback; "Wrong" or a red X.

- **Implementation hints:**
  - Files: `src/mixtral/chapters/lesson6/Ch6_0KvCache.tsx` and `lesson.css` (all classes/keyframes `.mx6-` / `mx6-`); import `./lesson.css`; render inside `<main class="chapter">` only (no `<h1>`, no intro line).
  - Imports: `MIXTRAL_8X7B` from `../../data`; `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `MarginNote` from `../../../gpt2/kit/ui`; `roughLine`, `roughRect`, `roughEllipse`, `roughArrow` from `../../../lib/rough` with stable seed keys (`"mx6-kv-spool"`, `"mx6-kv-tape"`, `"mx6-kv-arrow"`); optional `Sketch` from `../../../components/Doodle`. No `Toggle`; no JS timers, so `usePrefersReducedMotion` is not needed (CSS-only transitions). Wrap in try/catch? Not needed.
  - State: `const [ctx, setCtx] = useState(32768); const [precision, setPrecision] = useState<"bf16" | "int8" | "int4">("bf16");` plus check state (`pick`, `showAnswer`). Derivation in pure helpers (`bpeFor`, `kvPerToken`, `totalBytes`, formatters) with unit tests pinning all 12 rows of the table above.
  - Layout: `.mx6-kv-bench { display: grid; grid-template-columns: 196px 60px minmax(0, 1fr); gap: 16px; align-items: stretch; }` base; at `@container (max-width: 560px)` (480 layout) tighten the three columns (spools 4×8 at ~34px, vertical tape ~44px, readout values one step smaller). At `@container (max-width: 420px)` (350 layout) switch to spool grid 8×4 with `repeat(8, minmax(0, 1fr))`, horizontal tape and 2×2 readout grid; at `@container (max-width: 315px)` (280 layout) go single-column readouts (four rows), 28px spools and 0/32k tape ticks. Put `container-type: inline-size` on the chapter root.
  - Spools: map 32 decorative spool items with `aria-hidden="true"`; real text `32 shared attention layers` carries the count. Tape tick labels are real HTML text, not SVG-only. Highlighter fill uses a CSS custom property `--mx6-fill` (percentage) on the tape; flag position uses `top`/`left` percent.
  - Motion: transitions on flag transform/fill only inside `@media (prefers-reduced-motion: no-preference)`, duration ≤300ms, ease-out; base rules have no transition so reduced motion snaps.
  - A11y: a single visually hidden or small styled `role="status" aria-live="polite"` summary line announces the template above; do not put `aria-live` on the four big readouts. Preset chips: `<button type="button" aria-pressed={ctx === value}>`.

---

## 6.1 — Batching · "Why a crowd makes sparse cheaper."

- **Intro (one line, shown under the title):** `One token wakes 2 experts per layer, but a GPU hates tiny chores. In a batch, the busiest queue sets the pace.`
- **Why this, now:** One token already wakes 2 experts per layer; serving one token at a time leaves expert stacks mostly idle. Batching tokens queues rows at each expert so bigger stacks do real work per step — and the seeded sample shows a real tie that must be reported honestly.
- **Main visual:** **The supermarket checkouts** — open-paper scene, ~440px tall at 608px, no frame; 8 checkout lanes for experts 0–7, each drawn as a small till/counter with a queue of hand baskets in front (no conveyor belt).
  - *Scene header row:* pencil caption `seeded sample · NumPy seed 7` (left); hand-drawn stopwatch (crown, one hand, no ticking) with face numeral = busiest load count and small unit `loads`; beside it `pace: {busiest summary}` (default `pace: experts 2 & 7 — 7 loads each`); pencil note under it `busiest queue sets the step time`. At 608 the stopwatch hangs from a nail over the busiest lane column (a rough pencil bracket spans both lanes when tied); at 350/280 it sits in the header row with small pencil arrows to the busiest lane(s).
  - *Lanes (8 in one row at 608):* each lane has a hanging sign (`expert 0` … `expert 7`; large numeral, small word), a hand-drawn till/counter at the base, and a stack of baskets queued in front of it — one basket per load, stacked bottom-up, each carrying a tiny pencil token index (0–15) at ≥350px; under each counter the count numeral `{counts[i]}`. Empty lanes show a dashed empty spot and `0`. The busiest lane(s) receive a pencil oval around the lane and sign; when tied, a bracket spans both tied lanes and both are named — never a single "the busiest". A small pencil note appears by the quietest lane when the minimum is unique (`quietest: expert 3 — 1 load` at B=16; `quietest: expert 3 — 0 loads` at B=8; hidden when several lanes tie for minimum).
  - *Lane readout under the row:* `batch {batch} · {2 × batch} loads` and the count list `[2, 4, 7, 1, 2, 5, 4, 7]` in `Py`-style monospace.
  - *Margin pencil notes:* `all 46.7B weights still in memory` and `12.9B awake = compute, not memory`.
  - *Controls (below scene):* `Batch size` native range slider `min 1 max 16 step 1` (default 16), value output `16 tokens`, tick labels `1` / `16`; 44×44px `−` / `+` buttons (`aria-label="Decrease batch size"` / `"Increase batch size"`, disabled at bounds).
  - *Checkout leader board (page flow under the controls, no card border):* hand-lettered header `Checkout leader board · batch 8`; an 8-bar mini strip with numerals `1 3 4 0 1 3 1 3` beneath the bars (experts 0–7); prompt line; three torn lane cards (buttons) `Expert 2 — 4 loads`, `Expert 1 — 3 loads`, `Expert 3 — 0 loads`; feedback line below.
  - **480px:** same single row of 8 lanes with 6px gaps and slightly smaller baskets; header wraps its label above the lane row; controls full width; leader-board cards stay one row.
  - **350px:** lanes reflow to a 4×2 grid; stopwatch moves to the header row with the text `pace: …` and small pencil arrows to the busiest lanes (no bracket across grid rows); basket token tags stay; controls stack (slider full width, −/+ beside the output); leader-board bars full width, cards wrap to two rows; lane numerals and counts remain text.
  - **280px:** lanes become 8 labelled rows `Expert 0` … `Expert 7`, each with a horizontal bar (width = count ÷ 7 of the track), count numeral and `loads`; all pace text stays visible (`pace: experts 2 & 7 — 7 loads each`); slider full width with 44px −/+ buttons; leader-board cards stack vertically full width (min-height 44px); no horizontal scroll.
  - **Animates (no-preference only):** when batch changes, added or removed baskets scale/fade into place ≤250ms ease-out; the leader oval/bracket and stopwatch face settle ≤200ms. No looping stopwatch, no ticking timer, no autoplay.
  - **Static reduced-motion pose:** default `batch = 16`: counts `[2, 4, 7, 1, 2, 5, 4, 7]`, 32 loads total; stopwatch face `7` and unit `loads`; header `pace: experts 2 & 7 — 7 loads each`; pencil ovals around lanes 2 and 7 with bracket label `tie`; quietest note at lane 3 `quietest: expert 3 — 1 load`; leader board waiting. Every change snaps instantly; all controls usable.

- **Interaction:**
  - **State:** `batch` (1–16, default 16); check state separate: `checkPick` (`"e2" | "e1" | "e3" | null`), `showAnswer` (boolean). No timers, no RNG in JS.
  - **Constant (verified once against `default_rng(7)`; no RNG in the component):** `SEED7_TOP2 = [[7,1],[7,2],[7,5],[0,5],[2,5],[4,6],[1,2],[2,1],[3,2],[7,2],[2,6],[0,5],[7,1],[6,7],[6,4],[7,5]]` (equals `np.argsort(-np.random.default_rng(7).normal(size=(16, 8)), axis=1)[:, :2]`).
  - **Derivation:** start with `[0,0,0,0,0,0,0,0]`; for `t = 0 … batch − 1` add 1 to the two experts in `SEED7_TOP2[t]`. `maxCount = Math.max(...counts)`; `leaders = counts.flatMap((n, i) => (n === maxCount ? [i] : []))`; `minCount = Math.min(...counts)`; `quietIndices = counts.flatMap((n, i) => (n === minCount ? [i] : []))`. Display `counts` as `[2, 4, 7, 1, 2, 5, 4, 7]` (`", "` join); total loads `2 * batch`.
  - **Busiest summary (used in header and live region):** one leader → `expert {L} — {max} {load/loads}`; two → `experts {A} & {B} — {max} {load/loads} each`; three (batch 7: leaders 2, 5, 7) → `experts 2, 5 & 7 — 3 {load/loads} each`. Stopwatch face shows `{max}` only. Singular/plural: `1 load`, `0 loads`, `7 loads`.
  - **Quietest pencil note:** shown only when `quietIndices.length === 1`: `quietest: expert {q} — {minCount} {load/loads}` (batches 6–8: expert 3, 0 loads; batches 9–16: expert 3, 1 load).
  - **Controls:** `Batch size` native range (`min 1 max 16 step 1`), `aria-valuetext="{batch} tokens"`; Left/Down −1, Right/Up +1, Home 1, End 16. `−` / `+` buttons step ±1, disabled at 1 and 16; clamp in handler.
  - **Live region (`aria-live="polite"`, one region; updates on every change):** `Batch {batch}: loads [{counts}]. Busiest {busiest and-form}, {max} {load/loads}{each}. {2 × batch} loads total.` Where and-form is `expert 2` or `experts 2 and 7` or `experts 2, 5 and 7`; `each` is ` each` when leaders.length > 1. Examples: `Batch 8: loads [1, 3, 4, 0, 1, 3, 1, 3]. Busiest expert 2, 4 loads. 16 loads total.` · `Batch 16: loads [2, 4, 7, 1, 2, 5, 4, 7]. Busiest experts 2 and 7, 7 loads each. 32 loads total.` · `Batch 1: loads [0, 1, 0, 0, 0, 0, 0, 1]. Busiest experts 1 and 7, 1 load each. 2 loads total.`
  - **Check inputs:** the three leader-board cards are `<button>`s; tapping sets `checkPick`; cards stay enabled for retries; one `aria-live="polite"` status region below the board carries success/nudge/reveal; `Show answer` reveals the reveal copy at any time.
  - **Keyboard:** Tab order = slider → − → + → card `Expert 2 — 4 loads` → card `Expert 1 — 3 loads` → card `Expert 3 — 0 loads` → `Show answer`; Enter/Space activate; focus ring visible.
  - **Tap:** slider track 44px, thumb 28px; −/+ and cards ≥ 44px at every width, gaps ≥ 8px; lanes are not interactive (baskets and tills `aria-hidden`; counts and pace are real text); no drag-only actions.

- **Copy:**
  - Heading (shell; do not repeat in component): `Why a crowd makes sparse cheaper.`
  - Intro (shell; do not repeat in component): `One token wakes 2 experts per layer, but a GPU hates tiny chores. In a batch, the busiest queue sets the pace.`
  - Paragraph above scene: `Every token still wakes only two experts. But a lane with seven baskets takes longer than a lane with none, so the whole batch waits for its busiest lane.`
  - Paragraph under controls: `Eight tokens leave the longest queue at 4. Sixteen leave it at 7. More tokens per step, same loaded experts.`
  - Scene labels and arrow notes: `seeded sample · NumPy seed 7`; `pace`; `loads`; `busiest queue sets the step time`; `expert 0` … `expert 7`; `batch {batch} · {2 × batch} loads`; `tie`; `quietest: expert 3 — 1 load` / `quietest: expert 3 — 0 loads`; `all 46.7B weights still in memory`; `12.9B awake = compute, not memory`; controls `Batch size`, `16 tokens`, `−`, `+`, aria-labels `Decrease batch size` / `Increase batch size`; leader board `Checkout leader board · batch 8`; `Show answer`.
  - Check copy: exact prompt, cards, nudges, success and reveal under Check yourself.
  - Caption/bridge: `Every weight stays in memory; only the pace changes. Next: scale Tiny Mixtral up to the real 8x7B numbers.`
  - *(Prose count: heading 6 + intro 22 + paragraph above 29 + paragraph under 20 + bridge 19 = 96 words, excluding labels, diagram text and feedback strings.)*

- **Check yourself:** Format: **checkout leader-board pick** — three torn lane cards resting on a small hand-ruled leader-board plank in page flow under the controls (no card border, no quiz panel), with the batch-8 bar strip above them.
  - Prompt (single pencil prompt line above the cards): `At batch size 8, which expert gets the longest queue?`
  - Cards (buttons, exact text): `Expert 2 — 4 loads` (correct) · `Expert 1 — 3 loads` · `Expert 3 — 0 loads`.
  - On `Expert 2 — 4 loads`: mint hand-drawn tick (SVG) + yellow highlighter swipe on the card; success line `Right — expert 2 leads batch 8.`; reveal: `Expert 2 leads with 4 loads at batch size 8 ([1, 3, 4, 0, 1, 3, 1, 3]). At 16 tokens experts 2 and 7 tie at 7 loads each.` (the bracketed list in `Py` monospace, no backtick glyphs).
  - On `Expert 1 — 3 loads`: pencil ring on the card + gentle nudge: `Expert 1 has 3 loads; check expert 2.`
  - On `Expert 3 — 0 loads`: pencil ring on the card + gentle nudge: `Expert 3 has 0 loads at batch 8 — look at the bar heights.` (the leader-board strip shows expert 3's bar as an empty baseline with `0`).
  - `Show answer`: always-visible underlined text button; reveals the reveal sentence in the same polite live region. Cards stay enabled for retries; no red X, never "Wrong"; feedback is text + tick/ring (never colour alone).
  - Keyboard/tap: cards are buttons in DOM order with Enter/Space; `role="status" aria-live="polite"`; focus stays on the pressed card; reduced motion shows tick/ring/highlighter instantly with no tilt.

- **Python snippet:** S6.1 `batching.py` — tested with `python3` + NumPy 2.5.4.

```python
import numpy as np

rng = np.random.default_rng(7)
logits = rng.normal(size=(16, 8))                  # 16 tokens × 8 experts, seeded
top2 = np.argsort(-logits, axis=1)[:, :2]          # (16, 2) top-2 per token
counts = np.bincount(top2.ravel(), minlength=8)    # rows queued per expert
print(counts.tolist(), "sum", int(counts.sum()))
print("busiest:", np.flatnonzero(counts == counts.max()).tolist(), "count", int(counts.max()), "| quietest:", int(counts.min()))
half = np.bincount(top2[:8].ravel(), minlength=8)  # batch of 8: first 8 tokens
print("batch 8:", half.tolist(), "busiest expert", int(half.argmax()), "count", int(half.max()))
```

  - Expected output (verified):
    ```text
    [2, 4, 7, 1, 2, 5, 4, 7] sum 32
    busiest: [2, 7] count 7 | quietest: 1
    batch 8: [1, 3, 4, 0, 1, 3, 1, 3] busiest expert 2 count 4
    ```
  - Point at: `logits = rng.normal(size=(16, 8))  # 16 tokens × 8 experts, seeded` — one fixed sample so every learner sees identical queues; `counts = np.bincount(top2.ravel(), minlength=8)  # rows queued per expert` — one increment per token-expert assignment (2 per token); `np.flatnonzero(counts == counts.max()).tolist()` — reports the tie `[2, 7]` honestly instead of a lone argmax (note `quietest: 1` prints the minimum **count** in loads, not an expert index; the quietest expert is 3); `top2[:8]` — batch 8 is the prefix of the first 8 tokens, no re-draw. Render in `CodeBlock` with the exact output caption.

- **Numbers:**
  - Seed-7 top-2 pairs (tokens 0–15): `[[7,1],[7,2],[7,5],[0,5],[2,5],[4,6],[1,2],[2,1],[3,2],[7,2],[2,6],[0,5],[7,1],[6,7],[6,4],[7,5]]`.
  - Prefix counts table (all verified with `python3`; `sum = 2B`; `leaders` names every tied maximum):

    | B | counts (experts 0–7) | leaders | max | unique quietest |
    | --- | --- | --- | --- | --- |
    | 1 | [0, 1, 0, 0, 0, 0, 0, 1] | 1, 7 | 1 | none |
    | 2 | [0, 1, 1, 0, 0, 0, 0, 2] | 7 | 2 | none |
    | 3 | [0, 1, 1, 0, 0, 1, 0, 3] | 7 | 3 | none |
    | 4 | [1, 1, 1, 0, 0, 2, 0, 3] | 7 | 3 | none |
    | 5 | [1, 1, 2, 0, 0, 3, 0, 3] | 5, 7 | 3 | none |
    | 6 | [1, 1, 2, 0, 1, 3, 1, 3] | 5, 7 | 3 | expert 3 (0) |
    | 7 | [1, 2, 3, 0, 1, 3, 1, 3] | 2, 5, 7 | 3 | expert 3 (0) |
    | 8 | [1, 3, 4, 0, 1, 3, 1, 3] | 2 | 4 | expert 3 (0) |
    | 9 | [1, 3, 5, 1, 1, 3, 1, 3] | 2 | 5 | expert 3 (1) |
    | 10 | [1, 3, 6, 1, 1, 3, 1, 4] | 2 | 6 | expert 3 (1) |
    | 11 | [1, 3, 7, 1, 1, 3, 2, 4] | 2 | 7 | expert 3 (1) |
    | 12 | [2, 3, 7, 1, 1, 4, 2, 4] | 2 | 7 | expert 3 (1) |
    | 13 | [2, 4, 7, 1, 1, 4, 2, 5] | 2 | 7 | expert 3 (1) |
    | 14 | [2, 4, 7, 1, 1, 4, 3, 6] | 2 | 7 | expert 3 (1) |
    | 15 | [2, 4, 7, 1, 2, 4, 4, 6] | 2 | 7 | expert 3 (1) |
    | 16 | [2, 4, 7, 1, 2, 5, 4, 7] | 2, 7 | 7 | expert 3 (1) |

  - Required seed checkpoints: B1 `[0,1,0,0,0,0,0,1]` leaders 1,7 (1); B4 `[1,1,1,0,0,2,0,3]` busiest 7 (3); B8 `[1,3,4,0,1,3,1,3]` busiest 2 (4), quietest 3 (0); B12 `[2,3,7,1,1,4,2,4]` busiest 2 (7); B16 `[2,4,7,1,2,5,4,7]` busiest 2 & 7 tie (7), quietest 3 (1), sum 32.
  - Stopwatch face = busiest count in loads (no seconds, no invented speedup); label `busiest queue sets the step time`.
  - Provenance: config `num_experts_per_tok: 2` (two loads per token); seeded sample is an illustrative fixed draw, not lab data; paper reports routing overhead and qualitatively faster inference at low batch sizes and higher throughput at large batch sizes (no numbers invented); memory holds all 46.7B weights (93.4 GB bf16 from 6.0), while active 12.9B / 12,879,925,248 (from 6.2) is per-token compute, not memory.
  - Check values: batch 8 counts `[1, 3, 4, 0, 1, 3, 1, 3]`: expert 2 = 4, expert 1 = 3, expert 3 = 0; at batch 16 experts 2 and 7 tie at 7 loads each.

- **Hand-drawn details:**
  1. Each checkout lane is a small till/counter with a queue of hand baskets, each basket carrying its tiny pencil token index (0–15) at ≥350px so any queue traces back to the seeded sample.
  2. A pencil oval around the leading lane, or a two-lane bracket labelled `tie` when leaders tie (default B=16: lanes 2 and 7 both ovaled, stopwatch reading `7`, header `7 loads each`).
  3. Stopwatch hanging from a nail over the pace header, face reading the busiest count, pencil arrow note `busiest queue sets the step time`; never drawn ticking.
  4. Pencil margin notes `all 46.7B weights still in memory` and `12.9B awake = compute, not memory`; leader-board cards have perforated tear edges.

- **Avoid:** radio mixing-desk / dial-a-bench / scale / type-case (GPT-2, Llama 3, BERT), and conveyor belts (GPT-2 parcel conveyors) — draw queues in front of tills, no belt; claiming equal load at B=16 (experts 2 and 7 tie at 7; expert 3 gets 1; experts 0 and 4 get 2); hiding the tie or presenting a single argmax as "the busiest"; claiming active parameters are memory; inventing seconds or speedup factors; autoplay, ticking timers, or `Math.random()` in JS; colour-only lane distinction; "Wrong" or a red X; bordered quiz cards.

- **Implementation hints:**
  - Files: `src/mixtral/chapters/lesson6/Ch6_1Batching.tsx` and `lesson.css` (all classes/keyframes `.mx6-` / `mx6-`); render inside `<main class="chapter">` only; import `./lesson.css`.
  - Imports: `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py` from `../../../gpt2/kit/ui`; `roughLine`, `roughEllipse`, `roughArrow`, `roughRect` from `../../../lib/rough` with stable seeds per lane/stopwatch/bracket. No `../../data` imports required (labels only). No timers/autoplay, so `usePrefersReducedMotion` is not needed; CSS transitions live only inside `@media (prefers-reduced-motion: no-preference)`.
  - State: `const [batch, setBatch] = useState(16);` plus check state. `SEED7_TOP2: ReadonlyArray<readonly [number, number]>`; pure helpers `countsFor(b)`, `leadersOf(counts)`, `quietestOf(counts)`, `busiestText(counts)`; unit tests pin every table row above, especially B=8 counts and the B=16 tie `[2, 7]`.
  - Layout: `.mx6-batch-lanes { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 8px; }` base; at `@container (max-width: 560px)` (480 layout) keep 8 columns, tighten gaps to 6px and shrink baskets; at `@container (max-width: 420px)` (350 layout) switch to `repeat(4, minmax(0, 1fr))` (4×2); at `@container (max-width: 315px)` (280 layout) switch to 8 rows `grid-template-columns: 76px minmax(0, 1fr) auto` with horizontal bars. Root has `container-type: inline-size`.
  - Shared `Slider` has no stepper buttons: render `Slider` for `Batch size` and add local `.mx6-step-btn` `−` / `+` buttons in a row with it (min 44×44px at every width); clamp values 1–16.
  - Basket stacks: render `counts[i]` decorative baskets in a `flex-direction: column-reverse` stack capped at 7 (max count) so lane height stays stable; each basket is `aria-hidden="true"`; counts and pace are real text. Leader-board mini bars: eight bars with `height = count / 7`, numeral under each bar and expert index below.

---

## 6.2 — Scale · "Dial up the real Mixtral."

- **Intro (one line, shown under the title):** `Eight experts, pick two, 32 layers, 4096 wide, 32,000 pieces. Total climbs to 46.7B while active stays at 12.9B.`
- **Why this, now:** Tiny Mixtral already has every piece. Turning each dimension up to the released Mixtral 8x7B shows how total and active pull apart: 96.6% of all weights sit in the experts, and the k bookmark decides how many expert stacks wake for one token.
- **Main visual:** **The two-column tally sheet with a k bookmark** — open-paper scene, ~540px tall at 608px, no frame; the tally sheet is one hand-ruled paper sheet object (no rounded card border, no RoughFrame).
  - *Tally sheet (left, ~384px at 608; ruled pencil paper on `paper-2` with a torn top edge):* two hand-ruled columns — `TOTAL` (sub `every installed weight`) and `ACTIVE` (sub `one token touches`) — divided by a pencil double rule. Five ruled line items, each opening with a small hand-drawn 5-stroke tally glyph and exact comma-grouped integers in both columns:

    | line item | Tiny TOTAL | Tiny ACTIVE (k=2) | Real TOTAL | Real ACTIVE (k) |
    | --- | --- | --- | --- | --- |
    | `embedding table` | 16,384 | 16,384 | 131,072,000 | 131,072,000 |
    | `untied head` | 16,384 | 16,384 | 131,072,000 | 131,072,000 |
    | `final norm` | 64 | 64 | 4,096 | 4,096 |
    | `shared layers × 2` / `shared layers × 32` | 25,856 | 25,856 | 1,343,488,000 | 1,343,488,000 |
    | `experts × 2` / `experts × 32` | 196,608 | 49,152 | 45,097,156,608 | k × 5,637,144,576 (k=1 5,637,144,576; k=2 11,274,289,152; k=3 16,911,433,728; k=4 22,548,577,920) |
    | **TOTAL / ACTIVE** | **255,296** | **107,840** | **46,702,792,704** | **k=1 7,242,780,672; k=2 12,879,925,248; k=3 18,517,069,824; k=4 24,154,214,400** |

    Pencil sub-labels beside the shared and expert rows: `41,984,000 × 32` and `8 × 32 × 176,160,768` (Real); `12,928 × 2` and `8 × 2 × 12,288` (Tiny).
  - *k bookmark band (bottom of the sheet, full sheet width):* label `8 expert stacks` + `32 layers each` (Real) / `2 layers each` (Tiny); eight ruled stack slots numbered `0`–`7`, each a tall tally column stamped `5.64B` (sub `5,637,144,576`) in Real or `24,576` in Tiny; a red V-notched ribbon bookmark sits at the boundary after the first k stacks — between slot k − 1 and slot k (before slot 0 when k = 1) — labelled `k = 2`. In the ACTIVE half, the first k slots are inked and stamped `awake`, the rest stay dashed and stamped `asleep`; in TOTAL all eight stay inked `installed`. Moving k slides the bookmark one slot and fills or empties one expert stack.
  - *Margin readouts (right column, ~200px at 608):* big `ratio` `3.63×` (star-stamped), `active share` `27.6%`, `expert share` `96.6%` with pencil sub `experts hold 45,097,156,608 of all weights` (Tiny: `2.37×`, `42.2%`, `77.0%`, `experts hold 196,608 of all weights`). Pencil note `name says 8×7B; paper rounds 47B / 13B`.
  - *Stamp:* when mode is Real and k = 2, a marker-red double-ring rubber stamp rotated −6° sits across the sheet's lower-right corner reading `match: Mixtral 8x7B`; it lifts/fades (≤150ms; instant under reduced motion) whenever mode or k moves away and returns when back to Real k=2.
  - *Controls (right column under readouts):* `Model` Toggle off `Tiny Mixtral` / on `Mixtral 8x7B`; `top-k` slider `min 1 max 4 step 1` with 44×44px `−` / `+` buttons and value output `2`; in Tiny the slider and −/+ are disabled with visible note `Tiny uses top-2`.
  - *Check slips (full width below sheet and controls, page flow):* hand label `Tally slips · Mixtral 8x7B`; prompt line; three perforated slips (`Total stays; active rises 5.64B`, `Both rise 5.64B`, `Active stays; total rises`); feedback line below.
  - **480px:** sheet left (~310px) + controls right (~146px); numerals step down to ~14px, stack slots shrink, readouts stay in the right column; slips wrap to two rows if needed; no horizontal overflow.
  - **350px:** single column stack: tally sheet full width (label row then TOTAL / ACTIVE value columns still side by side, 13–14px numerals with commas); k bookmark band inside the sheet with 8 slots in one row (~36px each); readouts as a three-up strip (ratio / active share / expert share); controls full width; slips wrap to two rows; stamp moves inline above the sheet footer.
  - **280px:** tally rows become full-width paired blocks — label line, then `total {integer}` and `active {integer}` on separate labelled lines (never clipped, no horizontal scroll); k bookmark band wraps to 2 rows of 4 slots (`E0 · 5.64B` …) with a text line `k = 2 → first 2 stacks awake`; readouts stack as three labelled rows; Toggle and top-k controls wrap and stack (slider full width, −/+ 44px); slips stack vertically full width (min-height 44px).
  - **Animates (no-preference only):** moving k slides the red bookmark ≤300ms ease-out, inks the newly awake stack's tally strokes (≤300ms) and re-inks the ACTIVE experts-row tally glyph; Tiny/Real switch re-inks rows with a ≤300ms stagger; stamp lands/fades ≤150ms. No ambient loop.
  - **Static reduced-motion pose:** default Real, k = 2: TOTAL `46,702,792,704`, ACTIVE `12,879,925,248`, ratio `3.63×`, active share `27.6%`, expert share `96.6%`; bookmark at k = 2 (between slots 1 and 2); slots 0–1 `awake`, slots 2–7 `asleep` in ACTIVE; `match: Mixtral 8x7B` stamp visible; every tally glyph fully inked. Controls work instantly with no slide, ink or fade.

- **Interaction:**
  - **State:** `mode` (`"real" | "tiny"`, default `"real"`), `realK` (1–4, default 2), displayed `k = mode === "real" ? realK : 2`; check state separate (`slipPick`, `showAnswer`). Toggle checked = `mode === "real"` (on = `Mixtral 8x7B`, off = `Tiny Mixtral`). Switching to Tiny displays k = 2 and disables the slider and −/+ (`disabled` + `aria-disabled="true"`, visible note `Tiny uses top-2`); switching back to Real restores `realK` unchanged (default 2). Changing k in Real updates `realK`.
  - **Pure math (one source of truth; no hardcoded totals in JSX):** `parts(d, h, L, V, nq, nkv, E = 8)` returns `hd = d / nq; attn = d*d + 2*d*nkv*hd + d*d; shared = attn + d*E + 2*d; expert = 3*d*h; nonExpert = 2*V*d + d + L*shared; expertsTotal = L*E*expert; perExpertStack = L*expert; total = nonExpert + expertsTotal`. Real: `parts(4096, 14336, 32, 32000, 32, 8)` → shared 41,984,000; expert 176,160,768; perExpertStack 5,637,144,576; expertsTotal 45,097,156,608; nonExpert 1,605,636,096; total 46,702,792,704. `active = nonExpert + k * perExpertStack`; `ratio = (total / active).toFixed(2) + "×"`; `activeShare = (active / total * 100).toFixed(1) + "%"`; `expertShare = (expertsTotal / total * 100).toFixed(1) + "%"`. Tiny: `parts(64, 64, 2, 256, 4, 2)` → shared 12,928; expert 12,288; perExpertStack 24,576; expertsTotal 196,608; nonExpert 58,688; total 255,296; `active(2) = 107,840`; ratio `2.37×`; activeShare `42.2%`; expertShare `77.0%`.
  - **Formatting:** manual comma grouping for every integer (locale-free helper: `String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",")` — do not use `toLocaleString`); ratios 2 dp with `×`; shares 1 dp with `%`. Never write active as `13B`; exact `12,879,925,248` is primary (12.9B only as shorthand paired with the exact integer).
  - **Controls:** `Toggle` (id `mx6-scale-mode`, label `Model`, offText `Tiny Mixtral`, onText `Mixtral 8x7B`); `top-k` native range min 1 max 4 step 1, `aria-valuetext="top-{k}"`, arrows/Home/End; `−` / `+` buttons (`aria-label="Decrease top-k"` / `"Increase top-k"`), disabled at 1 / 4 and whenever mode is Tiny. Targets ≥ 44px at 608, ≥ 40px at 350, ≥ 36px at 280, gaps ≥ 8px.
  - **Live region (`aria-live="polite"`, one region; updates on mode/k change):** `{Tiny Mixtral | Mixtral 8x7B}, top-{k}: total {total:,}; active {active:,}; ratio {ratio}.` Append ` Match: Mixtral 8x7B.` when `mode === "real" && k === 2`. Example: `Mixtral 8x7B, top-2: total 46,702,792,704; active 12,879,925,248; ratio 3.63×. Match: Mixtral 8x7B.`
  - **Check inputs:** slips are `<button>`s; tapping sets `slipPick`; slips stay enabled for retries; one `aria-live="polite"` status region below the slips carries success/nudge/reveal; `Show answer` reveals the reveal copy at any time. Slip text is static for Mixtral 8x7B regardless of current mode/k (the header names the model).
  - **Keyboard:** Tab order = Model toggle → top-k slider (skipped while disabled in Tiny) → − → + → three slips → `Show answer`; Enter/Space activate; focus ring visible.
  - **Tap:** Toggle is a native button; slider track 44px, thumb 28px; no drag-only actions; total is invariant in k by construction.

- **Copy:**
  - Heading (shell; do not repeat in component): `Dial up the real Mixtral.`
  - Intro (shell; do not repeat in component): `Eight experts, pick two, 32 layers, 4096 wide, 32,000 pieces. Total climbs to 46.7B while active stays at 12.9B.`
  - Paragraph above the sheet: `Tiny Mixtral and Mixtral 8x7B share one blueprint. The tally sheet counts every weight installed, then the smaller column a single token actually touches.`
  - Paragraph under the controls: `Total never moves when top-k changes: every expert stays installed. Active follows the bookmark — each extra expert adds its 32-layer stack.`
  - Scene labels and notes: `TOTAL`; `every installed weight`; `ACTIVE`; `one token touches`; `embedding table`; `untied head`; `final norm`; `shared layers × 32` / `shared layers × 2`; `experts × 32` / `experts × 2`; `41,984,000 × 32`; `8 × 32 × 176,160,768`; `12,928 × 2`; `8 × 2 × 12,288`; `8 expert stacks`; `32 layers each` / `2 layers each`; `5.64B`; `5,637,144,576`; `24,576`; `installed`; `awake`; `asleep`; `k = 2`; `k = 2 → first 2 stacks awake` (280); `E0 · 5.64B` (280 slots); `ratio`; `active share`; `expert share`; `experts hold 45,097,156,608 of all weights`; `experts hold 196,608 of all weights`; `name says 8×7B; paper rounds 47B / 13B`; stamp `match: Mixtral 8x7B`; controls `Model`; `top-k`; `2`; `Tiny uses top-2`; `Show answer`; check header `Tally slips · Mixtral 8x7B`.
  - Check copy: exact prompt, slips, nudges, success and reveal under Check yourself.
  - Caption/bridge: `Total stays fixed, active follows k. Next: fold the whole machine onto one page.`
  - *(Prose count: heading 5 + intro 19 + paragraph above 24 + paragraph under 21 + bridge 14 = 83 words, excluding labels, diagram text and feedback strings.)*

- **Check yourself:** Format: **tally-slip cause-effect pick** — three perforated paper tally slips sitting on the page directly under the sheet (buttons; dashed tear-off top edge, tilted 1–2°, no bordered card); header names the model `Tally slips · Mixtral 8x7B`.
  - Prompt (single pencil prompt line above the slips): `Raise top-k from 2 to 3. What happens to total and active parameters?`
  - Slips (exact labels): `Total stays; active rises 5.64B` (correct) · `Both rise 5.64B` · `Active stays; total rises`.
  - On `Total stays; active rises 5.64B`: mint hand-drawn tick (SVG) + yellow highlighter swipe + slight tilt as if torn off (instant under reduced motion); success line `Right — one more expert stack wakes per layer.`; reveal: `Total stays 46,702,792,704; active rises by 32 × 176,160,768 = 5,637,144,576 to 18,517,069,824 (k=3).`
  - On `Both rise 5.64B`: pencil ring + gentle nudge: `Installed weights don't change when top-k changes; only more of them wake.`
  - On `Active stays; total rises`: pencil ring + gentle nudge: `Active is what one token touches — choosing 3 experts touches one more expert per layer.`
  - `Show answer`: always-visible underlined text button; reveals the reveal sentence in the same polite live region. Slips stay enabled for retries; no red X, never "Wrong"; feedback uses text + tick/ring, never colour alone.
  - Keyboard/tap: slips are buttons in DOM order with Enter/Space; `role="status" aria-live="polite"`; focus stays on the picked slip. Toggling to Real and dragging top-k to 3 is encouraged as a way to verify the claim.

- **Python snippet:** S6.2 `moe_params.py` — tested with `python3` (stdlib only).

```python
def moe_params(d, h, L, V, E=8, k=2, nq=32, nkv=8):
    hd = d // nq
    attn = d * d + 2 * d * nkv * hd + d * d           # Q, K, V, O (no bias)
    shared = attn + d * E + 2 * d                     # attention + router + 2 norms
    expert = 3 * d * h                                # SwiGLU gate, up, down
    total = 2 * V * d + d + L * (shared + E * expert) # emb + untied head + final norm
    active = 2 * V * d + d + L * (shared + k * expert)
    return total, active

t_tot, t_act = moe_params(64, 64, 2, 256, nq=4, nkv=2)
r_tot, r_act = moe_params(4096, 14336, 32, 32000)
print("tiny:", t_tot, t_act, "| ratio", round(t_tot / t_act, 2))
print("8x7B:", r_tot, r_act, "| ratio", round(r_tot / r_act, 2))
print("k=3 active:", r_act + 32 * 3 * 4096 * 14336, "(+5.64B), total unchanged")
```

  - Expected output (verified):
    ```text
    tiny: 255296 107840 | ratio 2.37
    8x7B: 46702792704 12879925248 | ratio 3.63
    k=3 active: 18517069824 (+5.64B), total unchanged
    ```
  - Point at: `total = 2 * V * d + d + L * (shared + E * expert)  # emb + untied head + final norm` — no `k` in the total line, so total is invariant; `active = 2 * V * d + d + L * (shared + k * expert)` — only chosen experts count; `r_act + 32 * 3 * 4096 * 14336` — one extra expert per layer (`3*d*h` is one expert's three matrices) gives k=3 active `18,517,069,824` while total is unchanged. Keep label comments `# Q, K, V, O (no bias)`, `# attention + router + 2 norms`, `# SwiGLU gate, up, down`, `# emb + untied head + final norm` visible; render in `CodeBlock` with the exact output caption.

- **Numbers:** all verified with `python3`.
  - Real pieces: emb 131,072,000; untied head 131,072,000; final norm 4,096; attention 41,943,040 (Q 16,777,216 + K 4,194,304 + V 4,194,304 + O 16,777,216); router 32,768; 2 norms 8,192; per-layer shared 41,984,000; one expert 176,160,768; 8 experts per layer 1,409,286,144; layer 1,451,270,144; 32 layers experts 45,097,156,608; shared × 32 = 1,343,488,000; non-expert 1,605,636,096; total 46,702,792,704; experts share 96.6%.
  - Real active by k (total always 46,702,792,704):

    | k | active | active share | ratio (total ÷ active) | delta vs k=2 |
    | --- | --- | --- | --- | --- |
    | 1 | 7,242,780,672 | 15.5% | 6.45× | −5,637,144,576 |
    | 2 | 12,879,925,248 | 27.6% | 3.63× | 0 |
    | 3 | 18,517,069,824 | 39.6% | 2.52× | +5,637,144,576 (+5.64B) |
    | 4 | 24,154,214,400 | 51.7% | 1.93× | +11,274,289,152 (+11.27B) |

  - Active expert portion by k: k=1 5,637,144,576; k=2 11,274,289,152; k=3 16,911,433,728; k=4 22,548,577,920 (`k × 32 × 176,160,768`).
  - Tiny pieces: emb 16,384; untied head 16,384; final norm 64; attention 12,288 (Q 4,096 + K 2,048 + V 2,048 + O 4,096); router 512; norms 128; shared per layer 12,928; shared × 2 = 25,856; expert 12,288; experts total 196,608; non-expert 58,688; total 255,296; active (k=2) 107,840; ratio 2.37×; active share 42.2%; experts share 77.0%; per-expert stack 2 × 12,288 = 24,576; active expert part 49,152.
  - Provenance: HF config (num_hidden_layers 32, hidden_size 4096, intermediate_size 14336, vocab_size 32000, num_local_experts 8, num_experts_per_tok 2, tie_word_embeddings false); "8x7B" is a name, not 8 × 7B = 56B; the paper's abstract rounds to 47B total / 13B active (never say active equals 13B exactly); tied head is off and would save 131,072,000 if tied; S6.2 snippet output verified (`tiny: 255296 107840 | ratio 2.37`, `8x7B: 46702792704 12879925248 | ratio 3.63`, `k=3 active: 18517069824 (+5.64B), total unchanged`).
  - Check values: 32 × 176,160,768 = 5,637,144,576 = +5.64B; k=3 active 18,517,069,824; total unchanged 46,702,792,704.

- **Hand-drawn details:**
  1. Two hand-ruled tally columns with a 5-stroke tally clump (four uprights + one slash) before every line item, inked in TOTAL and in ACTIVE only for the rows one token touches; a pencil double rule divides the columns.
  2. The `k` bookmark: a red ribbon with a V-notch tucked between expert stack k − 1 and stack k (after the first k stacks; before slot 0 when k = 1) in the band of eight ruled stack slots, each stack stamped `5.64B` (sub `5,637,144,576`; Tiny `24,576`); stacks after the bookmark are dashed and stamped `asleep`.
  3. A marker-red star stamp `3.63×` beside the ratio and the `match: Mixtral 8x7B` double-ring rubber stamp only at Real k=2; pencil note `name says 8×7B; paper rounds 47B / 13B`.
  4. The three tally slips have perforated tear-off edges and tiny pencil `tear here` ticks.

- **Avoid:** GPT-2 dial-a-config bench / rotary dials / radio bench; Llama 3 blueprint resizing table; BERT type-case wall scale; saying total changes with k; saying active is exactly 13B (paper rounds 47B / 13B; exact active is 12,879,925,248); confusing parameters with GB; tied head (Mixtral's head is untied); cloth bundles (1.3's workbench); "Wrong" or red X; colour-only feedback; locale-dependent `toLocaleString`.

- **Implementation hints:**
  - Files: `src/mixtral/chapters/lesson6/Ch6_2Scale.tsx` and `lesson.css` (all classes/keyframes `.mx6-` / `mx6-`); render inside `<main class="chapter">` only; import `./lesson.css`.
  - Imports: `Toggle` from `../../../components/Toggle`; `Slider` from `../../../components/Slider`; `CodeBlock` from `../../../gpt2/kit/CodeBlock`; `Py`, `MarginNote` from `../../../gpt2/kit/ui`; `roughLine`, `roughRect`, `roughArrow`, `roughEllipse` from `../../../lib/rough` (stable seed keys `"mx6-scale-row-…"`, `"mx6-scale-bookmark"`, `"mx6-scale-stamp"`); `TINY`, `MIXTRAL_8X7B` from `../../data` for dims. No timers, so CSS-only transitions gated by `@media (prefers-reduced-motion: no-preference)`.
  - State: `const [mode, setMode] = useState<"real" | "tiny">("real"); const [realK, setRealK] = useState<1 | 2 | 3 | 4>(2);` displayed `k = mode === "real" ? realK : 2`; check state separate; Toggle checked = `mode === "real"`. Pure helpers `parts(...)`, `activeFor(k)`, `formatInt(n)`; unit tests pin Tiny k=2 and Real k=1–4 rows, plus the check delta.
  - Shared `Slider` has no `disabled` prop: in Tiny render a local disabled `<input type="range" disabled aria-disabled="true">` with the same label/value markup (or guard `onChange` and apply disabled styling + `aria-disabled`), disable −/+ buttons, and show `Tiny uses top-2`. Switching to Tiny never overwrites `realK`.
  - Formatting: `formatInt(n)` via regex comma grouping; ratios `(total / active).toFixed(2) + "×"`; shares `(x * 100).toFixed(1) + "%"`; JS checks: `(255296 / 107840).toFixed(2) === "2.37"`, `(107840 / 255296 * 100).toFixed(1) === "42.2"`, `(196608 / 255296 * 100).toFixed(1) === "77.0"`, `(46702792704 / 12879925248).toFixed(2) === "3.63"`.
  - Layout: `.mx6-scale-grid { display: grid; grid-template-columns: minmax(0, 1fr) 204px; gap: 20px; }` base; at `@container (max-width: 560px)` (480 layout) use `grid-template-columns: minmax(0, 1fr) 146px; gap: 16px` so the sheet stays left and controls right; at `@container (max-width: 420px)` (350 layout) go single column. Root has `container-type: inline-size`. Tally rows stay `label | total | active` down to 350px; at `@container (max-width: 315px)` (280 layout) rows become stacked label + two labelled value lines. k band `repeat(8, minmax(0, 1fr))` at 608/480/350; `repeat(4, minmax(0, 1fr))` only at `@container (max-width: 315px)` (280). Stamp absolutely positioned within the sheet wrapper at 608/480, inline above the sheet footer at ≤420px (350/280); never cover numerals. Values everywhere derived from `parts()` and `activeFor()` so sheet, readouts, band and stamp cannot disagree.

---

## 6.3 — One page · "Mixtral, on one page."

- **Intro (one line, shown under the title):** `Fold it out. The whole switchboard, from token ticket to next-station odds, with real 8x7B numbers in the margin.`
- **Why this, now:** The last beat folds every earlier chapter — tokenizer, embeddings, RMSNorm, RoPE, GQA, router, SwiGLU experts, residual, stack, training blame and serving memory — onto one sheet. Nothing new is taught; the poster is the keepsake and the recap snippet is the same machine in ten lines.
- **Main visual:** **The fold-out signal-box wiring field guide** — one tall poster sheet (~608px wide at 608 content, ~1,180–1,300px tall), `paper-2` with faint paper grain, slightly irregular hand-drawn top/bottom edge, soft shadow, four masking-tape strips across the corners (rotated ±4°); no `RoughFrame`, no grid of panels or cards. A dashed vertical fold crease splits the wiring column (~72%) from a pencil margin column (~28%) and a dashed horizontal fold crease crosses the middle; each crease has a tiny pencil `fold here` tick at the sheet edge. All art is inline (CSS grid/flex + small seeded rough SVG/HTML pieces) so it reflows rather than scaling a fixed-width image.
  - *Header (inside sheet, full width):* Caveat title `Mixtral, on one page` (38–40px at 608), Patrick Hand subtitle `Every lesson, one cord.`, small rotated ink stamp top-right `Course 04 · Lesson 6`, pencil reading hint `Tap a numbered pin for the reminder.`
  - *Wiring column (left ~72%) — ONE continuous pen-blue cord top→bottom through eleven numbered brass pins; stations are drawn objects on open paper, not boxes or cards:*
    1. **Prompt ticket and pieces (Pin 1, `Hotspot 1: tokenizer`):** torn ticket in hand font `the train pulled into the`; perforation → five small piece tickets `▁the` `▁train` `▁pulled` `▁into` `▁the` plus a tiny `+ <s>` flag; visible label `32,000 SentencePiece pieces · Tiny lab: 256 bytes`.
    2. **Embedding row (Pin 2, `Hotspot 2: embedding`):** arrow `emb[ids]` from a small shared row stack `emb 32,000 × 4,096` (shape tag `ids (T,)`) to five vector strips labelled `x (T, 64) tiny · (T, 4,096) real`; note `same table for every token`.
    3. **Shared road — RMSNorm → RoPE → GQA causal attention → add:** RMSNorm (Pin 3, `Hotspot 3: RMSNorm`) drawn as a gain gate (divide-by-`√RMS` mark, gain tag `γ`, no centring, tag `eps 1e-5`); RoPE (Pin 4, `Hotspot 4: RoPE`) drawn as a small brass compass arc with `Q, K only` and `θ = pos × 1,000,000^(−2p/d)`; GQA + causal attention (Pin 5, `Hotspot 5: GQA`): 32 query prongs fan into 8 KV coils, each coil tied to 4 prongs (`4 each`; tiny note `tiny: 4 Q → 2 KV`), beside a causal mask triangle (lower-left dotted, upper-right hatched and crossed) and `softmax(QKᵀ/√128)`. A bypass wire loops around the shared road into a `+` junction (Pin 8, `Hotspot 8: residual`) labelled `+ add to stream`. Hand-lettered label D runs along RMSNorm → RoPE.
    4. **The fork — router and gates (Pin 6, `Hotspot 6: router`):** cord meets a junction of 8 brass terminals in a row carrying canonical logits `2.1  0.4  1.6  -0.3  0.9  1.2  -0.8  0.1`; terminals 0 and 2 are yellow-highlighted, their cords running into a gate splitter `0.622 | 0.378`; the other six terminals end in open pencil stubs labelled `not chosen`. Hand-lettered label B sits beside the gate splitter; label A sits above the fork.
    5. **Two of eight SwiGLU benches (Pin 7, `Hotspot 7: experts`):** the two live cords enter two inked mill-bench icons (each: hoppers `Wg` with SiLU chute and `Wu` into a trough `⊗`, then millstone `Wd`), numbered `0` and `2`; beside them six faded pencil benches `1, 3, 4, 5, 6, 7` tagged `6 asleep`; bench tag `SwiGLU · 14,336 hidden`. Outputs meet in a small blending jug `g0·E0 + g1·E2` and flow into the second `+` junction on the stream (covered by Pin 8). Hand-lettered label C sits under the jug.
    6. **Stack ladder (Pin 9, `Hotspot 9: stack`):** a dashed return wire leaves after the expert `+`, climbs the left edge back to the entrance of RMSNorm, drawn as a ladder with rungs `layer 1`, `layer 2`, `…`, `layer 32` (Tiny: two rungs) and a bracket `×2 tiny · ×32 real`. Pin 9 sits on the ladder; hand-lettered label E sits beside the ×32 bracket.
    7. **Final RMSNorm → untied head:** arrow `final RMSNorm` → separate matrix block `lm_head · 32,000 × 4,096`, with a dashed pencil thread to `emb` struck through by a small pencil cross and note `untied — no shared rows`; shape tag `logits (T, 32,000)`.
    8. **Next-station odds board:** small hand-lettered station board, heading `next-station odds · T = 1`; six horizontal bars (widths scaled by probability) built from `CANONICAL`: `" station" 0.442` (starred in red pencil), `" harbor" 0.243`, `" tunnel" 0.147`, `" siding" 0.089`, `" bridge" 0.054`, `" clouds" 0.024`; prompt line `prompt: "the train pulled into the"`. Tokens keep their leading spaces by staying quoted.
    9. **Training blame return (Pin 10, `Hotspot 10: train`):** a dashed marker-red wire runs from a taped loss tag beside the odds board (`CE 0.816 · ppl 2.26 · dlogits = p − onehot(0) = [-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]`) back along the cord to the router/gates and ONLY the two chosen bench cords; the six unchosen benches get no red wire; branch labels `E0 0.622`, `E2 0.378`, `unchosen 0.000`; note `aux loss optional — paper doesn't say`. Pin 10 sits on the red wire near the loss tag.
    10. **Serving margin (Pin 11, `Hotspot 11: serve`):** in the right pencil margin, small sketches of the 32 spools on a tape and 8 checkout lanes, with real numbers in pencil: `128 KiB KV/token → 4.0 GiB at 32k`; `93.4 GB bf16 weights`; `total 97.7 GB (91.0 GiB)`; `batching fills queues`; `experts 96.6%`. Hand-lettered label F sits beside these numbers; `91.0 GiB` stays separate in the margin (never added to the GB line). Pin 11 sits here.
  - *Margin column (right ~28% at 608, ruled pencil margin separated by the vertical fold):* top = the **reminder area** (5–6 ruled pencil lines, min-height ~150px at 608) showing the active pin's reminder exactly, with a small brass badge `Pin 1` (`aria-hidden`, outside the announced text); `role="status" aria-live="polite"`. Under it: the pencil real-number block (Pin 11 area); below the numbers: the static `You built it` checklist (heading, then seven hand-ticked labels with mint SVG ticks, no inputs, not focusable) and `Next steps` with the exact single string `train longer, compare k=1 vs k=3, try your own prompt, read Mixtral paper §5`. Footer colophon inside the sheet: left `One job · 46.7B installed · 12.9B awake`; right `Building LLM · Course 04 · Re-building Mixtral from scratch`; tiny pencil caps `32 layers · 8 experts · top-2 · 32,000 pieces`.
  - *Six hand-lettered labels (Caveat/Patrick Hand, exact strings, each ≤8 words):* A `Shared attention. Sparse experts: 2 of 8.` · B `Top two scores. Softmax those two.` · C `Blend two edits. Add to stream.` · D `RMSNorm keeps direction. RoPE marks seat.` · E `46.7B installed. 12.9B awake.` · F `93.4 GB + 4.3 GB = 97.7 GB.`
  - **480px:** same two-area poster (wiring + ~140px margin) with tighter gutters; odds bars narrower; pins 40px; checklist stays under the margin numbers; labels stay in place.
  - **350px:** one column: header → vertical zig-zag wiring diagram (the cord snakes down with stations alternating left/right; the single reminder node renders directly below the active pin's station row; each station pin ≥ 40px; lit benches and faded benches wrap 2×4; ladder return wire runs down the left edge) → pencil margin numbers block with label F → training loss tag → `You built it` checklist (single column) → `Next steps` → footer. Pins stay numbered 1–11 in reading order; the horizontal fold crease is hidden if it would cross text; no horizontal scroll.
  - **280px:** one-column schematic: each station is a compact row (pin button inline at left, mini drawing + text label beside it); the single reminder node renders directly below the active pin's row; odds bars full width with quoted token and 3-dp probability as text; all text ≥ 13px; margin numbers, checklist, next steps and footer stack full width; no microtext, no horizontal page scroll (only the code block scrolls).
  - **Animates (no-preference only):** nothing automatically — no draw-on, no scroll observer, no ambient motion. Pin highlight and the active label underline fade ≤200ms ease-out. Static pose on load = Pin 1 selected with its reminder visible and its part highlighted; every fact is permanently visible on the sheet without touching a pin.
  - **Static reduced-motion pose:** `activePin = 1` selected; all facts (title, subtitle, station labels, six hand-lettered labels, odds board, margin numbers, training tag, checklist, next steps, footer) permanently readable; reminder area shows reminder 1. Under reduced motion, pin selection changes highlight and reminder instantly with no fade. Print-friendly: `@media print` hides app chrome and the code block, removes the sheet shadow, keeps the sheet at page width with `break-inside: avoid`.

- **Interaction:**
  - **State:** `const [activePin, setActivePin] = useState(1);` (1–11, default 1). No other state, no timers, no quiz, no checklist inputs.
  - **Pins:** eleven real `<button type="button">` elements with `aria-label="Hotspot {n}: {title}"` and `aria-pressed={activePin === n}`; visible brass-ring numeral `n` at 36–40px with ≥ 40px hit area at 608/480/350 and ≥ 36px at 280, spaced ≥ 8px. Titles exactly: 1 `tokenizer`, 2 `embedding`, 3 `RMSNorm`, 4 `RoPE`, 5 `GQA`, 6 `router`, 7 `experts`, 8 `residual`, 9 `stack`, 10 `train`, 11 `serve`.
  - **Selection:** click/tap or Enter/Space sets `activePin = n`; the pin stays selected until another pin is chosen (no toggle-off, so the reminder never blanks). Active cues are multiple: pen-blue 2.5px ring + yellow highlighter wash inside the ring + bold numeral, plus the station's cord segment/label underline thickens with a yellow wash; other parts stay readable (never hidden or heavily dimmed).
  - **Reminder area (one node, `role="status" aria-live="polite"`):** at container width > 420px (608 and 480 content) it sits at the top of the right margin column; at container width ≤ 420px (350 and 280 content) the same single node renders directly below the active pin's row. Implement with a container-width/`matchMedia` hook or CSS-swapped slots where exactly one visible node carries `aria-live` and the hidden slot is `display:none`. The live text is exactly the active reminder string; the small `Pin {n}` badge is `aria-hidden` and outside the announced span.
  - **Hotspot reminders (exact copy, character-for-character; no backticks in the UI):**
    1. "Tokenizer: 32,000 SentencePiece pieces; Tiny lab uses 256 raw bytes."
    2. "Embedding: x = emb[ids]; shared by every token; 16,384 tiny / 131,072,000 real weights."
    3. "RMSNorm: divide by RMS, keep direction, scale by gain; eps 1e-5."
    4. "RoPE: rotate Q and K by seat × 1,000,000 base; relative gaps survive."
    5. "GQA: 32 queries share 8 KV heads (4 each); Tiny 4 share 2; causal mask."
    6. "Router: score 8, keep top 2, softmax only those two; gates sum to 1."
    7. "Experts: 8 SwiGLU benches per layer; 2 chosen; blend g0·E0 + g1·E2."
    8. "Residual: add attention's edit, then the blended expert edit, to the stream."
    9. "Stack: 2 tiny layers make a 255,296-param model; 32 real layers make 46.7B installed and 12.9B active."
    10. "Train: CE 0.816; dlogits = p − onehot; blame only chosen experts and gates; aux loss optional."
    11. "Serve: 128 KiB KV/token → 4.0 GiB at 32k; 93.4 GB bf16 weights; total 97.7 GB (91.0 GiB); batching fills queues."
  - **No extra controls:** pins are in DOM order 1–11 and reachable by Tab, Enter/Space in order, so there are no prev/next buttons and no arrow-key roving needed. Focus ring = global dashed pen-blue outline, never removed.
  - **Static checklist and next steps:** plain `<ul>` of seven labels, each preceded by an `aria-hidden` mint hand-drawn tick SVG; not inputs, not buttons, not focusable. `Next steps` is plain text.
  - **No quiz in this chapter:** the explorer plus checklist is the closing beat.

- **Copy:**
  - Heading (shell; do not repeat in component): `Mixtral, on one page.`
  - Intro (shell; do not repeat in component): `Fold it out. The whole switchboard, from token ticket to next-station odds, with real 8x7B numbers in the margin.`
  - Paragraph above the poster: `One sheet, the whole mixture. Follow the cord from the prompt ticket to the odds board; tap any numbered pin to read what that part does.`
  - Poster text: title `Mixtral, on one page`; subtitle `Every lesson, one cord.`; corner stamp `Course 04 · Lesson 6`; reading hint `Tap a numbered pin for the reminder.`; fold labels `fold here`; hand-lettered labels A–F exactly as listed; odds board heading `next-station odds · T = 1`, prompt line `prompt: "the train pulled into the"`, six token + probability strings derived from `CANONICAL`; loss tag `CE 0.816 · ppl 2.26 · dlogits = p − onehot(0) = [-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]`; branch labels `E0 0.622`, `E2 0.378`, `unchosen 0.000`; `untied — no shared rows`; `+ add to stream`; `6 asleep`; `not chosen`; `tiny: 4 Q → 2 KV`; `same table for every token`; `32,000 SentencePiece pieces · Tiny lab: 256 bytes`; `final RMSNorm`; `lm_head · 32,000 × 4,096`; shape tags `ids (T,)`, `x (T, 64)`, `logits (T, 32,000)`; margin heading `margin · real numbers`; margin lines `128 KiB KV/token → 4.0 GiB at 32k`, `93.4 GB bf16 weights`, `total 97.7 GB (91.0 GiB)`, `batching fills queues`, `experts 96.6%`, `tiny 255,296 total / 107,840 active`, `real 46,702,792,704 total / 12,879,925,248 active`, separate circled `91.0 GiB`.
  - Checklist heading `You built it`; seven static ticked labels exact: `tokenized with SentencePiece pieces`, `explained RMSNorm and RoPE`, `routed top 2 of 8 experts`, `wrote moe_layer in NumPy`, `balanced and trained Tiny Mixtral`, `scaled to 8x7B numbers`, `measured KV cache and memory`; heading `Next steps` with exact line `train longer, compare k=1 vs k=3, try your own prompt, read Mixtral paper §5`; footer colophon exact as above.
  - Bridge under the sheet, above the code: `That's the whole switchboard. The ten-line recap below is the same machine in NumPy.`
  - *(Prose count: heading 4 + intro 19 + subtitle 4 + reading hint 7 + paragraph above 26 + bridge 14 = 74 words, excluding poster labels, reminders, checklist, code and feedback.)*

- **Check yourself:** None — pin explorer + checklist close the course. (No prompt, no options, no nudges, no reveal, no `Show answer`. The seven-item `You built it` checklist is a static record of completed work: mint ticks drawn as SVG, no inputs, no buttons, not focusable; the pins are a reading explorer, not an assessment.)

- **Python snippet:** S6.3 `one_page.py` — tested with `python3` (stdlib only). Ten lines including the header comment (semantically identical to the pack; output unchanged).

```python
# one_page.py — Tiny Mixtral in one breath: parameters and shapes
d, L, E, k, h, V, nq, nkv, hd = 64, 2, 8, 2, 64, 256, 4, 2, 16
attn = d * d + 2 * d * nkv * hd + d * d            # Q, K, V, O: 12,288
expert = 3 * d * h                                  # SwiGLU gate, up, down: 12,288
shared = attn + d * E + 2 * d                       # attention + router + 2 norms
total = 2 * V * d + d + L * (shared + E * expert)   # emb + untied head + final norm
active = 2 * V * d + d + L * (shared + k * expert)  # two experts wake per token
print("tiny total / active / share:", total, active, f"{active / total:.1%}")
print("ids (2,5) -> x (2,5,64) -> router logits (2,5,8) -> gates (2,5,2) -> y (2,5,64)")
print("2 layers -> RMSNorm -> untied head -> logits (2,5,256) -> softmax")
```

  - Expected output (verified):
    ```text
    tiny total / active / share: 255296 107840 42.2%
    ids (2,5) -> x (2,5,64) -> router logits (2,5,8) -> gates (2,5,2) -> y (2,5,64)
    2 layers -> RMSNorm -> untied head -> logits (2,5,256) -> softmax
    ```
  - Point at: `# Q, K, V, O: 12,288` and `# SwiGLU gate, up, down: 12,288` — one shared attention block and one expert have the same tiny size; `# two experts wake per token` on the `active` line — the whole sparse idea in one factor of `k`; the two shape lines trace the whole machine: ids `(2,5)` → x `(2,5,64)` → router logits `(2,5,8)` → gates `(2,5,2)` → y `(2,5,64)` → 2 layers → RMSNorm → untied head → logits `(2,5,256)` → softmax. Render in `CodeBlock` (`bare` allowed) with the exact 3-line output caption; labels stay visible.
  - Mapping to pins: Pin 1 → tokenizer line; Pin 2 → `ids → x`; Pins 3–5 → `2 layers -> RMSNorm`; Pin 6 → router logits/gates; Pin 7 → experts/`y`; Pins 8–9 → `2 layers`; Pin 10 → loss/gradient tag and red wire; Pin 11 → memory margin.

- **Numbers:** every value printed on the poster or in the snippet comes from canon (verified with `python3`; import `CANONICAL`, `ROUTER`, `TINY`, `MIXTRAL_8X7B` from `../../data` and derive displayed strings rather than retyping):
  - Tiny: vocab 256 raw bytes in lab; block 64; d_model 64; 4 query heads; 2 KV heads (2 each); head_dim 16; 2 layers; 8 experts; top-2; hidden 64; total 255,296; active 107,840 (42.2%, 2.37×); emb 16,384; untied head 16,384; final norm 64; attention/layer 12,288 (Q 4,096 + K 2,048 + V 2,048 + O 4,096); router 512; 2 norms 128; shared/layer 12,928; expert 12,288; 8 experts/layer 98,304; layer 111,232; experts total 196,608 (77.0%).
  - Real: vocab 32,000 SentencePiece pieces; context 32,768; d_model 4,096; 32 query heads; 8 KV heads (4 each); head_dim 128; 32 layers; 8 experts; top-2; hidden 14,336; emb 131,072,000; untied head 131,072,000; final norm 4,096; per-layer shared 41,984,000 (attention 41,943,040 + router 32,768 + norms 8,192); expert 176,160,768; 8 experts/layer 1,409,286,144; layer 1,451,270,144; experts total 45,097,156,608 (96.6%); non-expert 1,605,636,096; total 46,702,792,704; active 12,879,925,248 (27.6%, 3.63×); per-expert 32-layer stack 5,637,144,576.
  - Canonical router vector (`ROUTER`): logits `[2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1]`; top-2 experts `[0, 2]`; gates `0.622 / 0.378` (softmax over only those two).
  - Canonical next-token distribution (`CANONICAL`): prompt `"the train pulled into the"`; tokens `[" station", " harbor", " tunnel", " siding", " bridge", " clouds"]`; logits `[3.1, 2.5, 2.0, 1.5, 1.0, 0.2]`; probs `[0.442, 0.243, 0.147, 0.089, 0.054, 0.024]` (3-dp display; exact via `softmaxAt(1)`); target `" station"`; CE loss 0.816; perplexity 2.26; dlogits `[-0.558, 0.243, 0.147, 0.089, 0.054, 0.024]` = p − onehot(0); gate blame split E0 0.622 / E2 0.378; unchosen experts 0.000.
  - Training / aux note: HF Transformers exposes an optional aux load-balancing loss (released config `router_aux_loss_coef: 0.02`, HF default 0.001); the paper doesn't say whether Mixtral used one — poster note `aux loss optional — paper doesn't say`.
  - Serving memory (bf16): KV/token 131,072 B = 128 KiB (32 layers × 4,096 B; K and V, 8 KV heads × 128 dims × 2 B); at 32,768 tokens 4,294,967,296 B = 4.0 GiB = 4.295 GB; weights 93,405,585,408 B = 93.406 GB (93.4 GB) = 86.99 GiB; total 97,700,552,704 B = 97.7 GB (91.0 GiB). Short label F uses decimal GB only: `93.4 GB + 4.3 GB = 97.7 GB` (4.295 rounds to 4.3); `91.0 GiB` is kept separate in the margin and never added to a GB figure.
  - Paper §5 (for the `Next steps` line and any tiny margin note): the router shows no obvious domain specialization; it tracks syntax, token identity and position more than topic, and consecutive tokens often repeat experts. Do not add topic-routing claims.
  - Snippet outputs: tiny total 255,296 / active 107,840 / share 42.2%; shape chain `ids (2,5) → x (2,5,64) → router logits (2,5,8) → gates (2,5,2) → y (2,5,64)`; `2 layers → RMSNorm → untied head → logits (2,5,256) → softmax`.

- **Hand-drawn details:**
  1. **One continuous cord with a true fork:** a single pen-blue cord runs from the prompt ticket and forks at the router into eight short stubs — only two carry weight tags `0.622` and `0.378` into two lit mill benches; the other six end in open pencil stubs. The cord is the spine of the sheet, unlike a grid of blocks or numbered panels.
  2. **Dashed red blame wire:** the only red dashed wire leaves the `CE 0.816` loss tag and returns to the two chosen benches and their gate cords only (`E0 0.622`, `E2 0.378`, `unchosen 0.000`); it never touches the six unchosen benches — training drawn as selective wiring.
  3. **Fold creases and tape corners:** dashed pencil `fold here` creases (vertical between wiring and margin, horizontal across the middle) plus four masking-tape strips at the sheet corners; the fold-out identity is physical and has no `RoughFrame`.
  4. **Pencil margin real numbers plus a `you built it` stamp:** real 8x7B numbers ruled in pencil down the right margin (`91.0 GiB` circled separately from the decimal GB line), a small `you built it` stamp above the checklist heading, and mint hand-drawn ticks beside the seven checklist lines.

- **Avoid:** GPT-2 block-grid poster / hotspot list / torn pinned note strip / scroll-triggered draw-on / six "sentences to keep"; Llama 3 lighthouse fold-out; BERT two-way manual; a quiz, prompt or blanks in 6.3; box-inside-box framing or a grid of 11 bordered cards; unreadable microtext below 13px at 280; a fixed-width SVG/image poster that overflows at 280; adding GB to GiB or writing `93.4 + 4.0 = 97.4`; backticks rendered as glyphs in hotspot 2 copy (`x = emb[ids]` appears in body/monospace style, never literal backtick marks); hiding required facts only inside pin reminders; emoji; auto motion on scroll.

- **Implementation hints:**
  - Files: `src/mixtral/chapters/lesson6/Ch6_3OnePage.tsx` and `lesson.css` (all classes/keyframes `.mx6-` / `mx6-`); render inside `<main class="chapter">` only; import `./lesson.css`; do not render the shell heading/intro.
  - Imports: `CodeBlock` from `../../../gpt2/kit/CodeBlock` (`bare` for the 10-line recap, `code` verbatim from the snippet above, `output` with the 3 verified lines); `Py`, `ShapeTag` from `../../../gpt2/kit/ui`; `roughLine`, `roughArrow`, `roughRect`, `roughEllipse` from `../../../lib/rough` with stable seed keys for cord segments, tape, creases and pins; `CANONICAL`, `ROUTER`, `TINY`, `MIXTRAL_8X7B` from `../../data` (odds bars from `CANONICAL.tokens` / `CANONICAL.probs` or `softmaxAt(1)`; gate strings from `ROUTER.gates`; memory labels from `MIXTRAL_8X7B`). No `Toggle` or `Slider`; `usePrefersReducedMotion` optional (motion is one CSS fade under no-preference).
  - Constants at top of file: `PINS = [{ n: 1, title: "tokenizer", reminder: "Tokenizer: 32,000 SentencePiece pieces; Tiny lab uses 256 raw bytes." }, …]` — the 11 reminders typed as plain strings (rendered text must equal the quoted strings exactly, no backtick characters); `LABELS = ["Shared attention. Sparse experts: 2 of 8.", "Top two scores. Softmax those two.", "Blend two edits. Add to stream.", "RMSNorm keeps direction. RoPE marks seat.", "46.7B installed. 12.9B awake.", "93.4 GB + 4.3 GB = 97.7 GB."]`; `CHECKLIST = ["tokenized with SentencePiece pieces", "explained RMSNorm and RoPE", "routed top 2 of 8 experts", "wrote moe_layer in NumPy", "balanced and trained Tiny Mixtral", "scaled to 8x7B numbers", "measured KV cache and memory"]`; `NEXT_STEPS = "train longer, compare k=1 vs k=3, try your own prompt, read Mixtral paper §5"`.
  - State: `const [activePin, setActivePin] = useState(1);` Pins: `<button type="button" aria-label={`Hotspot ${n}: ${title}`} aria-pressed={activePin === n} onClick={() => setActivePin(n)}>`. No roving tabindex needed. Each station wrapper gets `data-pin={n}` and `is-active` class when selected; CSS transitions on stroke width / highlighter wash / underline only inside `@media (prefers-reduced-motion: no-preference)` (≤200ms).
  - Reminder placement: one `ReminderNote` component = `Pin {n}` badge (`aria-hidden`) + `<span>{reminder}</span>` inside `<div role="status" aria-live="polite">`; at container > 420px (use a small `useContainerWidth`/`ResizeObserver` or `matchMedia` hook on the poster wrapper) place it at the top of the right margin column; at container ≤ 420px render it directly after the active pin's row. Ensure only one visible `aria-live` node exists at a time.
  - Layout: `.mx6-poster-wrap { container-type: inline-size; }`; `.mx6-poster { display: grid; grid-template-columns: minmax(0, 1fr) 168px; }` base; at `@container (max-width: 560px)` (480 layout) use `minmax(0, 1fr) 140px` with tighter gutters and 40px pins; at `@container (max-width: 420px)` (350/280) switch to single column; at `@container (max-width: 315px)` tune the 280 inline-pin rows (all text ≥ 13px). Draw stations with HTML + small inline SVGs using `viewBox` and `width: 100%` — never one fixed 608px-wide image; keep text labels in HTML (body ≥ 13px, labels/reminders 15–16px, hand-lettered labels 18–22px) so wrapping works. Verify no horizontal overflow at 280px: odds rows wrap token + number, bench row wraps 4×2, pins sit inline.
  - Cord art: `.mx6-cord` line segments/pseudo-elements + seeded rough SVG paths per station; continuous at 608, vertical zig-zag spine at 350/280; pin buttons `position: relative; z-index: 2` with ≥ 40px hit boxes at 608/480/350 and ≥ 36px at 280 so they are never covered by the drawing.
  - Accessibility: all six hand-lettered labels are real text (not baked into an SVG image); odds bars carry numeric text values; checklist uses `<ul><li>` with `aria-hidden` tick SVGs; pins are reachable in reading order; print CSS `@media print` as specified.

---

## Verification log (writer)

- Metadata headings, intros and promise checked character-for-character against `design/mixtral/BRIEF.md` metadata tables.
- No placeholder text remains anywhere in this blueprint.
- All four snippets executed with `python3` (3.15.0, NumPy 2.5.4) directly from this blueprint; outputs pasted verbatim above (S6.3 run as the 10-line version with header comment; output identical to the pack).
- Prose counts (verified by script over the exact strings): 6.0 = 95, 6.1 = 96, 6.2 = 83, 6.3 = 74 words (all ≤ 110, excluding labels, diagram text, code, check feedback and poster hand-lettered labels).
- No emoji; no checkmark/X glyphs; no "Wrong"; all feedback uses text + drawn tick/ring + live regions.
