<div align="center">

<a href="https://abhinav-prabhakar.github.io/LLMsExplained/">
  <img src="assets/home.webp" alt="Field Notes — a library homepage with an open cloth-bound book, a live attention demo and a shelf of upcoming books" width="900" />
</a>

# LLMsExplained

**Field notes on building an LLM from the ground up.**

[![Open the library](https://img.shields.io/badge/open_the_library-live-f6d64a?style=flat-square&labelColor=23201c)](https://abhinav-prabhakar.github.io/LLMsExplained/)
[![React](https://img.shields.io/badge/React-19-2f5d8c?style=flat-square&labelColor=23201c)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.9-2f5d8c?style=flat-square&labelColor=23201c)](https://www.typescriptlang.org)
[![Vite](https://img.shields.io/badge/Vite-7-2f5d8c?style=flat-square&labelColor=23201c)](https://vite.dev)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-4-2f5d8c?style=flat-square&labelColor=23201c)](https://tailwindcss.com)
[![Rough.js](https://img.shields.io/badge/Rough.js-hand--drawn-c8462f?style=flat-square&labelColor=23201c)](https://roughjs.com)
[![License](https://img.shields.io/badge/license-MIT-bfe3c6?style=flat-square&labelColor=23201c)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Abhinav-Prabhakar/LLMsExplained?style=flat-square&labelColor=23201c&color=f6d64a)](https://github.com/Abhinav-Prabhakar/LLMsExplained/stargazers)

**Seven thin books. Book 01 is open on the desk.**

</div>

A small lending library of hand-drawn, interactive field notebooks that take you from one sentence to a language model. **Book 01 — How Attention Works** is live: eight short chapters that follow *The cat sat on the mat because it was tired.* from raw tokens to a finished attention block, with doodles you can drag, dials you can turn, and numbers that actually come from the toy model. Books 02–07 sit on the shelf as upcoming signatures, each with its own cloth cover and animated vignette.

<a href="https://abhinav-prabhakar.github.io/LLMsExplained/">
  <img src="assets/shelf.webp" alt="The shelf — How Attention Works alongside upcoming books with illustrated cover plates" width="100%" />
</a>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="assets/meaning.webp"><img src="assets/meaning.webp" alt="Meaning map — drag a word and its neighbours redraw" width="100%" /></a>
      <br />
      <sub><b>Meaning map.</b> Drag a word and watch its neighbours redraw.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="assets/query-key.webp"><img src="assets/query-key.webp" alt="Query and key dials — turn a question and watch the score change" width="100%" /></a>
      <br />
      <sub><b>Query &amp; key.</b> Turn a question and watch the score move.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="assets/mixing.webp"><img src="assets/mixing.webp" alt="Mixing values — attention weights blend colours into a new vector" width="100%" /></a>
      <br />
      <sub><b>Mixing.</b> Attention blends every word's colour into a new one.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="assets/many-heads.webp"><img src="assets/many-heads.webp" alt="Many heads — compare four attention patterns side by side" width="100%" /></a>
      <br />
      <sub><b>Many heads.</b> Four patterns, four different ways of reading.</sub>
    </td>
  </tr>
</table>

## What's inside

- **A shelf of seven books** — How Attention Works is live; Tokens & Embeddings, The Transformer Block, Training & Gradients, Sampling & Generation, Alignment & Chat and the Capstone: Build a Tiny GPT are bound next.
- **A library-desk homepage** — an open cloth-bound book whose right leaf is a live attention playground, looping hand-drawn vignettes on every cover, a chapter contents card, and a manila checkout pocket that deals your library card.
- **Eight interactive chapters** — hook → tokens → meaning → query & key → spotlight → mixing → many heads → build it. Bookmarkable at `#attention/0` … `#attention/7`.
- **Predict first.** Most chapters ask for a guess before they show the answer. Wrong answers get a handwritten nudge, not a red cross.
- **Real arithmetic.** Scores, softmax weights, mixes and multi-head patterns all run on one hardcoded toy model in [`src/lib/model.ts`](src/lib/model.ts). The drawings and the maths never disagree.
- **Hand-drawn, not clip-art.** Every frame, underline, arrow, cover vignette and dial is sketched live with Rough.js or inline SVG.
- **Calm by default.** Every loop on the homepage rests as a still illustration under `prefers-reduced-motion`, and a fixed toggle pauses the ambient motion on demand.
- **One file at the end.** The production build inlines everything into a single self-contained `docs/index.html` — no backend, no API keys.

## Run it

```bash
npm install
npm run dev      # http://localhost:5173
npm test         # attention math + route tests
npm run build    # writes docs/index.html
npm run preview  # serve the built notebook
```

Built with [React](https://react.dev), [Vite](https://vite.dev), [Tailwind CSS](https://tailwindcss.com), [Rough.js](https://roughjs.com) and [Atkinson Hyperlegible](https://www.brailleinstitute.org/freefont/), Patrick Hand and Caveat.

<div align="center">
  <sub>Made by <a href="https://github.com/Abhinav-Prabhakar">Abhinav Prabhakar</a> · MIT licensed</sub>
</div>
