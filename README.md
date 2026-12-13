<div align="center">

<a href="https://abhinav-prabhakar.github.io/LLMsExplained/">
  <img src="assets/hook.webp" alt="LLMsExplained — an interactive, hand-drawn notebook about attention" width="900" />
</a>

# LLMsExplained

**Field notes on how attention works.**

[![Open the notebook](https://img.shields.io/badge/open_the_notebook-live-f6d64a?style=flat-square&labelColor=23201c)](https://abhinav-prabhakar.github.io/LLMsExplained/)
[![React](https://img.shields.io/badge/React-19-2f5d8c?style=flat-square&labelColor=23201c)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.9-2f5d8c?style=flat-square&labelColor=23201c)](https://www.typescriptlang.org)
[![Vite](https://img.shields.io/badge/Vite-7-2f5d8c?style=flat-square&labelColor=23201c)](https://vite.dev)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-4-2f5d8c?style=flat-square&labelColor=23201c)](https://tailwindcss.com)
[![Rough.js](https://img.shields.io/badge/Rough.js-hand--drawn-c8462f?style=flat-square&labelColor=23201c)](https://roughjs.com)
[![License](https://img.shields.io/badge/license-MIT-bfe3c6?style=flat-square&labelColor=23201c)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Abhinav-Prabhakar/LLMsExplained?style=flat-square&labelColor=23201c&color=f6d64a)](https://github.com/Abhinav-Prabhakar/LLMsExplained/stargazers)

**One sentence. Eight chapters. Every weight on the page.**

</div>

The model never reads **The cat sat on the mat because it was tired.** the way you do. This notebook follows that sentence from raw tokens to a finished attention block — queries, keys, softmax, weighted sums, multiple heads — with doodles you can drag, dials you can turn, and numbers that actually come from the model.

No hand-waving. No black box. Just a sentence, a notebook, and a few numbers.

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

- **Eight interactive chapters** — hook → tokens → meaning → query & key → spotlight → mixing → many heads → build it.
- **Predict first.** Most chapters ask for a guess before they show the answer. Wrong answers get a handwritten nudge, not a red cross.
- **Real arithmetic.** Scores, softmax weights, mixes and multi-head patterns all run on one hardcoded toy model in [`src/lib/model.ts`](src/lib/model.ts). The drawings and the maths never disagree.
- **Hand-drawn, not clip-art.** Every frame, underline, arrow and dial is sketched live with Rough.js.
- **One file at the end.** The production build inlines everything into a single self-contained `docs/index.html` — no backend, no API keys.

## Run it

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # writes docs/index.html
npm run preview  # serve the built notebook
```

Built with [React](https://react.dev), [Vite](https://vite.dev), [Tailwind CSS](https://tailwindcss.com), [Rough.js](https://roughjs.com) and [Atkinson Hyperlegible](https://www.brailleinstitute.org/freefont/), Patrick Hand and Caveat.

<div align="center">
  <sub>Made by <a href="https://github.com/Abhinav-Prabhakar">Abhinav Prabhakar</a> · MIT licensed</sub>
</div>
