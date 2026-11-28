# Notices

## Model weights

SD-Turbo is © Stability AI and is distributed under the
**Stability AI Non-Commercial Research Community License Agreement**.
This project downloads and runs the fp16 ONNX conversion published at
[`schmuell/sd-turbo-ort-web`](https://huggingface.co/schmuell/sd-turbo-ort-web),
derived from [`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo).
Review the license before any use beyond non-commercial research.

The local preparation script only adds probe outputs to the ONNX graph. It does
not modify weights.

## Runtime

- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) — MIT
- [three.js](https://threejs.org) — MIT
- [Vite](https://vitejs.dev) — MIT

## Research

- Adversarial Diffusion Distillation (Sauer et al., 2023) — the method behind SD-Turbo.
- Cross-attention attribution is inspired by DAAM / attention-map visualization work in
  the Stable Diffusion community.

Attention maps are diagnostic, not causal explanations of model behavior.
