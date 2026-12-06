<div align="center">

<img src="assets/icon.svg" width="72" height="72" alt="Kronos WebGPU logo">

# Kronos WebGPU

**Candlestick forecasting with foundation models, running entirely in your browser.**

WebGPU when available, multithreaded WebAssembly when not. No backend, no account, no data leaves your machine.

[**Live demo**](https://kronos.aminox.dev/en/) · [**Open the app**](https://kronos.aminox.dev/en/app/) · [Versión en español](https://kronos.aminox.dev/)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![WebGPU](https://img.shields.io/badge/WebGPU-WASM%20fallback-6E56CF)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005CED)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6)

<img src="public/shots/app-dark-en.jpg" alt="Kronos WebGPU app: BTC/USDT candles with a forecast fan of percentiles and sampled paths" width="900">

</div>

> [!WARNING]
> This is not financial advice. The models produce statistical scenarios that are often wrong. The app ships with a backtest precisely so you can measure how often.

## Highlights

- **Five models, one click.** [Kronos](https://github.com/shiyu-coder/Kronos) mini, small and base (MIT), plus Amazon's [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting) tiny and small (Apache-2.0). Weights are exported to ONNX, downloaded once and cached by the browser.
- **Faster than the original loop, same output.** The Kronos export adds a key/value cache, so the context is encoded once and shared by every sampled path. The browser engine is tested against the upstream PyTorch predictor.
- **Live market data.** Binance (with a live websocket), Bybit, OKX and Coinbase are fetched directly from the browser. You can also load your own OHLCV CSV.
- **Full sampling control.** Horizon, number of paths, temperature, top-p, top-k, seed, a start point in the past, and automatic re-forecasting on every candle close.
- **A chart built from scratch.** Canvas, no chart library. Real and forecast candles share one time axis. Percentile fan, individual paths, volume, log scale, light and dark themes, inertial panning, pinch zoom, and a tooltip with every percentile. You can pin up to two forecasts for comparison.
- **Honest evaluation.** Compare a forecast with what actually happened, or run a rolling backtest. Metrics: MAPE, skill against a "price stays flat" baseline, directional accuracy and band coverage.
- **Export anything.** CSV, JSON, PNG, and a shareable link that restores the full configuration.
- **Bilingual.** Every page is available in English and Spanish, with cross-linked `hreflang`.

<table>
  <tr>
    <td><img src="public/shots/app-light-en.jpg" alt="Light theme"></td>
    <td><img src="public/shots/app-dark-en.jpg" alt="Dark theme"></td>
  </tr>
</table>

## Models

| Model | Parameters | Context | Download | Output |
|---|---:|---:|---:|---|
| Kronos-mini | 4.1 M | 2,048 candles | ≈ 34 MB | Full OHLCV candles, sampled paths |
| Kronos-small | 24.7 M | 512 candles | ≈ 117 MB | Full OHLCV candles, sampled paths |
| Kronos-base | 102.3 M | 512 candles | ≈ 429 MB | Full OHLCV candles, sampled paths |
| Chronos-Bolt-tiny | 9 M | 2,048 values | ≈ 35 MB | 9 quantiles of the close |
| Chronos-Bolt-small | 48 M | 2,048 values | ≈ 191 MB | 9 quantiles of the close |

Download sizes include the tokenizer. All weights are 32-bit floats. `models/manifest.json` lists every file with its size and SHA-256. The app uses it for downloads, cache busting (`?v=<sha>`) and per-model limits.

## How inference works

The original Kronos loop re-encodes the whole context for every new candle. `tools/export_kronos.py` reimplements the model with the same weights and a key/value cache, then exports it as four ONNX graphs:

| Graph | Input → output |
|---|---|
| `tok*_enc.onnx` | normalised candles → tokenizer bits |
| `<model>_lm.onnx` | new tokens + cache → s1 token logits + extended cache |
| `<model>_s2.onnx` | hidden state + sampled s1 token → s2 token logits |
| `tok*_dec.onnx` | bits → normalised candles |

`src/engine/kronos.ts` drives the loop:

- The context is processed once and shared across all sampled paths. Each step then feeds a single token.
- On WebGPU the cache stays on the GPU between steps.
- Sampling (temperature, top-k, top-p) runs in JavaScript with a seeded, reproducible RNG.

**Past the context window.** When context plus horizon exceeds the model's window, the default mode slides one token per step, exactly like the original. The cache is rebuilt on every one of those steps, so that stretch is slower. The optional **fast mode** drops up to 64 tokens at once and rebuilds rarely. It is much faster, but the model sees slightly less history, so its forecast no longer matches the original's.

**Chronos-Bolt** is a single graph (`bolt_*.onnx`) that returns nine quantiles of the close for 64 steps. Longer horizons are chained by feeding the median back in.

## Getting started

Requires Node.js 24 or later. The tests use Node's built-in TypeScript support.

```bash
npm install
KRONOS_MODELS=/path/to/models npm run dev    # serves /models/ from that folder
KRONOS_MODELS=/path/to/models npm test       # engine vs. upstream PyTorch (greedy decoding)
npm run build                                # type-check and build into dist/
```

Without `KRONOS_MODELS`, the engine tests are skipped and only the CSV and i18n tests run.

### Exporting the models

The weights are not stored in this repository. To regenerate them you need Python 3.12 and about 2 GB of disk:

```bash
git clone --depth 1 https://github.com/shiyu-coder/Kronos.git upstream
python3 -m venv venv && ./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install numpy pandas einops huggingface_hub safetensors onnx onnxruntime tqdm chronos-forecasting

./venv/bin/python tools/export_kronos.py --upstream upstream --out models   # mini, small, base
./venv/bin/python tools/verify_kronos.py --upstream upstream --out models   # max abs diff ≈ 4e-5
./venv/bin/python tools/export_chronos.py --out models                      # tiny, small
```

`tools/make_reference.py` regenerates the PyTorch reference used by the tests, stored in `tests/fixtures/greedy.json`. `tools/make_demo.ts` rebuilds the sample forecast shown on the landing page:

```bash
KRONOS_MODELS=/path/to/models node tools/make_demo.ts > public/demo.json
```

## Project structure

```
src/
  main.ts            app entry: UI state, forecasting and backtest flow
  chart.ts           canvas chart (no dependencies)
  engine/            inference in a Web Worker: Kronos loop, Chronos-Bolt, sampling, model store
  data/              exchange sources (REST + websocket) and CSV import
  site/              landing page, figures and shared header/footer partials
  i18n.ts            t('…') helper; English strings in i18n.en.ts
tools/               model export, verification, reference fixtures, R2 upload, demo
tests/               engine parity, CSV parsing, translation coverage
deploy/nginx.conf    production server config
```

| Route | Source | Content |
|---|---|---|
| `/` | `index.html`, `src/site/` | Landing page with a sample forecast (`public/demo.json`) |
| `/app/` | `app/index.html`, `src/main.ts` | The app |
| `/aviso-legal/`, `/privacidad/`, `/terminos/`, `/licencias/` | `*/index.html` | Legal pages |

English pages live under `/en/` (`/en/app/`, `/en/legal-notice/`, `/en/privacy/`, `/en/terms/`, `/en/licenses/`). Each language is static HTML with its own canonical URL, cross-linked `hreflang` (x-default points to English) and a bilingual sitemap. App and figure strings go through `t('Spanish text')`. `tests/i18n.test.ts` fails if any string lacks an English translation.

## Self-hosting

Any static file server works. Serve `dist/` and put the exported models, with their `manifest.json`, under `/models/`.

- **Cross-origin isolation is required for multithreaded WebAssembly.** Every response must carry `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. See `deploy/nginx.conf`.
- **Optional CDN for weights.** Set `VITE_MODELS_URL` at build time (see `.env.production`). `manifest.json` is still read from `/models/`, and that folder becomes the fallback if the CDN fails. `tools/upload_r2.py` uploads the models to a Cloudflare R2 bucket.
- **Deploy script.** `./deploy.sh [/path/to/models]` builds and syncs `dist/` (and optionally the models) to `$KRONOS_DEPLOY_DIR`.

## Known limitations

- The WebGPU path was verified in Chromium with a software adapter, where results match the CPU, but not on physical GPUs. In automatic mode, a WebGPU failure retries on the CPU.
- No quantised variants yet: all models are 32-bit floats.
- No model forecasts markets reliably. That is what the backtest is for.

## License

The code is released under the [MIT License](LICENSE). Third-party components keep their own licenses:

- Kronos (MIT)
- Chronos-Bolt (Apache-2.0)
- ONNX Runtime Web (MIT)
- Inter (SIL OFL 1.1)
- Lucide icons (ISC)

Full details are on the [licenses page](https://kronos.aminox.dev/en/licenses/).

## Also by the author

[**Hindsight**](https://hindsight.aminox.dev/) is a free, open-source (AGPL-3.0) Pine Script v6 backtester. It uses the full real history of more than 2,700 crypto markets and has an optimizer with out-of-sample validation. Every strategy gets a robustness report with eight checks, a score from 0 to 100 and a plain verdict. It also exposes an MCP server and REST API for AI agents.

## Acknowledgements

Built on the work of the [Kronos](https://github.com/shiyu-coder/Kronos) authors (Shi et al.), Amazon Science's [Chronos](https://github.com/amazon-science/chronos-forecasting) team and the [ONNX Runtime](https://onnxruntime.ai/) project.
