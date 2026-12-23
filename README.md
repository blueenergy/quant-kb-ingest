# quant-kb-ingest

Async preprocessing and ingest worker for the P1 investment research KB.

- Consumes Mongo lease queue `finance.kb_ingest_jobs` (written by `quant-api`
  `POST /api/kb/documents` and `/reparse`).
- Classifies PDFs (text vs scanned, native tables), runs OCR (MinerU primary on
  WSL GPU, optional fallback), cleans table numbers, stores structured tables in
  `finance.kb_tables`, and uploads the body PDF plus per-page table companion
  knowledges to WeKnora through the low-level knowledge API.
- Extracts structured research facts (`quant_data.research_facts`) with rule +
  schema-constrained LLM extraction and a Tushare adapter.
- Writes back `finance.kb_documents` (1 doc → N `knowledge_ids`).

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
cp ../quant-infrastructure/apps/env/quant-kb-ingest.env.example ../quant-infrastructure/apps/env/quant-kb-ingest.env
.venv/bin/pytest -q
```

Foreground worker (development):

```bash
set -a; source ../quant-infrastructure/apps/env/quant-kb-ingest.env; set +a
.venv/bin/kb-ingest-worker --once
```

Long-running on the WSL host (per project rules):

```bash
setsid nohup .venv/bin/kb-ingest-worker >> ~/trading/logs/kb-ingest.log 2>&1 &
```

## GPU / VRAM budget (RTX A4000 Laptop 8GB)

The embedding server (`bge-large-zh-v1.5`) keeps ~1.3 GB resident. OCR (MinerU)
loads its own models on CUDA, so run GPU-heavy work serially
(`KB_GPU_MAX_CONCURRENT=1`); cache OCR output by sha256 in
`KB_PROCESSED_DIR/ocr_cache` to make retries and re-uploads cheap.

## OCR backend

MinerU is the primary backend (`KB_OCR_BACKEND=mineru`). The worker invokes the
command from `KB_MINERU_COMMAND` (default
`mineru -p {input} -o {output} -b pipeline -l ch -d {device}`), parses
`content_list.json` (or MinerU 2.7+ prefixed `<stem>_content_list.json`) with
page indices, and rebuilds a searchable PDF where output page i corresponds to
input page i. Set `KB_OCR_FALLBACK_BACKEND` to another provider (e.g. `paddle`)
once benchmarked on the P0 scanned/table set.

### Validated WSL setup (2026-12-23)

- Install MinerU in a separate `.venv-ocr` so torch/transformers do not conflict
  with the worker venv:
  `python3 -m venv .venv-ocr && .venv-ocr/bin/pip install 'mineru[pipeline]==2.7.6' six`.
- Set `KB_MINERU_COMMAND` to the absolute `.venv-ocr/bin/mineru` path and add
  `--source modelscope` (HuggingFace is unreachable on this host). Use
  `KB_OCR_FALLBACK_BACKEND=none` unless a second backend is actually installed.
- MinerU 2.7.6 loads legacy OCR checkpoints; with torch >= 2.6 set
  `weights_only=False` in both `torch.load` calls in
  `mineru/model/utils/pytorchocr/base_ocr_v20.py`.
- User-level pip uses the Aliyun mirror in `~/.config/pip/pip.conf`; mirrors
  sync most wheels and avoid slow `pypi.org` downloads.
