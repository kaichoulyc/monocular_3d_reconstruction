# Run History

Verified against: `91b5d8c`

## `3a2b93f` — Upstream Import
- Fetched `Hanzo-Huang/sharp-studio-rk3588` (`main`) and reset local `main` onto it.

## `170f642` — Workspace Guidelines
- Committed `AGENTS.md` on top of `upstream/main`.

## `91b5d8c` — Windows Port & End-to-End GPU Verification

- **Environment**: Windows, `NVIDIA GeForce RTX 4090 Laptop GPU` (16376 MiB VRAM, driver `617.42`), `uv 0.12.5`, Python `3.12.14`, `torch==2.8.0+cu128`, `torchvision==0.23.0+cu128`, Node `v24.20.0`.
- **Quality gates**:
  - `uv run --no-sync ruff format --check tests` — passed (1 file).
  - `uv run --no-sync ruff check tests` — passed.
  - `uv run --no-sync mypy tests` — passed (`no issues found in 1 source file`).
  - `uv run --no-sync pytest -v` — 5/5 tests passed in `tests/test_windows_compat.py`.
- **Setup (`.\run.ps1 -SetupOnly`)**:
  - Synced `.venv` with `--python 3.12 --extra cu128`.
  - Downloaded `models/sharp_2572gikvuh.pt` (2.61 GB).
  - Built Vite frontend (`frontend/` -> `web/index.html` + `web/ui/`).
- **Live Server & Inference Probe (`http://127.0.0.1:8765`, input `web/assets/example.webp`)**:
  - `GET /api/status`: `200 OK`, `ready: true`, `backend: "torch"`, `device: "cuda"`.
  - `GET /`: `200 OK` (534 bytes HTML).
  - `POST /api/jobs` + polling: `load: 6.748 s`, `predict: 1.652 s`, `pack: 0.263 s`, `splats: 600000`.
  - `GET /api/jobs/{id}/scene`: `200 OK`, `19,200,000` bytes (`600000 * 32`).
  - `POST` + `GET /api/jobs/{id}/scene.ply`: `200 OK`, `66,061,086` bytes.
