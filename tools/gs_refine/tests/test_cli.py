"""Unit tests for the gs-refine CLI orchestrator and preview export."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image
from plyfile import PlyData

import gs_refine.cli as cli_mod
from gs_refine.cli import main, parse_args, run_pipeline
from gs_refine.config import (
    DEFAULT_LAMA_CHECKPOINT,
    CameraPose,
    GaussianParams,
    GeometryData,
    NovelRender,
    PreparedImage,
    RefineConfig,
)
from gs_refine.export import (
    encode_turntable_stream,
    export_preview_artifacts,
)
from gs_refine.optimize import DistillRoundRequest, RenderViewsRequest
from gs_refine.seeding import SeedHoleRequest


def _make_sample_png(path: Path, width: int = 24, height: int = 16) -> None:
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    arr[:, : width // 2, 0] = 210
    Image.fromarray(arr).save(path, format="PNG")


def _synthetic_geom(
    width: int = 24, height: int = 16, pad: int = 4
) -> GeometryData:
    ext_h, ext_w = height + 2 * pad, width + 2 * pad
    focal = float(max(width, height))
    u = (np.arange(ext_w, dtype=np.float32) + 0.5 - ext_w * 0.5) / focal
    v = (np.arange(ext_h, dtype=np.float32) + 0.5 - ext_h * 0.5) / focal
    gx, gy = np.meshgrid(u, v)
    z_map = np.full((ext_h, ext_w), 2.5, dtype=np.float32)
    pts = np.stack([gx * z_map, gy * z_map, z_map], axis=-1).astype(np.float32)
    nrm = np.broadcast_to(
        np.array([0.0, 0.0, -1.0], dtype=np.float32), (ext_h, ext_w, 3)
    ).copy()
    rgb = np.full((ext_h, ext_w, 3), 40, dtype=np.uint8)
    rgb[pad : pad + height, pad : pad + width] = np.array(
        [180, 110, 60], dtype=np.uint8
    )
    source_mask = np.zeros((ext_h, ext_w), dtype=bool)
    source_mask[pad : pad + height, pad : pad + width] = True
    return GeometryData(
        rgb=rgb,
        points_3d=pts,
        normals=nrm,
        valid_mask=np.ones((ext_h, ext_w), dtype=bool),
        source_mask=source_mask,
        focal_px=focal,
        pad=pad,
    )


def _dummy_params(n: int = 8, sh_degree: int = 3) -> GaussianParams:
    k_rest = (sh_degree + 1) ** 2 - 1
    return GaussianParams(
        means=torch.tensor([[0.0, 0.0, 2.5]] * n, dtype=torch.float32),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n, dtype=torch.float32),
        log_scales=torch.full((n, 3), -4.0, dtype=torch.float32),
        opacity_logits=torch.full((n,), 2.0, dtype=torch.float32),
        sh0=torch.zeros((n, 1, 3), dtype=torch.float32),
        sh_n=torch.full((n, k_rest, 3), 0.1, dtype=torch.float32),
    )


@dataclass
class _PipelineTrace:
    geom: GeometryData
    raise_in_difix: bool = False
    events: list[str] = field(default_factory=list)
    distill_rounds: list[int] = field(default_factory=list)
    difix_ref_shapes: list[tuple[int, ...]] = field(default_factory=list)
    difix_ref_pixels: list[NDArray[np.uint8]] = field(default_factory=list)
    render_sizes: list[tuple[int, int]] = field(default_factory=list)


class _FakeDifix:
    def __init__(self, trace: _PipelineTrace) -> None:
        self._trace = trace

    def load(self, device: torch.device) -> None:
        del device
        self._trace.events.append("difix_load")

    def refine(
        self,
        novel_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        seed: int = 42,
    ) -> NDArray[np.uint8]:
        del seed
        self._trace.events.append("difix_refine")
        self._trace.difix_ref_shapes.append(ref_rgb.shape)
        self._trace.difix_ref_pixels.append(ref_rgb.copy())
        if self._trace.raise_in_difix:
            raise RuntimeError("simulated difix error")
        return np.clip(novel_rgb.astype(np.int32) + 10, 0, 255).astype(np.uint8)

    def unload(self) -> None:
        self._trace.events.append("difix_unload")


class _FakePipelineHooks:
    def __init__(self, trace: _PipelineTrace) -> None:
        self.trace = trace

    def prepare_geom(
        self,
        prepared: PreparedImage,
        config: RefineConfig,
        device: torch.device,
    ) -> GeometryData:
        del prepared, config, device
        self.trace.events.append("prepare_geom")
        return self.trace.geom

    def init_gaussians(
        self, g_data: GeometryData, config: RefineConfig, device: torch.device
    ) -> GaussianParams:
        del g_data, device
        self.trace.events.append("init_gaussians")
        return _dummy_params(10, config.sh_degree)

    def warm_fit(
        self,
        params: GaussianParams,
        g_data: GeometryData,
        config: RefineConfig,
    ) -> tuple[GaussianParams, float]:
        del g_data, config
        self.trace.events.append("warm_fit")
        return params, 30.25

    def render_novel(self, request: RenderViewsRequest) -> list[NovelRender]:
        self.trace.events.append("render_novel")
        self.trace.render_sizes.append(request.image_hw)
        h, w = request.image_hw
        return [
            NovelRender(
                pose=pose,
                rgb=np.full((h, w, 3), 100, dtype=np.uint8),
                depth=np.full((h, w), 2.5, dtype=np.float32),
                alpha=np.full((h, w), 0.9, dtype=np.float32),
            )
            for pose in request.poses
        ]

    def iter_novel(self, request: RenderViewsRequest) -> Iterator[NovelRender]:
        self.trace.events.append("iter_novel")
        self.trace.render_sizes.append(request.image_hw)
        h, w = request.image_hw
        for pose in request.poses:
            yield NovelRender(
                pose=pose,
                rgb=np.full((h, w, 3), 100, dtype=np.uint8),
                depth=np.full((h, w), 2.5, dtype=np.float32),
                alpha=np.full((h, w), 0.9, dtype=np.float32),
            )

    def make_difix(self) -> _FakeDifix:
        return _FakeDifix(self.trace)

    def seed_holes(
        self, request: SeedHoleRequest
    ) -> tuple[GaussianParams, int]:
        self.trace.events.append("seed_holes")
        return request.params, 4

    def distill(
        self, request: DistillRoundRequest
    ) -> tuple[GaussianParams, float]:
        self.trace.events.append(f"distill_{request.round_idx}")
        self.trace.distill_rounds.append(request.round_idx)
        return request.params, 31.5 + float(request.round_idx)

    def eval_metrics(
        self, params: GaussianParams, g_data: GeometryData, sh_degree: int
    ) -> tuple[float, float | None]:
        del params, g_data, sh_degree
        return 33.4, 0.96


def _install_pipeline_fakes(
    monkeypatch: pytest.MonkeyPatch,
    geom: GeometryData,
    raise_in_difix: bool = False,
) -> _PipelineTrace:
    trace = _PipelineTrace(geom=geom, raise_in_difix=raise_in_difix)
    hooks = _FakePipelineHooks(trace)
    monkeypatch.setattr(cli_mod, "prepare_scene_geometry", hooks.prepare_geom)
    monkeypatch.setattr(cli_mod, "initialize_gaussians", hooks.init_gaussians)
    monkeypatch.setattr(cli_mod, "run_warm_fit", hooks.warm_fit)
    monkeypatch.setattr(cli_mod, "render_novel_views", hooks.render_novel)
    monkeypatch.setattr(cli_mod, "iter_novel_renders", hooks.iter_novel)
    monkeypatch.setattr(cli_mod, "DifixRefiner", hooks.make_difix)
    monkeypatch.setattr(cli_mod, "seed_hole_gaussians", hooks.seed_holes)
    monkeypatch.setattr(cli_mod, "run_distillation_round", hooks.distill)
    monkeypatch.setattr(cli_mod, "_evaluate_source_metrics", hooks.eval_metrics)
    return trace


def test_parse_args_defaults_and_no_difix_override(tmp_path: Path) -> None:
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"stub")

    src, out, cfg = parse_args([str(img)])
    assert src == img
    assert out == tmp_path / "photo_3dgs.ply"
    assert cfg.use_difix is True
    assert cfg.sh_degree == 3
    assert cfg.border_outpaint is True
    assert cfg.layered is False
    assert cfg.max_edge == 1024
    assert cfg.max_tilt_deg == 20.0
    assert cfg.rounds == 2 and cfg.views_per_round == 12
    assert cfg.warm_steps == 500 and cfg.round_steps == 800
    assert cfg.init_splats == 300_000 and cfg.max_splats == 600_000
    assert cfg.lama_checkpoint == DEFAULT_LAMA_CHECKPOINT
    assert cfg.turntable_fps == 30
    assert cfg.turntable_frames == 120
    assert cfg.preview_edge == 1280
    assert cfg.seed == 42

    src2, out2, cfg2 = parse_args([str(img), "--no-difix", "--max-tilt", "15"])
    assert src2 == img and out2 == tmp_path / "photo_3dgs.ply"
    assert cfg2.use_difix is False
    assert cfg2.sh_degree == 0
    assert cfg2.max_tilt_deg == 15.0


def test_parse_args_explicit_flags(tmp_path: Path) -> None:
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"stub")
    _, out_ply, cfg = parse_args(
        [
            str(img),
            "-o",
            str(tmp_path / "custom.ply"),
            "--no-difix",
            "--sh-degree",
            "2",
            "--no-border-outpaint",
            "--layered",
            "--focal-mm",
            "50.0",
            "--preview-dir",
            str(tmp_path / "prev"),
            "--turntable-fps",
            "60",
            "--turntable-frames",
            "90",
            "--preview-edge",
            "1600",
            "--seed",
            "7",
        ]
    )
    assert out_ply == tmp_path / "custom.ply"
    assert cfg.use_difix is False and cfg.sh_degree == 2
    assert cfg.border_outpaint is False and cfg.layered is True
    assert cfg.focal_mm == 50.0
    assert cfg.preview_dir == tmp_path / "prev"
    assert cfg.turntable_fps == 60
    assert cfg.turntable_frames == 90
    assert cfg.preview_edge == 1600
    assert cfg.seed == 7


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--max-edge", "4"],
        ["--max-tilt", "-5"],
        ["--rounds", "-1"],
        ["--views-per-round", "0"],
        ["--sh-degree", "4"],
        ["--focal-mm", "0"],
        ["--init-splats", "0"],
        ["--max-splats", "0"],
        ["--init-splats", "200000", "--max-splats", "100000"],
        ["--init-splats", "700000"],
        ["--turntable-fps", "0"],
        ["--turntable-frames", "0"],
        ["--preview-edge", "32"],
    ],
)
def test_parse_args_rejects_invalid_values(
    tmp_path: Path, bad_args: list[str]
) -> None:
    img = tmp_path / "photo.png"
    img.write_bytes(b"stub")
    with pytest.raises(SystemExit):
        parse_args([str(img), *bad_args])


def test_parse_args_clamps_default_init_splats_to_max_splats(
    tmp_path: Path,
) -> None:
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"stub")

    _, _, cfg_clamped = parse_args([str(img), "--max-splats", "100000"])
    assert cfg_clamped.max_splats == 100_000
    assert cfg_clamped.init_splats == 100_000

    _, _, cfg_large = parse_args([str(img), "--max-splats", "1000000"])
    assert cfg_large.max_splats == 1_000_000
    assert cfg_large.init_splats == 300_000


def test_main_fails_gracefully_without_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    img = tmp_path / "photo.png"
    img.write_bytes(b"stub")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    code = main([str(img)])
    assert code != 0
    assert "cuda" in capsys.readouterr().err.lower()


def test_main_fails_gracefully_when_input_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing.png"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    code = main([str(missing)])
    assert code != 0
    err = capsys.readouterr().err.lower()
    assert "not found" in err or "missing" in err


def test_python_module_help_entrypoint() -> None:
    root_pkg = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "gs_refine", "--help"],
        cwd=root_pkg,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "gs-refine" in proc.stdout or "--no-difix" in proc.stdout


def test_export_preview_artifacts_writes_pngs_strips_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pose = CameraPose(np.eye(4, dtype=np.float32), 10.0, "view_00")
    renders = [
        NovelRender(
            pose=pose,
            rgb=np.full((12, 16, 3), 50, dtype=np.uint8),
            depth=np.ones((12, 16), dtype=np.float32),
            alpha=np.ones((12, 16), dtype=np.float32),
            fixed_rgb=np.full((12, 16, 3), 200, dtype=np.uint8),
        ),
        NovelRender(
            pose=pose,
            rgb=np.full((12, 16, 3), 90, dtype=np.uint8),
            depth=np.ones((12, 16), dtype=np.float32),
            alpha=np.ones((12, 16), dtype=np.float32),
            fixed_rgb=None,
        ),
    ]
    metrics: dict[str, object] = {"source_psnr_db": 32.1, "splat_count": 100}
    monkeypatch.setattr("gs_refine.export.shutil.which", lambda _: None)
    out_dir = tmp_path / "preview_no_ffmpeg"
    export_preview_artifacts(out_dir, renders, metrics)

    assert (out_dir / "novel_000.png").is_file()
    assert (out_dir / "novel_001.png").is_file()
    assert (out_dir / "compare_000.png").is_file()
    assert not (out_dir / "compare_001.png").exists()
    assert not (out_dir / "turntable.mp4").exists()
    with Image.open(out_dir / "compare_000.png") as strip:
        assert strip.size == (32, 12)
        arr = np.asarray(strip)
        assert int(arr[0, 0, 0]) == 50 and int(arr[0, 20, 0]) == 200
    assert json.loads((out_dir / "metrics.json").read_text("utf-8")) == metrics


def _fake_ffmpeg_fail(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(returncode=1, stderr=b"encode failed")


def _fake_ffmpeg_ok(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
    Path(cmd[-1]).write_bytes(b"ftypmp42")
    return SimpleNamespace(returncode=0, stderr=b"")


def test_export_preview_artifacts_handles_ffmpeg_success_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pose = CameraPose(np.eye(4, dtype=np.float32), 5.0, "view_00")
    renders = [
        NovelRender(
            pose=pose,
            rgb=np.full((12, 16, 3), 80, dtype=np.uint8),
            depth=np.ones((12, 16), dtype=np.float32),
            alpha=np.ones((12, 16), dtype=np.float32),
        )
    ]
    monkeypatch.setattr(
        "gs_refine.export.shutil.which", lambda _: "C:/fake/ffmpeg.exe"
    )
    monkeypatch.setattr("gs_refine.export.subprocess.run", _fake_ffmpeg_fail)
    fail_dir = tmp_path / "fail_mp4"
    export_preview_artifacts(fail_dir, renders, {"ok": True})
    assert not (fail_dir / "turntable.mp4").exists()

    monkeypatch.setattr("gs_refine.export.subprocess.run", _fake_ffmpeg_ok)
    ok_dir = tmp_path / "ok_mp4"
    export_preview_artifacts(ok_dir, renders, {"ok": True})
    assert (ok_dir / "turntable.mp4").read_bytes() == b"ftypmp42"


class _RecordingFfmpeg:
    def __init__(self) -> None:
        self.cmds: list[list[str]] = []

    def __call__(self, cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        self.cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"ftypmp42")
        return SimpleNamespace(returncode=0, stderr=b"")


def _seed_stale_preview(preview_dir: Path) -> Path:
    preview_dir.mkdir(parents=True)
    for name in (
        "novel_000.png",
        "novel_005.png",
        "compare_000.png",
        "compare_005.png",
    ):
        (preview_dir / name).write_bytes(b"stale")
    keep_path = preview_dir / "keep.txt"
    keep_path.write_text("keep", encoding="utf-8")
    return keep_path


def test_export_preview_artifacts_clears_stale_pngs_and_passes_frames_v(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pose = CameraPose(np.eye(4, dtype=np.float32), 5.0, "view_00")
    rgb_a = np.full((12, 16, 3), 80, dtype=np.uint8)
    rgb_b = np.full((12, 16, 3), 90, dtype=np.uint8)
    ones = np.ones((12, 16), dtype=np.float32)
    renders = [
        NovelRender(pose, rgb_a, ones, ones, np.full_like(rgb_a, 180)),
        NovelRender(pose, rgb_b, ones, ones, fixed_rgb=None),
    ]
    preview_dir = tmp_path / "reused_preview"
    keep_path = _seed_stale_preview(preview_dir)
    recorder = _RecordingFfmpeg()
    monkeypatch.setattr("gs_refine.export.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("gs_refine.export.subprocess.run", recorder)

    export_preview_artifacts(preview_dir, renders, {"ok": True})

    assert (preview_dir / "novel_000.png").is_file()
    assert (preview_dir / "novel_001.png").is_file()
    assert not (preview_dir / "novel_005.png").exists()
    assert (preview_dir / "compare_000.png").is_file()
    assert not (preview_dir / "compare_005.png").exists()
    assert keep_path.read_text(encoding="utf-8") == "keep"
    assert len(recorder.cmds) == 1
    cmd = recorder.cmds[0]
    assert cmd[cmd.index("-frames:v") + 1] == "2"


class _RecordingBytesIO(io.BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.saved = b""

    def close(self) -> None:
        if not self.closed:
            self.saved = self.getvalue()
        super().close()


class _FakeStreamPopen:
    def __init__(
        self, cmd: list[str], returncode: int = 0, write_file: bool = True
    ) -> None:
        self.cmd = list(cmd)
        self.returncode = returncode
        self.write_file = write_file
        self.stdin = _RecordingBytesIO()
        self.captured = b""

    def communicate(self, timeout: int | None = None) -> tuple[bytes, bytes]:
        del timeout
        self.captured = self.stdin.saved
        if self.returncode == 0 and self.write_file:
            Path(self.cmd[-1]).write_bytes(b"ftypmp42")
        return b"", b""


class _StreamSpawner:
    def __init__(self, returncode: int = 0, write_file: bool = True) -> None:
        self.procs: list[_FakeStreamPopen] = []
        self._returncode = returncode
        self._write_file = write_file

    def __call__(
        self,
        cmd: list[str],
        **_kwargs: object,
    ) -> _FakeStreamPopen:
        proc = _FakeStreamPopen(
            cmd, returncode=self._returncode, write_file=self._write_file
        )
        self.procs.append(proc)
        return proc


def test_encode_turntable_stream_passes_hq_flags_and_streams_rgb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = _StreamSpawner()
    monkeypatch.setattr("gs_refine.export.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("gs_refine.export.subprocess.Popen", spawner)
    frames = [np.full((8, 12, 3), idx * 40, dtype=np.uint8) for idx in range(3)]
    out_dir = tmp_path / "stream_ok"
    assert encode_turntable_stream(out_dir, frames, (12, 8), fps=30)
    assert (out_dir / "turntable.mp4").read_bytes() == b"ftypmp42"
    cmd = spawner.procs[0].cmd
    assert cmd[cmd.index("-crf") + 1] == "16"
    assert cmd[cmd.index("-preset") + 1] == "medium"
    assert cmd[cmd.index("-profile:v") + 1] == "high"
    assert cmd[cmd.index("-r") + 1] == "30"
    assert len(spawner.procs[0].captured) == 3 * 8 * 12 * 3


def test_encode_turntable_stream_handles_missing_and_failed_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [np.zeros((8, 12, 3), dtype=np.uint8)]
    monkeypatch.setattr("gs_refine.export.shutil.which", lambda _: None)
    assert not encode_turntable_stream(tmp_path / "no_ff", frames, (12, 8))
    monkeypatch.setattr("gs_refine.export.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr(
        "gs_refine.export.subprocess.Popen",
        _StreamSpawner(returncode=1, write_file=False),
    )
    fail_dir = tmp_path / "fail_ff"
    assert not encode_turntable_stream(fail_dir, frames, (12, 8))
    assert not (fail_dir / ".turntable.tmp.mp4").exists()


def test_run_pipeline_no_difix_skips_stage4_and_writes_ply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "input.png"
    out_ply = tmp_path / "out.ply"
    _make_sample_png(img_path, width=24, height=16)
    geom = _synthetic_geom(width=24, height=16, pad=4)
    trace = _install_pipeline_fakes(monkeypatch, geom)

    cfg = RefineConfig(use_difix=False, sh_degree=0, preview_dir=None)
    metrics = run_pipeline(img_path, out_ply, cfg)

    assert "difix_load" not in trace.events
    assert "seed_holes" not in trace.events
    assert trace.distill_rounds == []
    assert out_ply.is_file()
    assert PlyData.read(out_ply)["vertex"].count == 10
    assert metrics["splat_count"] == 10 and metrics["use_difix"] is False


def test_run_pipeline_full_difix_orchestrates_rounds_and_unloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "input.png"
    out_ply = tmp_path / "full.ply"
    prev_dir = tmp_path / "preview"
    _make_sample_png(img_path, width=24, height=16)
    geom = _synthetic_geom(width=24, height=16, pad=4)
    trace = _install_pipeline_fakes(monkeypatch, geom)
    monkeypatch.setattr("gs_refine.export.shutil.which", lambda _: None)

    cfg = RefineConfig(
        use_difix=True, rounds=2, views_per_round=2, preview_dir=prev_dir
    )
    metrics = run_pipeline(img_path, out_ply, cfg)

    assert trace.distill_rounds == [1, 2]
    assert trace.render_sizes == [(16, 24), (16, 24), (852, 1280)]
    assert all(shape == (16, 24, 3) for shape in trace.difix_ref_shapes)
    assert np.array_equal(trace.difix_ref_pixels[0], geom.rgb[4:20, 4:28])
    unloads = [i for i, ev in enumerate(trace.events) if ev == "difix_unload"]
    seeds = [i for i, ev in enumerate(trace.events) if ev == "seed_holes"]
    assert len(unloads) == 2 and len(seeds) == 2
    assert all(u < s for u, s in zip(unloads, seeds, strict=True))
    prop_names = [p.name for p in PlyData.read(out_ply)["vertex"].properties]
    assert "f_rest_0" in prop_names and "f_rest_44" in prop_names
    assert (prev_dir / "metrics.json").is_file()
    assert len(list(prev_dir.glob("novel_*.png"))) == 2
    assert (prev_dir / "compare_000.png").is_file()
    assert metrics["seeded_hole_splats"] == 8


def test_run_pipeline_unloads_difix_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "input.png"
    _make_sample_png(img_path, width=24, height=16)
    geom = _synthetic_geom(width=24, height=16, pad=4)
    trace = _install_pipeline_fakes(monkeypatch, geom, raise_in_difix=True)

    with pytest.raises(RuntimeError, match="simulated difix error"):
        run_pipeline(
            img_path,
            tmp_path / "err.ply",
            RefineConfig(use_difix=True, rounds=1, views_per_round=1),
        )
    assert "difix_load" in trace.events and "difix_unload" in trace.events
