"""Small binding to Rockchip's 64-bit RKNN C inference API."""
from __future__ import annotations

import ctypes as c
import functools
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORES = {"auto": 0, "0": 1, "1": 2, "2": 4, "all": 7}
TOKEN_SHAPE = (1, 1024, 1, 577)
FEATURE_SHAPE = (1, 1024, 24, 24)
RGB_SHAPE = (1, 3, 384, 384)
FLOAT32 = 0
NCHW = 0
QUERY_IN_OUT_NUM = 0
QUERY_SDK_VERSION = 5


class Input(c.Structure):
    _fields_ = [
        ("index", c.c_uint32), ("buf", c.c_void_p), ("size", c.c_uint32),
        ("pass_through", c.c_uint8), ("type", c.c_int), ("fmt", c.c_int),
    ]


class Output(c.Structure):
    _fields_ = [
        ("want_float", c.c_uint8), ("is_prealloc", c.c_uint8), ("index", c.c_uint32),
        ("buf", c.c_void_p), ("size", c.c_uint32),
    ]


class IOCount(c.Structure):
    _fields_ = [("inputs", c.c_uint32), ("outputs", c.c_uint32)]


class Version(c.Structure):
    _fields_ = [("runtime", c.c_char * 256), ("driver", c.c_char * 256)]


@functools.cache
def library():
    path = Path(os.environ.get("SHARP_RKNN_LIBRARY", ROOT / "vendor/librknnrt.so"))
    api = c.CDLL(str(path))
    context = c.c_uint64
    signatures = {
        "rknn_init": (c.POINTER(context), c.c_char_p, c.c_uint32, c.c_uint32, c.c_void_p),
        "rknn_set_core_mask": (context, c.c_int),
        "rknn_query": (context, c.c_int, c.c_void_p, c.c_uint32),
        "rknn_inputs_set": (context, c.c_uint32, c.POINTER(Input)),
        "rknn_run": (context, c.c_void_p),
        "rknn_outputs_get": (context, c.c_uint32, c.POINTER(Output), c.c_void_p),
        "rknn_outputs_release": (context, c.c_uint32, c.POINTER(Output)),
        "rknn_destroy": (context,),
    }
    for name, arguments in signatures.items():
        function = getattr(api, name)
        function.argtypes = arguments
        function.restype = c.c_int
    if hasattr(api, "rknn_dup_context"):
        api.rknn_dup_context.argtypes = (c.POINTER(context), c.POINTER(context))
        api.rknn_dup_context.restype = c.c_int
    return api


class Stage:
    def __init__(self, path: Path, names, core: str, source=None):
        self.api = library()
        self.path = path
        self.context = c.c_uint64()
        self.input_shape = RGB_SHAPE if "_00_" in path.stem else TOKEN_SHAPE
        self.shapes = [FEATURE_SHAPE if name == "feature" else TOKEN_SHAPE for name in names]
        try:
            if source is None:
                self.check(self.api.rknn_init(c.byref(self.context), os.fsencode(path), 0, 0, None), "init")
            else:
                self.check(self.api.rknn_dup_context(c.byref(source.context), c.byref(self.context)), "duplicate")
            self.check(self.api.rknn_set_core_mask(self.context, CORES[core]), "set core mask")
            count = IOCount()
            self.query(QUERY_IN_OUT_NUM, count)
            # A boundary tap is the same ONNX value as the stage's token output.
            # Toolkit2 2.5 deduplicates these outputs in the compiled tensor list.
            end = int(path.stem.rsplit("_", 1)[1])
            self.duplicate_tap = (
                count.outputs == 1 and list(names) == ["tokens", f"tap{end}"]
            )
            if self.duplicate_tap:
                self.shapes.pop()
            if (count.inputs, count.outputs) != (1, len(self.shapes)):
                raise RuntimeError(f"Unexpected tensor count for {path.name}: {count.inputs}, {count.outputs}")
        except Exception:
            self.close()
            raise

    def check(self, status, operation):
        if status:
            raise RuntimeError(f"RKNN {operation} for {self.path.name} returned {status}.")

    def query(self, kind, result):
        self.check(self.api.rknn_query(self.context, kind, c.byref(result), c.sizeof(result)), "query")

    def versions(self):
        result = Version()
        self.query(QUERY_SDK_VERSION, result)
        return result.runtime.decode(), result.driver.decode()

    def close(self):
        if self.context:
            self.api.rknn_destroy(self.context)
            self.context = c.c_uint64()

    def __del__(self):
        if hasattr(self, "context"):
            self.close()

    def infer(self, value):
        if value.shape != self.input_shape or value.dtype != np.float32 or not value.flags.c_contiguous:
            raise ValueError(f"Expected contiguous float32 NCHW {self.input_shape} for {self.path.name}.")
        input_tensor = Input(0, value.ctypes.data, value.nbytes, 0, FLOAT32, NCHW)
        self.check(self.api.rknn_inputs_set(self.context, 1, c.byref(input_tensor)), "set input")
        self.check(self.api.rknn_run(self.context, None), "run")
        buffers = [np.empty(shape, dtype=np.float32) for shape in self.shapes]
        outputs = (Output * len(buffers))(*[
            Output(1, 1, index, buffer.ctypes.data, buffer.nbytes) for index, buffer in enumerate(buffers)
        ])
        self.check(self.api.rknn_outputs_get(self.context, len(buffers), outputs, None), "get outputs")
        self.check(self.api.rknn_outputs_release(self.context, len(buffers), outputs), "release outputs")
        if self.duplicate_tap:
            buffers.append(buffers[0])
        return buffers
