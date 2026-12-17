"""L2 Crash-Proof Persistent Weight Holder Daemon & Zero-Copy Client for ZipInfer RSI.

Decouples multi-GB immutable model weights (VRAM ``OS-ZipFloat`` / ``CertLOD P0``
tensors and Pinned Host MoE 2-Blob / ``DenseLayerSwapper`` slabs) from ephemeral
inference/RSI worker processes:

  - **VRAM Zero-Copy Sharing**: Packs GPU tensors into contiguous 256B-aligned GPU
    slabs exported via CUDA Driver VMM (``cuMemCreate`` +
    ``cuMemExportToShareableHandle(..., CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)``)
    over Unix Domain Socket ``SCM_RIGHTS`` FD passing, with automatic fallback to
    ``cudaMalloc`` + ``cudaIpcGetMemHandle`` / ``cudaIpcOpenMemHandle``.
  - **Pinned Host Zero-Copy Sharing**: Packs Host MoE 2-Blob / Dense-Swap banks into
    POSIX shared memory (``os.memfd_create`` with ``/dev/shm`` fallback), passed via
    ``SCM_RIGHTS`` and mapped read-only + ``cudaHostRegister``-pinned by workers.
  - **Crash-Proof Recovery (~1-2s, 0 Weight Reload)**: If an experimental kernel in
    a worker triggers ``cudaErrorIllegalAddress`` or ``SIGSEGV`` and the worker is
    ``SIGKILL``ed, the Weight Holder's ``CUcontext``, GPU slabs, and Host memfds
    remain 100% unpoisoned. A fresh worker re-attaches zero-copy in ~1s with 0 disk
    I/O and 0 weight re-encoding.
  - **Stale-Weight Guard**: Every manifest carries a checkpoint + codec fingerprint;
    mismatched workers fail fast rather than reading stale weights.
  - **Security**: Local-only Unix Domain Socket created with ``0600`` permissions.
"""
from __future__ import annotations

import array
import base64
import ctypes
import glob
import hashlib
import json
import mmap
import os
import socket
import struct
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from freetoken.utils.logger import init_logger

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Dtype & Alignment Utilities
# ---------------------------------------------------------------------------
_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.uint8: "uint8",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.uint16: "uint16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}
_STR_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}

_GPU_ALIGN = 256
_HOST_ALIGN = 512


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _tensor_sample_sha256(t: torch.Tensor) -> str:
    """Fast content digest (exact for <= 64 KiB; head+mid+tail 16 KiB slices for large slabs)."""
    flat = t.detach().reshape(-1).view(torch.uint8)
    n = int(flat.numel())
    h = hashlib.sha256()
    h.update(struct.pack("<Q", n))
    if n == 0:
        return h.hexdigest()[:16]
    if n <= 65536:
        h.update(flat.cpu().numpy().tobytes())
    else:
        mid = n // 2
        for s in (0, max(0, mid - 8192), max(0, n - 16384)):
            e = min(n, s + 16384)
            h.update(flat[s:e].cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def compute_checkpoint_fingerprint(model_path: str | Path, extra_tag: str = "zipinfer_v1") -> str:
    """Compute a deterministic checkpoint + codec fingerprint for stale-weight detection."""
    mpath = Path(model_path).resolve()
    h = hashlib.sha256()
    h.update(f"tag={extra_tag}\npath={mpath}\n".encode("utf-8"))
    if mpath.is_dir():
        for mf in ("config.json", "model.safetensors.index.json"):
            fp = mpath / mf
            if fp.is_file():
                h.update(mf.encode("utf-8"))
                h.update(fp.read_bytes())
        for sf in sorted(mpath.glob("*.safetensors")):
            st = sf.stat()
            h.update(f"{sf.name}:{st.st_size}:{int(st.st_mtime_ns)}\n".encode("utf-8"))
    return h.hexdigest()[:24]


def default_holder_sock_path() -> str:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return os.path.join(tempfile.gettempdir(), f"zipinfer_weight_holder_{uid}.sock")


# ---------------------------------------------------------------------------
# Low-Level CUDA Driver VMM & Runtime IPC Bindings (ctypes, zero compile!)
# ---------------------------------------------------------------------------
_LIBCUDA = None
_LIBCUDART = None

CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
CU_MEM_ACCESS_FLAGS_PROT_READ = 1
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103
CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
CUDA_HOST_REGISTER_PORTABLE = 1
CUDA_HOST_REGISTER_READ_ONLY = 8


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint64 * 2),  # covers compressionType + usage + reserved
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


class _CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


def _load_libcuda():
    global _LIBCUDA
    if _LIBCUDA is not None:
        return _LIBCUDA
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.cuDeviceGetAttribute.restype = ctypes.c_int
    lib.cuMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_int,
    ]
    lib.cuMemGetAllocationGranularity.restype = ctypes.c_int
    lib.cuMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_uint64,
    ]
    lib.cuMemCreate.restype = ctypes.c_int
    lib.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.cuMemAddressReserve.restype = ctypes.c_int
    lib.cuMemMap.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.cuMemMap.restype = ctypes.c_int
    lib.cuMemSetAccess.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAccessDesc),
        ctypes.c_size_t,
    ]
    lib.cuMemSetAccess.restype = ctypes.c_int
    lib.cuMemExportToShareableHandle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.cuMemExportToShareableHandle.restype = ctypes.c_int
    lib.cuMemImportFromShareableHandle.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.cuMemImportFromShareableHandle.restype = ctypes.c_int
    lib.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemUnmap.restype = ctypes.c_int
    lib.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemAddressFree.restype = ctypes.c_int
    lib.cuMemRelease.argtypes = [ctypes.c_uint64]
    lib.cuMemRelease.restype = ctypes.c_int
    _LIBCUDA = lib
    return lib


def _load_libcudart():
    global _LIBCUDART
    if _LIBCUDART is not None:
        return _LIBCUDART
    t_cuda = getattr(torch.version, "cuda", None) or ""
    major = t_cuda.split(".")[0] if t_cuda else "13"
    cands = [f"libcudart.so.{major}", "libcudart.so"]
    cands.extend(
        glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "*", "lib", "libcudart.so*"))
    )
    last_err = None
    for cand in cands:
        try:
            lib = ctypes.CDLL(cand)
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_CudaIpcMemHandle), ctypes.c_void_p]
            lib.cudaIpcGetMemHandle.restype = ctypes.c_int
            lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint]
            lib.cudaIpcOpenMemHandle.restype = ctypes.c_int
            lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
            lib.cudaIpcCloseMemHandle.restype = ctypes.c_int
            lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            _LIBCUDART = lib
            return lib
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Could not load libcudart: {last_err}")


def _cu_check(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA call {op} failed with error code {rc}")


def _vmm_posix_fd_supported(dev_idx: int) -> bool:
    try:
        lib = _load_libcuda()
        v1, v2 = ctypes.c_int(0), ctypes.c_int(0)
        if lib.cuDeviceGetAttribute(ctypes.byref(v1), CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev_idx) != 0:
            return False
        if lib.cuDeviceGetAttribute(ctypes.byref(v2), CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, dev_idx) != 0:
            return False
        return bool(v1.value) and bool(v2.value)
    except Exception:
        return False


class _CudaUint8ArrayView:
    """Zero-copy ``__cuda_array_interface__`` adapter wrapping a raw CUDA device pointer."""

    def __init__(self, dev_ptr: int, nbytes: int) -> None:
        self._ptr = int(dev_ptr)
        self._nbytes = int(nbytes)
        self.__cuda_array_interface__ = {
            "shape": (self._nbytes,),
            "typestr": "|u1",
            "data": (self._ptr, False),
            "version": 3,
        }


def _wrap_cuda_ptr_as_uint8(dev_ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(_CudaUint8ArrayView(dev_ptr, nbytes), device=device)
    assert int(t.data_ptr()) == int(dev_ptr), f"Zero-copy GPU wrap violated: {t.data_ptr()} != {dev_ptr}"
    return t


def _slice_tensor_view(slab_u8: torch.Tensor, offset: int, nbytes: int, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device=slab_u8.device)
    return slab_u8[offset : offset + nbytes].view(dtype).view(shape)


# ---------------------------------------------------------------------------
# Exported & Imported GPU / Host Slab Objects
# ---------------------------------------------------------------------------
class _GpuExportedSlab:
    def __init__(self, nbytes: int, dev_idx: int, mode: str = "auto") -> None:
        torch.cuda.init()
        torch.cuda.set_device(dev_idx)
        # Ensure primary CUDA context is active before Driver API calls
        _ = torch.empty((1,), dtype=torch.uint8, device=f"cuda:{dev_idx}")
        self.dev_idx = int(dev_idx)
        self.device = torch.device(f"cuda:{dev_idx}")
        self.req_bytes = max(256, int(nbytes))
        self.mode = ""
        self.alloc_bytes = 0
        self.dev_ptr = 0
        self.vmm_handle = 0
        self.export_fd: int | None = None
        self.ipc_handle_bytes: bytes | None = None
        self._closed = False

        want_vmm = (mode == "vmm") or (mode == "auto" and _vmm_posix_fd_supported(dev_idx))
        if want_vmm:
            try:
                self._alloc_vmm()
                return
            except Exception as exc:
                if mode == "vmm":
                    raise
                logger.warning_rank0(f"WeightHolder VMM export unavailable ({exc}); falling back to cudaIpc")
        self._alloc_ipc()

    def _alloc_vmm(self) -> None:
        lib = _load_libcuda()
        prop = _CUmemAllocationProp()
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        prop.location = _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx)

        gran = ctypes.c_size_t(0)
        _cu_check(
            lib.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
            "cuMemGetAllocationGranularity",
        )
        g = max(int(gran.value), 2 * 1024 * 1024)
        aligned = _align_up(self.req_bytes, g)

        handle = ctypes.c_uint64(0)
        _cu_check(lib.cuMemCreate(ctypes.byref(handle), aligned, ctypes.byref(prop), 0), "cuMemCreate")
        dptr = ctypes.c_uint64(0)
        try:
            _cu_check(lib.cuMemAddressReserve(ctypes.byref(dptr), aligned, g, 0, 0), "cuMemAddressReserve")
            _cu_check(lib.cuMemMap(dptr.value, aligned, 0, handle.value, 0), "cuMemMap")
            acc = _CUmemAccessDesc(_CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx), CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            _cu_check(lib.cuMemSetAccess(dptr.value, aligned, ctypes.byref(acc), 1), "cuMemSetAccess")
            fd_c = ctypes.c_int(-1)
            _cu_check(
                lib.cuMemExportToShareableHandle(ctypes.byref(fd_c), handle.value, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                "cuMemExportToShareableHandle",
            )
        except Exception:
            if dptr.value:
                lib.cuMemUnmap(dptr.value, aligned)
                lib.cuMemAddressFree(dptr.value, aligned)
            lib.cuMemRelease(handle.value)
            raise

        self.mode = "vmm"
        self.alloc_bytes = aligned
        self.dev_ptr = int(dptr.value)
        self.vmm_handle = int(handle.value)
        self.export_fd = int(fd_c.value)
        self.tensor_u8 = _wrap_cuda_ptr_as_uint8(self.dev_ptr, self.alloc_bytes, self.device)

    def _alloc_ipc(self) -> None:
        rt = _load_libcudart()
        aligned = _align_up(self.req_bytes, _GPU_ALIGN)
        dptr = ctypes.c_void_p(0)
        _cu_check(rt.cudaMalloc(ctypes.byref(dptr), aligned), "cudaMalloc")
        handle_st = _CudaIpcMemHandle()
        try:
            _cu_check(rt.cudaIpcGetMemHandle(ctypes.byref(handle_st), dptr), "cudaIpcGetMemHandle")
        except Exception:
            rt.cudaFree(dptr)
            raise
        self.mode = "ipc"
        self.alloc_bytes = aligned
        self.dev_ptr = int(dptr.value)
        self.ipc_handle_bytes = bytes(handle_st.reserved)
        self.tensor_u8 = _wrap_cuda_ptr_as_uint8(self.dev_ptr, self.alloc_bytes, self.device)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.tensor_u8 = None
        if self.export_fd is not None:
            try:
                os.close(self.export_fd)
            except OSError:
                pass
            self.export_fd = None
        if self.mode == "vmm" and self.dev_ptr:
            lib = _load_libcuda()
            lib.cuMemUnmap(self.dev_ptr, self.alloc_bytes)
            lib.cuMemAddressFree(self.dev_ptr, self.alloc_bytes)
            lib.cuMemRelease(self.vmm_handle)
        elif self.mode == "ipc" and self.dev_ptr:
            rt = _load_libcudart()
            rt.cudaFree(ctypes.c_void_p(self.dev_ptr))
        self.dev_ptr = 0


class _GpuImportedSlab:
    def __init__(
        self,
        *,
        mode: str,
        alloc_bytes: int,
        dev_idx: int,
        import_fd: int | None = None,
        ipc_handle_bytes: bytes | None = None,
        read_only: bool = True,
    ) -> None:
        torch.cuda.init()
        torch.cuda.set_device(dev_idx)
        _ = torch.empty((1,), dtype=torch.uint8, device=f"cuda:{dev_idx}")
        self.mode = mode
        self.alloc_bytes = int(alloc_bytes)
        self.dev_idx = int(dev_idx)
        self.device = torch.device(f"cuda:{dev_idx}")
        self.dev_ptr = 0
        self.vmm_handle = 0
        self._closed = False

        if mode == "vmm":
            assert import_fd is not None
            lib = _load_libcuda()
            handle = ctypes.c_uint64(0)
            try:
                _cu_check(
                    lib.cuMemImportFromShareableHandle(
                        ctypes.byref(handle),
                        ctypes.c_void_p(int(import_fd)),
                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    ),
                    "cuMemImportFromShareableHandle",
                )
            finally:
                try:
                    os.close(import_fd)
                except OSError:
                    pass
            dptr = ctypes.c_uint64(0)
            _cu_check(lib.cuMemAddressReserve(ctypes.byref(dptr), self.alloc_bytes, 0, 0, 0), "cuMemAddressReserve")
            _cu_check(lib.cuMemMap(dptr.value, self.alloc_bytes, 0, handle.value, 0), "cuMemMap")
            prot = CU_MEM_ACCESS_FLAGS_PROT_READ if read_only else CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            acc = _CUmemAccessDesc(_CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, dev_idx), prot)
            _cu_check(lib.cuMemSetAccess(dptr.value, self.alloc_bytes, ctypes.byref(acc), 1), "cuMemSetAccess")
            self.dev_ptr = int(dptr.value)
            self.vmm_handle = int(handle.value)
        elif mode == "ipc":
            assert ipc_handle_bytes is not None and len(ipc_handle_bytes) == 64
            rt = _load_libcudart()
            dptr = ctypes.c_void_p(0)
            handle_st = _CudaIpcMemHandle()
            ctypes.memmove(handle_st.reserved, ipc_handle_bytes, 64)
            _cu_check(
                rt.cudaIpcOpenMemHandle(ctypes.byref(dptr), handle_st, CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
                "cudaIpcOpenMemHandle",
            )
            self.dev_ptr = int(dptr.value)
        else:
            raise ValueError(f"Unsupported GPU slab mode: {mode!r}")

        self.tensor_u8 = _wrap_cuda_ptr_as_uint8(self.dev_ptr, self.alloc_bytes, self.device)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.tensor_u8 = None
        if self.mode == "vmm" and self.dev_ptr:
            lib = _load_libcuda()
            lib.cuMemUnmap(self.dev_ptr, self.alloc_bytes)
            lib.cuMemAddressFree(self.dev_ptr, self.alloc_bytes)
            lib.cuMemRelease(self.vmm_handle)
        elif self.mode == "ipc" and self.dev_ptr:
            rt = _load_libcudart()
            rt.cudaIpcCloseMemHandle(ctypes.c_void_p(self.dev_ptr))
        self.dev_ptr = 0


class _HostExportedSlab:
    """POSIX Shared Memory slab backed by ``os.memfd_create`` (fallback: unlinked ``/dev/shm``)."""

    def __init__(self, nbytes: int, name: str = "zipinfer_wh") -> None:
        self.nbytes = max(4096, _align_up(int(nbytes), 4096))
        self.fd = self._create_shm_fd(name)
        os.ftruncate(self.fd, self.nbytes)
        self.mm = mmap.mmap(self.fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self.tensor_u8 = torch.frombuffer(self.mm, dtype=torch.uint8)
        self._closed = False

    @staticmethod
    def _create_shm_fd(name: str) -> int:
        if hasattr(os, "memfd_create"):
            try:
                return os.memfd_create(name, 0)
            except OSError:
                pass
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        path = os.path.join(shm_dir, f"{name}_{os.getpid()}_{time.time_ns()}.shm")
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.unlink(path)
        return fd

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.tensor_u8 = None
        try:
            self.mm.close()
        except Exception:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass


class _HostImportedSlab:
    def __init__(self, fd: int, nbytes: int, *, pin_cuda: bool = True) -> None:
        self.nbytes = int(nbytes)
        self.fd = int(fd)
        self.mm = mmap.mmap(self.fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        self.tensor_u8 = torch.frombuffer(self.mm, dtype=torch.uint8)
        self._pinned = False
        self._closed = False
        if pin_cuda and torch.cuda.is_available():
            try:
                rt = _load_libcudart()
                ptr = ctypes.c_void_p(int(self.tensor_u8.data_ptr()))
                rc = rt.cudaHostRegister(ptr, self.nbytes, CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_READ_ONLY)
                self._pinned = (rc == 0)
            except Exception:
                self._pinned = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pinned and self.tensor_u8 is not None:
            try:
                rt = _load_libcudart()
                rt.cudaHostUnregister(ctypes.c_void_p(int(self.tensor_u8.data_ptr())))
            except Exception:
                pass
            self._pinned = False
        self.tensor_u8 = None
        try:
            self.mm.close()
        except Exception:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Unix Domain Socket SCM_RIGHTS Framing
# ---------------------------------------------------------------------------
def _send_manifest_with_fds(conn: socket.socket, manifest: dict[str, Any], fds: list[int]) -> None:
    payload = json.dumps(manifest).encode("utf-8")
    hdr = struct.pack("!II", len(payload), len(fds))
    if fds:
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds).tobytes())]
        conn.sendmsg([hdr], anc)
    else:
        conn.sendall(hdr)
    conn.sendall(payload)


def _recv_manifest_with_fds(conn: socket.socket) -> tuple[dict[str, Any], list[int]]:
    max_fds = 128
    cmsg_space = socket.CMSG_SPACE(max_fds * array.array("i").itemsize)
    hdr, ancdata, _flags, _addr = conn.recvmsg(8, cmsg_space)
    if len(hdr) < 8:
        raise ConnectionError("WeightHolder socket closed while reading header")
    payload_len, expected_fds = struct.unpack("!II", hdr)
    fds: list[int] = []
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            arr = array.array("i")
            arr.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % arr.itemsize)])
            fds.extend(arr)
    if len(fds) != expected_fds:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise RuntimeError(f"Expected {expected_fds} SCM_RIGHTS FDs, received {len(fds)}")

    buf = bytearray()
    while len(buf) < payload_len:
        chunk = conn.recv(payload_len - len(buf))
        if not chunk:
            raise ConnectionError("WeightHolder socket closed mid-manifest")
        buf.extend(chunk)
    return json.loads(bytes(buf).decode("utf-8")), fds


# ---------------------------------------------------------------------------
# Weight Holder Daemon (Starts Once, Zero Experimental Code)
# ---------------------------------------------------------------------------
class WeightHolderDaemon:
    """Persistent crash-proof weight server exporting VRAM VMM/IPC + POSIX SHM slabs."""

    def __init__(
        self,
        *,
        fingerprint: str,
        sock_path: str | None = None,
        dev_idx: int = 0,
        vram_mode: str = "auto",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.fingerprint = fingerprint
        self.sock_path = sock_path or default_holder_sock_path()
        self.dev_idx = int(dev_idx)
        self.vram_mode = vram_mode
        self.metadata = dict(metadata or {})

        self._gpu_slabs: list[_GpuExportedSlab] = []
        self._host_slabs: list[_HostExportedSlab] = []
        self._entries: list[dict[str, Any]] = []
        self._sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._attach_count = 0

    def pack_gpu_tensors(self, tensors: dict[str, torch.Tensor]) -> int:
        """Pack named GPU tensors into one contiguous VMM/IPC-exported VRAM slab."""
        if not tensors:
            return 0
        total = 0
        plan: list[tuple[str, torch.Tensor, int, int]] = []
        for k, t in tensors.items():
            tc = t.detach().contiguous()
            nb = int(tc.numel() * tc.element_size())
            off = _align_up(total, _GPU_ALIGN)
            plan.append((k, tc, off, nb))
            total = off + nb

        slab = _GpuExportedSlab(total, self.dev_idx, mode=self.vram_mode)
        slab_id = len(self._gpu_slabs)
        self._gpu_slabs.append(slab)

        for k, tc, off, nb in plan:
            if nb > 0:
                src = tc.to(slab.device, non_blocking=False) if tc.device != slab.device else tc
                slab.tensor_u8[off : off + nb].copy_(src.reshape(-1).view(torch.uint8))
            self._entries.append(
                {
                    "key": k,
                    "kind": "gpu",
                    "slab_id": slab_id,
                    "offset": off,
                    "nbytes": nb,
                    "dtype": _DTYPE_TO_STR[tc.dtype],
                    "shape": list(tc.shape),
                    "sha16": _tensor_sample_sha256(tc),
                }
            )
        torch.cuda.synchronize(slab.device)
        return total

    def pack_host_tensors(self, tensors: dict[str, torch.Tensor], *, slab_name: str = "zipinfer_wh_host") -> int:
        """Pack named CPU / Pinned Host tensors into one POSIX ``memfd`` shared-memory slab."""
        if not tensors:
            return 0
        total = 0
        plan: list[tuple[str, torch.Tensor, int, int]] = []
        for k, t in tensors.items():
            tc = t.detach().cpu().contiguous()
            nb = int(tc.numel() * tc.element_size())
            off = _align_up(total, _HOST_ALIGN)
            plan.append((k, tc, off, nb))
            total = off + nb

        slab_id = len(self._host_slabs)
        slab = _HostExportedSlab(total, name=f"{slab_name}_{slab_id}")
        self._host_slabs.append(slab)

        for k, tc, off, nb in plan:
            if nb > 0:
                slab.tensor_u8[off : off + nb].copy_(tc.reshape(-1).view(torch.uint8))
            self._entries.append(
                {
                    "key": k,
                    "kind": "host",
                    "slab_id": slab_id,
                    "offset": off,
                    "nbytes": nb,
                    "dtype": _DTYPE_TO_STR[tc.dtype],
                    "shape": list(tc.shape),
                    "sha16": _tensor_sample_sha256(tc),
                }
            )
        return total

    def _build_manifest_and_fds(self) -> tuple[dict[str, Any], list[int]]:
        fds: list[int] = []
        gpu_slabs_meta = []
        for i, sl in enumerate(self._gpu_slabs):
            item: dict[str, Any] = {
                "slab_id": i,
                "mode": sl.mode,
                "alloc_bytes": sl.alloc_bytes,
                "dev_idx": sl.dev_idx,
            }
            if sl.mode == "vmm":
                assert sl.export_fd is not None
                item["fd_index"] = len(fds)
                fds.append(sl.export_fd)
            else:
                assert sl.ipc_handle_bytes is not None
                item["ipc_b64"] = base64.b64encode(sl.ipc_handle_bytes).decode("ascii")
            gpu_slabs_meta.append(item)

        host_slabs_meta = []
        for i, sl in enumerate(self._host_slabs):
            host_slabs_meta.append(
                {
                    "slab_id": i,
                    "nbytes": sl.nbytes,
                    "fd_index": len(fds),
                }
            )
            fds.append(sl.fd)

        manifest = {
            "status": "OK",
            "pid": os.getpid(),
            "fingerprint": self.fingerprint,
            "metadata": self.metadata,
            "gpu_slabs": gpu_slabs_meta,
            "host_slabs": host_slabs_meta,
            "entries": self._entries,
            "attach_count": self._attach_count,
        }
        return manifest, fds

    def start(self, background: bool = False) -> str:
        sp = Path(self.sock_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        if sp.exists():
            sp.unlink()

        old_umask = os.umask(0o077)
        try:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sp))
            os.chmod(str(sp), 0o600)
            srv.listen(16)
            srv.settimeout(0.5)
        finally:
            os.umask(old_umask)

        self._sock = srv
        self._stop_event.clear()

        def _serve_loop() -> None:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    try:
                        hdr = conn.recv(4)
                        if len(hdr) < 4:
                            continue
                        (rlen,) = struct.unpack("!I", hdr)
                        req = json.loads(conn.recv(rlen).decode("utf-8"))
                        cmd = str(req.get("cmd", "attach")).lower()
                        if cmd == "stop":
                            _send_manifest_with_fds(conn, {"status": "STOPPING"}, [])
                            self._stop_event.set()
                        elif cmd == "status":
                            _send_manifest_with_fds(
                                conn,
                                {
                                    "status": "OK",
                                    "pid": os.getpid(),
                                    "fingerprint": self.fingerprint,
                                    "gpu_slabs": len(self._gpu_slabs),
                                    "gpu_modes": [s.mode for s in self._gpu_slabs],
                                    "gpu_bytes": sum(s.alloc_bytes for s in self._gpu_slabs),
                                    "host_slabs": len(self._host_slabs),
                                    "host_bytes": sum(s.nbytes for s in self._host_slabs),
                                    "num_entries": len(self._entries),
                                    "attach_count": self._attach_count,
                                },
                                [],
                            )
                        else:
                            self._attach_count += 1
                            manifest, fds = self._build_manifest_and_fds()
                            _send_manifest_with_fds(conn, manifest, fds)
                    except Exception as exc:
                        try:
                            _send_manifest_with_fds(conn, {"status": "ERR", "error": f"{type(exc).__name__}: {exc}"}, [])
                        except Exception:
                            pass

        gpu_mib = sum(s.alloc_bytes for s in self._gpu_slabs) / (2**20)
        host_mib = sum(s.nbytes for s in self._host_slabs) / (2**20)
        modes = [s.mode for s in self._gpu_slabs]
        logger.info_rank0(
            f"WeightHolderDaemon ready at {self.sock_path} (mode 0600, fp={self.fingerprint[:12]}, "
            f"GPU={gpu_mib:.1f} MiB [{modes}], Host={host_mib:.1f} MiB, tensors={len(self._entries)})"
        )
        if background:
            self._thread = threading.Thread(target=_serve_loop, name="zipinfer-weight-holder", daemon=True)
            self._thread.start()
        else:
            try:
                _serve_loop()
            except KeyboardInterrupt:
                pass
            finally:
                self.close()
        return self.sock_path

    def close(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        for sl in self._gpu_slabs:
            sl.close()
        for sl in self._host_slabs:
            sl.close()
        self._gpu_slabs.clear()
        self._host_slabs.clear()
        try:
            if os.path.exists(self.sock_path):
                os.unlink(self.sock_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Zero-Copy Weight Holder Client (Attaches in ~5-50ms with 0 Disk I/O!)
# ---------------------------------------------------------------------------
@dataclass
class WeightHolderClient:
    """Zero-copy client attaching to a persistent ``WeightHolderDaemon`` over Unix socket."""

    sock_path: str
    fingerprint: str
    metadata: dict[str, Any]
    gpu_slabs: list[_GpuImportedSlab]
    host_slabs: list[_HostImportedSlab]
    tensors: dict[str, torch.Tensor]
    entries: list[dict[str, Any]]
    attach_s: float
    holder_pid: int

    @classmethod
    def connect(
        cls,
        sock_path: str | None = None,
        *,
        expected_fingerprint: str | None = None,
        dev_idx: int = 0,
        register_host_pinned: bool = True,
        verify_digests: bool = False,
        timeout_s: float = 30.0,
    ) -> "WeightHolderClient":
        t0 = time.perf_counter()
        sp = sock_path or default_holder_sock_path()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            s.connect(sp)
            req = json.dumps({"cmd": "attach"}).encode("utf-8")
            s.sendall(struct.pack("!I", len(req)) + req)
            manifest, fds = _recv_manifest_with_fds(s)

        if manifest.get("status") != "OK":
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise RuntimeError(f"WeightHolder attach failed: {manifest}")

        fp = str(manifest["fingerprint"])
        if expected_fingerprint is not None and fp != expected_fingerprint:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise RuntimeError(
                f"Stale WeightHolder fingerprint mismatch: expected {expected_fingerprint}, got {fp}"
            )

        gpu_slabs: list[_GpuImportedSlab] = []
        host_slabs: list[_HostImportedSlab] = []
        used_fd_indices: set[int] = set()
        try:
            for gmeta in manifest["gpu_slabs"]:
                mode = gmeta["mode"]
                if mode == "vmm":
                    fidx = int(gmeta["fd_index"])
                    used_fd_indices.add(fidx)
                    gpu_slabs.append(
                        _GpuImportedSlab(
                            mode="vmm",
                            alloc_bytes=int(gmeta["alloc_bytes"]),
                            dev_idx=dev_idx,
                            import_fd=fds[fidx],
                            read_only=True,
                        )
                    )
                else:
                    gpu_slabs.append(
                        _GpuImportedSlab(
                            mode="ipc",
                            alloc_bytes=int(gmeta["alloc_bytes"]),
                            dev_idx=dev_idx,
                            ipc_handle_bytes=base64.b64decode(gmeta["ipc_b64"]),
                            read_only=True,
                        )
                    )

            for hmeta in manifest["host_slabs"]:
                fidx = int(hmeta["fd_index"])
                used_fd_indices.add(fidx)
                host_slabs.append(
                    _HostImportedSlab(
                        fd=fds[fidx],
                        nbytes=int(hmeta["nbytes"]),
                        pin_cuda=register_host_pinned,
                    )
                )
        except Exception:
            for i, fd in enumerate(fds):
                if i not in used_fd_indices:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            for gs in gpu_slabs:
                gs.close()
            for hs in host_slabs:
                hs.close()
            raise

        tensors: dict[str, torch.Tensor] = {}
        for ent in manifest["entries"]:
            dt = _STR_TO_DTYPE[ent["dtype"]]
            shp = tuple(int(x) for x in ent["shape"])
            off = int(ent["offset"])
            nb = int(ent["nbytes"])
            sid = int(ent["slab_id"])
            slab_u8 = gpu_slabs[sid].tensor_u8 if ent["kind"] == "gpu" else host_slabs[sid].tensor_u8
            tv = _slice_tensor_view(slab_u8, off, nb, dt, shp)
            if verify_digests:
                got_sha = _tensor_sample_sha256(tv)
                if got_sha != ent["sha16"]:
                    raise RuntimeError(
                        f"WeightHolder digest mismatch for {ent['key']}: {got_sha} != {ent['sha16']}"
                    )
            tensors[str(ent["key"])] = tv

        return cls(
            sock_path=sp,
            fingerprint=fp,
            metadata=dict(manifest.get("metadata") or {}),
            gpu_slabs=gpu_slabs,
            host_slabs=host_slabs,
            tensors=tensors,
            entries=list(manifest["entries"]),
            attach_s=time.perf_counter() - t0,
            holder_pid=int(manifest.get("pid", 0)),
        )

    def reconstruct_zf_tuple(self, prefix: str) -> list[torch.Tensor]:
        """Reconstruct a 5-tensor OS-ZipFloat tuple ``[p8, ec, lut, eo, esc]`` zero-copy."""
        return [self.tensors[f"{prefix}.zf{i}"] for i in range(5)]

    def close(self) -> None:
        self.tensors.clear()
        for gs in self.gpu_slabs:
            gs.close()
        for hs in self.host_slabs:
            hs.close()
        self.gpu_slabs.clear()
        self.host_slabs.clear()


def stop_weight_holder(sock_path: str | None = None) -> dict[str, Any]:
    sp = sock_path or default_holder_sock_path()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(10.0)
        s.connect(sp)
        req = json.dumps({"cmd": "stop"}).encode("utf-8")
        s.sendall(struct.pack("!I", len(req)) + req)
        manifest, _ = _recv_manifest_with_fds(s)
        return manifest


def query_weight_holder_status(sock_path: str | None = None) -> dict[str, Any]:
    sp = sock_path or default_holder_sock_path()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(10.0)
        s.connect(sp)
        req = json.dumps({"cmd": "status"}).encode("utf-8")
        s.sendall(struct.pack("!I", len(req)) + req)
        manifest, _ = _recv_manifest_with_fds(s)
        return manifest


# ---------------------------------------------------------------------------
# ZipInfer Checkpoint -> WeightHolder Loader (OS-ZipFloat + CertLOD P0 + Host Blobs)
# ---------------------------------------------------------------------------
def build_holder_from_zipinfer_lmhead_and_layer(
    model_path: str | Path,
    *,
    sock_path: str | None = None,
    dev_idx: int = 0,
    vram_mode: str = "auto",
    max_lm_rows: int = 248320,
    include_host_moe_layers: int = 2,
) -> tuple[WeightHolderDaemon, dict[str, Any]]:
    """Load & losslessly encode real ZipInfer checkpoint weights ONCE into VMM/IPC + memfd slabs.

    Packs:
      - VRAM slab: OS-ZipFloat ``lm_head`` (5 tensors) + CertLOD P0 index (``W_p0``, ``S``, ``R_p0``)
        + Layer-0 resident linear OS-ZipFloat tensors.
      - Host POSIX SHM slab: Encoded 2-Blob MoE expert banks (or DenseLayerSwapper layer blob).
    """
    import safetensors
    from freetoken.kernel.certlod import CertLODZipFloatLMHead
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    t0 = time.perf_counter()
    mpath = Path(model_path).resolve()
    dev = torch.device(f"cuda:{dev_idx}")
    zf_ext = load_zip_mega_ext()

    idx_p = mpath / "model.safetensors.index.json"
    wmap: dict[str, str] = {}
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    else:
        for sf in sorted(mpath.glob("*.safetensors")):
            with safetensors.safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = sf.name

    def _get_tensor(pat_list: list[str], row_cap: int = 0) -> tuple[torch.Tensor | None, str]:
        for pat in pat_list:
            for k, shard in wmap.items():
                if k == pat or k.endswith(pat):
                    with safetensors.safe_open(str(mpath / shard), framework="pt", device="cpu") as f:
                        if row_cap > 0:
                            sl = f.get_slice(k)
                            r = min(row_cap, int(sl.get_shape()[0]))
                            return sl[:r, :].to(torch.bfloat16).contiguous(), k
                        return f.get_tensor(k).to(torch.bfloat16).contiguous(), k
        return None, ""

    gpu_tensors: dict[str, torch.Tensor] = {}
    host_tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {"model_name": mpath.name}

    # 1. Encode real LM-Head -> OS-ZipFloat + CertLOD P0 on GPU
    w_lm_cpu, lm_key = _get_tensor(["lm_head.weight", "model.language_model.embed_tokens.weight"], row_cap=max_lm_rows)
    if w_lm_cpu is not None:
        V, K = int(w_lm_cpu.shape[0]), int(w_lm_cpu.shape[1])
        blk = next((b for b in (2560, 2048, 1024, 512, 256) if K % b == 0), 256)
        w_lm_gpu = w_lm_cpu.to(dev, non_blocking=False)
        zf_lm = zf_ext.zf_encode(w_lm_gpu, blk)
        cert = CertLODZipFloatLMHead(w_lm_gpu, zf_lm, blk)
        del w_lm_gpu, w_lm_cpu
        for i, t in enumerate(zf_lm):
            gpu_tensors[f"lm_head.zf{i}"] = t
        gpu_tensors["lm_head.certlod.W_p0"] = cert.W_p0
        gpu_tensors["lm_head.certlod.S"] = cert.S
        gpu_tensors["lm_head.certlod.R_p0"] = cert.R_p0
        meta.update(lm_key=lm_key, lm_V=V, lm_K=K, lm_blk=blk)

    # 2. Encode Layer-0 dense linear projection -> OS-ZipFloat on GPU
    w_l0_cpu, l0_key = _get_tensor(
        [
            "layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.linear_attn.out_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.self_attn.o_proj.weight",
        ]
    )
    if w_l0_cpu is not None and w_l0_cpu.ndim == 2 and (w_l0_cpu.shape[1] % 256 == 0):
        N0, K0 = int(w_l0_cpu.shape[0]), int(w_l0_cpu.shape[1])
        blk0 = next((b for b in (2560, 2048, 640, 512, 256) if K0 % b == 0), 256)
        zf_l0 = zf_ext.zf_encode(w_l0_cpu.to(dev), blk0)
        del w_l0_cpu
        for i, t in enumerate(zf_l0):
            gpu_tensors[f"layer0.dense.zf{i}"] = t
        meta.update(l0_key=l0_key, l0_N=N0, l0_K=K0, l0_blk=blk0)

    # 3. Pack Host POSIX SHM slab (MoE 2-Blob experts or dense swap layers)
    for lid in range(max(0, int(include_host_moe_layers))):
        k_gu = f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj"
        if k_gu in wmap:
            with safetensors.safe_open(str(mpath / wmap[k_gu]), framework="pt", device="cpu") as f:
                # Pack first 32 real experts as compressed ZipFloat CPU blobs into POSIX memfd
                sl = f.get_slice(k_gu)
                shp = sl.get_shape()
                ne = min(32, int(shp[0]))
                raw_e = sl[:ne].to(torch.bfloat16).contiguous()
                H_e = int(shp[2])
                blk_e = next((b for b in (2560, 2048, 640, 512, 256) if H_e % b == 0), 256)
                packed_list = []
                for ei in range(ne):
                    zf_e = zf_ext.zf_encode(raw_e[ei].to(dev).contiguous(), blk_e)
                    packed_list.append(torch.cat([t.cpu().reshape(-1).view(torch.uint8) for t in zf_e]))
                host_tensors[f"moe.layer{lid}.gate_up_zf_stream"] = torch.cat(packed_list)
                del raw_e
        else:
            # Dense swap fallback: pack layer `lid` MLP down_proj compressed on host
            k_dn = f"model.language_model.layers.{lid}.mlp.down_proj.weight"
            if k_dn in wmap:
                with safetensors.safe_open(str(mpath / wmap[k_dn]), framework="pt", device="cpu") as f:
                    raw_d = f.get_tensor(k_dn).to(torch.bfloat16).contiguous()
                Kd = int(raw_d.shape[1])
                blkd = next((b for b in (2560, 2048, 640, 512, 256) if Kd % b == 0), 256)
                zf_d = zf_ext.zf_encode(raw_d.to(dev), blkd)
                for j, t in enumerate(zf_d):
                    host_tensors[f"dense_swap.layer{lid}.down_proj.zf{j}"] = t.cpu().contiguous()
                del raw_d

    fp = compute_checkpoint_fingerprint(mpath)
    daemon = WeightHolderDaemon(
        fingerprint=fp,
        sock_path=sock_path,
        dev_idx=dev_idx,
        vram_mode=vram_mode,
        metadata=meta,
    )
    gpu_bytes = daemon.pack_gpu_tensors(gpu_tensors)
    host_bytes = daemon.pack_host_tensors(host_tensors)
    del gpu_tensors, host_tensors
    torch.cuda.empty_cache()

    stats = {
        "load_and_encode_s": round(time.perf_counter() - t0, 3),
        "fingerprint": fp,
        "gpu_mib": round(gpu_bytes / (2**20), 2),
        "host_mib": round(host_bytes / (2**20), 2),
        "gpu_slab_modes": [s.mode for s in daemon._gpu_slabs],
        "num_tensors": len(daemon._entries),
    }
    return daemon, stats


__all__ = [
    "WeightHolderClient",
    "WeightHolderDaemon",
    "build_holder_from_zipinfer_lmhead_and_layer",
    "compute_checkpoint_fingerprint",
    "default_holder_sock_path",
    "query_weight_holder_status",
    "stop_weight_holder",
]
