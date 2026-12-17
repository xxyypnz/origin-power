# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 MegaMoE EP16 across two eight-GPU NVLink domains over NCCL GIN GDAKI.

Supports both eager execution and CUDA Graph capture/replay via Green Context
stream fork/join. Set ``VLLM_MEGAMOE_EP_VALIDATE=1`` to enable per-layer
synchronization and all-rank protocol fault checks (eager debug only).
"""

import ctypes as ct
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
    )

logger = init_logger(__name__)
_DEFAULT_ROOT = Path("/opt/origin/sm90-megamoe-ep16")
_EP_SIZE = 16
_BLOCK_M = 64
_H, _I, _TOTAL_E, _K = 5120, 2304, 384, 6
_PTR = ct.c_void_p


def _artifact_root() -> Path:
    return Path(os.environ.get("VLLM_SM90_MEGAMOE_EP_DIR", str(_DEFAULT_ROOT)))


def _checked(error: bytes | None) -> None:
    if error is not None:
        raise RuntimeError(f"SM90 EP16: {error.decode(errors='replace')}")


def _resolve_artifacts(num_experts: int = _TOTAL_E) -> tuple[Path, Path]:
    root = _artifact_root()
    suffix = "" if num_experts == _TOTAL_E else f"_e{num_experts}"
    so_path = root / f"libsm90_megamoe_ep16{suffix}.so"
    cubin_path = root / f"stage2_ep16{suffix}.cubin"
    if num_experts == _TOTAL_E and not cubin_path.exists():
        cubin_path = root / "stage2.cubin"
    return so_path, cubin_path


def _load_runtime(so_path: Path) -> tuple[ct.CDLL, bool]:
    lib = ct.CDLL(str(so_path))
    has_general_api = hasattr(lib, "ep_forward")
    if has_general_api:
        lib.ep_num_ranks.argtypes = []
        lib.ep_num_ranks.restype = ct.c_uint32
        if hasattr(lib, "ep_num_experts"):
            lib.ep_num_experts.argtypes = []
            lib.ep_num_experts.restype = ct.c_uint32
        lib.ep_max_tokens.argtypes = []
        lib.ep_max_tokens.restype = ct.c_uint32
        lib.ep_id_size.argtypes = []
        lib.ep_id_size.restype = ct.c_size_t
        lib.ep_get_id.argtypes = [_PTR]
        lib.ep_get_id.restype = ct.c_char_p
        lib.ep_create.argtypes = [ct.POINTER(_PTR), ct.c_int, _PTR, ct.c_char_p]
        lib.ep_create.restype = ct.c_char_p
        lib.ep_forward.argtypes = [_PTR, _PTR, ct.c_uint32, ct.POINTER(_PTR), ct.c_int]
        lib.ep_forward.restype = ct.c_char_p
        if hasattr(lib, "ep_get_input_ptrs"):
            lib.ep_get_input_ptrs.argtypes = [_PTR, ct.POINTER(ct.c_uint64)]
            lib.ep_get_input_ptrs.restype = None
        if hasattr(lib, "ep_poll_fault"):
            lib.ep_poll_fault.argtypes = [
                _PTR,
                ct.POINTER(ct.c_uint32),
                ct.POINTER(ct.c_uint32),
                ct.POINTER(ct.c_uint32),
                ct.POINTER(ct.c_uint64),
            ]
            lib.ep_poll_fault.restype = ct.c_uint32
        lib.ep_destroy.argtypes = [_PTR]
        lib.ep_destroy.restype = None
    else:
        lib.ep16_id_size.argtypes = []
        lib.ep16_id_size.restype = ct.c_size_t
        lib.ep16_get_id.argtypes = [_PTR]
        lib.ep16_get_id.restype = ct.c_char_p
        lib.ep16_create.argtypes = [ct.POINTER(_PTR), ct.c_int, _PTR, ct.c_char_p]
        lib.ep16_create.restype = ct.c_char_p
        lib.ep16_forward.argtypes = [_PTR, _PTR, ct.c_uint32, ct.POINTER(_PTR)]
        lib.ep16_forward.restype = ct.c_char_p
        lib.ep16_destroy.argtypes = [_PTR]
        lib.ep16_destroy.restype = None
    return lib, has_general_api


def _check_weight(pair, shape, dtype, device):
    w, sf = pair
    *outer, n, k = shape
    packed_k = k // 2 if dtype == torch.int8 else k
    if not (
        w.dtype == dtype
        and w.shape == (*outer, n, packed_k)
        and w.is_contiguous()
        and sf.dtype == torch.int32
        and sf.shape == (*outer, n, k // 128)
        and sf.transpose(-1, -2).is_contiguous()
        and w.device == sf.device == device
        and w.data_ptr() % 16 == sf.data_ptr() % 16 == 0
    ):
        raise ValueError(
            f"SM90 MegaMoE EP expected packed {dtype} {shape} with K32 scales"
        )
    return w.data_ptr(), sf.data_ptr()


class _CudaArrayView:
    """Zero-copy __cuda_array_interface__ wrapper over symmetric NCCL LSA device memory."""

    def __init__(
        self,
        ptr: int,
        shape: tuple[int, ...],
        typestr: str,
        strides: tuple[int, ...] | None = None,
    ):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
            **({"strides": strides} if strides is not None else {}),
        }


def _tensor_from_cuda_ptr(
    ptr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    strides_elems: tuple[int, ...] | None = None,
) -> torch.Tensor:
    typemap = {
        torch.uint8: ("|u1", 1),
        torch.float8_e4m3fn: ("|u1", 1),
        torch.float32: ("<f4", 4),
        torch.int64: ("<i8", 8),
    }
    typestr, elem_bytes = typemap[dtype]
    byte_strides = (
        tuple(s * elem_bytes for s in strides_elems)
        if strides_elems is not None
        else None
    )
    tensor = torch.as_tensor(
        _CudaArrayView(ptr, shape, typestr, byte_strides), device=device
    )
    if dtype == torch.float8_e4m3fn:
        tensor = tensor.view(torch.float8_e4m3fn)
    return tensor


class EP16Buffer:
    """One ordered communicator and staging area per EP16 group."""

    @classmethod
    def for_group(
        cls, group: "GroupCoordinator", num_experts: int = _TOTAL_E
    ) -> "EP16Buffer":
        buf = group._sm90_megamoe_ep16
        if buf is None:
            buf = cls(group, num_experts=num_experts)
            group._sm90_megamoe_ep16 = buf
        elif buf.num_experts != num_experts:
            raise RuntimeError(
                f"SM90 EP16 buffer already initialized for "
                f"num_experts={buf.num_experts}, got {num_experts}"
            )
        return buf

    def __init__(self, group: "GroupCoordinator", num_experts: int = _TOTAL_E):
        from vllm.utils.deep_gemm import _import_deep_gemm

        self.device = torch.device("cuda", torch.accelerator.current_device_index())
        self.ep_size = group.world_size
        self.num_experts = int(num_experts)
        if self.ep_size != _EP_SIZE:
            raise RuntimeError(
                f"SM90 EP16 requires a {_EP_SIZE}-rank group, got {self.ep_size}"
            )
        if self.num_experts < _TOTAL_E or self.num_experts % _EP_SIZE != 0:
            raise RuntimeError(
                f"SM90 EP16 requires num_experts >= {_TOTAL_E} "
                f"and divisible by {_EP_SIZE}, got {self.num_experts}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SM90 EP16 buffer must initialize outside capture")
        if not getattr(
            _import_deep_gemm(), "SM90_MEGA_MOE_NATIVE_SHARED_FP8_SCALES", False
        ):
            raise RuntimeError(
                "SM90 EP16 requires DeepGEMM with native K32 shared scales"
            )
        so_path, cubin = _resolve_artifacts(self.num_experts)
        self.lib, self.has_general_api = _load_runtime(so_path)
        if self.has_general_api:
            built_ranks = int(self.lib.ep_num_ranks())
            if built_ranks != _EP_SIZE:
                raise RuntimeError(
                    f"SM90 EP16 library built for EP{built_ranks}, expected EP16"
                )
            built_experts = (
                int(self.lib.ep_num_experts())
                if hasattr(self.lib, "ep_num_experts")
                else _TOTAL_E
            )
            if built_experts != self.num_experts:
                raise RuntimeError(
                    f"SM90 EP16 library built for E={built_experts}, "
                    f"got E={self.num_experts}"
                )
            max_rows = int(self.lib.ep_max_tokens())
            id_size = self.lib.ep_id_size()
        else:
            if self.num_experts != _TOTAL_E:
                raise RuntimeError(
                    "Legacy libsm90_megamoe_ep16.so only supports EP16 with 384 experts"
                )
            max_rows = 1024
            id_size = self.lib.ep16_id_size()

        self.handle = _PTR()
        self.num_max_tokens_per_rank = max_rows
        self.num_local_experts = self.num_experts // self.ep_size
        self.validate = os.environ.get("VLLM_MEGAMOE_EP_VALIDATE", "0") == "1"
        self.first = True
        self.rank = group.rank_in_group
        self.cpu_group = group.cpu_group

        digest = hashlib.sha256(cubin.read_bytes())
        digest.update(so_path.read_bytes())
        hashes = [None] * self.ep_size
        dist.all_gather_object(hashes, digest.hexdigest(), group=self.cpu_group)
        if len(set(hashes)) != 1:
            raise RuntimeError("SM90 MegaMoE EP library/cubin differ across ranks")

        uid = torch.empty(id_size, dtype=torch.uint8, device="cpu")
        if self.rank == 0:
            if self.has_general_api:
                _checked(self.lib.ep_get_id(uid.data_ptr()))
            else:
                _checked(self.lib.ep16_get_id(uid.data_ptr()))
        dist.broadcast(uid, src=group.ranks[0], group=self.cpu_group)

        if self.has_general_api:
            _checked(
                self.lib.ep_create(
                    ct.byref(self.handle), self.rank, uid.data_ptr(), bytes(cubin)
                )
            )
        else:
            _checked(
                self.lib.ep16_create(
                    ct.byref(self.handle), self.rank, uid.data_ptr(), bytes(cubin)
                )
            )
        self.zero_copy = False
        if self.has_general_api and hasattr(self.lib, "ep_get_input_ptrs"):
            ptrs6 = (ct.c_uint64 * 6)()
            self.lib.ep_get_input_ptrs(self.handle, ptrs6)
            ss = int(ptrs6[5])
            self.x = _tensor_from_cuda_ptr(
                int(ptrs6[0]), (max_rows, _H), torch.float8_e4m3fn, self.device
            )
            self.x_sf = _tensor_from_cuda_ptr(
                int(ptrs6[1]), (max_rows, _H // 128), torch.float32, self.device
            )
            self.topk_idx = _tensor_from_cuda_ptr(
                int(ptrs6[2]), (max_rows, _K), torch.int64, self.device
            )
            self.topk_weights = _tensor_from_cuda_ptr(
                int(ptrs6[3]), (max_rows, _K), torch.float32, self.device
            )
            self.shared_l1_acts_sf = _tensor_from_cuda_ptr(
                int(ptrs6[4]),
                (ss, _H // 128),
                torch.float32,
                self.device,
                strides_elems=(1, ss),
            )
            self.zero_copy = True
        else:
            self.x = torch.empty(
                (max_rows, _H), dtype=torch.float8_e4m3fn, device=self.device
            )
            self.x_sf = torch.empty(
                (max_rows, _H // 128), dtype=torch.float32, device=self.device
            )
            self.topk_idx = torch.empty(
                (max_rows, _K), dtype=torch.int64, device=self.device
            )
            self.topk_weights = torch.empty(
                (max_rows, _K), dtype=torch.float32, device=self.device
            )
            self.shared_l1_acts_sf = torch.empty(
                (_H // 128, max_rows // _BLOCK_M * 128),
                dtype=torch.float32,
                device=self.device,
            ).T
        logger.info(
            "SM90_EP16_READY rank=%d EP=16 E=%d P=%d LSA=2 MAX_ROWS=%d GIN=GDAKI "
            "SM=120+12 zero_copy=%s validate=%s sha256=%s",
            self.rank,
            self.num_experts,
            self.num_local_experts,
            max_rows,
            self.zero_copy,
            self.validate,
            digest.hexdigest(),
        )

    def close(self) -> None:
        if self.handle:
            if self.has_general_api:
                self.lib.ep_destroy(self.handle)
            else:
                self.lib.ep16_destroy(self.handle)
            self.handle = _PTR()

    def run(self, layer: "DeepGemmMegaMoEExperts", y: torch.Tensor) -> None:
        capturing = torch.cuda.is_current_stream_capturing()
        if not self.handle:
            raise RuntimeError("SM90 MegaMoE EP runtime unavailable")
        if capturing and not self.has_general_api:
            raise RuntimeError("Legacy EP16 runtime does not support CUDA Graph")
        n = y.shape[0]
        if (
            y.shape != (n, _H)
            or y.device != self.device
            or y.dtype != torch.bfloat16
            or not y.is_contiguous()
        ):
            raise ValueError(
                "SM90 MegaMoE EP output requires contiguous BF16 [tokens, 5120]"
            )
        if n == 0:
            self.topk_idx[0].fill_(-1)
            self.topk_weights[0].zero_()
            self.x[0].zero_()
            self.x_sf[0].fill_(1)
            self.shared_l1_acts_sf[0].fill_(1)
            y = y.new_empty((1, _H))
        n = max(n, 1)
        data = (
            y,
            self.x,
            self.x_sf,
            self.topk_idx,
            self.topk_weights,
            self.shared_l1_acts_sf,
        )
        e_local = self.num_local_experts
        params = (ct.c_void_p * 14)(
            *(x.data_ptr() for x in data),
            *_check_weight(
                layer.l1_weights, (e_local, 2 * _I, _H), torch.int8, self.device
            ),
            *_check_weight(
                layer.l2_weights, (e_local, _H, _I), torch.int8, self.device
            ),
            *_check_weight(
                layer._kernel_weights("shared_l1"),
                (2 * _I, _H),
                torch.float8_e4m3fn,
                self.device,
            ),
            *_check_weight(
                layer._kernel_weights("shared_l2"),
                (_H, _I),
                torch.float8_e4m3fn,
                self.device,
            ),
        )
        stream = torch.cuda.current_stream().cuda_stream
        if self.has_general_api:
            if not capturing and hasattr(self.lib, "ep_poll_fault"):
                f_rank, f_phase, f_sig = ct.c_uint32(), ct.c_uint32(), ct.c_uint32()
                f_epoch = ct.c_uint64()
                code = int(
                    self.lib.ep_poll_fault(
                        self.handle,
                        ct.byref(f_rank),
                        ct.byref(f_phase),
                        ct.byref(f_sig),
                        ct.byref(f_epoch),
                    )
                )
                if code:
                    raise RuntimeError(
                        f"SM90 MegaMoE EP{self.ep_size} arena fault latched "
                        f"(code={code} rank={f_rank.value} phase={f_phase.value} "
                        f"sig={f_sig.value} epoch={f_epoch.value})"
                    )
            if capturing:
                do_validate = 0
            elif self.validate:
                do_validate = 1
            else:
                do_validate = 2  # zero-sync async mirror of arena->diag to host-pinned memory
            _checked(self.lib.ep_forward(self.handle, stream, n, params, do_validate))
        else:
            _checked(self.lib.ep16_forward(self.handle, stream, n, params))
        if self.first:
            logger.info(
                "SM90_EP16_FORWARD_OK rank=%d EP=16 layer=%s T=%d capturing=%s M=64",
                self.rank,
                layer.prefix,
                n,
                capturing,
            )
            self.first = False


SM90MegaMoEEPBuffer = EP16Buffer
