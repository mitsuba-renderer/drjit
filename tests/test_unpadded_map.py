"""Kernels must not read past the end of zero-copy mapped NumPy arrays.

The LLVM backend loads kernel inputs in packets of ``jit_llvm_vector_width``
elements. Memory allocated by Dr.Jit is padded to a multiple of the packet
size, but NumPy buffers mapped via ``jit_var_mem_map`` are not. These tests
place each mapped buffer so that it ends exactly at a ``PROT_NONE`` guard page:
any out-of-bounds packet load faults.
"""

import ctypes
import ctypes.util
import mmap
import sys

import drjit as dr
import numpy as np
import pytest

_PROT_NONE = 0  # Not exported by every Python version's mmap module.

_SIZES = list(range(1, 18)) + [31, 33, 61, 1001, 4099, 100003]

_TYPES = [
    ('Bool', np.bool_),
    ('UInt8', np.uint8),
    ('Float16', np.float16),
    ('Float', np.float32),
    ('UInt', np.uint32),
    ('Int64', np.int64),
    ('Float64', np.float64),
]

# Mappings stay alive until interpreter exit: NumPy views hold buffer exports
# that prevent closing them, and Dr.Jit may still reference the memory.
_mappings = []


def _guarded_array(values):
    """Copies `values` into a buffer that ends at an inaccessible page."""
    page = mmap.PAGESIZE
    nbytes = values.nbytes
    npages = (nbytes + page - 1) // page
    mm = mmap.mmap(-1, (npages + 1) * page)
    _mappings.append(mm)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    if libc.mprotect(base + npages * page, page, _PROT_NONE) != 0:
        raise OSError(ctypes.get_errno(), 'mprotect failed')
    result = np.frombuffer(mm, dtype=values.dtype, count=values.size,
                           offset=npages * page - nbytes)
    result.flags.writeable = True
    result[:] = values
    return result


def _llvm_type(name):
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip('LLVM backend unavailable')
    t = getattr(dr.llvm, name, None)
    if t is None:
        pytest.skip(f'drjit.llvm.{name} is unavailable')
    return t


@pytest.mark.skipif(sys.platform != 'linux', reason='uses mmap/mprotect')
@pytest.mark.parametrize('n', _SIZES)
@pytest.mark.parametrize('name,dtype', _TYPES, ids=[t[0] for t in _TYPES])
def test01_kernel_input_at_guard_page(name, dtype, n):
    t = _llvm_type(name)
    ref = (np.arange(n) % 7).astype(dtype)
    x = t(_guarded_array(ref))
    if dtype == np.bool_:
        y = ~x
        expected = ~ref
    else:
        y = x * 2 + 1
        expected = (ref * 2 + 1).astype(dtype)
    dr.eval(y)
    np.testing.assert_array_equal(y.numpy(), expected)


@pytest.mark.skipif(sys.platform != 'linux', reason='uses mmap/mprotect')
@pytest.mark.parametrize('n', [5, 13, 100003])
def test02_mixed_inputs_at_guard_page(n):
    t = _llvm_type('Float')
    ref_a = np.arange(n, dtype=np.float32)
    ref_b = np.full(n, 3, dtype=np.float32)
    a = t(_guarded_array(ref_a))
    b = t(_guarded_array(ref_b))
    c = t(ref_a)  # Mapped, but not adjacent to a guard page.
    m = dr.llvm.Bool(_guarded_array(ref_a % 2 == 0))
    y = dr.select(m, a * b + c, a - b)
    dr.eval(y)
    expected = np.where(ref_a % 2 == 0, ref_a * ref_b + ref_a, ref_a - ref_b)
    np.testing.assert_array_equal(y.numpy(), expected)


@pytest.mark.skipif(sys.platform != 'linux', reason='uses mmap/mprotect')
@pytest.mark.parametrize('n', [5, 13, 100003])
@pytest.mark.parametrize('mode', ['symbolic', 'evaluated'])
def test03_input_read_in_loop_and_branch(n, mode):
    # Unpadded inputs are loaded at the top of the kernel body. Check that
    # this is also correct when they are only used in loops and branches.
    t = _llvm_type('Float')
    ref = np.arange(n, dtype=np.float32) % 5
    x = t(_guarded_array(ref))
    i = dr.zeros(dr.llvm.UInt, n)
    acc = dr.zeros(t, n)
    i, acc = dr.while_loop(
        state=(i, acc),
        cond=lambda i, acc: i < 3,
        body=lambda i, acc: (i + 1, acc + x),
        mode=mode,
    )
    y = dr.select(acc > 6, acc, -x)
    dr.eval(y)
    expected = np.where(3 * ref > 6, 3 * ref, -ref)
    np.testing.assert_array_equal(y.numpy(), expected)
