import ctypes
import mmap
import drjit as dr
import pytest
import sys

def test01_all_any_scalar():
    from drjit.scalar import Array2b, ArrayXb

    assert dr.all(True) == True
    assert dr.all(False) == False
    assert dr.any(True) == True
    assert dr.any(False) == False
    assert dr.any(()) == False
    assert dr.all(()) == True
    assert dr.all((True,)) == True
    assert dr.all((False,)) == False
    assert dr.any((True,)) == True
    assert dr.any((False,)) == False
    assert dr.all([True, True]) == True
    assert dr.all([True, False]) == False
    assert dr.all([False, False]) == False
    assert dr.any([True, True]) == True
    assert dr.any([True, False]) == True
    assert dr.any([False, False]) == False
    assert dr.none([True, True]) == False
    assert dr.none([True, False]) == False
    assert dr.none([False, False]) == True
    assert type(dr.all(Array2b(True, True))) is bool
    assert dr.all(Array2b(True, True)) == True
    assert dr.all(Array2b(True, True)) == True
    assert dr.all(Array2b(True, False)) == False
    assert dr.all(Array2b(False, False)) == False
    assert dr.any(Array2b(True, True)) == True
    assert dr.any(Array2b(True, False)) == True
    assert dr.any(Array2b(False, False)) == False
    assert dr.none(Array2b(True, True)) == False
    assert dr.none(Array2b(True, False)) == False
    assert dr.none(Array2b(False, False)) == True
    assert type(dr.all(ArrayXb(True, True))) is bool
    assert dr.all(ArrayXb(True, True)) == True
    assert dr.all(ArrayXb(True, False)) == False
    assert dr.all(ArrayXb(False, False)) == False
    assert dr.any(ArrayXb(True, True)) == True
    assert dr.any(ArrayXb(True, False)) == True
    assert dr.any(ArrayXb(False, False)) == False
    assert dr.none(ArrayXb(True, True)) == False
    assert dr.none(ArrayXb(True, False)) == False
    assert dr.none(ArrayXb(False, False)) == True


# Tests dr.{any/all}[_nested] and implicit conversion to 'bool'
@pytest.test_arrays('shape=(1, *), bool')
def test02_any_all_nested(t):
    t0 = dr.value_t(t)
    v0 = t0([True, False, False])

    v = t(v0)
    assert len(v) == 1 and len(v0) == 3

    v0_all = dr.all(v0)
    v0_any = dr.any(v0)
    v0_none = dr.none(v0)
    assert type(v0_all) is t0 and len(v0_all) == 1 and \
           type(v0_any) is t0 and len(v0_any) == 1 and \
           type(v0_none) is t0 and len(v0_none) == 1

    assert bool(v0_all) == False
    assert bool(v0_any) == True
    assert bool(v0_none) == False

    va = dr.all(v)
    assert type(va) is t0 and len(va) == 3

    van = dr.all(v, axis=None)
    assert type(van) is t0 and len(van) == 1

    with pytest.raises(RuntimeError) as ei:
        dr.all((True, "hello"))

    assert "unsupported operand type(s)" in str(ei.value.__cause__)


@pytest.test_arrays('shape=(1, *)')
def test03_implicit_bool_conversion_failures(t):
    if not dr.is_mask_v(t):
        with pytest.raises(TypeError, match=r'implicit conversion to \'bool\' is only supported for scalar mask arrays.'):
            bool(t()[0])
    else:
        with pytest.raises(RuntimeError, match=r'implicit conversion to \'bool\' requires an array with at most 1 dimension \(this one has 2 dimensions\).'):
            bool(t())
        with pytest.raises(RuntimeError, match=r'implicit conversion to \'bool\' requires an array with at most 1 element \(this one has 2 elements\).'):
            bool(dr.value_t(t)(True, False))


@pytest.test_arrays('shape=(*), float32, jit')
def test04_sum(t):
    m = sys.modules[t.__module__]
    assert dr.allclose(dr.sum(6.0), 6)

    a = dr.sum(m.Float([1, 2, 3]), mode='evaluated')
    assert dr.allclose(a, 6)
    assert type(a) is m.Float

    a = dr.sum(m.Float([1, 2, 3]), mode='symbolic')
    assert dr.allclose(a, 6)
    assert type(a) is m.Float

    a = dr.sum([1.0, 2.0, 3.0])
    assert dr.allclose(a, 6)
    assert type(a) is float

    a = dr.sum(m.Array3f(1, 2, 3))
    assert dr.allclose(a, 6)
    assert type(a) is m.Float

    a = dr.sum(m.Array3i(1, 2, 3))
    assert dr.allclose(a, 6)
    assert type(a) is m.Int

    a = dr.sum(m.ArrayXf([1, 2, 3], [2, 3, 4], [3, 4, 5]))
    assert dr.allclose(a, [6, 9, 12])
    assert type(a) is m.Float

    a = dr.sum(m.ArrayXf([1, 2, 3], [2, 3, 4], [3, 4, 5]), axis=-1)
    assert dr.allclose(a, [[6], [9], [12]])
    assert type(a) is m.ArrayXf

    a = dr.sum(m.Array3f([1, 2, 3], [2, 3, 4], [3, 4, 5]), axis=1)
    assert dr.allclose(a, [[6], [9], [12]])
    assert type(a) is m.Array3f

    a = dr.sum(dr.scalar.Matrix2f([1, 2], [3, 4]), axis=0)
    assert dr.allclose(a, [4, 6])
    assert type(a) is dr.scalar.Array2f

    a = dr.sum(dr.scalar.Matrix2f([1, 2], [3, 4]), axis=1)
    assert dr.allclose(a, [3, 7])
    assert type(a) is dr.scalar.Array2f

    a = dr.sum(dr.scalar.Array2f([3, 7]), axis=0)
    assert dr.allclose(a, 10)
    assert type(a) is float

    with pytest.raises(RuntimeError, match="out-of-bounds axis"):
        a = dr.sum(dr.scalar.Matrix2f([1, 2], [3, 4]), axis=3)

    with pytest.raises(RuntimeError, match="out-of-bounds axis"):
        a = dr.sum(dr.scalar.Matrix2f([1, 2], [3, 4]), axis=-3)

    # 'keepdims' is allowed when the type system already produces a size-1
    # output (1D dynamic array, or a trailing dynamic axis).
    a = dr.sum(m.Float([1, 2, 3]), keepdims=True)
    assert dr.allclose(a, 6) and type(a) is m.Float
    a = dr.sum(m.Array3f([1, 2, 3], [2, 3, 4], [3, 4, 5]), axis=1, keepdims=True)
    assert dr.allclose(a, [[6], [9], [12]]) and type(a) is m.Array3f

    # Reducing a fixed axis on a Dr.Jit array would change the type, so
    # 'keepdims=True' is rejected with a hint to convert to a tensor.
    with pytest.raises(RuntimeError, match="keepdims=True"):
        dr.sum(m.Array3f([1, 2, 3], [2, 3, 4], [3, 4, 5]), axis=0, keepdims=True)
    with pytest.raises(RuntimeError, match="keepdims=True"):
        dr.sum([1.0, 2.0, 3.0], keepdims=True)


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test05_prod(t):
    m = sys.modules[t.__module__]
    assert dr.allclose(dr.prod(6.0), 6.0)

    a = dr.prod(m.Float([1, 2, 3]))
    assert dr.allclose(a, 6)
    assert type(a) is m.Float

    a = dr.prod([1.0, 2.0, 3.0])
    assert dr.allclose(a, 6)
    assert type(a) is float

    a = dr.prod(m.Array3f(1, 2, 3))
    assert dr.allclose(a, 6)
    assert type(a) is m.Float

    a = dr.prod(m.Array3i(1, 2, 3))
    assert dr.allclose(a, 6)
    assert type(a) is m.Int

    a = dr.prod(m.ArrayXf([1, 2, 3], [2, 3, 4], [3, 4, 5]))
    assert dr.allclose(a, [6, 24, 60])
    assert type(a) is m.Float


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test06_max(t):
    m = sys.modules[t.__module__]
    assert dr.allclose(dr.max(6.0), 6.0)

    a = dr.max(m.Float([1, 2, 3]))
    assert dr.allclose(a, 3)
    assert type(a) is m.Float

    a = dr.max([1.0, 2.0, 3.0])
    assert dr.allclose(a, 3)
    assert type(a) is float

    a = dr.max(m.Array3f(1, 2, 3))
    assert dr.allclose(a, 3)
    assert type(a) is m.Float

    a = dr.max(m.Array3i(1, 2, 3))
    assert dr.allclose(a, 3)
    assert type(a) is m.Int

    a = dr.max(m.ArrayXf([1, 2, 5], [2, 3, 4], [3, 4, 3]))
    assert dr.allclose(a, [3, 4, 5])
    assert type(a) is m.Float


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test03_min(t):
    m = sys.modules[t.__module__]
    assert dr.allclose(dr.min(6.0), 6.0)

    a = dr.min(m.Float([1, 2, 3]))
    assert dr.allclose(a, 1)
    assert type(a) is m.Float

    a = dr.min([1.0, 2.0, 3.0])
    assert dr.allclose(a, 1)
    assert type(a) is float

    a = dr.min(m.Array3f(1, 2, 3))
    assert dr.allclose(a, 1)
    assert type(a) is m.Float

    a = dr.min(m.Array3i(1, 2, 3))
    assert dr.allclose(a, 1)
    assert type(a) is m.Int

    a = dr.min(m.ArrayXf([1, 2, 5], [2, 3, 4], [3, 4, 3]))
    assert dr.allclose(a, [1, 2, 3])
    assert type(a) is m.Float


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test04_minimum(t):
    m = sys.modules[t.__module__]
    assert dr.allclose(dr.minimum(6.0, 4.0), 4.0)

    a = dr.minimum(m.Float([1, 2, 3]), m.Float(2))
    assert dr.allclose(a, [1, 2, 2])
    assert type(a) is m.Float

    a = dr.minimum(m.Float([1, 2, 3]), [2.0, 2.0, 2.0])
    assert dr.allclose(a, [1, 2, 2])
    assert type(a) is m.Float

    a = dr.minimum(m.Array3f(1, 2, 3), m.Float(2))
    assert dr.allclose(a, [1, 2, 2])
    assert type(a) is m.Array3f

    a = dr.minimum(m.Array3i(1, 2, 3), m.Float(2))
    assert dr.allclose(a, [1, 2, 2])
    assert type(a) is m.Array3f

    a = dr.minimum(m.ArrayXf([1, 2, 5], [2, 1, 4], [3, 4, 3]), m.Float(1, 2, 3))
    assert dr.allclose(a, [[1, 2, 3], [1, 1, 3], [1, 2, 3]])
    assert type(a) is m.ArrayXf

    a = dr.minimum(m.ArrayXf([1, 2, 5], [2, 1, 4], [3, 4, 3]), m.Array3f(1, 2, 3))
    assert dr.allclose(a, [[1, 1, 1], [2, 1, 2], [3, 3, 3]])
    assert type(a) is m.ArrayXf


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test05_maximum(t):
    m = sys.modules[t.__module__]
    assert dr.allclose(dr.maximum(6.0, 4.0), 6.0)

    a = dr.maximum(m.Float([1, 2, 3]), m.Float(2))
    assert dr.allclose(a, [2, 2, 3])
    assert type(a) is m.Float

    a = dr.maximum(m.Float([1, 2, 3]), [2.0, 2.0, 2.0])
    assert dr.allclose(a, [2, 2, 3])
    assert type(a) is m.Float

    a = dr.maximum(m.Array3f(1, 2, 3), m.Float(2))
    assert dr.allclose(a, [2, 2, 3])
    assert type(a) is m.Array3f

    a = dr.maximum(m.Array3i(1, 2, 3), m.Float(2))
    assert dr.allclose(a, [2, 2, 3])
    assert type(a) is m.Array3f

    a = dr.maximum(m.ArrayXf([1, 2, 5], [2, 1, 4], [3, 4, 3]), m.Float(1, 2, 3))
    assert dr.allclose(a, [[1, 2, 5], [2, 2, 4], [3, 4, 3]])
    assert type(a) is m.ArrayXf

    a = dr.maximum(m.ArrayXf([1, 2, 5], [2, 1, 4], [3, 4, 3]), m.Array3f(1, 2, 3))
    assert dr.allclose(a, [[1, 2, 5], [2, 2, 4], [3, 4, 3]])
    assert type(a) is m.ArrayXf


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test06_dot(t):
    m = sys.modules[t.__module__]
    a = dr.dot(m.Float(1, 2, 3), m.Float(2, 1, 1))
    assert dr.allclose(a, 7)
    assert type(a) is m.Float

    a = dr.dot(m.Float(1, 2, 3), m.Float(2))
    assert dr.allclose(a, 12)
    assert type(a) is m.Float

    a = dr.dot([1, 2, 3], [2, 1, 1])
    assert dr.allclose(a, 7)
    assert type(a) is int

    a = dr.dot(m.Array3f(1, 2, 3), m.Array3f([2, 1, 1]))
    assert dr.allclose(a, 7)
    assert type(a) is m.Float

    a = dr.dot(m.ArrayXf([1, 2, 5], [2, 1, 4], [3, 4, 3]), m.ArrayXf([[1, 2, 5], [2, 2, 4], [3, 4, 3]]))
    assert dr.allclose(a, [14, 22, 50])
    assert type(a) is m.Float


@pytest.test_arrays('shape=(*), float, -float64, jit')
def test07_norm(t):
    m = sys.modules[t.__module__]
    a = dr.norm(m.Float(1, 2, 3))
    assert dr.allclose(a, 3.74166)
    assert type(a) is m.Float

    a = dr.norm(m.Array3f(1, 2, 3))
    assert dr.allclose(a, 3.74166)
    assert type(a) is m.Float

    # Per-column norm of an Array3f, and matching squared_norm
    v = m.Array3f([3, 1, 0], [4, 1, 0], [0, 1, 0])
    assert dr.allclose(dr.norm(v, axis=0), [5, 3 ** 0.5, 0])
    assert dr.allclose(dr.squared_norm(v, axis=0), dr.sum(v * v, axis=0))

    # Any axis spec that effectively reduces the whole array should
    # collapse to a scalar (0-dim tensor): default, axis=None, tuples
    # covering every dim (including reordered / negative indices), and
    # single-axis specs on shapes whose other dims happen to be size 1.
    tens = m.TensorXf(dr.arange(m.Float, 12), shape=(3, 4))
    expected = dr.sqrt(dr.sum(tens * tens))
    for axis in (..., None, (0, 1), (1, 0), (-2, -1)):
        a = dr.norm(tens, axis=axis)
        assert a.shape == () and dr.allclose(a, expected)

    # Single non-trivial axis -- shape (1,1,1,N) reducing axis=3 is a
    # whole-array reduction.
    sparse = m.TensorXf(dr.arange(m.Float, 5), shape=(1, 1, 1, 5))
    assert dr.allclose(dr.norm(sparse, axis=3), dr.sqrt(dr.sum(sparse * sparse)))
    assert dr.norm(sparse, axis=3).shape == ()

    # 1D Jit-array full reduction across spellings.
    x = m.Float([1, 2, 3, 4])
    expected = dr.sqrt(dr.sum(x * x))
    for axis in (..., 0, None, (0,), (-1,)):
        assert dr.allclose(dr.norm(x, axis=axis), expected)

    # Tensor norm with keepdims still matches sum-of-squares
    a = dr.norm(tens, axis=1, keepdims=True)
    assert a.shape == (3, 1)
    assert dr.allclose(a, dr.sqrt(dr.sum(tens * tens, axis=1, keepdims=True)))


@pytest.test_arrays('shape=(*), float32')
def test08_prefix_sum(t):
    m = sys.modules[t.__module__]
    assert dr.all(dr.prefix_sum(t(1, 2, 3)) == t(0, 1, 3))
    assert dr.all(dr.cumsum(t(1, 2, 3)) == t(1, 3, 6))
    assert dr.all(dr.prefix_sum(m.TensorXf([1, 2, 3])) == m.TensorXf([0, 1, 3]))
    assert dr.all(dr.cumsum(m.TensorXf([1, 2, 3])) == m.TensorXf([1, 3, 6]))
    assert dr.all(dr.prefix_sum(m.Array3f(1, 2, 3)) == m.Array3f(0, 1, 3), axis=None)
    assert dr.all(dr.cumsum(m.Array3f(1, 2, 3)) == m.Array3f(1, 3, 6), axis=None)

    # Prefix sum of literals
    x = dr.full(t, 3, 4)
    assert dr.all(dr.prefix_sum(x) == [0, 3, 6, 9])
    assert dr.all(dr.cumsum(x) == [3, 6, 9, 12])

    A = m.TensorXf([[1, 2, 3], [4, 5, 6]])
    assert dr.all(dr.cumsum(A, axis=(0, 1)) == m.TensorXf([[1, 3, 6], [5, 12, 21]]))
    assert dr.all(dr.prefix_sum(A, axis=(0, 1)) == m.TensorXf([[0, 0, 0], [0, 1, 3]]))


@pytest.test_arrays('shape=(*), bool')
def test09_compress(t):
    a = t(False, True, True, False, False, True, False, True, True)
    i = dr.compress(a)
    assert dr.all(i == [1, 2, 5, 7, 8])
    assert dr.all(dr.compress(t(False, False, False)) == [])
    assert dr.all(dr.compress(t()) == [])


# Sizes chosen to cover both the single-threadgroup ("small") and the multi-
# threadgroup ("large") backend paths, plus block-boundary edge cases.
@pytest.test_arrays('shape=(*), bool')
@pytest.mark.parametrize('size', [1, 4095, 4096, 4097, 8192, 100000, 200001])
@pytest.mark.parametrize('density', [0.0, 0.01, 0.5, 0.99, 1.0])
def test10_compress_large(t, size, density):
    import numpy as np
    rng = np.random.default_rng(seed=0xC0FFEE ^ size)
    mask_np = rng.uniform(0.0, 1.0, size) < density
    expected = np.flatnonzero(mask_np).astype(np.uint32)

    mask = t(mask_np.tolist())
    result = dr.compress(mask)

    assert len(result) == int(mask_np.sum())
    if len(result) > 0:
        assert dr.all(result == expected.tolist())


@pytest.test_arrays('shape=(3, *), float32')
def test10_sum_avg_mixed_size(t):
    assert dr.all(dr.sum(t([1,2],2,3)) == [6, 7])
    assert dr.all(dr.sum(t([1,2],2,3), axis=None) == [13])
    assert dr.allclose(dr.mean(t([1,2],2,3)), [2, 7/3])
    assert dr.allclose(dr.mean(t([1,2],2,3), axis=None), [13/6])
    assert dr.mean(3) == 3


@pytest.test_arrays('shape=(*), bool')
def test11_count(t):
    i = dr.uint32_array_t(t)
    m = sys.modules[t.__module__]

    assert dr.count(t(True, False)) == i(1)
    assert dr.count(t(True, False, True, True, False, False, False)) == i(3)
    assert dr.count(t()) == i(0)
    assert dr.count(False) == 0
    assert dr.count(True) == 1
    assert dr.count((True, False)) == 1
    assert dr.count(m.TensorXb([True, False, True])) == 2
    assert dr.count(m.Array3b([True, False, True])) == 2


@pytest.test_arrays('shape=(3, *), bool')
def test11a_count_nested(t):
    m = sys.modules[t.__module__]
    u = dr.uint32_array_t(t)
    i = dr.uint32_array_t(dr.value_t(t))

    v = t([True,  False, False, True ],
          [False, False, True,  False],
          [False, True,  False, False])

    assert dr.all(dr.count(v) == i(1, 1, 1, 1))
    assert type(dr.count(v)) is i
    assert dr.all(dr.count(v, axis=0) == i(1, 1, 1, 1))
    assert dr.all(dr.count(v, axis=1) == u(2, 1, 1), axis=None)
    assert dr.count(v, axis=None) == i(4)
    assert dr.count(v, axis=(0, 1)) == i(4)
    assert dr.all(dr.count(v, axis=()) == u([1, 0, 0, 1],
                                            [0, 0, 1, 0],
                                            [0, 1, 0, 0]), axis=None)

    # Reductions of a nested Python list along all axes
    assert dr.count([[True, False], [True, True]], axis=None) == 3

    # Tensors, including axes other than the outermost one
    tn = m.TensorXb([[True, False], [True, True]])
    assert dr.all(dr.count(tn, axis=0) == [2, 1])
    assert dr.all(dr.count(tn, axis=1) == [1, 2])
    assert dr.count(tn, axis=None) == 3
    assert dr.all(dr.count(tn, axis=1, keepdims=True) == m.TensorXu([[1], [2]]))

    t3 = m.TensorXb([True, False, True, True, False, False, True, False], (2, 2, 2))
    assert dr.count(t3, axis=None) == 4
    assert dr.all(dr.count(t3, axis=(0, 2)) == m.TensorXu([1, 3], (2,)))
    assert dr.all(dr.count(t3, axis=2) == m.TensorXu([1, 2, 0, 1], (2, 2)), axis=None)


@pytest.test_arrays('shape=(*), float32, jit, -is_diff')
def test11b_var_std(t):
    """``dr.var`` and ``dr.std`` should match NumPy's two-pass formulation
    across 1D arrays, tensors with various axis specs, ``keepdims``, and
    ``ddof``. For fixed-shape Dr.Jit arrays only the trailing-dynamic-axis
    case (with ``keepdims=True``) is supported -- the rest inherits
    ``mean``'s keepdims restriction."""
    import numpy as np
    m = sys.modules[t.__module__]

    # 1D Float full reduction, with and without ddof
    x = m.Float([1, 2, 3, 4, 5])
    xnp = x.numpy()
    assert dr.allclose(dr.var(x), np.var(xnp))
    assert dr.allclose(dr.std(x), np.std(xnp))
    assert dr.allclose(dr.var(x, ddof=1), np.var(xnp, ddof=1))
    assert dr.allclose(dr.std(x, ddof=1), np.std(xnp, ddof=1))

    # Tensor: various axis specs, with and without keepdims
    tens = m.TensorXf(dr.arange(m.Float, 24), shape=(2, 3, 4))
    tnp = tens.numpy()
    for axis in (None, 0, 1, 2, -1, (0, 1), (1, 2)):
        for keepdims in (False, True):
            a = dr.var(tens, axis=axis, keepdims=keepdims)
            e = np.var(tnp, axis=axis, keepdims=keepdims)
            assert a.shape == e.shape, f'var shape mismatch for axis={axis}, keepdims={keepdims}'
            assert dr.allclose(a, e), f'var value mismatch for axis={axis}, keepdims={keepdims}'

            a = dr.std(tens, axis=axis, keepdims=keepdims)
            e = np.std(tnp, axis=axis, keepdims=keepdims)
            assert dr.allclose(a, e), f'std mismatch for axis={axis}, keepdims={keepdims}'

    # ddof on tensors
    assert dr.allclose(dr.var(tens, ddof=1), np.var(tnp, ddof=1))
    assert dr.allclose(dr.std(tens, axis=1, ddof=1), np.std(tnp, axis=1, ddof=1))

    # Fixed-shape Dr.Jit array: only axis=-1 with keepdims=True is
    # supported (per-component variance over the trailing dynamic axis).
    v = m.Array3f([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12])
    vnp = v.numpy()
    a = dr.var(v, axis=-1, keepdims=True)
    e = np.var(vnp, axis=-1, keepdims=True)
    assert a.shape == e.shape and dr.allclose(a, e)

    # Other axis specs on Array3f inherit mean's keepdims restriction.
    # The error is chained through mean -> sum -> reduce, so check the
    # full cause chain for the keepdims hint.
    def has_keepdims_cause(exc):
        while exc is not None:
            if "keepdims=True" in str(exc):
                return True
            exc = exc.__cause__
        return False
    for bad_axis in (..., 0):
        with pytest.raises(RuntimeError) as exc_info:
            dr.var(v, axis=bad_axis)
        assert has_keepdims_cause(exc_info.value)


@pytest.mark.parametrize('keepdims', [False, True])
@pytest.mark.parametrize('op', [dr.ReduceOp.Add, dr.ReduceOp.Max, dr.ReduceOp.Min])
@pytest.skip_on(RuntimeError, "backend does not support the requested type of atomic reduction")
@pytest.test_arrays('int, tensor, -is_diff, -int8')
def test12_tensor_reduce(t, op, keepdims):
    def check(y, axis, mode):
        import numpy as np

        ynp = y.numpy()
        if op is dr.ReduceOp.Add:
            a0 = ynp.sum(axis=axis, keepdims=keepdims)
        elif op is dr.ReduceOp.Min:
            a0 = ynp.min(axis=axis, keepdims=keepdims)
        elif op is dr.ReduceOp.Max:
            a0 = ynp.max(axis=axis, keepdims=keepdims)
        a1 = dr.reduce(op, y, axis, mode, keepdims=keepdims)
        assert a1.shape == a0.shape
        assert np.all(a1.numpy() == a0)


    def check_all(y):
        import itertools

        axes = []
        for i in range(0, y.ndim + 1):
            axes.extend(list(itertools.combinations(range(y.ndim), i)))

        for a in axes:
            check(y, a, 'symbolic')
            check(y, a, 'evaluated')


    if True:
        x = dr.arange(t, 256)
        y = dr.reshape(t, x, (4, 4, 4, 4))

        check_all(y)

    if True:
        x = dr.arange(t, 1155)
        y = dr.reshape(t, x, (3, 5, 7, 11))

        check_all(y)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('exclusive', [False, True])
@pytest.test_arrays('tensor, uint32, jit, -diff')
def test13_test_prefix_reduction(t, reverse, exclusive):
    try:
        import numpy as np
    except:
        pytest.skip(reason="NumPy is required")

    def randint(shape):
        np.random.seed(0)
        X = np.random.randint(low=0, high=0xFFFFFFFF, size=np.prod(shape), dtype=np.uint32)
        return np.reshape(X, shape)

    def test_red(shape, axis):
        X = randint(shape)

        Xt = t(X)
        if reverse:
            Xr1 = np.flip(np.cumsum(np.flip(X, axis), axis=axis), axis)
        else:
            Xr1 = np.cumsum(X, axis=axis)

        if exclusive:
            Xr1 = np.swapaxes(Xr1, 0, axis)
            if reverse:
                Xr1[0:-1, ...] =  Xr1[1:, ...]
                Xr1[-1, ...] = 0
            else:
                Xr1[1:, ...] =  Xr1[0:-1, ...]
                Xr1[0, ...] = 0
            Xr1 = np.swapaxes(Xr1, 0, axis)

        Xr2 = dr.prefix_reduce(op=dr.ReduceOp.Add, value=Xt,
                               axis=axis, exclusive=exclusive,
                               reverse=reverse)

        assert dr.all(t(Xr1) == Xr2, axis=None)

    test_red((1, ), 0)
    test_red((17, ), 0)
    test_red((1, 1), 0)
    test_red((1, 1), 1)
    test_red((13, 17), 1)
    test_red((13, 17), 0)
    test_red((9, 5, 7), 0)
    test_red((9, 5, 7), 1)
    test_red((9, 5, 7), 2)
    test_red((9, 5, 7), -1)

@pytest.test_arrays('jit, uint32, shape=(*)')
def test20_concat_array(t):
    assert dr.all(dr.concat((t(1,2,3), t(4,5,6))) == t(1,2,3,4,5,6))

@pytest.test_arrays('shape=(*), float, jit')
def test21_clip(t):
    assert dr.allclose(dr.clip(3, 4.0, 6.0), 4.0)

    a = dr.clip(t([1, 2, 3]), 0, 2)
    assert dr.allclose(a, [1, 2, 2])


@pytest.test_arrays('jit, float32, shape=(*)')
def test22_argmin_argmax_1d(t):
    np = pytest.importorskip("numpy")

    for vals in [[3, 1, 4, 1, 5, 9, 2, 6], [-3, -1, -4, -1, 5],
                 [1, 0, 0, 1], [42]]:
        a_np = np.array(vals, dtype=np.float32)
        assert dr.argmin(t(vals))[0] == np.argmin(a_np)
        assert dr.argmax(t(vals))[0] == np.argmax(a_np)

    # signed integer path
    i32 = dr.int32_array_t(t)
    a_np = np.array([-5, 3, -8, 1, 0], dtype=np.int32)
    assert dr.argmin(i32(-5, 3, -8, 1, 0))[0] == np.argmin(a_np)
    assert dr.argmax(i32(-5, 3, -8, 1, 0))[0] == np.argmax(a_np)

    # unsigned integer path
    u32 = dr.uint32_array_t(t)
    a_np = np.array([5, 3, 8, 1, 7], dtype=np.uint32)
    assert dr.argmin(u32(5, 3, 8, 1, 7))[0] == np.argmin(a_np)
    assert dr.argmax(u32(5, 3, 8, 1, 7))[0] == np.argmax(a_np)


@pytest.test_arrays('is_tensor, jit, float')
def test23_argmin_argmax_tensor(t):
    np = pytest.importorskip("numpy")
    ta = dr.array_t(t)
    np_dtype = np.float32 if dr.itemsize_v(ta) <= 4 else np.float64

    # 2D
    v = t(ta(3, 1, 4, 1, 5, 9), (2, 3))
    v_np = np.array([[3, 1, 4], [1, 5, 9]], dtype=np_dtype)
    for axis in [0, 1, -1, None]:
        r_dr = dr.argmin(v, axis=axis)
        r_np = np.argmin(v_np, axis=axis)
        if axis is None:
            assert r_dr[0] == r_np
        else:
            assert np.array_equal(r_dr.numpy(), r_np)

        r_dr = dr.argmax(v, axis=axis)
        r_np = np.argmax(v_np, axis=axis)
        if axis is None:
            assert r_dr[0] == r_np
        else:
            assert np.array_equal(r_dr.numpy(), r_np)

    # 3D
    v3 = t(dr.arange(ta, 24) * ta(7) - ta(40), (2, 3, 4))
    v3_np = (np.arange(24) * 7 - 40).astype(np_dtype).reshape(2, 3, 4)
    for axis in [0, 1, 2]:
        assert np.array_equal(dr.argmin(v3, axis=axis).numpy(), np.argmin(v3_np, axis=axis))
        assert np.array_equal(dr.argmax(v3, axis=axis).numpy(), np.argmax(v3_np, axis=axis))

    # keepdims
    r = dr.argmin(v, axis=1, keepdims=True)
    r_np = np.argmin(v_np, axis=1, keepdims=True)
    assert r.shape == r_np.shape
    assert np.array_equal(r.numpy(), r_np)


@pytest.test_arrays('jit, float32, shape=(*)')
def test24_sort_argsort_1d(t):
    np = pytest.importorskip("numpy")

    def check(arr_t, x_np):
        x_dr = arr_t(x_np)
        s_np = np.sort(x_np, kind='stable')
        assert np.array_equal(dr.sort(x_dr).numpy(), s_np)
        assert np.array_equal(dr.sort(x_dr, descending=True).numpy(), s_np[::-1])
        idx = dr.argsort(x_dr)
        assert np.array_equal(dr.gather(arr_t, x_dr, idx).numpy(), s_np)
        idx_d = dr.argsort(x_dr, descending=True)
        assert np.array_equal(dr.gather(arr_t, x_dr, idx_d).numpy(), s_np[::-1])

    f32 = t
    f16 = dr.float16_array_t(t)
    f64 = dr.float64_array_t(t)
    i32 = dr.int32_array_t(t)
    u32 = dr.uint32_array_t(t)
    i64 = dr.int64_array_t(t)
    u64 = dr.uint64_array_t(t)

    check(f32, np.array([42.0], dtype=np.float32))              # n=1
    check(f32, np.array([2.0, 1.0], dtype=np.float32))          # n=2, must swap
    check(f32, np.array([1.0, 1.0, 1.0], dtype=np.float32))     # all equal
    check(f32, np.array([3, 1, 4, 1, 5, 9, 2, 6], dtype=np.float32))
    check(f32, np.array([-3.5, 1.0, -0.5, 2.0, 0.0], dtype=np.float32))

    check(f16, np.array([3, 1, 4, 1, 5, 9], dtype=np.float16))
    check(f16, np.array([-1.5, 0.5, -0.5, 2.0], dtype=np.float16))

    check(f64, np.array([3.0, 1.0, 4.0, 1.0, 5.0], dtype=np.float64))
    # The Metal backend demotes float64 to float32 and lacks the exponent
    # range for this step.
    if dr.backend_v(t) != dr.JitBackend.Metal:
        check(f64, np.array([-1e300, 1e300, 0.0, -1.0], dtype=np.float64))

    check(i32, np.array([-5, 3, -8, 1, 0], dtype=np.int32))
    check(i32, np.array([-(2**31), 2**31 - 1, 0], dtype=np.int32))   # int32 boundary

    check(u32, np.array([5, 3, 8, 1, 7], dtype=np.uint32))
    check(u32, np.array([2**32 - 1, 0, 2**16, 1], dtype=np.uint32))  # uint32 boundary

    check(i64, np.array([-5, 3, -8, 1, 0], dtype=np.int64))
    check(i64, np.array([-(2**63), 2**63 - 1, 0], dtype=np.int64))   # int64 boundary

    check(u64, np.array([5, 3, 8, 1, 7], dtype=np.uint64))
    check(u64, np.array([2**64 - 1, 0, 2**32, 1], dtype=np.uint64))  # uint64 boundary


@pytest.test_arrays('is_tensor, jit, float32')
def test25_sort_argsort_tensor(t):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)

    def check_tensor(shape, axis):
        x_np = rng.integers(0, 100, size=shape).astype(np.float32)
        x_dr = t(x_np)
        s_np = np.sort(x_np, axis=axis, kind='stable')

        # ascending sort: shape and values must match
        s_dr = dr.sort(x_dr, axis=axis)
        assert s_dr.shape == s_np.shape, f'shape mismatch shape={shape} axis={axis}'
        assert np.array_equal(s_dr.numpy(), s_np), f'sort mismatch shape={shape} axis={axis}'

        # descending sort
        s_np_d = np.flip(s_np, axis=axis)
        assert np.array_equal(dr.sort(x_dr, axis=axis, descending=True).numpy(), s_np_d), \
            f'descending sort mismatch shape={shape} axis={axis}'

        # argsort ascending: np.take_along_axis must reproduce the sorted values
        idx_np = dr.argsort(x_dr, axis=axis).numpy()
        assert np.array_equal(np.take_along_axis(x_np, idx_np, axis=axis), s_np), \
            f'argsort mismatch shape={shape} axis={axis}'

        # argsort descending
        idx_np_d = dr.argsort(x_dr, axis=axis, descending=True).numpy()
        assert np.array_equal(np.take_along_axis(x_np, idx_np_d, axis=axis), s_np_d), \
            f'argsort descending mismatch shape={shape} axis={axis}'

    for shape, axis in [
        # 2D: standard shapes
        ((4, 6),  0), ((4, 6),  1), ((4, 6), -1),
        # 2D: prime dimensions
        ((7, 11), 0), ((7, 11), 1),
        ((13, 5), 0), ((13, 5), 1),
        # 2D: degenerate (single row/column)
        ((1, 10), 0), ((1, 10), 1),
        ((10, 1), 0), ((10, 1), 1),
        # 3D: standard shapes and all axes
        ((3, 4, 5), 0), ((3, 4, 5), 1), ((3, 4, 5), 2), ((3, 4, 5), -1),
        # 3D: prime last dimension
        ((2, 3, 7), 0), ((2, 3, 7), 1), ((2, 3, 7), 2),
        # 3D: prime middle dimension
        ((2, 7, 3), 0), ((2, 7, 3), 1), ((2, 7, 3), 2),
    ]:
        check_tensor(shape, axis)


@pytest.test_arrays('jit, float32, shape=(*)')
def test26_sort_stress(t):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    u64 = dr.uint64_array_t(t)

    for n in [97, 512, 2049, 10007, 100003]:
        # 32-bit path (Float32)
        x32 = rng.random(n).astype(np.float32)
        assert np.array_equal(dr.sort(t(x32)).numpy(), np.sort(x32)), \
            f'float32 stress sort failed n={n}'

        # 64-bit path (UInt64, values spanning full 64 bits)
        lo = rng.integers(0, 2**32, size=n, dtype=np.uint64)
        hi = rng.integers(0, 2**32, size=n, dtype=np.uint64)
        x64 = (hi << 32) | lo
        assert np.array_equal(dr.sort(u64(x64)).numpy(), np.sort(x64)), \
            f'uint64 stress sort failed n={n}'


@pytest.test_arrays('jit, float32, shape=(*)')
def test27_permutation_1d(t):
    np = pytest.importorskip("numpy")

    u32 = dr.uint32_array_t(t)

    # Integer input: returns a permutation of arange(n)
    for n in [0, 1, 10, 1000]:
        perm = dr.rng(seed=42).permutation(u32, n)
        perm_np = perm.numpy()
        assert perm_np.shape == (n,)
        assert np.array_equal(np.sort(perm_np), np.arange(n, dtype=np.uint32))

    # Different seeds produce different permutations
    p1 = dr.rng(seed=0).permutation(u32, 100).numpy()
    p2 = dr.rng(seed=1).permutation(u32, 100).numpy()
    assert not np.array_equal(p1, p2)

    # Same seed produces the same permutation
    p3 = dr.rng(seed=0).permutation(u32, 100).numpy()
    assert np.array_equal(p1, p3)

    # 1D array input: returns a shuffled copy
    x = t([10, 20, 30, 40, 50, 60, 70, 80])
    shuffled = dr.rng(seed=7).permutation(x)
    assert type(shuffled) is type(x)
    assert np.array_equal(np.sort(shuffled.numpy()), np.sort(x.numpy()))
    assert not np.array_equal(shuffled.numpy(), x.numpy())


@pytest.test_arrays('is_tensor, jit, float32')
def test28_permutation_tensor(t):
    np = pytest.importorskip("numpy")

    def check(shape, axis, seed=42):
        x_np = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        x_dr = t(x_np)

        result = dr.rng(seed=seed).permutation(x_dr, axis=axis)
        r_np = result.numpy()

        assert result.shape == x_dr.shape, \
            f'shape mismatch for shape={shape} axis={axis}'

        axis_n = axis if axis >= 0 else axis + len(shape)
        n = shape[axis_n]
        orig = set()
        shuf = set()
        for i in range(n):
            idx = tuple(i if d == axis_n else slice(None)
                        for d in range(len(shape)))
            orig.add(x_np[idx].tobytes())
            shuf.add(r_np[idx].tobytes())
        assert orig == shuf, \
            f'slices differ for shape={shape} axis={axis}'

    for shape, axis in [
        ((4, 3), 0), ((4, 3), 1), ((4, 3), -1), ((4, 3), -2),
        ((2, 3, 4), 0), ((2, 3, 4), 1), ((2, 3, 4), 2), ((2, 3, 4), -1),
        ((3, 5, 2, 4), 0), ((3, 5, 2, 4), 1), ((3, 5, 2, 4), 2), ((3, 5, 2, 4), 3),
    ]:
        check(shape, axis)


# Lower median oracle: the element at sorted rank (n - 1) // 2.
def _lower_median(x_np, axis=None, keepdims=False):
    import numpy as np
    return np.quantile(x_np, 0.5, axis=axis, method='lower', keepdims=keepdims)


@pytest.test_arrays('jit, float32, shape=(*)')
def test29_median_1d(t):
    np = pytest.importorskip("numpy")

    # The lower median preserves the element type (an existing element is
    # selected), so it works identically across float and integer types.
    for arr_t in (t, dr.float64_array_t(t), dr.int32_array_t(t)):
        for x in ([3, 1, 4, 1, 5, 9, 2],          # odd  -> central element
                  [3, 1, 4, 1, 5, 9, 2, 6],       # even -> lower of the two
                  [42],                           # n=1
                  [2, 1]):                         # n=2
            x_np = np.array(x)
            assert dr.median(arr_t(x))[0] == _lower_median(x_np)
            assert dr.median(arr_t(x), axis=None)[0] == _lower_median(x_np)

    # The result keeps the input element type, including for integers.
    i32 = dr.int32_array_t(t)
    assert dr.median(i32([1, 2, 3, 4]))[0] == 2   # lower of (2, 3), exact int

    # return_index gives the position of the selected element
    x = t([3, 1, 4, 1, 5, 9, 2, 6])
    v, idx = dr.median(x, return_index=True)
    assert v[0] == _lower_median(x.numpy())
    assert dr.gather(t, x, idx)[0] == v[0]

    # Python iterables and scalars fall back to a sorted-list median
    assert dr.median([3, 1, 2]) == _lower_median(np.array([3, 1, 2]))
    assert dr.median([3, 1, 2, 4]) == _lower_median(np.array([3, 1, 2, 4]))
    v, idx = dr.median([3, 1, 2, 4], return_index=True)
    assert v == 2 and idx == 2
    assert dr.median(7.0) == 7.0


@pytest.test_arrays('is_tensor, jit, float32')
def test30_median_tensor(t):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)

    def check(shape, axis, keepdims):
        x_np = rng.standard_normal(shape).astype(np.float32)
        x_dr = t(x_np)
        a = dr.median(x_dr, axis=axis, keepdims=keepdims)
        e = _lower_median(x_np, axis=axis, keepdims=keepdims)
        assert a.shape == e.shape, f'shape mismatch shape={shape} axis={axis} keepdims={keepdims}'
        assert dr.allclose(a, e), f'value mismatch shape={shape} axis={axis} keepdims={keepdims}'

    import itertools
    for shape in [(4, 6), (7, 11), (3, 4, 5), (2, 3, 7)]:
        ndim = len(shape)
        axes = [None, -1, *range(ndim)]
        for r in range(2, ndim + 1):
            axes += itertools.combinations(range(ndim), r)
        for axis in axes:
            for keepdims in (False, True):
                check(shape, axis, keepdims)

    # return_index along a single axis yields along-axis indices that
    # reproduce the median values via take_along_axis.
    x_np = rng.standard_normal((4, 6)).astype(np.float32)
    x_dr = t(x_np)
    for axis in (0, 1, -1):
        v, idx = dr.median(x_dr, axis=axis, keepdims=True, return_index=True)
        picked = np.take_along_axis(x_np, idx.numpy(), axis=axis)
        assert np.array_equal(picked, v.numpy()), f'return_index mismatch axis={axis}'


@pytest.test_arrays('jit, float32, shape=(*), is_diff')
def test31_median_ad(t):
    # The lower median selects a single input element, so the gradient is
    # 1.0 on that element and 0.0 elsewhere (odd and even alike).

    x = t([3, 1, 4, 1, 5, 9, 2])  # sorted central value is 3 (index 0)
    dr.enable_grad(x)
    m = dr.median(x)
    dr.backward(m)
    assert dr.allclose(x.grad, [1, 0, 0, 0, 0, 0, 0])

    # Even count: lower median is 3 (index 0), the lower of {3, 4}
    y = t([3, 1, 4, 1, 5, 9, 2, 6])
    dr.enable_grad(y)
    m = dr.median(y)
    dr.backward(m)
    assert dr.allclose(y.grad, [1, 0, 0, 0, 0, 0, 0, 0])


@pytest.test_arrays('jit, float32, shape=(*)')
def test32_median_where(t):
    np = pytest.importorskip("numpy")
    Bool = dr.mask_t(t)
    Int32 = dr.int32_array_t(t)

    x = t([3, 1, 4, 1, 5, 9, 2, 6])
    a = Bool([True, False, True, True, False, True, False, True])
    v, idx = dr.median(x, where=a, return_index=True)
    assert v[0] == _lower_median(x.numpy()[a.numpy()])
    assert dr.gather(t, x, idx)[0] == v[0]

    # Inactive elements never leak in, even if they would sort first or last
    y = Int32([-2**31, 7, 2**31 - 1, 3, 0])
    assert dr.median(y, where=Bool([False, True, False, True, True]))[0] == 3
    z = t([dr.inf, dr.nan, 2.0, dr.inf, 1.0])
    assert dr.median(z, where=Bool([True, False, True, True, True]))[0] == 2.0

    # Nothing active: NaN for floats, 0 for integers
    assert dr.isnan(dr.median(x, where=Bool(False)))[0]
    assert dr.median(y, where=Bool(False))[0] == 0

    # Tensors take a mask of the same shape and reduce along the given axes
    T = dr.tensor_t(t)
    x_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    a_np = np.array([[1, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 0]], dtype=bool)
    x_dr, a_dr = T(x_np), dr.mask_t(T)(a_np)
    r = dr.median(x_dr, axis=1, where=a_dr).numpy()
    assert np.array_equal(r[[0, 2]], [2, 9]) and np.isnan(r[1])
    assert np.array_equal(dr.median(x_dr, axis=0, where=a_dr).numpy(), [0, 9, 2, 3])
    assert dr.median(x_dr, axis=None, where=a_dr) == _lower_median(x_np[a_np])
    with pytest.raises(RuntimeError, match='shape'):
        dr.median(x_dr, where=dr.mask_t(T)(a_np.T))

    # Python iterables
    assert dr.median([3, 1, 2, 4], where=[True, False, True, True]) == 3


@pytest.test_arrays('jit, float32, shape=(*)')
def test33_sort_small_blocks(t):
    # Blocks up to _RANK_SORT_MAX_BLOCK use the rank-counting sort, larger
    # ones the radix sort. Both must agree with a stable NumPy sort.
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(7)
    Bool = dr.mask_t(t)
    u64 = dr.uint64_array_t(t)
    T = dr.tensor_t(t)
    limit = dr._RANK_SORT_MAX_BLOCK

    for cols in (2, 3, 8, 37, limit, limit + 1):
        rows = 500
        x_np = rng.integers(0, 10, size=(rows, cols)).astype(np.float32)
        x_dr = T(x_np)
        s_np = np.sort(x_np, axis=1, kind='stable')
        assert np.array_equal(dr.sort(x_dr, axis=1).numpy(), s_np)
        assert np.array_equal(dr.sort(x_dr, axis=1, descending=True).numpy(),
                              np.flip(s_np, axis=1))
        idx = dr.argsort(x_dr, axis=1).numpy()
        assert np.array_equal(idx, np.argsort(x_np, axis=1, kind='stable'))

        a_np = rng.random((rows, cols)) < 0.5
        m = dr.median(x_dr, axis=1, where=dr.mask_t(T)(a_np)).numpy()
        for i in range(rows):
            sel = x_np[i][a_np[i]]
            if len(sel):
                assert m[i] == np.sort(sel)[(len(sel) - 1) // 2]
            else:
                assert np.isnan(m[i])

    # 64-bit keys through the rank path, flat array as a single block
    x64 = rng.integers(0, 2**63, size=200, dtype=np.uint64)
    assert np.array_equal(dr.sort(u64(x64)).numpy(), np.sort(x64))
    a = Bool(rng.random(200) < 0.5)
    v = dr.median(u64(x64), where=a)[0]
    sel = np.sort(x64[a.numpy()])
    assert v == sel[(len(sel) - 1) // 2]


@pytest.test_arrays('jit, float32, shape=(*)')
def test34_reductions_where(t):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(11)
    Bool = dr.mask_t(t)
    Int32 = dr.int32_array_t(t)
    T = dr.tensor_t(t)

    x_np = rng.normal(size=16).astype(np.float32)
    w_np = rng.random(16) < 0.5
    x, w = t(x_np), Bool(w_np)
    sel = x_np[w_np]

    assert dr.allclose(dr.sum(x, where=w), sel.sum())
    assert dr.allclose(dr.prod(x, where=w), np.prod(sel))
    assert dr.min(x, where=w)[0] == sel.min()
    assert dr.max(x, where=w)[0] == sel.max()
    assert dr.allclose(dr.mean(x, where=w), sel.mean())
    assert dr.allclose(dr.var(x, where=w), sel.var())
    assert dr.allclose(dr.var(x, where=w, ddof=1), sel.var(ddof=1))
    assert dr.allclose(dr.std(x, where=w), sel.std())
    assert dr.allclose(dr.norm(x, where=w), np.linalg.norm(sel))
    assert dr.allclose(dr.squared_norm(x, where=w), (sel ** 2).sum())
    assert dr.allclose(dr.dot(x, x, where=w), (sel ** 2).sum())
    assert dr.allclose(dr.abs_dot(x, -x, where=w), (sel ** 2).sum())
    assert dr.allclose(dr.reduce(dr.ReduceOp.Add, x, where=w), sel.sum())

    # Integer identities: the extremes of the type
    i = Int32([-5, 3, 9, -1])
    wi = Bool([False, True, False, True])
    assert dr.min(i, where=wi)[0] == -1 and dr.max(i, where=wi)[0] == 3
    assert dr.sum(i, where=wi)[0] == 2 and dr.prod(i, where=wi)[0] == -3

    # Mask reductions
    b = Bool([True, False, True, True])
    wb = Bool([True, False, False, True])
    assert dr.all(b, where=wb)[0] and dr.any(b, where=wb)[0]
    assert not dr.none(b, where=wb)[0]
    assert dr.count(b, where=wb)[0] == 2
    assert dr.all(b, where=Bool([False, True, False, False]))[0] is False

    # Scans and block reductions
    v = t([1, 2, 3, 4, 5, 6])
    wv = Bool([True, False, True, True, False, True])
    assert dr.all(dr.cumsum(v, where=wv) == t([1, 1, 4, 8, 8, 14]))
    assert dr.all(dr.prefix_sum(v, where=wv) == t([0, 1, 1, 4, 8, 8]))
    assert dr.all(dr.block_sum(v, 3, where=wv) == t([4, 10]))
    assert dr.all(dr.block_reduce(dr.ReduceOp.Max, v, 3, where=wv) == t([3, 6]))
    assert dr.all(dr.block_prefix_sum(v, 3, where=wv) == t([0, 1, 1, 0, 4, 4]))

    # Nothing selected: identity element, NaN for the mean
    assert dr.sum(x, where=Bool(False))[0] == 0
    assert dr.max(x, where=Bool(False))[0] == -dr.inf
    assert dr.isnan(dr.mean(x, where=Bool(False)))[0]

    # Tensors reduce along axes with a mask of the same shape
    t_np = rng.normal(size=(4, 5)).astype(np.float32)
    m_np = rng.random((4, 5)) < 0.5
    m_np[2, :] = True
    t_dr, m_dr = T(t_np), dr.mask_t(T)(m_np)
    assert np.allclose(dr.sum(t_dr, axis=1, where=m_dr).numpy(),
                       np.where(m_np, t_np, 0).sum(axis=1))
    assert np.allclose(dr.mean(t_dr, axis=0, where=m_dr).numpy(),
                       np.where(m_np, t_np, 0).sum(axis=0) / m_np.sum(axis=0))
    assert np.allclose(dr.var(t_dr, axis=1, where=m_dr).numpy()[2], t_np[2].var())
    assert np.allclose(dr.max(t_dr, axis=None, where=m_dr), t_np[m_np].max())


    # Python sequences accept a matching sequence of bools
    assert dr.sum([1, 2, 3, 4], where=[True, False, True, False]) == 4
    assert dr.max([1, 7, 3], where=[True, False, True]) == 3
    assert dr.mean([1.0, 2.0, 6.0], where=[True, False, True]) == 3.5
    assert dr.var([1.0, 2.0, 5.0], where=[True, False, True]) == 4.0
    assert dr.all([True, False], where=[True, False])
    assert dr.count([True, True, False], where=[True, False, True]) == 1
    with pytest.raises(RuntimeError, match='length'):
        dr.sum([1, 2, 3], where=[True, False])


@pytest.test_arrays('shape=(*), float32, jit, -diff')
def test35_prefix_reduction_large(t):
    # Prefix reductions over many thread blocks must be accurate and produce
    # bitwise identical results across repeated evaluations
    try:
        import numpy as np
    except:
        pytest.skip(reason="NumPy is required")

    np.random.seed(0)
    n = 1 << 20
    X = np.random.uniform(-1, 1, n).astype(np.float32)
    Xt = t(X)

    for block_size in (n, 70003, 1000):
        for exclusive in (False, True):
            for reverse in (False, True):
                def scan():
                    return dr.block_prefix_reduce(
                        dr.ReduceOp.Add, Xt, block_size,
                        exclusive=exclusive, reverse=reverse).numpy()

                ref = np.empty(n, dtype=np.float64)
                for lo in range(0, n, block_size):
                    seg = X[lo:lo + block_size].astype(np.float64)
                    if reverse:
                        seg = seg[::-1]
                    acc = np.cumsum(seg)
                    if exclusive:
                        acc = np.concatenate([[0.0], acc[:-1]])
                    if reverse:
                        acc = acc[::-1]
                    ref[lo:lo + block_size] = acc

                Y = scan()
                assert np.max(np.abs(Y - ref)) < 1e-3 * max(1.0, np.max(np.abs(ref)))
                for _ in range(3):
                    assert np.array_equal(Y, scan())


@pytest.test_arrays('shape=(*), jit, -bool, -float64, -int8, -int16, -uint16')
def test36_simd_reduce(t):
    # Compare against the plain reduction kernel applied to evaluated inputs.
    # (The two use different summation orders, hence the tolerance.)
    Index = dr.uint32_array_t(t)

    # Check that the SIMD path actually runs (support on Metal depends on the driver)
    always_reduces = dr.type_v(t) == dr.VarType.Float32 and \
                     dr.backend_v(t) != dr.JitBackend.Metal

    for op in (dr.ReduceOp.Add, dr.ReduceOp.Mul, dr.ReduceOp.Min, dr.ReduceOp.Max):
        for size in (1, 5, 31, 32, 33, 100, 1027):
            x = t(dr.arange(Index, size) % 7 + 1)
            y = x * 2
            dr.eval(x, y)

            r, rem = dr.simd_reduce(op, x * 2)
            assert rem is None
            if always_reduces and size > 1:
                assert dr.width(r) < size
            assert dr.allclose(dr.reduce(op, r), dr.reduce(op, y))

            # Evaluated inputs are returned unchanged
            r, rem = dr.simd_reduce(op, y, 4)
            assert dr.width(r) == size and rem == 4

            for block_size in (1, 2, 3, 4, 6, 32, 64, 96):
                if size % block_size != 0:
                    continue
                r, rem = dr.simd_reduce(op, x * 2, block_size)
                assert block_size % rem == 0
                block = block_size // rem
                assert block & (block - 1) == 0
                assert dr.width(r) == size // block
                if always_reduces and block_size % 2 == 0:
                    assert rem < block_size
                a = dr.block_reduce(op, r, rem)
                b = dr.block_reduce(op, y, block_size, mode='evaluated')
                assert dr.allclose(a, b)


@pytest.test_arrays('shape=(*), jit, float32')
def test37_simd_reduce_symbolic(t):
    # Within symbolic loops, the operation returns the input unchanged
    Index = dr.uint32_array_t(t)
    x = dr.arange(t, 100) * 2
    i = Index(0)

    def body(i):
        r, rem = dr.simd_reduce(dr.ReduceOp.Add, x, 4)
        assert dr.width(r) == 100 and rem == 4
        assert dr.sum(r)[0] == 9900
        return (i + 1,)

    dr.while_loop((i,), lambda i: i < 1, body)


@pytest.test_arrays('shape=(*), jit, float32')
def test38_simd_reduce_mask(t):
    for size in (1, 5, 31, 32, 33, 100, 1027):
        x = dr.arange(t, size)
        for k in (0, 1, size // 2, size - 1, size):
            assert dr.all(dr.simd_reduce(dr.ReduceOp.And, x < k)[0]) == (k >= size)
            assert dr.any(dr.simd_reduce(dr.ReduceOp.Or, x < k)[0]) == (k > 0)

            r, _ = dr.simd_reduce(dr.ReduceOp.Add, x * 2, where=x < k)
            assert dr.sum(r)[0] == sum(2 * i for i in range(min(k, size)))


@pytest.test_arrays('shape=(3, *), jit, float32')
def test39_simd_reduce_nested(t):
    # Size-1 components remain unchanged. A component that cannot be reduced
    # within SIMD groups (here: an evaluated one) disables the reduction.
    Float = dr.value_t(t)
    always_reduces = dr.backend_v(t) != dr.JitBackend.Metal

    for op in (dr.ReduceOp.Add, dr.ReduceOp.Min, dr.ReduceOp.Max):
        for size in (1, 5, 33, 100):
            x = dr.arange(Float, size)
            y = dr.arange(Float, size) + 3
            dr.eval(x, y)

            v = t(x * 2, x * 3, 1)
            r, _ = dr.simd_reduce(op, v)
            assert dr.width(r.x) == dr.width(r.y) and dr.width(r.z) == 1
            if always_reduces and size > 1:
                assert dr.width(r.x) < size
            assert dr.allclose(dr.reduce(op, r, axis=1), dr.reduce(op, v, axis=1))

            v = t(x * 2, y, 1)
            r, _ = dr.simd_reduce(op, v)
            assert dr.width(r.x) == dr.width(r.y) == size

            # PyTrees with a block size, including non-array leaves
            if size % 4 == 0:
                (rx, ry, n), rem = dr.simd_reduce(op, (x * 2, x * 3, 'a'), 4)
                assert n == 'a'
                assert dr.width(rx) == dr.width(ry) == size * rem // 4
                assert dr.allclose(dr.block_reduce(op, rx, rem),
                                   dr.block_reduce(op, x * 2, 4))
                assert dr.allclose(dr.block_reduce(op, ry, rem),
                                   dr.block_reduce(op, x * 3, 4))

                (rx, ry), rem = dr.simd_reduce(op, (x * 2, y), 4)
                assert rem == 4 and dr.width(rx) == dr.width(ry) == size

    # Non-JIT arrays cannot share the block size of the JIT arrays
    with pytest.raises(RuntimeError):
        dr.simd_reduce(dr.ReduceOp.Add, (x, dr.scalar.ArrayXf(1, 2)))


@pytest.test_arrays('tensor, jit, float32')
def test40_simd_reduce_tensor(t):
    Float = dr.array_t(t)

    for cols in (1, 7, 12, 100, 128):
        x = t(dr.arange(Float, 16 * cols), shape=(16, cols))
        y = dr.square(x)
        r, rem = dr.simd_reduce(dr.ReduceOp.Add, dr.square(x))
        dr.eval(y)

        assert r.shape == (16, rem)
        block = cols // rem
        assert block & (block - 1) == 0
        assert dr.allclose(dr.sum(r, axis=1), dr.sum(y, axis=1))
        assert dr.allclose(dr.sum(r), dr.sum(y))

    with pytest.raises(RuntimeError, match="must divide"):
        dr.simd_reduce(dr.ReduceOp.Add, t(dr.arange(Float, 12), shape=(2, 6)), 4)

    with pytest.raises(RuntimeError) as e:
        dr.simd_reduce(dr.ReduceOp.Add, [t(dr.arange(Float, 12), shape=(2, 6))])
    assert "top-level" in str(e.value.__cause__)


@pytest.test_arrays('shape=(3, *), jit, is_diff, float32')
def test41_simd_reduce_ad(t):
    # Compare derivatives against dr.block_reduce()
    Float = dr.value_t(t)
    for op in (dr.ReduceOp.Add, dr.ReduceOp.Mul, dr.ReduceOp.Max):
        grads = []
        for simd in (True, False):
            x = dr.arange(Float, 128) % 5 + 1
            dr.enable_grad(x)
            v = t(x * 2, x * 3, dr.detach(x) * 4)

            if simd:
                r, rem = dr.simd_reduce(op, v, 32)
                assert dr.width(r.x) == dr.width(r.y) == dr.width(r.z)
                r = dr.block_reduce(op, r, rem)
            else:
                r = dr.block_reduce(op, v, 32)

            dr.backward(dr.sum(r.x + r.y + r.z, axis=None))
            grads.append(dr.grad(x))

        assert dr.allclose(grads[0], grads[1])


@pytest.test_arrays('shape=(*), jit, float32')
def test42_simd_mode(t):
    # mode="simd" must match the default strategy for all axis combinations
    m = sys.modules[t.__module__]
    x = dr.arange(t, 96) % 7 + 1

    for f in (dr.sum, dr.prod, dr.min, dr.max, dr.mean):
        assert dr.allclose(f(x * 2, mode="simd"), f(x * 2))

        v = m.Array3f(x, x * 2, 1)
        for axis in (0, 1, None):
            assert dr.allclose(f(v * 2, axis=axis, mode="simd"),
                               f(v * 2, axis=axis))

        tx = m.TensorXf(x, shape=(4, 24))
        for axis in (0, 1, -1, (0, 1), None):
            assert dr.allclose(f(tx * 2, axis=axis, mode="simd"),
                               f(tx * 2, axis=axis))

    for op in (dr.ReduceOp.Add, dr.ReduceOp.Max):
        for block_size in (2, 12, 48):
            assert dr.allclose(dr.block_reduce(op, x * 2, block_size, mode="simd"),
                               dr.block_reduce(op, x * 2, block_size))
    assert dr.allclose(dr.block_sum(x * 2, 12, mode="simd"), dr.block_sum(x * 2, 12))


# The tests below check that dr.all()/dr.any() neither modify nor read past
# zero-copy mapped NumPy arrays: the boolean block reduction processes 4 bytes
# at a time and used to pad its input in place.

_PROT_NONE = 0  # Not exported by every Python version's mmap module.
_PROT_READ = 1

# All residues modulo 4, multiple words, page-straddling and multi-block sizes
_MAPPED_SIZES = [1, 2, 3, 4, 13, 4099, 100003]

if sys.platform == 'linux':
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

# Mappings stay alive until interpreter exit: NumPy views hold buffer exports
# that prevent closing them, and Dr.Jit may still reference the memory.
_mappings = []


def _bool_patterns(n):
    """Yields inputs for which dr.all()/dr.any() are true and false."""
    import numpy as np
    ones = np.ones(n, dtype=np.bool_)
    zeros = np.zeros(n, dtype=np.bool_)
    last_false = ones.copy()
    last_false[-1] = False
    last_true = zeros.copy()
    last_true[-1] = True
    yield ones
    yield zeros
    yield last_false
    yield last_true


def _check_all_any(x, values):
    assert bool(dr.all(x)) == bool(values.all())
    assert bool(dr.any(x)) == bool(values.any())


def _guarded_bool_array(n, prot):
    """Returns a bool array of size 'n' that ends right before a 'prot' page."""
    import numpy as np
    page = mmap.PAGESIZE
    npages = (n + page - 1) // page
    mm = mmap.mmap(-1, (npages + 1) * page)
    _mappings.append(mm)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    if _LIBC.mprotect(base + npages * page, page, prot) != 0:
        raise OSError(ctypes.get_errno(), 'mprotect failed')
    return np.frombuffer(mm, dtype=np.bool_, count=n,
                         offset=npages * page - n)


@pytest.mark.skipif(not dr.has_backend(dr.JitBackend.LLVM),
                    reason='LLVM backend unavailable')
@pytest.mark.parametrize('n', _MAPPED_SIZES)
@pytest.mark.parametrize('offset', [0, 1, 2, 3])
def test43_all_any_mapped_slice(n, offset):
    # The array is a view into a larger buffer: the reduction must neither
    # change the surrounding bytes nor let them affect the result.
    np = pytest.importorskip('numpy')
    for values in _bool_patterns(n):
        for fill in (False, True):
            buf = np.full(offset + n + 8, fill, dtype=np.bool_)
            buf[offset:offset + n] = values
            before = buf.copy()
            _check_all_any(dr.llvm.Bool(buf[offset:offset + n]), values)
            np.testing.assert_array_equal(buf, before)


@pytest.mark.skipif(sys.platform != 'linux', reason='uses mmap/mprotect')
@pytest.mark.skipif(not dr.has_backend(dr.JitBackend.LLVM),
                    reason='LLVM backend unavailable')
@pytest.mark.parametrize('n', _MAPPED_SIZES)
@pytest.mark.parametrize('prot', [_PROT_NONE, _PROT_READ],
                         ids=['prot_none', 'prot_read'])
def test44_all_any_mapped_guard_page(n, prot):
    # The array ends right before an inaccessible or read-only page. It is
    # passed to dr.all()/dr.any() directly, so no kernel reads it first.
    pytest.importorskip('numpy')
    buf = _guarded_bool_array(n, prot)
    for values in _bool_patterns(n):
        buf[:] = values
        _check_all_any(dr.llvm.Bool(buf), values)


@pytest.mark.skipif(not dr.has_backend(dr.JitBackend.LLVM),
                    reason='LLVM backend unavailable')
@pytest.mark.parametrize('n', [5, 13, 1001])
@pytest.mark.parametrize('fill', [False, True])
def test45_all_any_mapped_frozen_replay(n, fill):
    # A frozen function replays the recorded reduction directly on new
    # inputs, which must not pad a mapped array in place either.
    np = pytest.importorskip('numpy')

    @dr.freeze
    def reduce(x):
        return dr.any(x), dr.all(x)

    # Record with an array allocated by Dr.Jit (which needs no copy)
    recorded = dr.arange(dr.llvm.UInt32, 8) < 4
    dr.eval(recorded)
    any_, all_ = reduce(recorded)
    assert bool(any_) and not bool(all_)

    for values in _bool_patterns(n):
        buf = np.full(n + 8, fill, dtype=np.bool_)
        buf[:n] = values
        before = buf.copy()
        any_, all_ = reduce(dr.llvm.Bool(buf[:n]))
        assert bool(any_) == bool(values.any())
        assert bool(all_) == bool(values.all())
        np.testing.assert_array_equal(buf, before)

    # Every call above replayed the original recording
    assert reduce.n_recordings == 1
