import drjit as dr
import pytest
import subprocess
import sys

# Test the default ``Array()`` initialization for every Dr.Jit type
@pytest.test_arrays()
def test01_init_default(t):
    if dr.is_dynamic_v(t):
        s = '[]'
    else:
        if dr.is_complex_v(t) or dr.is_quaternion_v(t):
            s = '0'
        else:
            s = 'False' if dr.is_mask_v(t) else '0'

            def recurse(curr_t, curr_size, s_in, depth):
                if dr.depth_v(curr_t) == 1:
                    return '[' + ', '.join([s_in]*curr_size) + ']'

                next_t = dr.value_t(curr_t)
                next_size = dr.size_v(next_t)
                s = recurse(next_t, next_size, s_in, depth + 1)

                indent = ''.join([' '] * depth)
                s = '[' + (',\n ' + indent).join([s]*curr_size) + ']'

                return s

            size = dr.size_v(t)
            s = recurse(t, size, s, 0)

    assert str(t()) == s


# Test broadcasting from a constant, i.e., ``Array(1)``
@pytest.test_arrays('-tensor, -bool, -shape=()')
def test02_init_broadcast(t):
    size = dr.size_v(t)
    if size < 0:
        size = 1

    if dr.is_matrix_v(t):
        depth = dr.depth_v(t)
        if (depth == 3 and dr.is_jit_v(t)) or depth < 3:
            s = '[[' + '],\n ['.join([', '.join(['1' if i == j else '0' for i in range(size)]) for j in range(size)]) + ']]'
        else:
            inner_most_size = size
            curr_t = t
            while dr.is_array_v(curr_t):
                curr_size = dr.size_v(curr_t)
                if curr_size > 0:
                    inner_most_size = curr_size
                curr_t = dr.value_t(curr_t)

            s = (
                '[[' +
                '],\n ['.join(
                    [',\n  '.join(
                        [
                            '[' + ', '.join(['1' for _ in range(inner_most_size)]) + ']' if i == j else
                            '[' + ', '.join(['0' for _ in range(inner_most_size)]) + ']'
                            for i in range(size)
                        ])
                        for j in range(size)
                    ]) +
                ']]'
            )

    elif dr.is_vector_v(t):
        def recurse(curr_t, curr_size, s_in, depth):
            if dr.depth_v(curr_t) == 1 and curr_size != -1:
                return '[' + ', '.join([s_in]*curr_size) + ']'
            if dr.depth_v(curr_t) == 2 and dr.is_dynamic_v(dr.value_t(t)):
                return '[' + ', '.join([s_in]*curr_size) + ']'

            next_t = dr.value_t(curr_t)
            next_size = dr.size_v(next_t)
            s = recurse(next_t, next_size, s_in, depth + 1)

            indent = ''.join([' '] * depth)
            s = '[' + (',\n ' + indent).join([s]*curr_size) + ']'

            return s

        s = recurse(t, size, '1', 0)
    else:
        s = '1'

    if dr.is_jit_v(t):
        s = '[' + '\n '.join(s.split('\n')) + ']'

    assert str(t(1)) == s

    # Test copy constructor
    assert str(t(t(1))) == s


# Test array initialization from a list of arguments (explicit, list, tuple, iterable)
@pytest.test_arrays('-tensor')
def test03_init_list(t):
    with pytest.raises(TypeError, match='Unknown keyword argument'):
        t(hello='world')

    value = False if dr.is_mask_v(t) else 0

    size = dr.size_v(t)
    if size >= 0 or size == dr.Dynamic:
        if size == dr.Dynamic:
            size = 5
        else:
            msg = rf'Input has the wrong size \(expected {size} elements, got {size+1}\).'
            with pytest.raises(TypeError, match=msg):
                t(*([value] * (size + 1)))
            with pytest.raises(TypeError, match=msg):
                t([value] * (size + 1))
            with pytest.raises(TypeError, match=msg):
                t(tuple([value] * (size + 1)))
            with pytest.raises(TypeError, match=msg):
                t((value for i in range(size + 1)))

        class my_list(list):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

        # Explicit
        v1 = t(*([value] * size))

        # List
        v2 = t([value] * size)

        # Tuple
        v3 = t(tuple([value] * size))

        # Sequence
        v4 = t(my_list(value for i in range(size)))

        # Iterator
        v5 = t((value for i in range(size)))

        # Explicit, from elements of another array
        v6 = t(*[v1[i] for i in range(len(v1))])

        s = str(value)

        def recurse(curr_t, curr_size, s_in, depth):
            if dr.depth_v(curr_t) == 1 and curr_size != -1:
                return '[' + ', '.join([s_in]*curr_size) + ']'
            if dr.depth_v(curr_t) == 2 and dr.is_dynamic_v(dr.value_t(t)):
                return '[' + ', '.join([s_in]*curr_size) + ']'

            next_t = dr.value_t(curr_t)
            next_size = dr.size_v(next_t)
            s = recurse(next_t, next_size, s_in, depth + 1)

            indent = ''.join([' '] * depth)
            s = '[' + (',\n ' + indent).join([s]*curr_size) + ']'

            return s

        if not (dr.is_complex_v(t) or dr.is_quaternion_v(t)):
            s = recurse(t, size, s, 1 if dr.is_dynamic_v(t) else 0)
        if dr.is_dynamic_v(t) and dr.depth_v(t) > 1:
            s = '[' + s + ']'
        s = '[]' if dr.size_v(t) == 0 else s


        assert str(v1) == s
        assert str(v2) == s
        assert str(v3) == s
        assert str(v4) == s
        assert str(v5) == s
        assert str(v6) == s

        if size > 1:
            msg_1 = r'Could not construct from sequence \(invalid type in input\).'
            msg_2 = 'Item assignment failed.'
            msg = '(' + msg_1 + '|' + msg_2 + ')'
            with pytest.raises(TypeError, match=msg):
                t(*([None] * size))
            with pytest.raises(TypeError, match=msg):
                t([None] * size)
            with pytest.raises(TypeError, match=msg):
                t(tuple([None] * size))
            with pytest.raises(TypeError, match=msg):
                t((None for i in range(size)))


# Test initialization+stringification of arrays with diff. # of components
@pytest.test_arrays('vector, int, shape=(3, *)')
def test04_init_ragged(t):
    assert str(t(1, [2, 3], 4)) == '[[1, 2, 4],\n [1, 3, 4]]'
    assert str(t([1, 5, 6], [2, 3], 4)) == '[ragged array]'


# Test literal initialization
@pytest.test_arrays('float32, shape=(*), jit')
def test05_literal(t, drjit_verbose, capsys):
    v = t(123)
    assert " = 123" in capsys.readouterr().out
    v[0] = 124
    assert "jit_poke" in capsys.readouterr().out


# Test efficient initialization from lists/tuples/sequences
@pytest.test_arrays('float32, shape=(*), jit')
def test06_literal(t, drjit_verbose, capsys):
    t(123, 234)
    assert "jit_var_mem_copy" in capsys.readouterr().out
    t([123, 234])
    assert "jit_var_mem_copy" in capsys.readouterr().out
    t(range(10))
    assert "jit_var_mem_copy" in capsys.readouterr().out


# Test dr.zeros (1)
@pytest.test_arrays('float32, shape=(*)')
def test07_zeros(t, drjit_verbose, capsys):
    is_jit = "jit" in t.__meta__
    v = dr.zeros(t)
    v2 = dr.zeros_like(v)
    assert len(v) == 1 and v[0] == 0
    assert len(v2) == 1 and v[0] == 0
    assert not is_jit or " = 0" in capsys.readouterr().out

    v = dr.zeros(t, 100)
    assert len(v) == 100 and v[0] == 0
    assert not is_jit or "[100] = 0" in capsys.readouterr().out

    v = dr.zeros(t, [100])
    assert len(v) == 100 and v[0] == 0
    assert not is_jit or "[100] = 0" in capsys.readouterr().out

    with pytest.raises(RuntimeError, match='the provided "shape" and "dtype" parameters are incompatible.'):
        v = dr.zeros(t, (100, 200))

    assert type(dr.zeros_like(0)) is int
    assert type(dr.zeros_like(0.0)) is float
    assert dr.zeros_like(0) == 0

# Test dr.zeros (2)
@pytest.test_arrays('float32, shape=(3, *)')
def test08_zeros_3d(t, drjit_verbose, capsys):
    is_jit = "jit" in t.__meta__
    v = dr.zeros(t)
    assert len(v) == 3 and len(v[1]) == 1 and v[0][0] == 0
    v2 = dr.zeros_like(v)
    assert len(v2) == 3 and len(v2[1]) == 1 and v2[0][0] == 0

    v = dr.zeros(t, 100)
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 0
    assert not is_jit or "[100] = 0" in capsys.readouterr().out

    v = dr.zeros(t, (3, 100))
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 0
    assert not is_jit or "[100] = 0" in capsys.readouterr().out

    with pytest.raises(RuntimeError, match='the provided "shape" and "dtype" parameters are incompatible.'):
        v = dr.zeros(t, (100, 3))


# Test dr.zeros (3)
@pytest.test_arrays('float32, shape=(*, *)')
def test09_zeros_nd(t, drjit_verbose, capsys):
    is_jit = "jit" in t.__meta__
    v = dr.zeros(t)
    assert len(v) == 1 and len(v[1]) == 1 and v[0][0] == 0

    v = dr.zeros(t, 100)
    assert len(v) == 1 and len(v[1]) == 100 and v[0][0] == 0
    assert not is_jit or "[100] = 0" in capsys.readouterr().out

    v = dr.zeros(t, (3, 100))
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 0
    assert not is_jit or "[100] = 0" in capsys.readouterr().out


# Test dr.zeros (4)
@pytest.test_arrays('float32, matrix, shape=(3, 3, *)')
def test10_zeros_matrix(t):
    v = dr.zeros(t)
    assert len(v) == 3 and len(v[1]) == 3 and len(v[1][1]) == 1 and v[1][1][0] == 0
    v = dr.zeros(t, 100)
    assert len(v) == 3 and len(v[1]) == 3 and len(v[1][1]) == 100 and v[1][1][1] == 0
    v = dr.zeros(t, (3, 3, 100))
    assert len(v) == 3 and len(v[1]) == 3 and len(v[1][1]) == 100 and v[1][1][1] == 0
    with pytest.raises(RuntimeError, match='the provided "shape" and "dtype" parameters are incompatible.'):
        v = dr.zeros(t, (3, 4, 100))


# Test dr.zeros (5)
@pytest.test_arrays('float32, shape=(*)')
def test11_zeros_struct(t):
    class Q:
        DRJIT_STRUCT = { 'a': t }

    is_jit = "jit" in t.__meta__
    v = dr.zeros(Q)
    assert type(v) is Q and type(v.a) is t and len(v.a) == 1 and v.a[0] == 0
    v = dr.zeros(Q, 100)
    assert type(v) is Q and type(v.a) is t and len(v.a) == 100 and v.a[0] == 0


# Test dr.zeros (t)
def test12_zeros_simple():
    v = dr.zeros(float)
    assert type(v) is float and v == 0
    v = dr.zeros(int)
    assert type(v) is int and v == 0


# Test dr.empty
@pytest.test_arrays('float32, shape=(*)')
def test13_empty(t, drjit_verbose, capsys):
    is_jit = "jit" in t.__meta__
    v = dr.empty(t)
    assert len(v) == 1
    assert not is_jit or "jit_var_new" in capsys.readouterr().out

    v = dr.empty(t, 100)
    assert len(v) == 100
    assert not is_jit or "jit_var_new" in capsys.readouterr().out

    v = dr.empty(t, [100])
    assert len(v) == 100
    assert not is_jit or "jit_var_new" in capsys.readouterr().out

    with pytest.raises(RuntimeError, match='the provided "shape" and "dtype" parameters are incompatible.'):
        v = dr.empty(t, [100, 200])


# Test dr.full (2)
@pytest.test_arrays('float32, shape=(3, *)')
def test14_zeros_3d(t, drjit_verbose, capsys):
    is_jit = "jit" in t.__meta__
    v = dr.full(t, 5)
    assert len(v) == 3 and len(v[1]) == 1 and v[0][0] == 5
    assert v.state == dr.VarState.Literal

    v = dr.full(t, 5, 100)
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 5
    assert not is_jit or "[100] = 5" in capsys.readouterr().out
    assert v.state == dr.VarState.Literal

    v = dr.full(dtype=t, value=5, shape=(3, 100))
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 5
    assert not is_jit or "[100] = 5" in capsys.readouterr().out
    assert v.state == dr.VarState.Literal

    with pytest.raises(RuntimeError, match='the provided "shape" and "dtype" parameters are incompatible.'):
        v = dr.full(t, 5, (100, 3))


# Test dr.full with a per-component tuple/list value
@pytest.test_arrays('float32, shape=(3, *)')
def test14b_full_sequence(t):
    for seq in ((1, 2, 3), [1, 2, 3]):
        v = dr.full(t, seq, 4)
        assert len(v) == 3 and len(v[0]) == 4
        assert v[0][0] == 1 and v[1][0] == 2 and v[2][0] == 3

    # Length mismatch is reported
    with pytest.raises(RuntimeError):
        dr.full(t, (1, 2), 4)


@pytest.test_arrays('shape=(*), -bool')
def test15_arange(t):
    assert dr.all(dr.arange(t, 5) == t(0, 1, 2, 3, 4))

    if dr.is_signed_v(t):
        assert dr.all(dr.arange(t, -2, 5, 2) == t(-2, 0, 2, 4))
        assert dr.all(dr.arange(t, start=-2, stop=5, step=2) == t(-2, 0, 2, 4))


@pytest.test_arrays('shape=(*), -bool, float, -float16')
def test16_linspace(t):
    assert dr.allclose(dr.linspace(t, -2, 4, 4), t(-2, 0, 2, 4))
    assert dr.allclose(dr.linspace(t, start=-2, stop=5, num=4), t(-2, 1/3, 8/3, 5))
    assert dr.allclose(dr.linspace(t, start=-2, stop=4, num=4, endpoint=False), t(-2, -0.5, 1, 2.5))


@pytest.test_arrays('shape=(*), uint32')
def test17_repr_long_1(t):
  assert repr(t(range(1000))) == '[0, 1, 2, .. 994 skipped .., 997, 998, 999]'


@pytest.test_arrays('shape=(1, *), uint32')
def test18_repr_long_2(t):
  assert repr(t([range(1000)])) == '[[0],\n [1],\n [2],\n .. 994 skipped ..,\n [997],\n [998],\n [999]]'


@pytest.test_packages()
def test19_shape_vectorized(p):
    if 'scalar' in p.__name__:
        assert dr.shape(p.Array0f()) == (0,) and p.Array0f().shape == (0,)
        assert dr.shape(p.Array2f()) == (2,) and p.Array2f().shape == (2,)
        assert dr.shape(p.Matrix3f()) == (3, 3) and p.Matrix3f().shape == (3, 3)
        assert dr.shape(p.ArrayXf(1, 2, 3)) == (3,) and p.ArrayXf(1, 2, 3).shape == (3,)
        assert p.ArrayXf().ndim == 1
    else:
        v = p.Float([1,2,3,4,5])
        assert dr.shape(p.Array0f()) == (0, 0) and p.Array0f().shape == (0, 0)
        assert dr.shape(p.Array2f()) == (2, 0) and p.Array2f().shape == (2, 0)
        assert dr.shape(p.Matrix3f()) == (3, 3, 0) and p.Matrix3f().shape == (3, 3, 0)
        assert dr.shape(p.Matrix3f(v)) == (3, 3, 5) and p.Matrix3f(v).shape == (3, 3, 5)
        assert dr.shape(p.ArrayXf(1, 2, 3)) == (3, 1) and p.ArrayXf(1, 2, 3).shape == (3, 1)
        assert dr.shape(p.ArrayXf(1, v, 3)) == (3, 5) and p.ArrayXf(1, v, 3).shape == (3, 5)
        with pytest.raises(RuntimeError, match="ragged"):
            assert dr.shape(p.ArrayXf([1, 2], v, 3)) is None
        with pytest.raises(RuntimeError, match="ragged"):
            assert p.ArrayXf([1, 2], v, 3).shape is None
        with pytest.raises(RuntimeError, match="ragged"):
            assert dr.shape(p.Array2f([1, 2], [])) is None
        with pytest.raises(RuntimeError, match="ragged"):
            assert p.Array2f([1, 2], []).shape is None
        assert p.ArrayXf().ndim == 2

def test20_shape_other():
    assert dr.shape(0) == ()
    assert dr.shape([]) == (0,)
    assert dr.shape([1]) == (1,)
    assert dr.shape([1, 2]) == (2,)
    assert dr.shape([[1, 2], [3, 4]]) == (2, 2)
    assert dr.shape([[1, 2, 5], [3, 4, 5]]) == (2, 3)
    assert dr.shape([[[1], [2], [5]], [[3], [4], [5]]]) == (2, 3, 1)
    assert dr.shape((dr.scalar.Array3f(), dr.scalar.Array3f())) == (2, 3)

    # Ragged
    with pytest.raises(RuntimeError, match="ragged"):
        assert dr.shape([[1, 2, 5], [3, 4]]) is None
    with pytest.raises(RuntimeError, match="ragged"):
        assert dr.shape([[1, 2], [3, 4, 5]]) is None
    with pytest.raises(RuntimeError, match="ragged"):
        assert dr.shape([[1, 2], 1]) is None
    with pytest.raises(RuntimeError, match="ragged"):
        assert dr.shape([1, [1, 2]]) is None
    with pytest.raises(RuntimeError, match="ragged"):
        assert dr.shape((dr.scalar.Array2f(), dr.scalar.Array3f())) is None


@pytest.test_arrays('matrix, -jit, float32')
def test21_stringify_matrix_scalar(t):
    if dr.depth_v(t) > 2:
        return
    if dr.size_v(t) == 2:
        m = t([[1,2],[3,4]])
        ref = "[[1, 2],\n [3, 4]]"
    elif dr.size_v(t) == 3:
        m = t([[1,2,3],[4,5,6],[7,8,9]])
        ref = "[[1, 2, 3],\n [4, 5, 6],\n [7, 8, 9]]"
    elif dr.size_v(t) == 4:
        m = t([[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]])
        ref = "[[1, 2, 3, 4],\n [5, 6, 7, 8],\n " \
              "[9, 10, 11, 12],\n [13, 14, 15, 16]]"

    assert str(m) == ref

    try:
        import numpy as np
    except:
        return

    def simplify(s):
        s = s.replace(",", '')
        s = s.replace(' ', '')
        s = s.replace('\n', '')
        s = s.replace('.', '')
        return s

    assert simplify(str(np.array(m))) == simplify(ref)


@pytest.test_arrays('matrix, jit, float32')
def test22_stringify_matrix_vectorized(t):
    if dr.depth_v(t) > 3:
        return
    if dr.size_v(t) == 2:
        m = t([[1,2],[3,[4,-1]]])
        ref = "[[[1, 2],\n  [3, 4]],\n [[1, 2],\n  [3, -1]]]"
    elif dr.size_v(t) == 3:
        m = t([[1,2,3],[4,5,6],[7,8,[9, -1]]])
        ref = "[[[1, 2, 3],\n  [4, 5, 6],\n  [7, 8, 9]],\n" \
             " [[1, 2, 3],\n  [4, 5, 6],\n  [7, 8, -1]]]"
    elif dr.size_v(t) == 4:
        m = t([[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,[16, -1]]])
        ref = "[[[1, 2, 3, 4],\n  [5, 6, 7, 8],\n  [9, 10, 11, 12],\n" \
              "  [13, 14, 15, 16]],\n [[1, 2, 3, 4],\n  [5, 6, 7, 8],\n" \
              "  [9, 10, 11, 12],\n  [13, 14, 15, -1]]]"

    assert str(m) == ref

    try:
        import numpy as np
        m = np.array(m)
        m = np.moveaxis(m, -1, 0)
    except:
        return

    def simplify(s):
        s = s.replace(",", '')
        s = s.replace(' ', '')
        s = s.replace('\n', '')
        s = s.replace('.', '')
        return s

    assert simplify(str(m)) == simplify(ref)


@pytest.test_arrays('float32, shape=(3, *)')
def test23_init_from_ndarray_various_cases(t):
    np = pytest.importorskip("numpy")

    v = t(np.array([1, 2, 3], dtype=np.float32))
    assert dr.all(v == t(1, 2, 3))

    v = t(np.array([[1], [2], [3]], dtype=np.float32))
    assert dr.all(v == t(1, 2, 3))

    a = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32, order='F')
    v = t(a)
    assert dr.all(v == t([1, 2], [3, 4], [5, 6]), axis=None)
    a[0] = 5 # Gather made a copy, comparison still holds
    assert dr.all(v == t([1, 2], [3, 4], [5, 6]), axis=None)

    # Implicit conversion
    v = t(np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32, order='C'))
    assert dr.all(v == t([1, 2], [3, 4], [5, 6]), axis=None)

    a = np.array([1, 2, 3], dtype=np.float32)
    tv = dr.value_t(t)
    v = tv(a)
    assert dr.all(v == [1, 2, 3])

    if dr.backend_v(t) not in (dr.JitBackend.CUDA, dr.JitBackend.Metal):
        a[1] = 5 # Should affect 'v' as well
        assert dr.any(v != [1, 2, 3])
        assert dr.all(v == [1, 5, 3])

    # Once more, with an implicit conversion
    a = np.array([1, 2, 3], dtype=np.float64)
    tv = dr.value_t(t)
    v = tv(a)
    assert dr.all(v == [1, 2, 3])
    a[1] = 5 # This time, 'v' should be unaffected
    assert dr.all(v == [1, 2, 3])

    # Ndim = 0 ndarray construction should be same as scalar
    v = t(np.array(1))
    assert dr.all(v == t(1))

    msg = r"Unable to initialize from an array of type 'ndarray'. The input " \
        r"should have the following configuration for this to succeed: " \
        r"ndim=2, shape=\(3, \*\), dtype=float32, order='C'."

    with pytest.raises(TypeError, match=msg):
        v = t(np.array([[1, 2], [3, 4], [5, 6], [7, 8]]))


@pytest.test_arrays('tensor, float32')
def test24_init_tensor_from_ndarray(t):
    np = pytest.importorskip("numpy")

    v = t(np.array(1, dtype=np.float32))
    assert v.shape == () and v.array[0] == 1

    v = t(np.array([1], dtype=np.float32))
    assert v.shape == (1,) and v.array[0] == 1

    a = np.array([1, 2], dtype=np.float32)
    v = t(a)
    assert v.shape == (2,) and dr.all(v.array == (1, 2))
    if dr.is_jit_v(t) and dr.backend_v(t) not in (dr.JitBackend.CUDA, dr.JitBackend.Metal):
        a[0] = 5
        assert dr.any(v.array != (1, 2)) and dr.all(v.array == (5, 2))

    a = np.array([1, 2], dtype=np.int32)
    v = t(a)
    assert v.shape == (2,) and dr.all(v.array == (1, 2))
    if dr.is_jit_v(t):
        a[0] = 5
        assert dr.any(v.array == (1, 2))

    a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    assert dr.all(t(a) == t([[1, 2, 3], [4, 5, 6]]), axis=None)

# Test dr.opaque
@pytest.test_arrays('float32, shape=(3, *)')
def test25_opaque_3d(t):
    is_jit = "jit" in t.__meta__
    v = dr.opaque(t, 5)
    assert len(v) == 3 and len(v[1]) == 1 and v[0][0] == 5
    assert v.state == dr.VarState.Evaluated

    v = dr.opaque(t, 5, 100)
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 5
    assert v.state == dr.VarState.Evaluated

    v = dr.opaque(dtype=t, value=5, shape=(3, 100))
    assert len(v) == 3 and len(v[1]) == 100 and v[0][0] == 5
    assert v.state == dr.VarState.Evaluated

    with pytest.raises(RuntimeError, match='the provided "shape" and "dtype" parameters are incompatible.'):
        v = dr.opaque(t, 5, (100, 3))


# Test dr.make_opaque()
@pytest.test_arrays('uint32, jit, shape=(*)')
def test26_make_opaque(t):
    a, b, c = t(3), t(3), t(3)
    assert a.index == b.index and a.index == c.index
    assert a.state == dr.VarState.Literal
    dr.make_opaque(b, c)
    for i in range(2):
        assert a.index != b.index and a.index != c.index and b.index != c.index
        assert a.state == dr.VarState.Literal
        assert b.state == dr.VarState.Evaluated
        dr.make_opaque(b, c)

    d = dr.arange(t, 5)
    assert d.state == dr.VarState.Unevaluated
    for i in range(2):
        dr.make_opaque(d)
        assert d.state == dr.VarState.Evaluated

# Test dr.zeros applied to a dataclass
@pytest.test_arrays('float32, shape=(*), jit')
def test27_zeros_dataclass(t):
    from dataclasses import dataclass

    @dataclass
    class Test:
        x: t = t(0)

    v = dr.zeros(Test, 10)
    assert isinstance(v, Test)
    assert isinstance(v.x, t)
    assert len(v.x) == 10


@pytest.test_arrays('float32, shape=(*), jit')
def test28_width(t):
    # dr.width only cares about Dr.Jit arrays
    assert dr.width([1,2,3,"hello"]) == 1
    assert dr.width(t()) == 0
    assert dr.width(t(1, 2)) == 2
    assert dr.width([t(1, 2), t(1)]) == 2
    with pytest.raises(RuntimeError, match='ragged'):
        dr.width([t(1, 2), t(2, 3, 3)])


@pytest.test_arrays('uint32, jit, shape=(*)')
def test29_bool_casts(t):
    Mask = dr.mask_t(t)

    assert dr.all(Mask(t([0, 1, 0, 3])) == [False, True, False, True])
    assert dr.all(t(Mask([False, True, False, True])) == [0, 1, 0, 1])


@pytest.mark.parametrize('reverse', [True, False])
@pytest.test_arrays('uint32, -is_diff, shape=(*), jit')
def test30_init_ad_from_non_ad_with_cast(t, reverse):
    mod = sys.modules[t.__module__]
    Float = mod.Float
    UInt32 = mod.UInt32
    Array3f = mod.Array3f
    Array3i = mod.Array3i
    TensorXf = mod.TensorXf
    TensorXi = mod.TensorXi

    def make_ad_types(output_tp, arg_tp):
        if not reverse: # Other way around
            output_tp = dr.diff_array_t(output_tp)
            arg_tp = dr.detached_t(arg_tp)
            return output_tp, arg_tp
        else:
            output_tp = dr.detached_t(output_tp)
            arg_tp = dr.diff_array_t(arg_tp)
            return output_tp, arg_tp

    # 1D
    Float, UInt32 = make_ad_types(Float, UInt32)
    assert Float.__module__ != UInt32.__module__
    casted = Float(UInt32([0, 1, 2, 3]))
    assert type(casted) == Float
    assert dr.all(casted == [0., 1., 2., 3.])

    # 2D
    Array3f, Array3i = make_ad_types(Array3f, Array3i)
    assert Array3f.__module__ != Array3i.__module__
    casted = Array3f(Array3i([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]))
    assert type(casted) == Array3f
    assert dr.all(casted == [[0., 1., 2., 3.], [4., 5., 6., 7.], [8., 9., 10., 11.]], axis=None)

    # Tensor
    TensorXf, TensorXi = make_ad_types(TensorXf, TensorXi)
    assert TensorXf.__module__ != TensorXi.__module__
    casted = TensorXf(TensorXi([[0, 1], [2, 3]]))
    assert type(casted) == TensorXf
    assert dr.all(casted == [[0, 1], [2, 3]], axis=None)


@pytest.test_arrays('float32, shape=(*, *), jit')
def test31_init_arrayx_from_tensor_and_ndarray(t):
    # Test initialization of ArrayXf from tensors
    np = pytest.importorskip("numpy")
    mod = sys.modules[t.__module__]
    TensorXf = mod.TensorXf

    x = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.float32)

    def check(result):
        assert len(result) == 2
        assert len(result[0]) == 5
        assert dr.all(result[0] == [1, 2, 3, 4, 5])
        assert dr.all(result[1] == [6, 7, 8, 9, 10])

    check(t(x))
    check(t(TensorXf(x)))


@pytest.test_arrays('float32, shape=(*), jit')
def test32_gpu_ndarray_is_copy(t):
    """GPU backends should copy ndarray data, not map it (bug A3/A5)."""
    import numpy as np
    if dr.backend_v(t) not in (dr.JitBackend.CUDA, dr.JitBackend.Metal):
        pytest.skip("GPU-only test")
    a = np.array([1, 2, 3], dtype=np.float32)
    v = t(a)
    a[0] = 999  # modify source
    assert v[0] == 1  # drjit array should be unchanged


# Test that dr.opaque() gives each array in a PyTree storage of its own
@pytest.test_arrays('float32, jit, shape=(*)')
def test33_opaque_pytree(t):
    Array3f = getattr(sys.modules[t.__module__], 'Array3f')

    a = t(1, 2, 3)
    b = dr.opaque(a)
    assert b.state == dr.VarState.Evaluated and dr.all(a == b)

    # The copy has separate storage
    dr.scatter(b, t(0), dr.uint32_array_t(t)(0))
    assert dr.all(a == [1, 2, 3]) and dr.all(b == [0, 2, 3])

    # Repeated and literal-valued entries are not aliased
    c = dr.opaque((a, a, Array3f(0, 1, 0)))
    indices = [c[0].index, c[1].index] + [c[2][i].index for i in range(3)]
    assert len(set(indices)) == 5
    assert all(v.state == dr.VarState.Evaluated for v in (c[0], c[1], c[2][0]))

    # Non-array leaves pass through, type objects are rejected
    assert dr.opaque({'x': None}) == {'x': None}
    with pytest.raises(RuntimeError, match='received a type object'):
        dr.opaque(t)

    if dr.is_diff_v(t):
        d = t(1, 2, 3)
        dr.enable_grad(d)
        dr.backward(dr.opaque(d))
        assert dr.all(dr.grad(d) == 1)


# Test which single-argument inputs broadcast, and which ones are unpacked
@pytest.test_arrays('float32, shape=(3, *), jit')
def test34_init_broadcast_vs_unpack(t):
    np = pytest.importorskip("numpy")
    mod = sys.modules[t.__module__]

    # A 1D array is replicated across all components, converting its element
    # type as needed. The decision only depends on the depth of the argument
    for arg in (mod.Float(1, 2, 3), mod.Float64(1, 2, 3), mod.Int(1, 2, 3)):
        v = t(arg)
        assert v.shape == (3, 3)
        assert dr.all(v == t([1, 2, 3], [1, 2, 3], [1, 2, 3]), axis=None)

    # Everything else is unpacked component by component: sequences,
    # ndarrays, and arrays of equal depth
    for arg in ([1, 2, 3], (1, 2, 3), np.array([1, 2, 3], dtype=np.float32),
                mod.Array3f64(1, 2, 3)):
        v = t(arg)
        assert dr.all(v == t(1, 2, 3), axis=None)


# Test 'flip_axes' when initializing from an ndarray
@pytest.test_arrays('float32, shape=(3, *), jit')
def test35_init_from_ndarray_flip_axes(t):
    np = pytest.importorskip("numpy")
    mod = sys.modules[t.__module__]

    a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    ref = t([1, 4], [2, 5], [3, 6])

    assert dr.all(t(a, flip_axes=True) == ref, axis=None)
    assert dr.all(t(a.T.copy()) == ref, axis=None)

    # The element type is converted just like everywhere else
    assert dr.all(mod.Array3f64(a, flip_axes=True) == ref, axis=None)
    assert dr.all(t(a.astype(np.float64), flip_axes=True) == ref, axis=None)

    # An input that omits the vectorized dimension stays acceptable
    assert dr.all(t(np.array([1, 2, 3], dtype=np.float32), flip_axes=True) ==
                  t(1, 2, 3), axis=None)
    assert dr.all(mod.Quaternion4f(np.array([1, 2, 3, 4], dtype=np.float32),
                                   flip_axes=True) ==
                  mod.Quaternion4f(1, 2, 3, 4), axis=None)

    m = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert dr.all(mod.Matrix4f(m, flip_axes=True) == mod.Matrix4f(m.T.copy()),
                  axis=None)

    # A source shape that does not match once transposed is rejected
    with pytest.raises(TypeError, match=r"shape=\(\*, 3\)"):
        t(a.T.copy(), flip_axes=True)

    # For complex arrays, 'flip_axes' refers to their interleaved storage
    # format and does not transpose the input
    c = mod.Complex2f(np.array((3+5j, 4+5j)))
    assert dr.all(c == mod.Complex2f((3, 4), (5, 5)), axis=None)

    # The number of entries is unrelated to the size of the complex axis
    c = mod.Complex2f(np.array((1+2j, 3+4j, 5+6j)))
    assert dr.all(c == mod.Complex2f((1, 3, 5), (2, 4, 6)), axis=None)


# Failure to load the binary extension should raise an informative 'ImportError'
def test36_import_error():
    code = f"""
import sys
sys.path = {sys.path!r}
sys.modules['drjit._drjit_ext'] = None # Causes the import to fail
try:
    import drjit
except ImportError as e:
    assert 'Could not import the Dr.Jit binary extension' in str(e)
    assert isinstance(e.__cause__, ImportError)
else:
    raise AssertionError('Import unexpectedly succeeded')
"""
    result = subprocess.run([sys.executable, '-c', code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
