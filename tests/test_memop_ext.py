import drjit as dr
import pytest
import sys


def get_pkg(t):
    with dr.detail.scoped_rtld_deepbind():
        m = pytest.importorskip("memop_ext")
    backend = dr.backend_v(t)
    if backend == dr.JitBackend.LLVM:
        return m.llvm
    elif backend == dr.JitBackend.CUDA:
        return m.cuda
    elif backend == dr.JitBackend.Metal:
        return m.metal


@pytest.test_arrays('float32,is_diff,shape=(*)')
@pytest.mark.parametrize('fn,packet', [('gather', False),
                                       ('packet_gather', True),
                                       ('packet_gather_dynamic', True)])
def test01_gather(t, fn, packet):
    pkg = get_pkg(t)
    UInt32 = sys.modules[t.__module__].UInt32
    index = UInt32(0, 2)
    source, source_r = dr.arange(t, 8) + 0.5, dr.arange(t, 8) + 0.5
    dr.enable_grad(source, source_r)

    if packet:
        a, b = getattr(pkg, fn)(source, index)
        r, r_ref = a + b, dr.gather(t, source_r, index * 2) + \
                          dr.gather(t, source_r, index * 2 + 1)
    else:
        r, r_ref = pkg.gather(source, index), dr.gather(t, source_r, index)

    dr.backward(dr.sum(r))
    dr.backward(dr.sum(r_ref))
    assert dr.allclose(r, r_ref)
    assert dr.allclose(dr.grad(source), dr.grad(source_r))


@pytest.skip_on(RuntimeError, "backend does not support the requested type of atomic reduction")
@pytest.test_arrays('float32,is_diff,shape=(*)')
@pytest.mark.parametrize('fn,packet', [('scatter', False),
                                       ('packet_scatter', True),
                                       ('packet_scatter3', True),
                                       ('packet_scatter_dynamic', True)])
def test02_scatter(t, fn, packet):
    pkg = get_pkg(t)
    UInt32 = sys.modules[t.__module__].UInt32
    target, target_r = dr.full(t, 1, 6), dr.full(t, 1, 6)
    acc = dr.zeros(t, 6)

    if packet:
        n = 3 if fn == 'packet_scatter3' else 2
        index = UInt32(0, 1)
        vals = [t(10, 20), t(30, 40), t(50, 60)][:n]
        vals_r = [t(10, 20), t(30, 40), t(50, 60)][:n]
        dr.enable_grad(target, target_r, *vals, *vals_r)
        r = getattr(pkg, fn)(target, *vals, index)
        for j, v_r in enumerate(vals_r):
            dr.scatter_reduce(dr.ReduceOp.Add, acc, v_r, index * n + j)
    else:
        index = UInt32(0, 5)
        vals, vals_r = [t(10, 20)], [t(10, 20)]
        dr.enable_grad(target, target_r, *vals, *vals_r)
        r = pkg.scatter(target, vals[0], index)
        dr.scatter_reduce(dr.ReduceOp.Add, acc, vals_r[0], index)

    r_ref = target_r + acc
    dr.backward(dr.sum(r))
    dr.backward(dr.sum(r_ref))
    assert dr.allclose(r, r_ref)
    assert dr.allclose(dr.grad(target), dr.grad(target_r))
    for v, v_r in zip(vals, vals_r):
        assert dr.allclose(dr.grad(v), dr.grad(v_r))


def test03_packet_scatter_ptr():
    with dr.detail.scoped_rtld_deepbind():
        pkg = pytest.importorskip("memop_ext")

    result = pkg.packet_scatter_ptr()

    assert list(result) == [0, 0, 0, 1, 2, 3]


def test04_nested_packet_scatter_ptr():
    with dr.detail.scoped_rtld_deepbind():
        pkg = pytest.importorskip("memop_ext")

    result = pkg.nested_packet_scatter_ptr()

    assert list(result) == [
        1, 5, 9, 13,
        2, 6, 10, 14,
        3, 7, 11, 15,
        4, 8, 12, 16,
    ]


def test05_deep_nested_packet_scatter_ptr():
    with dr.detail.scoped_rtld_deepbind():
        pkg = pytest.importorskip("memop_ext")

    result = pkg.deep_nested_packet_scatter_ptr()

    assert list(result) == list(range(1, 17))


def test06_nested_dynamic_scatter_ptr():
    with dr.detail.scoped_rtld_deepbind():
        pkg = pytest.importorskip("memop_ext")

    result = pkg.nested_dynamic_scatter_ptr()

    assert list(result) == [1, 2, 3, 4, 5, 6]


@pytest.test_arrays('float32,is_diff,shape=(*)')
def test07_packet_scatter_assign(t):
    pkg = get_pkg(t)
    UInt32 = sys.modules[t.__module__].UInt32
    target = dr.zeros(t, 4)
    index = UInt32(0, 1)

    result = pkg.packet_scatter_assign(target, t(10, 20), t(30, 40), index)

    assert dr.allclose(result, t(10, 30, 20, 40))


def test08_nested_packet_scatter_add_ptr():
    with dr.detail.scoped_rtld_deepbind():
        pkg = pytest.importorskip("memop_ext")

    result = pkg.nested_packet_scatter_add_ptr()

    assert list(result) == [
        3, 11, 19, 27,
        5, 13, 21, 29,
        7, 15, 23, 31,
        9, 17, 25, 33,
    ]


def test09_deep_nested_packet_scatter_max_ptr():
    with dr.detail.scoped_rtld_deepbind():
        pkg = pytest.importorskip("memop_ext")

    result = pkg.deep_nested_packet_scatter_max_ptr()

    assert list(result) == [max(8, i) for i in range(1, 17)]
