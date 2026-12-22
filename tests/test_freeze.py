import drjit as dr
from drjit.opt import Adam, SGD, RMSProp
import pytest
from math import ceil
from dataclasses import dataclass
import sys

def skip_if_coopvec_not_supported(t):
    backend = dr.backend_v(t)
    if backend == dr.JitBackend.Metal:
        pytest.skip("Metal does not support cooperative vectors")
    elif backend == dr.JitBackend.CUDA:
        if dr.detail.cuda_version() < (12, 8):
            pytest.skip("CUDA driver does not support cooperative vectors (Driver R570) or later is required")
    elif backend == dr.JitBackend.LLVM:
        if dr.detail.llvm_version() < (17, 0):
            pytest.skip(f"LLVM version {dr.detail.llvm_version()} does not support"
                        " cooperative vectors, LLVM 17.0 or later is required")

def get_single_entry(x):
    tp = type(x)
    result = x
    shape = dr.shape(x)
    if len(shape) == 2:
        result = result[shape[0] - 1]
    if len(shape) == 3:
        result = result[shape[0] - 1][shape[1] - 1]
    return result


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test01_basic(t, auto_opaque):
    """
    Tests a very basic frozen function, adding two integers x, y.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return x + y

    i0 = t(0, 1, 2)
    i1 = t(2, 1, 0)

    o0 = func(i0, i1)
    assert dr.all(t(2, 2, 2) == o0)

    i0 = t(1, 2, 3)
    i1 = t(3, 2, 1)

    o0 = func(i0, i1)
    assert dr.all(t(4, 4, 4) == o0)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test02_flush_kernel_cache(t, auto_opaque):
    """
    Tests that flushing the kernel between recording and replaying a frozen
    function causes the function to be re-traced.
    """

    def func(x, y):
        return x + y

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    x = t(0, 1, 2)
    y = t(2, 1, 0)

    res = frozen(x, y)
    ref = func(x, y)
    assert dr.all(res == ref)

    dr.flush_kernel_cache()

    x = t(1, 2, 3)
    y = t(3, 2, 1)

    # Flushing the kernel cache should force a re-trace
    res = frozen(x, y)
    ref = func(x, y)
    assert dr.all(res == ref)
    assert frozen.n_recordings == 2


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test03_output_tuple(t, auto_opaque):
    """
    Tests that returning tuples from frozen functions is possible.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return (x + y, x * y)

    i0 = t(0, 1, 2)
    i1 = t(2, 1, 0)

    (o0, o1) = func(i0, i1)
    assert dr.all(t(2, 2, 2) == o0)
    assert dr.all(t(0, 1, 0) == o1)

    i0 = t(1, 2, 3)
    i1 = t(3, 2, 1)

    (o0, o1) = func(i0, i1)
    assert dr.all(t(4, 4, 4) == o0)
    assert dr.all(t(3, 4, 3) == o1)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test04_output_list(t, auto_opaque):
    """
    Tests that returning lists from forzen functions is possible.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return [x + y, x * y]

    i0 = t(0, 1, 2)
    i1 = t(2, 1, 0)

    [o0, o1] = func(i0, i1)
    assert dr.all(t(2, 2, 2) == o0)
    assert dr.all(t(0, 1, 0) == o1)

    i0 = t(1, 2, 3)
    i1 = t(3, 2, 1)

    [o0, o1] = func(i0, i1)
    assert dr.all(t(4, 4, 4) == o0)
    assert dr.all(t(3, 4, 3) == o1)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test05_output_dict(t, auto_opaque):
    """
    Tests that returning dictionaries from forzen functions is possible.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return {"add": x + y, "mul": x * y}

    i0 = t(0, 1, 2)
    i1 = t(2, 1, 0)

    o = func(i0, i1)
    o0 = o["add"]
    o1 = o["mul"]
    assert dr.all(t(2, 2, 2) == o0)
    assert dr.all(t(0, 1, 0) == o1)

    i0 = t(1, 2, 3)
    i1 = t(3, 2, 1)

    o = func(i0, i1)
    o0 = o["add"]
    o1 = o["mul"]
    assert dr.all(t(4, 4, 4) == o0)
    assert dr.all(t(3, 4, 3) == o1)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test06_nested_tuple(t, auto_opaque):
    """
    Tests that returning nested tuples from forzen functions is possible.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        return (x + 1, x + 2, (x + 3, x + 4))

    i0 = t(0, 1, 2)

    (o0, o1, (o2, o3)) = func(i0)
    assert dr.all(t(1, 2, 3) == o0)
    assert dr.all(t(2, 3, 4) == o1)
    assert dr.all(t(3, 4, 5) == o2)
    assert dr.all(t(4, 5, 6) == o3)

    i0 = t(1, 2, 3)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test07_drjit_struct(t, auto_opaque):
    """
    Tests that returning custom classes, annotated with ``DRJIT_STRUCT`` from
    forzen functions is possible.
    """

    class Point:
        x: t
        y: t
        DRJIT_STRUCT = {"x": t, "y": t}

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        p = Point()
        p.x = x + 1
        p.y = x + 2
        return p

    i0 = t(0, 1, 2)

    o = func(i0)
    o0 = o.x
    o1 = o.y
    assert dr.all(t(1, 2, 3) == o0)
    assert dr.all(t(2, 3, 4) == o1)

    i0 = t(1, 2, 3)

    o = func(i0)
    o0 = o.x
    o1 = o.y
    assert dr.all(t(2, 3, 4) == o0)
    assert dr.all(t(3, 4, 5) == o1)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test08_dataclass(t, auto_opaque):
    """
    Tests that returning custom dataclasses from forzen functions is possible.
    """

    @dataclass
    class Point:
        x: t
        y: t

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        p = Point(x + 1, x + 2)
        return p

    i0 = t(0, 1, 2)

    o = func(i0)
    o0 = o.x
    o1 = o.y
    assert dr.all(t(1, 2, 3) == o0)
    assert dr.all(t(2, 3, 4) == o1)

    i0 = t(1, 2, 3)

    o = func(i0)
    o0 = o.x
    o1 = o.y
    assert dr.all(t(2, 3, 4) == o0)
    assert dr.all(t(3, 4, 5) == o1)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test09_traverse_cb(t, auto_opaque):
    """
    Tests that passing opaque C++ objects to frozen functions is possible.
    It should not be possible to return these from frozen functions.
    """
    pkg = get_pkg(t)
    Sampler = pkg.Sampler

    def func(sampler):
        return sampler.next()

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    sampler_frozen = Sampler(10)
    sampler_func = Sampler(10)

    result1_frozen = frozen(sampler_frozen)
    result1_func = func(sampler_func)
    assert dr.allclose(result1_frozen, result1_func)

    sampler_frozen = Sampler(10)
    sampler_func = Sampler(10)

    result2_frozen = frozen(sampler_frozen)
    result2_func = func(sampler_func)
    assert dr.allclose(result2_frozen, result2_func)

    assert frozen.n_recordings == 1

    result3_frozen = frozen(sampler_frozen)
    result3_func = func(sampler_func)
    assert dr.allclose(result3_func, result3_frozen)

    assert frozen.n_recordings == 1


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test10_scatter(t, auto_opaque):
    """
    Tests that it is possible to scatter to the input of a frozen function,
    while leaving variables depending on the input the same (scattering problem).
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        dr.scatter(x, 0, dr.arange(t, 3))

    x = t(0, 1, 2)
    func(x)

    x = t(0, 1, 2)
    y = x + 1
    z = x
    w = t(x)

    func(x)

    assert dr.all(t(0, 0, 0) == x)
    assert dr.all(t(1, 2, 3) == y)
    assert dr.all(t(0, 0, 0) == z)
    assert dr.all(t(0, 1, 2) == w)


@pytest.test_arrays("float16, jit, -is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test10b_scatter_reduce_f16(t, auto_opaque):
    """
    Tests frozen float16 scatter-reductions, including several bundled
    scatter-adds to the same buffer. On Metal these are emulated by
    accumulating into a float32 shadow that is narrowed back after the kernel
    (jit_var_scatter / jitc_var_narrow_promoted); this exercises the
    record/replay path of that narrow (RecordThreadState::narrow_f32_to_f16).
    """
    UInt = dr.uint32_array_t(t)

    @dr.freeze(auto_opaque=auto_opaque)
    def func(target, value, index):
        # Two bundled scatter-adds into the same (promoted) buffer.
        dr.scatter_reduce(dr.ReduceOp.Add, target, value, index)
        dr.scatter_reduce(dr.ReduceOp.Add, target, value * t(2), index)
        return target

    def ref(value, index):
        target = dr.zeros(t, 8)
        dr.scatter_reduce(dr.ReduceOp.Add, target, value, index)
        dr.scatter_reduce(dr.ReduceOp.Add, target, value * t(2), index)
        dr.eval(target)
        return target

    for run in range(3):
        b = 10 * run
        value = t(1 + b, 2 + b, 3 + b, 4 + b)
        index = UInt(1, 3, 5, 7)  # odd indices (regression: float16 CAS rounding)
        out = func(dr.zeros(t, 8), value, index)
        assert dr.all(out == ref(t(1 + b, 2 + b, 3 + b, 4 + b), UInt(1, 3, 5, 7)))

    assert func.n_recordings == 1


@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test11_optimization(t, auto_opaque):
    """
    Implements a simple gradient descent optimization of a variable in a
    frozen function. This verifies that gradient descent kernels are evaluated
    correctly.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(state, ref):
        for k, x in state.items():
            dr.enable_grad(x)
            loss = dr.mean(dr.square(x - ref))

            dr.backward(loss)

            grad = dr.grad(x)
            dr.disable_grad(x)
            state[k] = x - grad

    state = {"x": t(0, 0, 0, 0)}

    ref = t(1, 1, 1, 1)
    func(state, ref)
    assert dr.allclose(t(0.5, 0.5, 0.5, 0.5), state["x"])

    state = {"x": t(0, 0, 0, 0)}
    ref = t(1, 1, 1, 1)
    func(state, ref)

    assert dr.allclose(t(0.5, 0.5, 0.5, 0.5), state["x"])


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test12_resized(t, auto_opaque):
    """
    Tests that it is possible to call a frozen function with inputs of different
    size compared to the recording without having to re-trace the function.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return x + y

    i0 = t(0, 1, 2)
    i1 = t(2, 1, 0)

    o0 = func(i0, i1)
    assert dr.all(t(2, 2, 2) == o0)

    i0 = dr.arange(t, 64) + dr.opaque(t, 0)
    i1 = dr.arange(t, 64) + dr.opaque(t, 0)
    r0 = i0 + i1
    dr.eval(i0, i1, r0)

    o0 = func(i0, i1)
    assert dr.all(r0 == o0)
    assert func.n_recordings == 1


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test13_changed_input_dict(t, auto_opaque):
    """
    Tests that a frozen function may replace the value stored under a key of
    an input dictionary, and that adding a key (a structural change of the
    input) costs one extra recording.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(d: dict):
        d["x"] = d["x"] + 1

    for i in range(2):
        d = {"x": t(i, i + 1, i + 2)}
        func(d)
        assert dr.all(t(i + 1, i + 2, i + 3) == d["x"])
    assert func.n_recordings == 1

    # The first call adds the key, which changes the structure of the input.
    # The function is recorded again, starting from the dictionary that now
    # holds the key, and the recording replaces its value from then on.
    @dr.freeze(auto_opaque=auto_opaque)
    def func2(d: dict):
        d["y"] = d["x"] + 1

    d = {"x": t(0, 1, 2)}
    func2(d)
    assert dr.all(t(1, 2, 3) == d["y"])
    assert func2.n_recordings == 2

    for i in range(2):
        d["x"] = t(i, i + 1, i + 2)
        func2(d)
        assert dr.all(t(i + 1, i + 2, i + 3) == d["y"])
    assert func2.n_recordings == 2


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test14_changed_input_dataclass(t, auto_opaque):
    """
    Tests that it is possible to asing to the input of a dataclass inside a
    frozen function. This also relies on correct back-assignment of the input.
    """

    @dataclass
    class Point:
        x: t

    @dr.freeze(auto_opaque=auto_opaque)
    def func(p: Point):
        p.x = p.x + 1

    p = Point(x=t(0, 1, 2))

    func(p)
    assert dr.all(t(1, 2, 3) == p.x)

    p = Point(x=t(1, 2, 3))

    func(p)
    assert dr.all(t(2, 3, 4) == p.x)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test15_kwargs(t, auto_opaque):
    """
    Tests that it is possible to pass keyword arguments to a frozen function
    that modifies them.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x=t(0, 1, 2)):
        return x + 1

    y = func(x=t(0, 1, 2))
    assert dr.all(t(1, 2, 3) == y)

    y = func(x=t(1, 2, 3))
    assert dr.all(t(2, 3, 4) == y)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test16_opaque(t, auto_opaque):
    """
    Tests that changing from an opaque (1-sized array) to an array of size
    larger than 1 causes the funcion to be re-traced. This is necessary, because
    different kernels are compiled for the two cases.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return x + y

    x = t(0, 1, 2)
    dr.set_label(x, "x")
    y = dr.opaque(t, 1)
    dr.set_label(y, "y")
    z = func(x, y)
    assert dr.all(t(1, 2, 3) == z)

    x = t(1, 2, 3)
    y = t(1, 2, 3)
    z = func(x, y)
    assert dr.all(t(2, 4, 6) == z)

    assert func.n_recordings == 2


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test17_performance(t, auto_opaque):
    """
    Tests the performance of a frozen function versus a non-frozen function.
    """
    import time

    n = 1024
    n_iter = 1_000
    n_iter_warmeup = 10

    def func(x, y):
        z = 0.5
        result = dr.fma(dr.square(x), y, z)
        result = dr.sqrt(dr.abs(result) + dr.power(result, 10))
        result = dr.log(1 + result)
        return result

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for name, fn in [("normal", func), ("frozen", frozen)]:
        x = dr.arange(t, n)  # + dr.opaque(t, i)
        y = dr.arange(t, n)  # + dr.opaque(t, i)
        dr.eval(x, y)
        for i in range(n_iter + n_iter_warmeup):
            if i == n_iter_warmeup:
                t0 = time.time()

            result = fn(x, y)

            dr.eval(result)

        dr.sync_thread()
        elapsed = time.time() - t0


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test18_aliasing(t, auto_opaque):
    """
    Tests that changing the inputs from being the same variable to two different
    variables causes the function to be re-traced.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        return x + y

    x = t(0, 1, 2)
    y = x
    z = func(x, y)
    assert dr.all(t(0, 2, 4) == z)

    x = t(1, 2, 3)
    y = x
    z = func(x, y)
    assert dr.all(t(2, 4, 6) == z)

    x = t(1, 2, 3)
    y = t(2, 3, 4)
    z = func(x, y)
    assert dr.all(t(3, 5, 7) == z)
    assert func.n_recordings == 2


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test19_non_jit_types(t, auto_opaque):
    """
    Tests that it is possible to pass non-jit types such as integers to frozen
    functions.
    """

    def func(x, y):
        return x + y

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = t(1, 2, 3)
        y = i

        res = frozen(x, y)
        ref = func(x, y)
        assert dr.all(res == ref)

    assert frozen.n_recordings == 3


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test20_literal(t, auto_opaque):
    """
    Test that drjit literals, passed to frozen functions do not cause the
    function to be re-traced if they change. This is enabled by making the input
    opaque.
    """

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x, y):
        z = x + y
        w = t(1)
        return z, w

    # Literals
    x = t(0, 1, 2)
    dr.set_label(x, "x")
    y = t(1)
    dr.set_label(y, "y")
    z, w = func(x, y)
    assert dr.all(z == t(1, 2, 3))
    assert dr.all(w == t(1))

    x = t(0, 1, 2)
    y = t(1)
    z, w = func(x, y)
    assert dr.all(z == t(1, 2, 3))
    assert dr.all(w == t(1))

    assert func.n_recordings == 1

    x = t(0, 1, 2)
    y = t(2)
    z = func(x, y)

    if auto_opaque:
        assert func.n_recordings == 2
    else:
        assert func.n_recordings == 1


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test21_pointers(t, auto_opaque):
    """
    Test that it is possible to gather from a same-sized variable. This tests
    the kernel size inference algorithm as well as having two kernels in a
    frozen function.
    """
    UInt32 = dr.uint32_array_t(t)

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        idx = dr.arange(UInt32, 0, dr.width(x), 3)

        return dr.gather(t, x, idx)

    y = func(t(0, 1, 2, 3, 4, 5, 6))


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test22_gather_memcpy(t, auto_opaque):
    """
    The gather operation might be elided in favor of a memcpy
    if the index is a literal of size 1.
    The source of the memcpy is however not known to the recording
    mechansim as it might index into the source array.
    """

    def func(x, idx: int):
        idx = t(idx)
        return dr.gather(t, x, idx)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = dr.arange(t, i, 3 + i)
        dr.make_opaque(x)
        ref = func(x, 2)
        result = frozen(x, 2)

        assert dr.all(ref == result)

    assert frozen.n_recordings == 1


def get_pkg(t):
    with dr.detail.scoped_rtld_deepbind():
        m = pytest.importorskip("call_ext")
    backend = dr.backend_v(t)
    if backend == dr.JitBackend.LLVM:
        return m.llvm
    elif backend == dr.JitBackend.CUDA:
        return m.cuda
    elif backend == dr.JitBackend.Metal:
        return getattr(m, "metal", None)


@pytest.mark.parametrize("symbolic", [True])
@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test23_vcall(t, auto_opaque, symbolic):
    """
    Tests a basic symbolic vcall being called inside a frozen function.
    """
    pkg = get_pkg(t)

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    Mask = dr.mask_t(t)
    a, b = A(), B()

    c = BasePtr(a, a, None, a, a)

    xi = t(1, 2, 8, 3, 4)
    yi = t(5, 6, 8, 7, 8)

    @dr.freeze(auto_opaque=auto_opaque)
    def func(c, xi, yi):
        return c.f(xi, yi)

    with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, symbolic):
        xo, yo = func(c, xi, yi)

    assert dr.all(xo == t(10, 12, 0, 14, 16))
    assert dr.all(yo == t(-1, -2, 0, -3, -4))

    c = BasePtr(a, a, None, b, b)

    with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, symbolic):
        xo, yo = func(c, xi, yi)

    assert func.n_recordings == 1

    assert dr.all(xo == t(10, 12, 0, 21, 24))
    assert dr.all(yo == t(-1, -2, 0, 3, 4))


@pytest.mark.parametrize("symbolic", [True])
@pytest.mark.parametrize("optimize", [True, False])
@pytest.mark.parametrize("opaque", [True, False])
@pytest.test_arrays("float32, -is_diff, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test24_vcall_optimize(t, auto_opaque, symbolic, optimize, opaque):
    """
    Test a basic vcall being called inside a frozen function, with the
    "OptimizeCalls" flag either being set or not set. As well as opaque and
    non-opaque inputs.
    """
    pkg = get_pkg(t)

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    Mask = dr.mask_t(t)
    a, b = B(), B()

    dr.set_label(A.opaque, "A.opaque")
    dr.set_label(B.opaque, "B.opaque")

    a.value = t(2)
    b.value = t(3)

    if opaque:
        dr.make_opaque(a.value, b.value)

    c = BasePtr(a, a, None, a, a)
    dr.set_label(c, "c")

    x = t(1, 2, 8, 3, 4)
    dr.set_label(x, "x")

    def func(c, xi):
        return c.g(xi)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, symbolic):
        with dr.scoped_set_flag(dr.JitFlag.OptimizeCalls, optimize):
            xo = frozen(c, x)

    assert dr.all(xo == func(c, x))

    a.value = t(3)
    b.value = t(2)

    if opaque:
        dr.make_opaque(a.value, b.value)

    c = BasePtr(a, a, None, b, b)
    dr.set_label(c, "c")

    with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, symbolic):
        with dr.scoped_set_flag(dr.JitFlag.OptimizeCalls, optimize):
            xo = frozen(c, x)

    if not auto_opaque:
        assert frozen.n_recordings == 1
    assert dr.all(xo == func(c, x))


@pytest.mark.parametrize("symbolic", [True])
@pytest.mark.parametrize("optimize", [True, False])
@pytest.mark.parametrize("opaque", [True, False])
@pytest.test_arrays("float32, -is_diff, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test25_multiple_vcalls(t, auto_opaque, symbolic, optimize, opaque):
    """
    Test calling multiple vcalls in a frozen function, where the result of the
    first is used as the input to the second.
    """
    pkg = get_pkg(t)

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    Mask = dr.mask_t(t)
    a, b = B(), B()

    dr.set_label(A.opaque, "A.opaque")
    dr.set_label(B.opaque, "B.opaque")

    a.value = t(2)
    b.value = t(3)

    if opaque:
        dr.make_opaque(a.value, b.value)

    c = BasePtr(a, a, None, a, a)
    dr.set_label(c, "c")

    x = t(1, 2, 8, 3, 4)
    dr.set_label(x, "x")

    def func(c, xi):
        x = c.h(xi)
        dr.make_opaque(x)
        return c.g(x)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, symbolic):
        with dr.scoped_set_flag(dr.JitFlag.OptimizeCalls, optimize):
            xo = frozen(c, x)

    assert dr.all(xo == func(c, x))

    a.value = t(3)
    b.value = t(2)

    if opaque:
        dr.make_opaque(a.value, b.value)

    c = BasePtr(a, a, None, b, b)
    dr.set_label(c, "c")

    with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, symbolic):
        with dr.scoped_set_flag(dr.JitFlag.OptimizeCalls, optimize):
            xo = frozen(c, x)

    if not auto_opaque:
        assert frozen.n_recordings == 1

    assert dr.all(xo == func(c, x))


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test26_freeze(t, auto_opaque):
    """
    Test freezing a simple frozen function.
    """
    UInt32 = dr.uint32_array_t(t)
    Float = dr.float32_array_t(t)

    @dr.freeze(auto_opaque=auto_opaque)
    def my_kernel(x):
        x_int = UInt32(x)
        result = x * x
        result_int = UInt32(result)

        return result, x_int, result_int

    for i in range(3):
        x = Float([1.0, 2.0, 3.0]) + dr.opaque(Float, i)

        y, x_int, y_int = my_kernel(x)
        dr.schedule(y, x_int, y_int)
        assert dr.allclose(y, dr.square(x))
        assert dr.allclose(x_int, UInt32(x))
        assert dr.allclose(y_int, UInt32(y))


@pytest.mark.parametrize("freeze_first", (True, False))
@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test27_calling_frozen_from_frozen(t, auto_opaque, freeze_first):
    """
    Test calling a frozen function from within another frozen function.
    The inner frozen function should behave as a normal function.
    """
    mod = sys.modules[t.__module__]
    Float = mod.Float32
    Array3f = mod.Array3f
    n = 37
    x = dr.full(Float, 1.5, n) + dr.opaque(Float, 2)
    y = dr.full(Float, 0.5, n) + dr.opaque(Float, 10)
    dr.eval(x, y)

    @dr.freeze(auto_opaque=auto_opaque)
    def fun1(x):
        return dr.square(x)

    @dr.freeze(auto_opaque=auto_opaque)
    def fun2(x, y):
        return fun1(x) + fun1(y)

    # Calling a frozen function from a frozen function.
    if freeze_first:
        dr.eval(fun1(x))

    result1 = fun2(x, y)
    assert dr.allclose(result1, dr.square(x) + dr.square(y))

    if not freeze_first:
        # If the nested function hasn't been recorded yet, calling it
        # while freezing the outer function shouldn't freeze it with
        # those arguments.
        # In other words, any freezing mechanism should be completely
        # disabled while recording a frozen function.
        # assert fun1.frozen.kernels is None

        # We should therefore be able to freeze `fun1` with a different
        # type of argument, and both `fun1` and `fun2` should work fine.
        result2 = fun1(Array3f(0.5, x, y))
        assert dr.allclose(result2, Array3f(0.5 * 0.5, dr.square(x), dr.square(y)))

        result3 = fun2(2 * x, 0.5 * y)
        assert dr.allclose(result3, dr.square(2 * x) + dr.square(0.5 * y))


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test28_recorded_size(t, auto_opaque):
    """
    Tests that a frozen function, producing a variable with a constant size,
    can be replayed and produces an output of the same size.
    """
    mod = sys.modules[t.__module__]
    UInt32 = mod.UInt32
    Float = mod.Float

    @dr.freeze(auto_opaque=auto_opaque)
    def fun(a):
        x = t(dr.linspace(Float, -1, 1, 10)) + a
        source = x + 2 * x
        # source = get_single_entry(x + 2 * x)
        index = dr.arange(UInt32, dr.width(source))
        active = index % UInt32(2) != 0

        return dr.gather(Float, source, index, active)

    a = t(0.1)
    res1 = fun(a)
    res2 = fun(a)
    res3 = fun(a)

    assert dr.allclose(res1, res2)
    assert dr.allclose(res1, res3)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test29_with_gathers(t, auto_opaque):
    """
    Test gathering from an array at every second index in a frozen function.
    """
    import numpy as np

    n = 20
    mod = sys.modules[t.__module__]
    UInt32 = mod.UInt32

    rng = np.random.default_rng(seed=1234)
    shape = tuple(reversed(dr.shape(dr.zeros(t, n))))

    def fun(x, idx):
        active = idx % 2 != 0
        source = get_single_entry(x)
        return dr.gather(type(source), source, idx, active=active)

    fun_frozen = dr.freeze(fun, auto_opaque=auto_opaque)

    # 1. Recording call
    x1 = t(rng.uniform(low=-1, high=1, size=shape))
    idx1 = dr.arange(UInt32, n)
    result1 = fun_frozen(x1, idx1)
    assert dr.allclose(result1, fun(x1, idx1))

    # 2. Different source as during recording
    x2 = t(rng.uniform(low=-2, high=-1, size=shape))
    idx2 = idx1

    result2 = fun_frozen(x2, idx2)
    assert dr.allclose(result2, fun(x2, idx2))

    x3 = x2
    idx3 = UInt32([i for i in reversed(range(n))])
    result3 = fun_frozen(x3, idx3)
    assert dr.allclose(result3, fun(x3, idx3))

    # 3. Same source as during recording
    result4 = fun_frozen(x1, idx1)
    assert dr.allclose(result4, result1)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test30_scatter_with_op(t, auto_opaque):
    """
    Tests scattering into the input of a frozen function.
    """
    import numpy as np

    n = 16
    mod = sys.modules[t.__module__]
    UInt32 = mod.UInt32

    rng = np.random.default_rng(seed=1234)

    def func(x, idx):
        active = idx % 2 != 0

        result = x - 0.5
        dr.scatter(x, result, idx, active=active)
        return result

    func_frozen = dr.freeze(func, auto_opaque=auto_opaque)

    # 1. Recording call
    x1 = t(rng.uniform(low=-1, high=1, size=[n]))
    x1_copy = t(x1)
    x1_copy_copy = t(x1)
    idx1 = dr.arange(UInt32, n)

    result1 = func_frozen(x1, idx1)

    # assert dr.allclose(x1, x1_copy)
    assert dr.allclose(result1, func(x1_copy, idx1))

    # 2. Different source as during recording
    # TODO: problem: during trace, the actual x1 Python variable changes
    #       from index r2 to index r12 as a result of the `scatter`.
    #       But in subsequent launches, even if we successfully create a new
    #       output buffer equivalent to r12, it doesn't get assigned to `x2`.
    x2 = t(rng.uniform(low=-2, high=-1, size=[n]))
    x2_copy = t(x2)
    idx2 = idx1

    result2 = func_frozen(x2, idx2)
    assert dr.allclose(result2, func(x2_copy, idx2))
    # assert dr.allclose(x2, x2_copy)

    x3 = x2
    x3_copy = t(x3)
    idx3 = UInt32([i for i in reversed(range(n))])
    result3 = func_frozen(x3, idx3)
    assert dr.allclose(result3, func(x3_copy, idx3))
    # assert dr.allclose(x3, x3_copy)

    # # 3. Same source as during recording
    result4 = func_frozen(x1_copy_copy, idx1)
    assert dr.allclose(result4, result1)
    # # assert dr.allclose(x1_copy_copy, x1)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test31_with_gather_and_scatter(t, auto_opaque):
    """
    Tests a combination of scatters and gathers in a frozen function.
    """

    import numpy as np

    n = 20
    mod = sys.modules[t.__module__]
    UInt32 = mod.UInt32

    rng = np.random.default_rng(seed=1234)
    shape = tuple(reversed(dr.shape(dr.zeros(t, n))))

    def fun(x, idx):
        active = idx % 2 != 0
        dest = get_single_entry(x)

        values = dr.gather(UInt32, idx, idx, active=active)
        values = type(dest)(values)
        dr.scatter(dest, values, idx, active=active)
        return dest, values

    fun_frozen = dr.freeze(fun, auto_opaque=auto_opaque)

    # 1. Recording call
    x1 = t(rng.uniform(low=-1, high=1, size=shape))
    x1_copy = t(x1)
    x1_copy_copy = t(x1)
    idx1 = dr.arange(UInt32, n)

    result1 = fun_frozen(x1, idx1)
    assert dr.allclose(result1, fun(x1_copy, idx1))
    assert dr.allclose(x1, x1_copy)

    # 2. Different source as during recording
    x2 = t(rng.uniform(low=-2, high=-1, size=shape))
    x2_copy = t(x2)
    idx2 = idx1

    result2 = fun_frozen(x2, idx2)
    assert dr.allclose(result2, fun(x2_copy, idx2))
    assert dr.allclose(x2, x2_copy)

    x3 = x2
    x3_copy = t(x3)
    idx3 = UInt32([i for i in reversed(range(n))])
    result3 = fun_frozen(x3, idx3)
    assert dr.allclose(result3, fun(x3_copy, idx3))
    assert dr.allclose(x3, x3_copy)

    # 3. Same source as during recording
    result4 = fun_frozen(x1_copy_copy, idx1)
    assert dr.allclose(result4, result1)
    assert dr.allclose(x1_copy_copy, x1)


@pytest.mark.parametrize("relative_size", ["<", "=", ">"])
@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test32_gather_only_pointer_as_input(t, auto_opaque, relative_size):
    """
    Tests that it is possible to infer the launch size of kernels, if the width
    of the resulting variable is a multiple/fraction of the variables from which
    the result was gathered.
    """
    mod = sys.modules[t.__module__]
    Array3f = mod.Array3f
    Float = mod.Float32
    UInt32 = mod.UInt32

    import numpy as np

    rng = np.random.default_rng(seed=1234)

    if relative_size == "<":

        def fun(v):
            idx = dr.arange(UInt32, 0, dr.width(v), 3)
            return Array3f(
                dr.gather(Float, v, idx),
                dr.gather(Float, v, idx + 1),
                dr.gather(Float, v, idx + 2),
            )

    elif relative_size == "=":

        def fun(v):
            idx = dr.arange(UInt32, 0, dr.width(v)) // 2
            return Array3f(
                dr.gather(Float, v, idx),
                dr.gather(Float, v, idx + 1),
                dr.gather(Float, v, idx + 2),
            )

    elif relative_size == ">":

        def fun(v):
            max_width = dr.width(v)
            idx = dr.arange(UInt32, 0, 5 * max_width)
            # TODO(!): what can we do against this literal being baked into the kernel?
            active = (idx + 2) < max_width
            return Array3f(
                dr.gather(Float, v, idx, active=active),
                dr.gather(Float, v, idx + 1, active=active),
                dr.gather(Float, v, idx + 2, active=active),
            )

    fun_freeze = dr.freeze(fun, auto_opaque=auto_opaque)

    def check_results(v, result):
        size = v.size
        if relative_size == "<":
            expected = v.T
        if relative_size == "=":
            idx = np.arange(0, size) // 2
            expected = v.ravel()
            expected = np.stack(
                [
                    expected[idx],
                    expected[idx + 1],
                    expected[idx + 2],
                ],
                axis=0,
            )
        elif relative_size == ">":
            idx = np.arange(0, 5 * size)
            mask = (idx + 2) < size
            expected = v.ravel()
            expected = np.stack(
                [
                    np.where(mask, expected[(idx) % size], 0),
                    np.where(mask, expected[(idx + 1) % size], 0),
                    np.where(mask, expected[(idx + 2) % size], 0),
                ],
                axis=0,
            )

        assert np.allclose(result.numpy(), expected)

    # Note: Does not fail for n=1
    n = 7

    for i in range(3):
        v = rng.uniform(size=[n, 3])
        result = fun(Float(v.ravel()))
        check_results(v, result)

    for i in range(10):
        if i <= 5:
            n_lanes = n
        else:
            n_lanes = n + i

        v = rng.uniform(size=[n_lanes, 3])
        result = fun_freeze(Float(v.ravel()))

        expected_width = {
            "<": n_lanes,
            "=": n_lanes * 3,
            ">": n_lanes * 3 * 5,
        }[relative_size]

        # if i == 0:
        # assert len(fun_freeze.frozen.kernels)
        # for kernel in fun_freeze.frozen.kernels.values():
        #     assert kernel.original_input_size == n * 3
        #     if relative_size == "<":
        #         assert kernel.original_launch_size == expected_width
        #         assert kernel.original_launch_size_ratio == (False, 3, True)
        #     elif relative_size == "=":
        #         assert kernel.original_launch_size == expected_width
        #         assert kernel.original_launch_size_ratio == (False, 1, True)
        #     else:
        #         assert kernel.original_launch_size == expected_width
        #         assert kernel.original_launch_size_ratio == (True, 5, True)

        assert dr.width(result) == expected_width
        if relative_size == ">" and n_lanes != n:
            pytest.xfail(
                reason="The width() of the original input is baked into the kernel to compute the `active` mask during the first launch, so results are incorrect once the width changes."
            )

        check_results(v, result)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test33_multiple_kernels(t, auto_opaque):
    def fn(x: dr.ArrayBase, y: dr.ArrayBase, flag: bool):

        # First kernel uses only `x`
        quantity = 0.5 if flag else -0.5
        intermediate1 = x + quantity
        intermediate2 = x * quantity
        dr.eval(intermediate1, intermediate2)

        # Second kernel uses `x`, `y` and one of the intermediate result
        result = intermediate2 + y

        # The function returns some mix of outputs
        return intermediate1, None, y, result

    n = 15
    x = dr.full(t, 1.5, n) + dr.opaque(t, 0.2)
    y = dr.full(t, 0.5, n) + dr.opaque(t, 0.1)
    dr.eval(x, y)

    ref_results = fn(x, y, flag=True)
    dr.eval(ref_results)

    fn_frozen = dr.freeze(fn, auto_opaque=auto_opaque)
    for _ in range(2):
        results = fn_frozen(x, y, flag=True)
        assert dr.allclose(results[0], ref_results[0])
        assert results[1] is None
        assert dr.allclose(results[2], y)
        assert dr.allclose(results[3], ref_results[3])

    for i in range(4):
        new_y = y + float(i)
        new_flag = (i % 2) == 0
        results = fn_frozen(x, new_y, flag=new_flag)
        ref_results = fn(x, new_y, flag = new_flag)
        assert dr.allclose(results[0], ref_results[0])
        assert results[1] is None
        assert dr.allclose(results[2], new_y)
        assert dr.allclose(results[3], ref_results[3])


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test34_global_flag(t, auto_opaque):
    Float = t

    @dr.freeze(auto_opaque=auto_opaque)
    def my_fn(a, b, c=0.5):
        return a + b + c

    # Recording
    one = Float([1.0] * 9)
    result1 = my_fn(one, one, c=0.1)
    assert dr.allclose(result1, 2.1)

    # Can change the type of an input
    result2 = my_fn(one, one, c=Float(0.6))
    assert dr.allclose(result2, 2.6)

    assert my_fn.n_recordings == 2

    # Disable frozen kernels globally, now the freezing
    # logic should be completely bypassed
    with dr.scoped_set_flag(dr.JitFlag.KernelFreezing, False):
        result3 = my_fn(one, one, c=0.9)
        assert dr.allclose(result3, 2.9)


# @pytest.mark.parametrize("struct_style", ["drjit", "dataclass"])
@pytest.mark.parametrize("struct_style", ["drjit", "dataclass"])
# @pytest.test_arrays("float32, llvm, jit, -is_diff, shape=(*)")
@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test35_return_types(t, auto_opaque, struct_style):
    # WARN: only working on CUDA!
    mod = sys.modules[t.__module__]
    Float = t
    Array3f = mod.Array3f
    UInt32 = mod.UInt32

    import numpy as np

    if struct_style == "drjit":

        class ToyDataclass:
            DRJIT_STRUCT: dict = {"a": Float, "b": Float}
            a: Float
            b: Float

            def __init__(self, a=None, b=None):
                self.a = a
                self.b = b

    else:
        assert struct_style == "dataclass"

        @dataclass(frozen=True)
        class ToyDataclass:
            a: Float
            b: Float

    # 1. Many different types
    @dr.freeze(auto_opaque=auto_opaque)
    def toy1(x: Float) -> Float:
        y = x**2 + dr.sin(x)
        z = x**2 + dr.cos(x)
        return (x, y, z, ToyDataclass(a=x, b=y), {"x": x, "yi": UInt32(y)}, [[[[x]]]])

    for i in range(2):
        input = Float(np.full(17, i))
        # input = dr.full(Float, i, 17)
        result = toy1(input)
        assert isinstance(result[0], Float)
        assert isinstance(result[1], Float)
        assert isinstance(result[2], Float)
        assert isinstance(result[3], ToyDataclass)
        assert isinstance(result[4], dict)
        assert result[4].keys() == set(("x", "yi"))
        assert isinstance(result[4]["x"], Float)
        assert isinstance(result[4]["yi"], UInt32)
        assert isinstance(result[5], list)
        assert isinstance(result[5][0], list)
        assert isinstance(result[5][0][0], list)
        assert isinstance(result[5][0][0][0], list)

    # 2. Many different types
    @dr.freeze(auto_opaque=auto_opaque)
    def toy2(x: Float, target: Float) -> Float:
        dr.scatter(target, 0.5 + x, dr.arange(UInt32, dr.width(x)))
        return None

    for i in range(3):
        input = Float([i] * 17)
        target = dr.opaque(Float, 0, dr.width(input))
        # target = dr.full(Float, 0, dr.width(input))
        # target = dr.empty(Float, dr.width(input))

        result = toy2(input, target)
        assert dr.allclose(target, 0.5 + input)
        assert result is None

    # 3. DRJIT_STRUCT as input and returning nested dictionaries
    @dr.freeze(auto_opaque=auto_opaque)
    def toy3(x: Float, y: ToyDataclass) -> Float:
        x_d = dr.detach(x, preserve_type=False)
        return {
            "a": x,
            "b": (x, UInt32(2 * y.a + y.b)),
            "c": None,
            "d": {
                "d1": x + x,
                "d2": Array3f(x_d, -x_d, 2 * x_d),
                "d3": None,
                "d4": {},
                "d5": tuple(),
                "d6": list(),
                "d7": ToyDataclass(a=x, b=2 * x),
            },
            "e": [x, {"e1": None}],
        }

    for i in range(3):
        input = Float([i] * 5)
        input2 = ToyDataclass(a=input, b=Float(4.0))
        result = toy3(input, input2)
        assert isinstance(result, dict)
        assert isinstance(result["a"], Float)
        assert isinstance(result["b"], tuple)
        assert isinstance(result["b"][0], Float)
        assert isinstance(result["b"][1], UInt32)
        assert result["c"] is None
        assert isinstance(result["d"], dict)
        assert isinstance(result["d"]["d1"], Float)
        assert isinstance(result["d"]["d2"], Array3f)
        assert result["d"]["d3"] is None
        assert isinstance(result["d"]["d4"], dict) and len(result["d"]["d4"]) == 0
        assert isinstance(result["d"]["d5"], tuple) and len(result["d"]["d5"]) == 0
        assert isinstance(result["d"]["d6"], list) and len(result["d"]["d6"]) == 0
        assert isinstance(result["d"]["d7"], ToyDataclass)
        assert dr.allclose(result["d"]["d7"].a, input)
        assert dr.allclose(result["d"]["d7"].b, 2 * input)
        assert isinstance(result["e"], list)
        assert isinstance(result["e"][0], Float)
        assert isinstance(result["e"][1], dict)
        assert result["e"][1]["e1"] is None


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test36_drjit_struct_and_matrix(t, auto_opaque):
    package = sys.modules[t.__module__]
    Float = package.Float
    Array4f = package.Array4f
    Matrix4f = package.Matrix4f

    class MyTransform4f:
        DRJIT_STRUCT = {
            "matrix": Matrix4f,
            "inverse": Matrix4f,
        }

        def __init__(self, matrix: Matrix4f = None, inverse: Matrix4f = None):
            self.matrix = matrix
            self.inverse = inverse

    @dataclass(frozen=False)
    class Camera:
        to_world: MyTransform4f

    @dataclass(frozen=False)
    class Batch:
        camera: Camera
        value: float = 0.5
        offset: float = 0.5

    @dataclass(frozen=False)
    class Result:
        value: Float
        constant: int = 5

    def fun(batch: Batch, x: Array4f):
        res1 = batch.camera.to_world.matrix @ x
        res2 = batch.camera.to_world.matrix @ x + batch.offset
        res3 = batch.value + x
        res4 = Result(value=batch.value)
        return res1, res2, res3, res4

    fun_frozen = dr.freeze(fun, auto_opaque=auto_opaque)

    n = 7
    for i in range(4):
        x = Array4f(
            *(dr.linspace(Float, 0, 1, n) + dr.opaque(Float, i) + k for k in range(4))
        )
        mat = Matrix4f(
            *(
                dr.linspace(Float, 0, 1, n) + dr.opaque(Float, i) + ii + jj
                for jj in range(4)
                for ii in range(4)
            )
        )
        trafo = MyTransform4f()
        trafo.matrix = mat
        trafo.inverse = dr.rcp(mat)

        batch = Batch(
            camera=Camera(to_world=trafo),
            value=dr.linspace(Float, -1, 0, n) - dr.opaque(Float, i),
        )
        # dr.eval(x, trafo, batch.value)

        results = fun_frozen(batch, x)
        expected = fun(batch, x)

        assert len(results) == len(expected)
        for result_i, (value, expected) in enumerate(zip(results, expected)):

            assert type(value) == type(expected)
            if isinstance(value, Result):
                value = value.value
                expected = expected.value
            assert dr.allclose(value, expected), str(result_i)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test37_with_dataclass_in_out(t, auto_opaque):
    mod = sys.modules[t.__module__]
    Int32 = mod.Int32
    UInt32 = mod.UInt32
    Bool = mod.Bool

    @dataclass(frozen=False)
    class MyRecord:
        step_in_segment: Int32
        total_steps: UInt32
        short_segment: Bool

    def acc_fn(record: MyRecord):
        record.step_in_segment += Int32(2)
        return Int32(record.total_steps + record.step_in_segment)

    # Initialize MyRecord
    n_rays = 100
    record = MyRecord(
        step_in_segment=UInt32([1] * n_rays),
        total_steps=UInt32([0] * n_rays),
        short_segment=dr.zeros(Bool, n_rays),
    )

    # Create frozen kernel that contains another function
    frozen_acc_fn = dr.freeze(acc_fn, auto_opaque=auto_opaque)

    accumulation = dr.zeros(UInt32, n_rays)
    n_iter = 12
    for _ in range(n_iter):
        accumulation += frozen_acc_fn(record)

    expected = 0
    for i in range(n_iter):
        expected += 0 + 2 * (i + 1) + 1
    assert dr.all(accumulation == expected)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test38_allocated_scratch_buffer(t, auto_opaque):
    """
    Frozen functions may want to allocate some scratch space, scatter to it
    in a first kernel, and read / use the values later on. As long as the
    size of the scratch space can be guessed (e.g. a multiple of the launch width,
    or matching the width of an existing input), we should be able to support it.

    On the other hand, the "scattering to an unknown buffer" pattern may actually
    be scattering to an actual pre-existing buffer, which the user simply forgot
    to include in the `state` lambda. In order to catch that case, we at least
    check that the "scratch buffer" was read from in one of the kernels.
    Otherwise, we assume it was meant as a side-effect into a pre-existing buffer.
    """
    mod = sys.modules[t.__module__]
    # dr.set_flag(dr.JitFlag.KernelFreezing, False)
    UInt32 = mod.UInt32

    # Note: we are going through an object / method, otherwise the closure
    # checker would already catch the `forgotten_target_buffer` usage.
    class Model:
        DRJIT_STRUCT = {
            "some_state": UInt32,
            # "forgotten_target_buffer": UInt32,
        }

        def __init__(self):
            self.some_state = UInt32([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            self.forgotten_target_buffer = self.some_state + 1
            dr.eval(self.some_state, self.forgotten_target_buffer)

        @dr.freeze(auto_opaque=auto_opaque)
        def fn1(self, x):
            # Note: assuming here that the width of `forgotten_target_buffer` doesn't change
            index = dr.arange(UInt32, dr.width(x)) % dr.width(
                self.forgotten_target_buffer
            )
            dr.scatter(self.forgotten_target_buffer, x, index)

            return 2 * x

        @dr.freeze(auto_opaque=auto_opaque)
        def fn2(self, x):
            # Scratch buffer with width equal to a state variable
            scratch = dr.zeros(UInt32, dr.width(self.some_state))
            # Kernel 1: write to `scratch`
            index = dr.arange(UInt32, dr.width(x)) % dr.width(self.some_state)
            dr.scatter(scratch, x, index)
            # Kernel 2: use values from `scratch` directly
            result = dr.square(scratch)
            # We don't actually return `scratch`, its lifetime is limited to the frozen function.
            return result

        @dr.freeze(auto_opaque=auto_opaque)
        def fn3(self, x):
            # Scratch buffer with width equal to a state variable
            scratch = dr.zeros(UInt32, dr.width(self.some_state))
            # Kernel 1: write to `scratch`
            index = dr.arange(UInt32, dr.width(x)) % dr.width(self.some_state)
            dr.scatter(scratch, x, index)
            # Kernel 2: use values from `scratch` via a gather
            result = x + dr.gather(UInt32, scratch, index)
            # We don't actually return `scratch`, its lifetime is limited to the frozen function.
            return result

    model = Model()

    # Suspicious usage, should not allow it to avoid silent surprising behavior
    for i in range(4):
        x = UInt32(list(range(i + 2)))
        assert dr.width(x) < dr.width(model.forgotten_target_buffer)

        if dr.flag(dr.JitFlag.KernelFreezing):
            with pytest.raises(RuntimeError):
                result = model.fn1(x)
            break

        else:
            result = model.fn1(x)
            assert dr.allclose(result, 2 * x)

            expected = UInt32(model.some_state + 1)
            dr.scatter(expected, x, dr.arange(UInt32, dr.width(x)))
            assert dr.allclose(model.forgotten_target_buffer, expected)

    # Expected usage, we should allocate the buffer and allow the launch
    for i in range(4):
        x = UInt32(list(range(i + 2)))  # i+1
        assert dr.width(x) < dr.width(model.some_state)
        result = model.fn2(x)
        expected = dr.zeros(UInt32, dr.width(model.some_state))
        dr.scatter(expected, x, dr.arange(UInt32, dr.width(x)))
        assert dr.allclose(result, dr.square(expected))

    # Expected usage, we should allocate the buffer and allow the launch
    for i in range(4):
        x = UInt32(list(range(i + 2)))  # i+1
        assert dr.width(x) < dr.width(model.some_state)
        result = model.fn3(x)
        assert dr.allclose(result, 2 * x)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test39_simple_reductions(t, auto_opaque):
    import numpy as np

    mod = sys.modules[t.__module__]
    Float = mod.Float32
    n = 37

    @dr.freeze(auto_opaque=auto_opaque)
    def simple_sum(x):
        return dr.sum(x)

    @dr.freeze(auto_opaque=auto_opaque)
    def simple_product(x):
        return dr.prod(x)

    @dr.freeze(auto_opaque=auto_opaque)
    def simple_min(x):
        return dr.min(x)

    @dr.freeze(auto_opaque=auto_opaque)
    def simple_max(x):
        return dr.max(x)

    @dr.freeze(auto_opaque=auto_opaque)
    def sum_not_returned_wide(x):
        return dr.sum(x) + x

    @dr.freeze(auto_opaque=auto_opaque)
    def sum_not_returned_single(x):
        return dr.sum(x) + 4

    def check_expected(fn, expected):
        result = fn(x)

        assert dr.width(result) == dr.width(expected)
        assert isinstance(result, Float)
        assert dr.allclose(result, expected)

    for i in range(3):
        x = dr.linspace(Float, 0, 1, n) + dr.opaque(Float, i)

        x_np = x.numpy()
        check_expected(simple_sum, np.sum(x_np).item())
        check_expected(simple_product, np.prod(x_np).item())
        check_expected(simple_min, np.min(x_np).item())
        check_expected(simple_max, np.max(x_np).item())

        check_expected(sum_not_returned_wide, np.sum(x_np).item() + x)
        check_expected(sum_not_returned_single, np.sum(x_np).item() + 4)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test40_prefix_reductions(t, auto_opaque):
    import numpy as np

    mod = sys.modules[t.__module__]
    Float = mod.Float32
    n = 37

    @dr.freeze(auto_opaque=auto_opaque)
    def prefix_sum(x):
        return dr.prefix_reduce(dr.ReduceOp.Add, x, exclusive=False)

    def check_expected(fn, expected):
        result = fn(x)

        assert dr.width(result) == dr.width(expected)
        assert isinstance(result, Float)
        assert dr.allclose(result, expected)

    for i in range(3):
        x = dr.linspace(Float, 0, 1, n) + dr.opaque(Float, i)

        x_np = x.numpy()
        check_expected(prefix_sum, Float(np.cumsum(x_np)))


@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test41_reductions_with_ad(t, auto_opaque):
    Float = t
    n = 37

    @dr.freeze(auto_opaque=auto_opaque)
    def sum_with_ad(x, width_opaque):
        intermediate = 2 * x + 1
        dr.enable_grad(intermediate)

        result = dr.square(intermediate)

        # Unfortunately, as long as we don't support creating opaque values
        # within a frozen kernel, we can't use `dr.mean()` directly.
        loss = dr.sum(result) / width_opaque
        # loss = dr.mean(result)
        dr.backward(loss)

        return result, intermediate

    @dr.freeze(auto_opaque=auto_opaque)
    def product_with_ad(x):
        dr.enable_grad(x)
        loss = dr.prod(x)
        dr.backward_from(loss)

    for i in range(3):
        x = dr.linspace(Float, 0, 1, n + i) + dr.opaque(Float, i)
        result, intermediate = sum_with_ad(x, dr.opaque(Float, dr.width(x)))
        assert dr.width(result) == n + i

        assert dr.grad_enabled(result)
        assert dr.grad_enabled(intermediate)
        assert not dr.grad_enabled(x)
        intermediate_expected = 2 * x + 1
        assert dr.allclose(intermediate, intermediate_expected)
        assert dr.allclose(result, dr.square(intermediate_expected))
        assert sum_with_ad.n_recordings == 1
        assert dr.allclose(dr.grad(result), 0)
        assert dr.allclose(
            dr.grad(intermediate), 2 * intermediate_expected / dr.width(x)
        )

    for i in range(3):
        x = dr.linspace(Float, 0.1, 1, n + i) + dr.opaque(Float, i)
        result = product_with_ad(x)

        assert result is None
        assert dr.grad_enabled(x)
        with dr.suspend_grad():
            expected_grad = dr.prod(x) / x
        assert dr.allclose(dr.grad(x), expected_grad)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test42_size_aliasing(t, auto_opaque):
    def func(x, y):
        return x + 1, y + 2

    frozen_func = dr.freeze(func, auto_opaque=auto_opaque)

    n = 3

    for i in range(3):
        x = dr.linspace(t, 0, 1, n) + dr.opaque(t, i)
        y = dr.linspace(t, 0, 1, n + i) + dr.opaque(t, i)

        result = frozen_func(x, y)

        assert dr.allclose(result, func(x, y))

    """
    We should have two recordings, one for which the experssions x+1 and y+1 are compiled into the same kernel,
    because x and y have the same size and one where they are compiled seperately because their sizes are different.
    """
    assert frozen_func.n_recordings == 2


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test43_pointer_aliasing(t, auto_opaque):
    """
    Dr.Jit employs a memory cache, which means that two variables
    get allocated the same memory region, if one is destroyed
    before the other is created.
    Since we track variables using their pointers in the `RecordThreadState`,
    we have to update the `ptr_to_slot` mapping for new variables.
    """

    n = 4

    def func(x):
        y = x + 1
        dr.make_opaque(y)
        for i in range(3):
            y = y + 1
            dr.make_opaque(y)
        return y

    for i in range(10):
        frozen_func = dr.freeze(func, auto_opaque=auto_opaque)

        x = dr.linspace(t, 0, 1, n) + dr.opaque(t, i)
        assert dr.allclose(frozen_func(x), func(x))

        x = dr.linspace(t, 0, 1, n) + dr.opaque(t, i)
        assert dr.allclose(frozen_func(x), func(x))


@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test44_simple_ad_fully_inside(t, auto_opaque):
    mod = sys.modules[t.__module__]
    Float = mod.Float

    def my_kernel(x):
        dr.enable_grad(x)

        result = x * x
        dr.backward(result)

        return result

    for start_enabled in (True, False):
        # Re-freeze
        my_kernel_frozen = dr.freeze(my_kernel, auto_opaque=auto_opaque)

        for i in range(3):
            x = Float([1.0, 2.0, 3.0]) + dr.opaque(Float, i)
            if start_enabled:
                dr.enable_grad(x)

            y = my_kernel_frozen(x)
            grad_x = dr.grad(x)
            grad_y = dr.grad(y)
            dr.schedule(y, grad_x, grad_y)
            assert dr.allclose(y, dr.square(x))
            assert dr.allclose(grad_y, 0)
            assert dr.allclose(grad_x, 2 * x)

            # Status of grad_enabled should be restored (side-effect of the function),
            #  even if it wasn't enabled at first
            assert dr.grad_enabled(x)


@pytest.mark.parametrize("set_some_literal_grad", (False,))
@pytest.mark.parametrize("inputs_end_enabled", (True, False))
@pytest.mark.parametrize("inputs_start_enabled", (True,))
@pytest.mark.parametrize("params_end_enabled", (False, False))
@pytest.mark.parametrize("params_start_enabled", (True,))
@pytest.mark.parametrize("freeze", (True,))
@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test45_suspend_resume(
    t,
    auto_opaque,
    params_start_enabled,
    params_end_enabled,
    inputs_start_enabled,
    inputs_end_enabled,
    set_some_literal_grad,
    freeze,
):

    mod = sys.modules[t.__module__]
    Float = mod.Float32
    UInt32 = mod.UInt32
    log_level = dr.log_level()

    # TODO: remove this
    # dr.set_flag(dr.JitFlag.KernelFreezing, False)

    class MyModel:
        DRJIT_STRUCT = {"params": Float}

        def __init__(self, params):
            self.params = params
            self.frozen_eval = (
                dr.freeze(type(self).eval, auto_opaque=auto_opaque)
                if freeze
                else type(self).eval
            )

        def eval(
            self,
            x: Float,
            params_end_enabled: bool,
            inputs_end_enabled: bool,
            set_some_literal_grad: bool,
        ):
            idx = dr.arange(UInt32, dr.width(x)) % dr.width(self.params)
            latents = dr.gather(Float, self.params, idx)
            result = x * latents

            with dr.resume_grad():
                dr.set_grad_enabled(self.params, params_end_enabled)
                dr.set_grad_enabled(x, inputs_end_enabled)
                if set_some_literal_grad:
                    # If grads are not enabled, this will get ignored, which is fine
                    dr.set_grad(x, Float(6.66))

            return result

    model = MyModel(params=Float([1, 2, 3, 4, 5]))

    for i in range(3):
        # Inputs of different widths
        x = Float([0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * (i + 1)) + dr.opaque(Float, i)

        dr.set_grad_enabled(model.params, params_start_enabled)
        dr.set_grad_enabled(x, inputs_start_enabled)

        dr.eval(x, dr.grad(x))

        with dr.suspend_grad():
            result = model.frozen_eval(
                model, x, params_end_enabled, inputs_end_enabled, set_some_literal_grad
            )

        # dr.eval(result, model.params, dr.grad(model.params))
        assert not dr.grad_enabled(result)
        assert dr.grad_enabled(model.params) == params_end_enabled
        assert dr.grad_enabled(x) == inputs_end_enabled

        # The frozen function should restore the right width, even for a zero-valued literal.
        # The default gradients are a zero-valued literal array
        # with a width equal to the array's width
        grads = dr.grad(model.params)
        assert dr.width(grads) == dr.width(model.params)
        assert dr.all(grads == 0)

        grads = dr.grad(x)
        assert dr.width(grads) == dr.width(x)
        if inputs_end_enabled and set_some_literal_grad:
            assert dr.all(grads == 6.66)
        else:
            assert dr.all(grads == 0)

    if not auto_opaque:
        assert model.frozen_eval.n_recordings == 1


@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
@pytest.mark.parametrize("freeze", (True,))
@pytest.mark.parametrize("change_params_width", (False,))
@pytest.mark.parametrize("auto_opaque", [False, True])
def test46_with_grad_scatter(t, auto_opaque, freeze: bool, change_params_width):
    mod = sys.modules[t.__module__]
    Float = mod.Float32
    UInt32 = mod.UInt32
    log_level = dr.log_level()

    class Model:
        DRJIT_STRUCT = {"params": Float}

        def __init__(self, n):
            self.params = Float(list(range(1, n + 1)))
            assert dr.width(self.params) == n
            dr.enable_grad(self.params)

        def __call__(self):
            # Cheeky workaround for the frozen kernel signature checking
            pass

    def my_kernel(model, x, opaque_params_width):
        idx = dr.arange(UInt32, dr.width(x)) % opaque_params_width

        with dr.resume_grad():
            latents = dr.gather(Float, model.params, idx)
            contrib = x * latents
            dr.backward_from(contrib)

            return dr.detach(contrib)

    model = Model(5)
    my_kernel_frozen = (
        dr.freeze(my_kernel, auto_opaque=auto_opaque) if freeze else my_kernel
    )

    for i in range(6):
        # Different width at each iteration
        x = Float([1.0, 2.0, 3.0] * (i + 1)) + dr.opaque(Float, i)

        # The frozen kernel should also support the params (and therefore its gradient buffer)
        # changing width without issues.
        if change_params_width and (i == 3):
            model = Model(10)
        # Reset gradients
        dr.set_grad(model.params, 0)
        assert dr.grad_enabled(model.params)

        with dr.suspend_grad():
            y = my_kernel_frozen(model, x, dr.opaque(UInt32, dr.width(model.params)))
        assert not dr.grad_enabled(x)
        assert not dr.grad_enabled(y)
        assert dr.grad_enabled(model.params)

        grad_x = dr.grad(x)
        grad_y = dr.grad(y)
        grad_p = dr.grad(model.params)
        # assert dr.allclose(y, dr.sqr(x))

        # Expected grads
        assert dr.allclose(grad_y, 0)
        assert dr.allclose(grad_x, 0)
        grad_p_expected = dr.zeros(Float, dr.width(model.params))
        idx = dr.arange(UInt32, dr.width(x)) % dr.width(model.params)
        dr.scatter_reduce(dr.ReduceOp.Add, grad_p_expected, x, idx)
        assert dr.allclose(grad_p, grad_p_expected)


@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test47_tutorial_example(t, auto_opaque):
    mod = sys.modules[t.__module__]
    Float = mod.Float32
    UInt32 = mod.UInt32

    @dr.freeze(auto_opaque=auto_opaque)
    def frozen_eval(inputs, idx, params, target_value, grad_factor):
        intermediate = dr.gather(Float, params, idx)
        result = 0.5 * dr.square(intermediate) * inputs

        # Since reductions are not supported yet, we cannot compute a single
        # loss value here. It's not really a problem though, since DrJit can
        # backpropagate starting from arrays of any widths.
        loss_per_entry = dr.square(result - target_value) * grad_factor

        # The gradients resulting from backpropagation will be directly accumulated
        # (via dr.scatter_add()) into the gradient buffer of `params` (= `dr.grad(params)`).
        dr.backward_from(loss_per_entry)

        # It's fine to return the primal values of `result`, but keep in mind that they will
        # not be differentiable w.r.t. `params`.
        return dr.detach(result)

    params = Float([1, 2, 3, 4, 5])

    for _ in range(3):
        dr.disable_grad(params)
        dr.enable_grad(params)
        assert dr.all(dr.grad(params) == 0)

        inputs = Float([0.1, 0.2, 0.3])
        idx = UInt32([1, 2, 3])
        # Represents the optimizer's loss scale
        grad_factor = 4096 / dr.opaque(Float, dr.width(inputs))

        result = frozen_eval(
            inputs, idx, params, target_value=0.5, grad_factor=grad_factor
        )
        assert not dr.grad_enabled(result)
        # Gradients were correctly accumulated to `params`'s gradients.
        assert not dr.all(dr.grad(params) == 0)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test48_compress(t, auto_opaque):

    mod = sys.modules[t.__module__]
    Float = mod.Float32
    UInt32 = mod.UInt32

    pkg = get_pkg(t)
    Sampler = pkg.Sampler

    def func(sampler: Sampler) -> UInt32:
        indices = dr.compress(sampler.next() < 0.5)
        return indices

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    sampler_func = Sampler(10)
    sampler_frozen = Sampler(10)
    for i in range(3):
        dr.all(frozen(sampler_frozen) == func(sampler_func))

    sampler_func = Sampler(11)
    sampler_frozen = Sampler(11)
    for i in range(3):
        dr.all(frozen(sampler_frozen) == func(sampler_func))

    assert frozen.n_recordings == 1


@pytest.test_arrays("uint32, llvm, -is_diff, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test49_scatter_reduce_expanded(t, auto_opaque):

    def func(target: t, src: t):
        dr.scatter_reduce(dr.ReduceOp.Add, target, src, dr.arange(t, dr.width(src)) % 2)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(4):
        src = dr.full(t, 1, 10 + i)
        dr.make_opaque(src)

        result = t([0] * (i + 2))
        dr.make_opaque(result)
        frozen(result, src)

        reference = t([0] * (i + 2))
        dr.make_opaque(reference)
        func(reference, src)

        assert dr.all(result == reference)

    assert frozen.n_cached_recordings == 1
    assert frozen.n_recordings == 4


@pytest.test_arrays("uint32, llvm, -is_diff, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test50_scatter_reduce_expanded_identity(t, auto_opaque):

    def func(src: t):
        target = dr.zeros(t, 5)
        dr.scatter_reduce(dr.ReduceOp.Add, target, src, dr.arange(t, dr.width(src)) % 2)
        return target

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(4):
        src = dr.full(t, 1, 10 + i)
        dr.make_opaque(src)

        result = frozen(src)

        reference = func(src)

        assert dr.all(result == reference)

    assert frozen.n_recordings == 1


@pytest.test_arrays("uint32, llvm, -is_diff, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test51_scatter_reduce_expanded_no_memset(t, auto_opaque):

    def func(src: t):
        target = dr.full(t, 5)
        dr.scatter_reduce(dr.ReduceOp.Add, target, src, dr.arange(t, dr.width(src)) % 2)
        return target

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(4):
        src = dr.full(t, 1, 10 + i)
        dr.make_opaque(src)

        result = frozen(src)

        reference = func(src)

        assert dr.all(result == reference)

    assert frozen.n_recordings == 1
    assert frozen.n_cached_recordings == 1


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test52_python_inputs(t, auto_opaque):

    def func(x: t, neg: bool):
        if neg:
            return -x + 1
        else:
            return x + 1

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        for neg in [False, True]:
            x = t(1, 2, 3) + dr.opaque(t, i)

            res = frozen(x, neg)
            ref = func(x, neg)
            assert dr.all(res == ref)

    assert frozen.n_recordings == 2


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test53_scatter_inc(t, auto_opaque):

    mod = sys.modules[t.__module__]
    Float = mod.Float32
    UInt32 = mod.UInt32

    n = 37

    def acc_with_scatter_inc(x, counter, out_buffer, max_points):
        active = x > 0.5
        out_idx = dr.scatter_inc(counter, UInt32(0), active=active)
        active &= out_idx < max_points

        # TODO: also test within a loop
        dr.scatter(out_buffer, x, out_idx, active=active)

    def test(i, func):
        x = dr.linspace(Float, 0.1, 1, n + i) + dr.opaque(Float, i) / 100
        counter = UInt32(dr.opaque(UInt32, 0))
        out_buffer = dr.zeros(Float, 10)
        max_points = UInt32(dr.opaque(UInt32, dr.width(out_buffer)))

        dr.set_label(x, "x")
        dr.set_label(counter, "counter")
        dr.set_label(out_buffer, "out_buffer")
        dr.set_label(max_points, "max_points")
        dr.eval(x, counter, out_buffer, max_points)

        func(x, counter, out_buffer, max_points)

        return out_buffer, counter

    def func(i):
        return test(i, acc_with_scatter_inc)

    acc_with_scatter_inc = dr.freeze(acc_with_scatter_inc, auto_opaque=auto_opaque)

    def frozen(i):
        return test(i, acc_with_scatter_inc)

    for i in range(3):

        res, _ = frozen(i)
        ref, _ = func(i)

        # assert dr.all(res == ref)

        # Should have filled all of the entries
        assert dr.all(res > 0.5)


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test54_read_while_frozen(t, auto_opaque):
    # dr.set_flag(dr.JitFlag.KernelFreezing, True)
    assert dr.flag(dr.JitFlag.KernelFreezing)

    def func(x):
        return x[1]

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    x = t(1, 2, 3)
    with pytest.raises(RuntimeError):
        frozen(x)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test55_var_upload(t, auto_opaque):
    def func(x):

        arrays = []

        for i in range(3):
            y = dr.arange(t, 3)
            dr.make_opaque(y)
            arrays.append(y)

        del arrays
        del y

        return x / t(10, 10, 10)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = dr.arange(t, 3)
        dr.make_opaque(x)

        # with pytest.raises(RuntimeError, match = "created while recording"):
        with pytest.raises(RuntimeError):
            z = frozen(x)

        # assert dr.allclose(z, func(x))


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test56_grad_isolate(t, auto_opaque):
    dr.set_flag(dr.JitFlag.ReuseIndices, False)

    def f(x):
        return x * 2

    def g(y):
        return y * 3

    def func(y):
        z = g(y)
        dr.backward(z)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):

        x = dr.arange(t, 3)
        dr.make_opaque(x)
        dr.enable_grad(x)

        y = f(x)
        with dr.isolate_grad():
            func(y)

        ref = dr.grad(x)

        x = dr.arange(t, 3)
        dr.make_opaque(x)
        dr.enable_grad(x)

        y = f(x)
        dr.make_opaque(y)
        frozen(y)

        res = dr.grad(x)

        assert dr.allclose(ref, res)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test57_isolate_grad_fwd(t, auto_opaque):

    def f(x):
        return x * x

    def g(y):
        return y * 2

    def func(x):
        with dr.isolate_grad():
            y = f(x)
            dr.forward(x)
        return y

    def frozen(x):
        y = f(x)
        dr.forward(x)
        return y

    frozen = dr.freeze(frozen, auto_opaque=auto_opaque)

    for i in range(3):
        x = t(i)
        dr.make_opaque(x)
        dr.enable_grad(x)

        y = func(x)
        # z = g(y)

        ref = dr.grad(y)

        x = t(i)
        dr.make_opaque(x)
        dr.enable_grad(x)

        y = frozen(x)
        # z = g(y)

        res = dr.grad(y)

        assert dr.allclose(ref, res)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test58_grad_postponed_part(t, auto_opaque):
    dr.set_flag(dr.JitFlag.ReuseIndices, False)

    def f(x):
        return x * x * 2

    def g(y):
        return y * y * 3

    def func(y1, y2):
        z1 = g(y1)
        z2 = g(y2)
        dr.backward(z1)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    def run(i, name, func):
        x1 = dr.arange(t, 3) + i
        dr.make_opaque(x1)
        dr.enable_grad(x1)
        y1 = f(x1)

        x2 = dr.arange(t, 3) + i
        dr.make_opaque(x2)
        dr.enable_grad(x2)
        dr.set_grad(x2, 2)
        y2 = f(x2)

        func(y1, y2)

        dx1 = dr.grad(x1)
        dx2_1 = dr.grad(x2)

        dr.set_grad(x2, 1)
        dr.backward(x2)
        dx1_2 = dr.grad(x2)

        return [dx1, dx1_2, dx2_1]

    for i in range(3):

        def isolated(y1, y2):
            with dr.isolate_grad():
                func(y1, y2)

        ref = run(i, "reference", isolated)
        res = run(i, "frozen", frozen)

        for ref, res in zip(ref, res):
            assert dr.allclose(ref, res)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", (False, True))
def test59_nested(t, auto_opaque):

    pkg = get_pkg(t)
    mod = sys.modules[t.__module__]

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    a, b = A(), B()
    a.value = dr.ones(t, 16)
    dr.enable_grad(a.value)

    U = mod.UInt32
    xi = t(1, 2, 8, 3, 4)
    yi = dr.reinterpret_array(U, BasePtr(a, a, a, a, a))

    def nested(self, xi, yi):
        return self.nested(xi, yi)

    def func(c, xi, yi):
        return dr.dispatch(c, nested, xi, yi)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        c = BasePtr(a, a, a, b, b)
        xi = t(1, 2, 8, 3, 4)
        yi = dr.reinterpret_array(U, BasePtr(a, a, a, a, a))

        with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, True):
            xref = func(c, xi, yi)

        assert dr.all(xref == xi + 1)

        c = BasePtr(a, a, a, b, b)
        xi = t(1, 2, 8, 3, 4)
        yi = dr.reinterpret_array(U, BasePtr(a, a, a, a, a))

        with dr.scoped_set_flag(dr.JitFlag.SymbolicCalls, True):
            xfrozen = frozen(c, xi, yi)

        assert dr.all(xfrozen == xref)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test60_call_raise(t, auto_opaque):

    mod = sys.modules[t.__module__]
    pkg = get_pkg(t)

    UInt = mod.UInt

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    a, b = A(), B()

    def f(x: t):
        raise RuntimeError("test")

    def g(self, x: t):
        if isinstance(self, B):
            raise RuntimeError
        return x + 1

    c = BasePtr(a, a, a, b, b)

    with pytest.raises(RuntimeError):
        dr.dispatch(c, g, t(1, 1, 2, 2, 2))


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test61_reduce_dot(t, auto_opaque):
    def func(x, y):
        return dr.dot(x, y)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = dr.arange(t, 10 + i)
        y = dr.arange(t, 10 + i)

        result = frozen(x, y)
        reference = func(x, y)

        assert dr.allclose(result, reference)

    assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test62_clear(t, auto_opaque):
    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        return x + 1

    x = dr.arange(t, 10)
    y = func(x)
    assert func.n_recordings == 1

    func.clear()
    assert func.n_recordings == 0

    x = dr.arange(t, 10)
    y = func(x)
    assert func.n_recordings == 1


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test63_method_decorator(t, auto_opaque, enabled):
    mod = sys.modules[t.__module__]

    class Custom:
        DRJIT_STRUCT = {"state": t}

        def __init__(self) -> None:
            self.state = t([1, 2, 3])

        @dr.freeze(auto_opaque=auto_opaque, enabled = enabled)
        def frozen(self, x):
            return x + self.state

        def func(self, x):
            return x + self.state

    c = Custom()
    for i in range(3):
        x = dr.arange(t, 3) + i
        dr.make_opaque(x)
        res = c.frozen(x)
        ref = c.func(x)

        assert dr.all(res == ref)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test64_tensor(t, auto_opaque):
    """
    Tests that constructing tensors in frozen functions is possible, and does
    not cause leaks.
    """
    mod = sys.modules[t.__module__]
    Float32 = mod.Float32
    TensorXf = mod.TensorXf

    def func(x):
        return TensorXf(x + 1)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = dr.arange(Float32, 100)
        ref = func(x)
        res = frozen(x)
        assert dr.all(res == ref)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test65_assign_tensor(t, auto_opaque):
    """
    Tests that assigning tensors to the input of frozen functions is possible,
    and does not cause leaks.
    """
    mod = sys.modules[t.__module__]
    Float32 = mod.Float32
    TensorXf = mod.TensorXf

    def func(x):
        x += 1

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = TensorXf(dr.arange(Float32, 100))
        func(x)
        ref = x

        x = TensorXf(dr.arange(Float32, 100))
        frozen(x)
        res = x
        assert dr.all(res == ref)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test66_closure(t, auto_opaque):

    c1 = 1
    c2 = t(2)

    def func(x):
        return x + c1 + c2

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = dr.arange(t, i + 2)
        ref = func(x)

        x = dr.arange(t, i + 2)
        res = frozen(x)

        assert dr.allclose(ref, res)

    assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test67_mutable_closure(t, auto_opaque):
    """
    Test that it is possible to use and modify closures in frozen functions.
    """
    y1 = t(1, 2, 3)
    y2 = t(1, 2, 3)

    def func(x):
        nonlocal y1
        y1 += x

    @dr.freeze(auto_opaque=auto_opaque)
    def frozen(x):
        nonlocal y2
        y2 += x

    for i in range(3):
        x = t(i)
        dr.make_opaque(x)

        func(x)
        frozen(x)

        assert dr.allclose(y1, y2)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test68_state_decorator(t, auto_opaque):
    mod = sys.modules[t.__module__]
    Float = mod.Float32
    UInt32 = mod.UInt32

    # Note: not a dataclass or DRJIT_STRUCT
    class MyClass:
        def __init__(self):
            self.something1 = 4.5
            self.something2 = Float([1, 2, 3, 4, 5])

        @dr.freeze(
            auto_opaque=auto_opaque, state_fn=lambda self, *_, **__: (self.something2)
        )
        def frozen(self, x: Float, idx: UInt32) -> Float:
            return x * self.something1 * dr.gather(Float, self.something2, idx)

        def func(self, x: Float, idx: UInt32) -> Float:
            return x * self.something1 * dr.gather(Float, self.something2, idx)

    c = MyClass()

    for i in range(3):
        x = dr.arange(Float, i + 2)
        idx = dr.arange(UInt32, i + 2)

        res = c.frozen(x, idx)
        ref = c.func(x, idx)

        assert dr.allclose(res, ref)
    assert c.frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("limit", (-1, None, 0, 1, 2))
@pytest.mark.parametrize("auto_opaque", [False, True])
def test69_max_cache_size(t, auto_opaque, limit):
    """
    Tests different cache size limitations for the frozen function.
    """

    def func(x, p):
        return x + p

    frozen = dr.freeze(func, auto_opaque=auto_opaque, limit=limit)

    n = 3
    for i in range(n):

        x = t(i, i + 1, i + 2)

        res = frozen(x, i)
        ref = func(x, i)

        assert dr.allclose(res, ref)

    if limit == -1 or limit is None:
        assert frozen.n_recordings == n
        assert frozen.n_cached_recordings == n
    elif limit == 0:
        assert frozen.n_recordings == 0
        assert frozen.n_cached_recordings == 0
    else:
        assert frozen.n_recordings == n
        assert frozen.n_cached_recordings == limit


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test69_lru_eviction(t, auto_opaque):
    """
    Tests that the least recently used cache entry is evicted from the frozen
    function if the cache size is limited.
    """

    def func(x, p):
        return x + p

    frozen = dr.freeze(func, auto_opaque=auto_opaque, limit=2)

    x = t(0, 1, 2)

    # Create two entries in the cache
    frozen(x, 0)
    frozen(x, 1)

    # This should evict the first one
    frozen(x, 2)

    assert frozen.n_recordings == 3

    # p = 1 should still be in the cache, and calling it should not increment
    # the recording counter.
    frozen(x, 1)

    assert frozen.n_recordings == 3

    # p = 0 should be evicted, and calling it will increment the counter
    frozen(x, 0)

    assert frozen.n_recordings == 4


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test70_warn_recordings(t, auto_opaque):
    """
    This test simply calls the frozen function with incompattible inputs, and
    should print two warnings.
    """

    def func(x, i):
        return x + i

    frozen = dr.freeze(func, auto_opaque=auto_opaque, warn_after=2)

    for i in range(4):
        x = t(1, 2, 3)
        frozen(x, i)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("force_optix", [True, False])
@pytest.mark.parametrize("auto_opaque", [False, True])
def test71_texture(t, auto_opaque, force_optix):
    mod = sys.modules[t.__module__]
    Texture1f = mod.Texture1f
    Float = mod.Float32

    def func(tex: Texture1f, pos: Float):
        return tex.eval(pos)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    with dr.scoped_set_flag(dr.JitFlag.ForceOptiX, force_optix):
        n = 4
        for i in range(3):
            tex = Texture1f([2], 1, True, dr.FilterMode.Linear, dr.WrapMode.Repeat)
            tex.set_value(t(0, 1))

            pos = dr.arange(Float, i + 2) / n

            res = frozen(tex, pos)
            ref = func(tex, pos)

            assert dr.allclose(res, ref)

    assert frozen.n_recordings < n


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test71b_texture_write(t, auto_opaque):
    # Frozen capture of a *writable* texture: the sub-texture handles (and, on
    # CUDA, the per-sub-texture surface handles exposed via jit_tex_get_indices)
    # must be captured and rebound on replay, and the hardware read-back must
    # not depend on host-side migration state that replay does not re-run.
    if dr.backend_v(t) not in (dr.JitBackend.CUDA, dr.JitBackend.Metal):
        pytest.skip("hardware texture writes require the CUDA or Metal backend")
    mod = sys.modules[t.__module__]
    Texture2f = mod.Texture2f
    Float = mod.Float32
    UInt32 = dr.uint32_array_t(t)
    Array2u = getattr(mod, 'Array2u')

    H, W, ch = 4, 8, 4
    idx = dr.arange(UInt32, H * W)
    px, py = idx % W, idx // W

    def func(tex, scale):
        vals = [Float(idx * ch + c) * scale for c in range(ch)]
        tex.write(Array2u(px, py), vals)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    n = 4
    for i in range(n):
        tex = Texture2f([H, W], ch, writable=True)
        s = 0.01 * (i + 1)
        frozen(tex, Float(s))
        ref = dr.arange(Float, H * W * ch) * s
        assert dr.allclose(tex.value(), ref, atol=5e-3)

    assert frozen.n_recordings < n


@pytest.test_arrays("float32, jit, shape=(*)")
def test72_no_input(t):
    mod = sys.modules[t.__module__]

    backend = dr.backend_v(t)

    def func():
        return dr.arange(t, 10)

    frozen = dr.freeze(func, backend=backend)

    for i in range(3):
        res = frozen()
        ref = func()

        assert dr.allclose(res, ref)

    wrong_backend = (
        dr.JitBackend.CUDA if backend == dr.JitBackend.LLVM else dr.JitBackend.LLVM
    )

    frozen = dr.freeze(func, backend=wrong_backend)

    with pytest.raises(RuntimeError):
        for i in range(3):
            res = frozen()


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test73_opaque_width(t, auto_opaque):
    def func(x: t):
        return dr.mean(x)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    n = 3
    for i in range(n):
        x = dr.arange(t, 3 + i)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(ref, res)

    assert frozen.n_recordings < n


@pytest.test_arrays("float32, jit, shape=(*)")
def test74_auto_opaque_retraverse(t):
    """
    Tests that the auto_oaque feature correctly evaluates the changing literal.
    """

    def func(x: t):
        return x + 1

    frozen = dr.freeze(func, auto_opaque=True)

    n = 3
    for i in range(n):
        x = t(i)  # Create as literal

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(ref, res)

        # The literal is made opaque by the auto_opaque feature before re-tracing
        # the function in the second iteration (i = 1).
        if i >= 1:
            assert x.state == dr.VarState.Evaluated
        else:
            assert x.state == dr.VarState.Literal

    assert frozen.n_recordings == 2


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test75_changing_literal_width(t, auto_opaque):
    """
    Tests that the auto opaque feature correctly forces evaluation of literals,
    if the literal size changes between calls to the frozen function.
    """

    def func(x: t, lit: t):
        return x + 1

    frozen = dr.freeze(func, warn_after=3, auto_opaque=auto_opaque)

    n = 10
    for i in range(n):
        lit = dr.zeros(t, (i + 1) * 10)
        x = lit + 0.5
        dr.make_opaque(x)

        res = frozen(x, lit)
        ref = func(x, lit)

        assert dr.allclose(ref, res)

        if auto_opaque:
            # The literal is made opaque by the auto_opaque feature before re-tracing
            # the function in the second iteration (i = 1).
            if i >= 1:
                assert lit.state == dr.VarState.Evaluated
            else:
                assert lit.state == dr.VarState.Literal
        else:
            # Otherwise, all literals are made opaque.
            assert lit.state == dr.VarState.Evaluated

    if auto_opaque:
        assert frozen.n_recordings == 2
    else:
        assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test76_changing_literal_width_holder(t, auto_opaque):
    class MyHolder:
        DRJIT_STRUCT = {"lit": t}

        def __init__(self, lit):
            self.lit = lit

    def func(x: t, lit: MyHolder):
        return x + 1

    frozen = dr.freeze(func, warn_after=3, auto_opaque=auto_opaque)

    n = 10
    for i in range(n):
        holder = MyHolder(dr.zeros(dr.tensor_t(t), (i + 1) * 10))
        x = holder.lit + 0.5
        dr.make_opaque(x)

        res = frozen(x, holder)
        ref = func(x, holder)

        assert dr.allclose(ref, res)

    if auto_opaque:
        assert frozen.n_recordings == 2
    else:
        assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("optimizer", ["sdg", "rmsprop", "adam"])
@pytest.mark.parametrize("auto_opaque", [False, True])
def test77_optimizers(t, optimizer, auto_opaque):
    n = 10

    def func(target, opt):
        loss = dr.mean(dr.square(opt["x"] - target))

        dr.backward(loss)

        opt.step()

        return [opt["x"], opt["y"]], loss

    def init_optimizer():
        if optimizer == "sdg":
            opt = SGD(lr=0.001, momentum=0.9)
        elif optimizer == "rmsprop":
            opt = RMSProp(lr=0.001)
        elif optimizer == "adam":
            opt = Adam(lr=0.001)
        return opt

    frozen = dr.freeze(func)

    opt_func = init_optimizer()
    opt_frozen = init_optimizer()

    for i in range(n):
        x = dr.full(t, 1, 10)
        y = dr.full(t, -1, 10)
        target = dr.full(t, 0, 10)

        opt_func["x"] = x
        opt_frozen["x"] = x

        opt_func["y"] = y
        opt_frozen["y"] = y

        opt_func.set_learning_rate({"x": 1e-4, "y": 1e-3})
        opt_frozen.set_learning_rate({"x": 1e-4, "y": 1e-3})

        res_params, res_loss = frozen(target, opt_frozen)
        ref_params, ref_loss = func(target, opt_func)

        assert dr.allclose(res_params, ref_params)
        assert dr.allclose(res_loss, ref_loss)

    if optimizer == "adam":
        assert frozen.n_recordings == 2
    else:
        assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test78_hash_id_fallback(t, auto_opaque):
    """
    Test the hash to id fallback for object hashing if the object is not
    traversible nor hashable.
    """

    n = 3

    class Test:
        x = 0

        def __init__(self, x) -> None:
            self.x = x

        __hash__ = None

    def func(x, test):
        return x + test.x

    frozen = dr.freeze(func)

    for i in range(n):
        x = dr.arange(t, 3)
        y = Test(i)

        res = frozen(x, y)
        ref = func(x, y)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 3


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test79_empty(t, auto_opaque):
    if auto_opaque and dr.backend_v(t) == dr.JitBackend.Metal:
        pytest.skip("Metal: auto_opaque with dr.empty creates untrackable allocations")

    n = 5

    mod = sys.modules[t.__module__]

    def func(x, i, v):
        dr.scatter(x, v, i)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(n):
        i = mod.UInt32(i)

        res = dr.empty(t, n)
        frozen(res, i, 1)

        ref = dr.empty(t, n)
        func(ref, i, 1)

        assert res[i] == ref[i]


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test80_tensor_mean(t, auto_opaque):
    """
    Tests that the mean of a tensor inside a frozen function is computed correctly
    when changing the last tensor dimension.
    """
    mod = sys.modules[t.__module__]
    Float32 = mod.Float32
    TensorXf = mod.TensorXf

    def func(x):
        return dr.mean(x)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        shape = ((i + 3), 10, 5)
        x = TensorXf(dr.arange(Float32, dr.prod(shape)), shape=shape)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1

    # Changing the trailing dimensions should cause the function to be re-traced
    for i in range(3):
        shape = (10, (i + 3), 5)
        x = TensorXf(dr.arange(Float32, dr.prod(shape)), shape=shape)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 4


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test81_changing_closures(t, auto_opaque):

    y = 1

    def func(x):
        return x + y

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        x = dr.arange(t, i + 3)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1

    for i in range(3):
        x = dr.arange(t, i + 3)

        y += 1

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 4


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test82_changing_closures_methods(t, auto_opaque):

    y = 1

    class Test:
        def func(self, x):
            return x + y

        @dr.freeze(auto_opaque=auto_opaque)
        def frozen(self, x):
            return x + y

    test = Test()

    for i in range(3):
        x = dr.arange(t, i + 3)

        res = test.frozen(x)
        ref = test.func(x)

        assert dr.allclose(res, ref)

    assert test.frozen.n_recordings == 1

    for i in range(3):
        x = dr.arange(t, i + 3)

        y += 1

        res = test.frozen(x)
        ref = test.func(x)

        assert dr.allclose(res, ref)

    assert test.frozen.n_recordings == 4


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test83_any(t, auto_opaque):
    mod = sys.modules[t.__module__]

    def func(x):
        return dr.any(x)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(4):
        x = dr.zeros(mod.Bool, i + 3)
        if i % 2:
            x[2] = True

        res = frozen(x)
        ref = func(x)

        dr.all(res == ref)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test84_block_sum(t, auto_opaque):
    """
    Tests a dry-run, resulting from a block sum.
    """
    mod = sys.modules[t.__module__]

    def func(x):
        return dr.block_sum(x, 2)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(7):
        x = dr.arange(t, i + 4)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 4
    assert frozen.n_cached_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test85_dry_run_failure(t, auto_opaque):
    """
    Test the dry-run block_sum + compress failure case
    """
    n = 4

    mod = sys.modules[t.__module__]

    def func(x):
        y = dr.block_sum(x, 2)
        return dr.compress(y > 3)

    frozen = dr.freeze(func, auto_opaque=auto_opaque, warn_after=0)

    for i in range(n):
        x = dr.arange(t, i + 4)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == n
    assert frozen.n_cached_recordings == 1


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test86_nested_vcalls(t, auto_opaque):
    """
    Test that nested vcalls are in principle possible.
    """
    mod = sys.modules[t.__module__]

    pkg = get_pkg(t)
    mod = sys.modules[t.__module__]

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    a, b = A(), B()
    a.value = dr.ones(t, 16)

    c = BasePtr(a, a, None, None, b, b)
    s = BasePtr(a, b, None, b, b, a)
    s = dr.reinterpret_array(mod.UInt32, s)

    def func(c, x, s):
        return c.nested(x, s)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):

        x = dr.arange(t, 6)

        res = frozen(c, x, s)
        ref = func(c, x, s)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test87_nested_vcalls_member(t, auto_opaque):
    """
    Tests that a vcall, using an opaque member as the pointer fails correctly.
    """
    pkg = get_pkg(t)
    mod = sys.modules[t.__module__]

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr
    a, b = A(), B()
    a.value = dr.ones(t, 16)

    c = BasePtr(a, a, None, None, b, b)

    b.s = dr.reinterpret_array(mod.UInt32, BasePtr(a))
    dr.make_opaque(b.s)

    def func(c, x):
        return c.nested_self(x)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    x = dr.arange(t, 6)

    with pytest.raises(RuntimeError):
        frozen(c, x)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test88_tensor_indexing(t, auto_opaque):
    """
    Tests that changes in the first dimension of a tensor do not cause re-tracing.
    """
    mod = sys.modules[t.__module__]

    def func(x: mod.TensorXf, row: mod.UInt32, col: mod.UInt32):
        return dr.gather(mod.Float, x.array, row * dr.shape(x)[1] + col)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        shape = ((i + 4), 10)
        x = mod.TensorXf(dr.arange(mod.Float, dr.prod(shape)), shape=shape)
        row = dr.arange(mod.UInt32, i + 3)
        col = dr.arange(mod.UInt32, i + 3) + 1

        res = frozen(x, row, col)
        ref = func(x, row, col)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test89_tensor_slicing(t, auto_opaque):
    """
    Tests that changes in the first dimension of a tensor do not cause re-tracing,
    and slicing works inside of frozen functions.
    """
    mod = sys.modules[t.__module__]

    def func(x: mod.TensorXf):
        return x[:, 3, 1]

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        shape = ((i + 4), 10, 3)
        x = mod.TensorXf(dr.arange(mod.Float, dr.prod(shape)), shape=shape)

        res = frozen(x)
        ref = func(x)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1

@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test90_tensor_slicing(t, auto_opaque):
    """
    Tests dynamic indexing of tensors using the Dr.Jit's slicing implementation
    inside of frozen functions.
    """
    mod = sys.modules[t.__module__]

    def func(x: mod.TensorXf, row: mod.UInt32, col: mod.UInt32):
        res = x[row, col]
        return res

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(4):
        shape = ((i + 5), 10)
        x = mod.TensorXf(dr.arange(mod.Float, dr.prod(shape)), shape=shape)
        # Both row and col must have the same length for advanced indexing
        row = dr.arange(mod.UInt32, i+2)
        col = dr.arange(mod.UInt32, i+2) + 1

        res = frozen(x, row, col)
        ref = func(x, row, col)

        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1

@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test91_grad_doc(t, auto_opaque):
    """
    Tests the code snippet from the docs section on gradients.
    """

    @dr.freeze
    def func(y):
        # Some differentiable operation...
        z = dr.mean(y)
        # Propagate the gradients to the input of the function...
        dr.backward(z)

    x = dr.arange(t, 3)
    dr.enable_grad(x)

    y = dr.square(x)

    # The first time the function is called, it will be recorded and the correct
    # gradients will be accumulated into x.
    func(y)

    # Compare against manually calculated gradient
    assert dr.allclose(dr.grad(x), 2 * 1 / dr.width(x) * x)

    dr.clear_grad(x)

    y = x * 2

    # On subsequent calls the the function will be replayed, and gradients will
    # be accumulated in x.
    func(y)

    # Compare against manually calculated gradient
    assert dr.allclose(dr.grad(x), [2 * 1 / dr.width(x)] * dr.width(x))


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test92_refcycle(t, auto_opaque):
    """
    Tests that traversing PyTrees with direct ref cycles is possible.
    """

    def func(l: list):
        l[0] += 1

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for i in range(3):
        res = [dr.arange(t, i + 3)]
        res.append(res)
        frozen(res)

        ref = [dr.arange(t, i + 3)]
        ref.append(ref)
        func(ref)

        assert dr.allclose(ref[0], res[0])


@pytest.test_arrays("float32, jit, diff, shape=(*)")
def test93_auto_opaque_list(t):
    """
    Tests that traversing PyTrees with direct ref cycles is possible.
    """

    @dr.freeze
    def frozen(x, y, l, c):
        return x + 1
        ...

    @dataclass
    class MyClass:
        z: t

    for i in range(3):
        x = dr.arange(t, i + 2)
        y = t(i)
        l = [t(1), t(i)]
        c = MyClass(t(i))

        frozen(x, y, l, c=c)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test94_exception(t, auto_opaque):
    """
    Tests that raising an exception inside a frozen function does not cause memory
    leaks.
    """

    @dr.freeze
    def frozen(x):
        raise RuntimeError("test")
        return x + 1

    x = dr.arange(t, 3)

    with pytest.raises(RuntimeError):
        frozen(x)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test95_vcall_exception(t, auto_opaque):
    """
    Tests that raising an exception inside a frozen function does not cause memory
    leaks, even if the function uses a vcall.
    """
    pkg = get_pkg(t)
    mod = sys.modules[t.__module__]

    A, B, Base, BasePtr = pkg.A, pkg.B, pkg.Base, pkg.BasePtr

    a, b = A(), B()
    a.value = dr.ones(t, 16)

    b.s = dr.reinterpret_array(mod.UInt32, BasePtr(a))
    dr.make_opaque(b.s)

    c = BasePtr(a, a, None, None, b, b)

    @dr.freeze
    def frozen(c, x):
        c.nested_self(x)
        raise RuntimeError("test")

    x = dr.arange(t, 3)

    with pytest.raises(RuntimeError):
        frozen(x)



@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.mark.parametrize("layout", ["training", "inference"])
def test96_coop_vec(t, auto_opaque, layout):
    """
    Tests that it is possible to evaluate a neural network inside a frozen function.
    """
    skip_if_coopvec_not_supported(t)
    mod = sys.modules[t.__module__]
    Float16 = mod.Float16
    ArrayXf = mod.ArrayXf
    TensorXf16 = mod.TensorXf16

    import drjit.nn as nn

    def func(net, x: ArrayXf):
        return ArrayXf(net(nn.CoopVec(x)))

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    net = nn.Sequential(
        nn.Cast(Float16),
        nn.Linear(2, 32, bias=False),
        nn.LeakyReLU(),
        nn.Linear(-1, 3, bias=False),
        nn.Exp(),
    )

    rng = dr.rng(seed=0)
    net = net.alloc(TensorXf16, size=2, rng=rng)

    net = nn.pack(net, layout=layout)

    rng = dr.rng()
    for i in range(3):
        x = rng.random(ArrayXf, (2, 2 * i + 4))

        res = frozen(net=net, x=x)
        ref = func(net = net, x = x)

        assert dr.allclose(res, ref)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test97_coop_vec_bwd(t, auto_opaque):
    """
    Tests that it is possible to evaluate a neural network inside a frozen function,
    and calculate gradients w.r.t. some loss.
    """
    skip_if_coopvec_not_supported(t)
    mod = sys.modules[t.__module__]
    Float16 = mod.Float16
    ArrayXf = mod.ArrayXf
    TensorXf16 = mod.TensorXf16

    import drjit.nn as nn

    def func(net, x: ArrayXf):
        y = ArrayXf(net(nn.CoopVec(x)))
        loss = dr.squared_norm(y - 1)
        dr.backward(loss)
        return loss

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    net = nn.Sequential(
        nn.Cast(Float16),
        nn.Linear(2, 32, bias=False),
        nn.LeakyReLU(),
        nn.Linear(-1, 3, bias=False),
        nn.Exp(),
    )

    net = net.alloc(TensorXf16, 2)

    net = nn.pack(net, layout="training")
    weights = net['weights']

    rng = dr.rng()
    x = rng.random(ArrayXf, (2, 2))

    for i in range(3):
        dr.enable_grad(weights)
        dr.clear_grad(weights)

        x = rng.random(ArrayXf, (2, i * 2 + 4))

        loss_res = frozen(net, x)
        grad_res = dr.grad(weights)

        dr.clear_grad(weights)

        loss_ref = frozen(net, x)
        grad_ref = dr.grad(weights)

        assert dr.allclose(loss_res, loss_ref)
        assert dr.allclose(grad_res, grad_ref)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test98_changing_list(t, auto_opaque):
    """
    Tests that changing the number of elements in a list fails gracefully.
    """
    @dr.freeze
    def frozen(x: list):
        x.append(x[0] + 1)

    x = [t(1, 2, 3)]
    with pytest.raises(RuntimeError, match="changed its input"):
        frozen(x)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test99_construction_failure(t, auto_opaque):
    """
    Tests that trying to return a variable that cannot be constructed from a frozen
    function fails gracefully.
    """
    mod = sys.modules[t.__module__]

    class NonConstructable:
        DRJIT_STRUCT = {
            "x": t,
        }

        x: t

        def __init__(self, x: t):
            self.x = x

    @dr.freeze
    def frozen(x: t):
        return NonConstructable(x)

    x = t(1, 2, 3)
    with pytest.raises(RuntimeError):
        frozen(x)

    x = t(1, 2, 3, 4)
    with pytest.raises(RuntimeError):
        frozen(x)


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.mark.parametrize("recorded_func", ["kernel", "compress", "block_sum"])
def test100_kernel_history(t, auto_opaque, recorded_func):
    """
    Tests that the kernel history is reproduced when replaying a frozen function.
    """

    if recorded_func == "kernel":
        def func(x):
            return x + 1
    elif recorded_func == "compress":
        def func(x):
            return dr.compress(x > 2)
    elif recorded_func == "block_sum":
        def func(x):
            return dr.block_sum(x, 2)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    x = dr.arange(t, 4)
    dr.make_opaque(x)

    with dr.kernel_history() as history_record:
        frozen(x)

    with dr.kernel_history() as history_replay:
        frozen(x)

    assert len(history_record) == len(history_replay)
    for k1, k2 in zip(history_record, history_replay):
        assert k1.backend == k2.backend
        assert k1.type == k2.type
        if recorded_func == "kernel":
            assert k1.hash == k2.hash
            assert k1.uses_optix == k2.uses_optix
        assert k1.size == k2.size
        assert k1.input_count == k2.input_count
        assert k1.output_count == k2.output_count
        if k1.type == dr.KernelType.JIT:
            assert k1.operation_count == k2.operation_count
        assert k1.recording_mode == dr.KernelRecordingMode.Recorded
        assert k2.recording_mode == dr.KernelRecordingMode.Replayed


@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.test_arrays("float32, jit, diff, shape=(*)")
def test101_enabled(t, auto_opaque):
    """
    Tests that the enabled keyword argument works, and can be changed afterwards.
    """

    def func(x):
        return x + 1

    frozen = dr.freeze(func, auto_opaque=auto_opaque, enabled=False)
    assert not frozen.enabled

    x = dr.arange(t, 10)
    assert dr.allclose(func(x), frozen(x))
    assert frozen.n_recordings == 0

    frozen.enabled = True
    x = dr.arange(t, 11)
    assert dr.allclose(func(x), frozen(x))
    assert frozen.n_recordings == 1

    x = dr.arange(t, 12)
    assert dr.allclose(func(x), frozen(x))
    assert frozen.n_recordings == 1


@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.test_arrays("float32, jit, diff, shape=(*)")
def test102_assignment(t, auto_opaque):
    """
    Tests that assignment of input variables is consistent between frozen and
    non frozen functions.
    """
    def func(x):
        x = x + 1

    frozen = dr.freeze(func, auto_opaque = auto_opaque)

    for i in range(3):
        ref = dr.arange(t, i + 3)
        res = dr.arange(t, i + 3)

        frozen(ref)
        func(res)

        assert dr.allclose(ref, res)

    def func(x):
        x += 1

    frozen = dr.freeze(func, auto_opaque = auto_opaque)

    for i in range(3):
        ref = dr.arange(t, i + 3)
        res = dr.arange(t, i + 3)

        frozen(ref)
        func(res)

        assert dr.allclose(ref, res)

@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.test_arrays("float32, jit, diff, shape=(*)")
def test103_rng(t, auto_opaque):
    """
    Tests a random number generator that is passed to a frozen function and
    advances across calls. A generator seeded with a Python integer converts
    its state to arrays on first use. That changes the structure of the input,
    so the function is recorded a second time and this first call draws twice.
    Seeded with an array, the generator is replayed.
    """
    UInt64 = dr.uint64_array_t(t)

    def func(rng: dr.random.Generator, _):
        return rng.random(t, 10)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)
    x = t(1)

    rng_int = dr.rng()
    assert dr.width(frozen(rng_int, x)) == 10
    assert frozen.n_recordings == 2

    rng_ref = dr.rng(UInt64(0))
    rng_frozen = dr.rng(UInt64(0))

    for i in range(3):
        res = frozen(rng_frozen, x)
        ref = func(rng_ref, x)
        assert dr.allclose(ref, res)

    # Re-seeding replays an existing recording
    n = frozen.n_recordings
    res = frozen(dr.rng(UInt64(0)), x)
    ref = func(dr.rng(UInt64(0)), x)
    assert dr.allclose(ref, res)
    assert frozen.n_recordings == n


@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.test_arrays("float32, jit, shape=(*)")
def test104_batched_gemm(t, auto_opaque):
    """Tests that ``dr.matmul`` on tensors can be recorded and replayed."""
    import numpy as np
    mod = sys.modules[t.__module__]
    TensorXf = mod.TensorXf

    def func(A, B):
        return dr.matmul(A, B)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)
    for i in range(3):
        rng = np.random.default_rng(seed=i)
        A = TensorXf(rng.standard_normal((7, 5)).astype(np.float32))
        B = TensorXf(rng.standard_normal((5, 9)).astype(np.float32))
        res = frozen(A, B)
        ref = func(A, B)
        assert dr.allclose(res, ref, atol=1e-3)


@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.test_arrays("float32, jit, shape=(*)")
def test105_batched_gemm_varying_batch(t, auto_opaque):
    """Replays ``dr.matmul`` on 3-D tensors with varying leading batch
    dim. The FrozenFunction input key only hashes the inner shape
    (``shape[1:]``), so the cached recording is reused across batch
    sizes. Without a dry-run pass the GEMM replay would launch with
    the stale recorded batch extent; this test guards that path."""
    import numpy as np
    mod = sys.modules[t.__module__]
    TensorXf = mod.TensorXf

    def func(A, B):
        return dr.matmul(A, B)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)
    for batch in (2, 5, 3, 1):
        rng = np.random.default_rng(seed=batch)
        A = TensorXf(rng.standard_normal((batch, 4, 8)).astype(np.float32))
        B = TensorXf(rng.standard_normal((batch, 8, 4)).astype(np.float32))
        res = frozen(A, B)
        ref = func(A, B)
        assert tuple(res.shape) == tuple(ref.shape)
        assert dr.allclose(res, ref, atol=1e-3)


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test106_nested_switch(t, auto_opaque):
    """
    Freeze a nested dr.switch that captures opaque scalars at each nesting level,
    then replay it with changing captured values. The per-kernel call-data buffer
    must be rebuilt with the new values on each replay.
    """
    UInt32 = dr.uint32_array_t(t)

    def func(i1, i2, x, a0, a1, c0, c1):
        def leaf0(x): return x + c0
        def leaf1(x): return x + c1
        def top0(i2, x): return dr.switch(i2, [leaf0, leaf1], x) + a0
        def top1(i2, x): return dr.switch(i2, [leaf0, leaf1], x) + a1
        return dr.switch(i1, [top0, top1], i2, x)

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for it in range(4):
        i1 = UInt32(0, 0, 1, 1)
        i2 = UInt32(0, 1, 0, 1)
        x = dr.arange(t, 4) + it
        a0 = dr.opaque(t, 10.0 + it); a1 = dr.opaque(t, 20.0 + it)
        c0 = dr.opaque(t, 1000.0 + it); c1 = dr.opaque(t, 2000.0 + it)

        res = frozen(i1, i2, x, a0, a1, c0, c1)
        ref = func(i1, i2, x, a0, a1, c0, c1)
        assert dr.allclose(res, ref)

    assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test107_frozen_getter(t, auto_opaque):
    """
    Freeze a function performing opaque getters. Replaying with changed
    per-instance opaque values must rebuild the getter value table in the shared
    call-data buffer, i.e. the getter's deferred value references must survive
    into the aggregate.
    """
    pkg = get_pkg(t)
    A, B, BasePtr = pkg.A, pkg.B, pkg.BasePtr
    a, b = A(), B()
    c = BasePtr(a, a, a, b, b)

    @dr.freeze(auto_opaque=auto_opaque)
    def func(c):
        return c.opaque_getter()

    for it in range(4):
        a.opaque = dr.opaque(t, 1.0 + it)
        b.opaque = dr.opaque(t, 2.0 + it)
        res = func(c)
        assert dr.all(res == t([1 + it, 1 + it, 1 + it, 2 + it, 2 + it]))

    assert func.n_recordings == 1


@pytest.test_arrays("float32, jit, diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
@pytest.mark.xfail(reason="Consecutive advanced + slice dims bakes "
                           "advanced_size in the kernel")
def test108_tensor_slicing_advanced_trailing(t, auto_opaque):
    """
    Tests advanced tensor indexing with a trailing slice dimension
    inside frozen functions. The tensor shape is fixed so the freeze
    key matches and replay is attempted with differently sized arrays.
    """
    mod = sys.modules[t.__module__]

    def func(x: mod.TensorXf, row: mod.UInt32):
        return x[row, :]

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    x = mod.TensorXf(dr.arange(mod.Float, 10 * 3), shape=(10, 3))
    for i in range(4):
        row = dr.arange(mod.UInt32, i + 2)

        res = frozen(x, row)
        ref = func(x, row)

        assert dr.allclose(res, ref)



@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test109_replay_frees_temporaries(t, auto_opaque):
    """
    Tests that replaying a frozen function frees intermediate buffers as
    soon as they are no longer needed instead of keeping the whole chain
    alive until the end of the replay.
    """
    n = 1024 * 1024
    nbytes = n * 4
    steps = 16

    @dr.freeze(auto_opaque=auto_opaque)
    def func(x):
        for _ in range(steps):
            x = x + 1
            dr.eval(x)
        return x

    x = dr.arange(t, n)
    dr.eval(x)
    func(x)
    assert func.n_recordings == 1

    # The watermark only grows on fresh allocations, so empty the cache first
    backend = dr.backend_v(t)
    dr.flush_malloc_cache()
    dr.detail.malloc_clear_statistics()
    base = dr.detail.malloc_watermark(backend)

    y = func(x)
    dr.eval(y)
    assert func.n_recordings == 1
    assert dr.all(y == x + steps)

    assert dr.detail.malloc_watermark(backend) - base < 6 * nbytes


@pytest.test_arrays("uint32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test110_namedtuple(t, auto_opaque):
    """
    Tests that namedtuples can be passed to and returned from frozen
    functions.
    """
    from collections import namedtuple

    Pair = namedtuple("Pair", ["a", "b"])

    @dr.freeze(auto_opaque=auto_opaque)
    def func(p):
        return Pair(p.a + p.b, p.a * p.b)

    for i in range(2):
        p = Pair(t(1 + i, 2, 3), t(4, 5 + i, 6))
        res = func(p)
        assert type(res) is Pair
        assert dr.all(res.a == p.a + p.b)
        assert dr.all(res.b == p.a * p.b)

    assert func.n_recordings == 1


def get_custom_type_pkg(t):
    with dr.detail.scoped_rtld_deepbind():
        m = pytest.importorskip("custom_type_ext")
    backend = dr.backend_v(t)
    if backend == dr.JitBackend.LLVM:
        return m.llvm
    elif backend == dr.JitBackend.CUDA:
        return m.cuda
    elif backend == dr.JitBackend.Metal:
        return getattr(m, "metal", None)


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test111_cpp_objects(t, auto_opaque):
    """
    Tests frozen functions whose inputs are C++ objects: an object that is
    reachable through several references, and a Python subclass of a C++
    class with Dr.Jit arrays in its attributes.
    """
    pkg = get_custom_type_pkg(t)

    class Holder(pkg.CustomBase):
        def __init__(self, value, base_value):
            super().__init__(base_value)
            self.v = value

        def value(self):
            return self.v

    @dr.freeze(auto_opaque=auto_opaque)
    def func(nested, a, h):
        return a.value() + a.base_value(), h.value() * h.base_value()

    for i in range(3):
        value = dr.arange(t, 4) + i
        base_value = dr.arange(t, 4) * 2 + i
        a = pkg.CustomA(value, base_value)
        nested = pkg.Nested(a, a)
        h = Holder(value + 1, base_value + 1)

        r0, r1 = func(nested, a, h)
        assert dr.all(r0 == value + base_value)
        assert dr.all(r1 == (value + 1) * (base_value + 1))

    assert func.n_recordings == 1


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
def test112_late_python_binding(t):
    """
    Tests that a C++ object which acquires a Python counterpart while the
    frozen function runs (or in between calls) does not invalidate the
    recording.
    """
    pkg = get_custom_type_pkg(t)

    @dr.freeze
    def func(nested):
        # Accessing the child creates its Python object during the recording
        c = nested.child(0)
        return c.value() + c.base_value()

    for i in range(3):
        value = dr.arange(t, 4) + i
        base_value = dr.arange(t, 4) * 2 + i
        nested = pkg.make_nested(value, base_value)
        res = func(nested)
        assert dr.all(res == value + base_value)
        # Bind the second child in between calls
        nested.child(1)
        res = func(nested)
        assert dr.all(res == value + base_value)

    assert func.n_recordings == 1


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
def test113_python_subclass_of_cpp_class(t):
    """
    Tests that a Python subclass of a C++ class is traversed on both sides:
    the Python attributes and the members of the C++ base, whether the object
    is passed directly or reached through another C++ object.
    """
    pkg = get_custom_type_pkg(t)

    class Holder(pkg.CustomBase):
        def __init__(self, value, base_value):
            super().__init__(base_value)
            self.v = value

        def value(self):
            return self.v

    @dr.freeze
    def func(h, nested):
        c = nested.child(0)
        return h.value() + h.base_value(), c.value() * c.base_value()

    for i in range(3):
        value = dr.arange(t, 4) + i
        base_value = dr.arange(t, 4) * 2 + i
        h = Holder(value, base_value)
        nested = pkg.Nested(Holder(value + 1, base_value + 1),
                            Holder(value + 2, base_value + 2))

        r0, r1 = func(h, nested)
        assert dr.all(r0 == value + base_value)
        assert dr.all(r1 == (value + 1) * (base_value + 1))

    assert func.n_recordings == 1


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
def test114_tensor_rank(t):
    """
    Tests that tensors keep their rank through a frozen function, including
    0-dimensional tensors.
    """
    Tensor = dr.tensor_t(t)

    @dr.freeze
    def func(x):
        return x * 2

    x0 = Tensor(3.0)
    x1 = Tensor(t(3.0))
    assert x0.shape == () and x1.shape == (1,)

    assert func(x0).shape == ()
    assert func(x1).shape == (1,)
    assert func(x0).shape == ()
    assert func.n_recordings == 2


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
def test115_registry_type_change(t):
    """
    Tests that replacing a registered object by an instance of another class
    with the same variable layout forces a new recording, since the recorded
    kernels contain the code of the class seen while recording.
    """
    pkg = get_pkg(t)
    A, B, BasePtr = pkg.A, pkg.B, pkg.BasePtr

    @dr.freeze
    def func(c, xi, yi):
        return c.f(xi, yi)

    xi = t(1, 2, 3)
    yi = t(5, 6, 7)

    a = A()
    c = BasePtr(a, a, a)
    xo, yo = func(c, xi, yi)
    assert dr.all(xo == 2 * yi) and dr.all(yo == -xi)
    del c, a

    b = B()
    c = BasePtr(b, b, b)
    xo, yo = func(c, xi, yi)
    assert dr.all(xo == 3 * yi) and dr.all(yo == xi)
    assert func.n_recordings == 2


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
def test116_property_field(t):
    """
    Tests a ``DRJIT_STRUCT`` field implemented as a property whose getter
    builds a new array on every access.
    """
    class Holder:
        DRJIT_STRUCT = { 'x': t }

        def __init__(self, x):
            self._x = x

        @property
        def x(self):
            return self._x + 0

        @x.setter
        def x(self, value):
            self._x = value

    @dr.freeze
    def func(h):
        return h.x * 2

    for i in range(4):
        h = Holder(dr.arange(t, 8) + i)
        assert dr.all(func(h) == (dr.arange(t, 8) + i) * 2)
    assert func.n_recordings == 1


@pytest.test_arrays("float32, jit, -is_diff, shape=(*)")
def test117_self_reference_collected(t):
    """
    Tests that a frozen function whose layouts refer back to the function
    itself (a reference cycle) is collected by the garbage collector.
    """
    import gc, weakref

    @dr.freeze
    def func(x, f):
        return x + 1

    x = t(1, 2, 3)
    assert dr.all(func(x, func) == x + 1)
    ref = weakref.ref(func)
    del func
    gc.collect()
    assert ref() is None


@pytest.test_arrays("uint32, jit, shape=(*)")
def test118_input_changes_rejected(t):
    """
    Tests how a frozen function that changes anything but the arrays held by
    its input is treated. A change that the function repeats on every call
    raises, since a replay could not reproduce it. A change that the function
    performs only once, such as the reordering of dictionary keys or the
    reshaping of a tensor, costs one extra recording.
    """
    Tensor = dr.tensor_t(t)

    # The diagnostic refers to the modified input by the name of the
    # parameter that holds it, rather than by its position
    def check_raises(func, arg):
        with pytest.raises(RuntimeError, match="changed its input at d"):
            func(arg)

    def check_retraced(func, arg):
        func(arg)
        assert func.n_recordings == 2
        func(arg)
        assert func.n_recordings == 2

    @dr.freeze
    def f1(d):
        d["n"] += 1
    check_raises(f1, {"n": 5, "x": t(1, 2, 3)})

    @dr.freeze
    def f2(d):
        x = d.pop("a")
        d["a"] = x + 10
    check_retraced(f2, {"a": t(0, 1, 2), "b": t(3, 4, 5)})

    @dr.freeze
    def f3(d):
        d["x"] = Tensor(d["x"].array, (2, 3))
    check_retraced(f3, {"x": Tensor(dr.arange(t, 6), (3, 2))})

    @dr.freeze
    def f4(d):
        d["x"] = d["y"] + 1
    check_retraced(f4, {"x": None, "y": t(1, 2, 3)})

    # Assigning a new array is fine
    @dr.freeze
    def f5(d):
        d["x"] = d["x"] + 1
    d = {"x": t(1, 2, 3)}
    f5(d)
    assert dr.all(d["x"] == t(2, 3, 4))


@pytest.test_arrays("uint32, jit, shape=(*)")
def test119_captured_globals(t):
    """
    Tests the set of global variables that a frozen function captures. It is
    determined by scanning the bytecode of the function, whose format depends
    on the Python version, so the two properties that matter are checked
    directly: a global that the function reads must be captured, and an
    attribute name must not be mistaken for one.
    """
    x = t(1, 2, 3)

    # The functions are compiled in a namespace of their own, which stands in
    # for the globals of a module
    def make_frozen(source, **names):
        ns = dict(dr=dr, t=t, **names)
        exec(source, ns)
        return ns, dr.freeze(ns["func"])

    # A global that the function reads is captured, even when its name sits
    # at a high index of the name table (which needs an EXTENDED_ARG prefix)
    attrs = "".join(f" + holder.a{i}" for i in range(300))
    holder = type("Holder", (), { f"a{i}": 0 for i in range(300) })()
    ns, func = make_frozen(f"def func(x):\n    return x{attrs} + scale\n",
                           holder=holder, scale=1)

    assert dr.all(func(x) == x + 1)
    ns["scale"] = 2
    assert dr.all(func(x) == x + 2)
    assert func.n_recordings == 2

    # An attribute name that happens to also be a global is not captured,
    # so that changing that global does not trigger a new recording
    ns, func = make_frozen("def func(x):\n    return x + dr.zeros(t, 3)\n",
                           zeros=1)

    assert dr.all(func(x) == x)
    ns["zeros"] = 2
    assert dr.all(func(x) == x)
    assert func.n_recordings == 1


    # A global that is only read from a lambda, a comprehension or a nested
    # function lives in a code object of its own, which is scanned as well
    ns, func = make_frozen(
        "def func(x):\n"
        "    scale = lambda y: y * factor\n"
        "    return scale(x) + sum(y * weight for y in [x])\n",
        factor=1, weight=0)

    assert dr.all(func(x) == x)
    ns["factor"] = 2
    assert dr.all(func(x) == x * 2)
    ns["weight"] = 1
    assert dr.all(func(x) == x * 3)
    assert func.n_recordings == 3


def test120_function_environment():
    """
    ``FunctionEnvironment`` extracts what a frozen function reads from the
    callable that it wraps: the names of its positional parameters, of the
    global variables that it loads and of its closure variables. The
    extraction reaches into CPython internals, hence this test.
    """
    env = dr.detail.FunctionEnvironment

    # Only the positional parameters are named, in declaration order.
    # Keyword-only parameters, ``*args`` and ``**kwargs`` are left out: a
    # call passes them by name, or beyond the end of the parameter list.
    def f0(a, b, /, c, d=1, *rest, e, g=2, **kw):
        pass

    assert env(f0).arg_names == ("a", "b", "c", "d")
    assert env(lambda: None).arg_names == ()
    assert env(lambda *args, **kwargs: None).arg_names == ()

    # The object of a method is an ordinary parameter
    class MyClass:
        def method(self, x):
            pass

    assert env(MyClass.method).arg_names == ("self", "x")

    # A global that the function reads is captured, an attribute name that
    # happens to look like one is not
    ns = dict(scale=1, zeros=2)
    exec("def func(x):\n    return x * scale + dr.zeros(x, 3)\n", ns)
    e = env(ns["func"])
    assert "scale" in e.global_names
    assert "dr" in e.global_names
    assert "zeros" not in e.global_names

    # Builtins cannot change and are skipped
    exec("def func2(x):\n    return len(x) + scale\n", ns)
    assert env(ns["func2"]).global_names == ("scale",)

    # The captured values are read when the call happens
    assert e.capture()["scale"] == 1
    ns["scale"] = 5
    assert e.capture()["scale"] == 5

    # A global that only a nested code object reads (a lambda, a
    # comprehension or a nested function) is captured too
    exec("def func3(x):\n"
         "    fn = lambda y: y * inner\n"
         "    return [fn(y) + comp for y in x]\n", ns)
    names = env(ns["func3"]).global_names
    assert "inner" in names and "comp" in names

    # Closure variables are captured by name as well
    def outer():
        captured = 7

        def inner(y):
            return y + captured

        return inner

    e = env(outer())
    assert e.free_names == ("captured",)
    assert e.capture()["captured"] == 7


@pytest.test_arrays("float32, jit, shape=(*)")
def test121_scalar_arrays(t):
    """
    Tests that Dr.Jit arrays without a JIT backend (the ``drjit.scalar.*``
    types) can appear anywhere in the input and output. Their entries are
    captured by value, just like a Python ``float``, hence a change of the
    value triggers a new recording.
    """
    @dr.freeze
    def func(v, m, x):
        return {"y": v.x * x + m[1, 1], "v": v}

    v, m = dr.scalar.Array3f(1, 2, 3), dr.scalar.Matrix4f(2)
    x = t(1, 2, 3)

    r = func(v, m, x)
    assert dr.all(r["y"] == t(3, 4, 5))
    assert dr.all(r["v"] == v)

    r = func(v, m, t(4, 5, 6))
    assert dr.all(r["y"] == t(6, 7, 8))
    assert func.n_recordings == 1

    r = func(dr.scalar.Array3f(10, 2, 3), m, t(1, 2, 3))
    assert dr.all(r["y"] == t(12, 22, 32))
    assert func.n_recordings == 2


@pytest.test_arrays("float32, jit, is_diff, shape=(*)")
def test122_input_init_gradients(t):
    """
    Tests that the extra recording of a callable that initializes its input
    does not accumulate the gradients of its aborted first attempt.
    """

    @dr.freeze
    def func(d):
        d.setdefault("y", d["x"] * 2)
        dr.backward(dr.sum(d["x"] * d["p"]))

    p = t(1, 2, 3)
    dr.enable_grad(p)
    d = {"x": t(1, 1, 1), "p": p}
    func(d)
    assert func.n_recordings == 2
    assert dr.all(dr.grad(p) == t(1, 1, 1))

    dr.set_grad(p, 0)
    func(d)
    assert func.n_recordings == 2
    assert dr.all(dr.grad(p) == t(1, 1, 1))


@pytest.test_arrays("float32, jit, shape=(*)")
@pytest.mark.parametrize("auto_opaque", [False, True])
def test123_simd_reduce_changing_width(t, auto_opaque):
    """
    dr.simd_reduce() writes to an allocation whose size depends on the launch
    size. Check that replays with a different input width size it correctly.
    """

    def func(x):
        p, _ = dr.simd_reduce(dr.ReduceOp.Add, x * 3)
        s = dr.sum(dr.simd_reduce(dr.ReduceOp.Add, x * 2)[0])
        a = dr.all(dr.simd_reduce(dr.ReduceOp.And, x * 2 >= 0)[0])
        return (s, p, a, p + s, dr.gather(t, p, dr.uint32_array_t(t)(0)))

    frozen = dr.freeze(func, auto_opaque=auto_opaque)

    for n in (100, 101, 130, 7):
        x = dr.arange(t, n)
        res = frozen(x)
        ref = func(x)
        for a, b in zip(res, ref):
            assert dr.width(a) == dr.width(b)
            assert dr.allclose(a, b)

    assert frozen.n_recordings == 1


@pytest.test_arrays("float32, jit, shape=(*)")
def test124_texture_filter_mode(t):
    mod = sys.modules[t.__module__]
    Texture1f = mod.Texture1f

    def func(tex, pos):
        return tex.eval(pos)

    frozen = dr.freeze(func)

    pos = dr.linspace(t, 0, 1, 5)

    tex = Texture1f([2], 1, False, dr.FilterMode.Nearest, dr.WrapMode.Repeat)
    tex.set_value([0, 1])
    frozen(tex, pos)

    tex = Texture1f([2], 1, False, dr.FilterMode.Linear, dr.WrapMode.Repeat)
    tex.set_value([0, 1])
    res = frozen(tex, pos)
    ref = func(tex, pos)

    assert dr.allclose(res, ref)


@pytest.test_arrays("uint32, jit, tensor")
@pytest.mark.parametrize("shapes", [
    (300, 600),              # Flat array
    (100, 600),              # Flat array, initially small
    ((300,), (600,)),        # 1D tensor
    ((1, 300), (2, 300)),    # Going from one to multiple rows
    ((1, 100), (2, 100))     # Going from one to multiple short rows
])
@pytest.mark.parametrize("func", [
    lambda x: dr.sort(x),
    lambda x: dr.argsort(x),
    lambda x: dr.cumsum(x, axis=-1),
    lambda x: dr.sum(x, axis=-1)
])
def test125_block_size(t, func, shapes):
    """
    Operations on entire arrays must adapt to the array size during replay,
    while those on the rows of a tensor must preserve the row size.
    """
    frozen = dr.freeze(func)

    for shape in shapes:
        x = (dr.arange(dr.array_t(t), dr.prod(shape)) * 7919) % 10007
        if isinstance(shape, tuple):
            x = t(x, shape)
        dr.eval(x)
        res, ref = frozen(x), func(x)
        assert res.shape == ref.shape and dr.all(res == ref, axis=None)

    assert frozen.n_recordings == 1


@pytest.test_arrays("uint32, jit, shape=(*)")
def test126_all_any(t):
    """dr.all() and dr.any() must consider every array entry during replay"""
    frozen = dr.freeze(lambda x: (dr.any(x), dr.all(~x)))

    for i in range(4):
        x = dr.arange(t, 16) == i
        dr.eval(x)
        any_x, all_not_x = frozen(x)
        assert any_x[0] and not all_not_x[0]

    assert frozen.n_recordings == 1
