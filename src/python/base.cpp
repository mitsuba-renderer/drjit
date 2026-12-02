/*
    base.cpp -- Bindings of the ArrayBase type underlying
    all Dr.Jit arrays

    Dr.Jit: A Just-In-Time-Compiler for Differentiable Rendering
    Copyright 2023, Realistic Graphics Lab, EPFL.

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "base.h"
#include "apply.h"
#include "iter.h"
#include "meta.h"
#include "print.h"
#include "shape.h"
#include "slice.h"
#include "inspect.h"
#include "traits.h"
#include "autodiff.h"
#include "reduce.h"
#include <drjit/extra.h>
#include <cmath>
#include <nanobind/typing.h>

#define DR_NB_UNOP(name, op)                                                   \
    static PyObject *nb_##name(PyObject *h0) noexcept {                        \
        return apply<Normal>(op, Py_nb_##name, std::make_index_sequence<1>(),  \
                             h0);                                              \
    }

#define DR_NB_BINOP(name, op)                                                  \
    static PyObject *nb_##name(PyObject *h0, PyObject *h1) noexcept {          \
        return apply<Normal>(op, Py_nb_##name, std::make_index_sequence<2>(),  \
                             h0, h1);                                          \
    }                                                                          \
    static PyObject *nb_inplace_##name(PyObject *h0, PyObject *h1) noexcept {  \
        return apply<InPlace>(op, Py_nb_##name, std::make_index_sequence<2>(), \
                              h0, h1);                                         \
    }

#define DR_MATH_UNOP(name, op)                                                 \
    m.def(#name, [](nb::handle_t<ArrayBase> h0) {                              \
        return nb::steal(apply<Normal>(                                        \
            op, #name, std::make_index_sequence<1>(), h0.ptr()));              \
    }, doc_##name, nb::sig("def " #name "(arg: ArrayT, /) -> ArrayT"));        \
    m.def(#name, [](double v0) { return dr::name(v0); });

#define DR_MATH_UNOP_UINT32(name, op)                                          \
    m.def(#name, [](nb::handle_t<ArrayBase> h0) {                              \
        return nb::steal(apply<Normal>(                                        \
            op, #name, std::make_index_sequence<1>(), h0.ptr()));              \
    }, doc_##name, nb::sig("def " #name "(arg: ArrayT, /) -> ArrayT"));        \
    m.def(#name, [](uint32_t v0) { return dr::name(v0); });

#define DR_MATH_UNOP_PAIR(name, op)                                            \
    m.def(                                                                     \
        #name,                                                                 \
        [](nb::handle_t<ArrayBase> h0) {                                       \
            return apply_ret_pair(op, #name, h0);                              \
        },                                                                     \
        doc_##name,                                                            \
        nb::sig("def " #name "(arg: ArrayT, /) -> tuple[ArrayT, ArrayT]"));    \
    m.def(#name, [](double v0) { return dr::name(v0); });

#define DR_MATH_BINOP(name, op)                                                \
    m.def(#name, [](nb::handle h0, nb::handle h1) {                            \
        if (NB_UNLIKELY(!is_drjit_array(h0) && !is_drjit_array(h1)))           \
            return nb::steal(NB_NEXT_OVERLOAD);                                \
        return nb::steal(apply<Normal>(                                        \
            op, #name, std::make_index_sequence<2>(), h0.ptr(), h1.ptr()));    \
    }, doc_##name);                                                            \
    m.def(#name, [](double v0, double v1) { return dr::name(v0, v1); });

nb::handle array_module;
nb::handle array_submodules[7];
nb::handle array_base;

#define Py_nb_absolute_base Py_nb_absolute
#define Py_nb_multiply_base Py_nb_multiply
#define Py_nb_true_divide_base Py_nb_true_divide
#define Py_nb_remainder_base Py_nb_remainder

DR_NB_UNOP(negative, ArrayOp::Neg)
DR_NB_UNOP(absolute_base, ArrayOp::Abs)
DR_NB_UNOP(invert, ArrayOp::Invert)
DR_NB_BINOP(add, ArrayOp::Add)
DR_NB_BINOP(subtract, ArrayOp::Sub)
DR_NB_BINOP(multiply_base, ArrayOp::Mul)
DR_NB_BINOP(true_divide_base, ArrayOp::TrueDiv)
DR_NB_BINOP(floor_divide, ArrayOp::FloorDiv)
DR_NB_BINOP(lshift, ArrayOp::LShift)
DR_NB_BINOP(rshift, ArrayOp::RShift)
DR_NB_BINOP(remainder_base, ArrayOp::Mod)
DR_NB_BINOP(or, ArrayOp::Or)
DR_NB_BINOP(xor, ArrayOp::Xor)

static PyObject *nb_remainder(PyObject *h0, PyObject *h1) noexcept {
    nb::object o[2] = { nb::borrow(h0), nb::borrow(h1) };

    try {
        if (!o[0].type().is(o[1].type()))
            promote(o, 2);

        if (!is_float(supp(o[0].type())))
            return nb_remainder_base(o[0].ptr(), o[1].ptr());

        nb::object a = o[0], b = o[1], zero = nb::int_(0),
                   trunc = array_module.attr("trunc"),
                   copysign = array_module.attr("copysign");

        auto cmp = [](nb::handle x, nb::handle y, int op) {
            PyObject *r = PyObject_RichCompare(x.ptr(), y.ptr(), op);
            if (!r)
                nb::raise_python_error();
            return nb::steal(r);
        };

        // fmod(a, b). The quotient is exact when |a| < |b|, which also
        // covers infinite 'b' where the FMA below would produce NaN.
        nb::object t = trunc(a / b),
                   m = select(cmp(t, zero, Py_EQ), a, fma(-t, b, a));

        // Match the sign of 'b', including the sign of zero-valued results
        m = select(cmp(m, zero, Py_EQ), copysign(m, b),
                   select(cmp(m, zero, Py_LT) ^ cmp(b, zero, Py_LT), m + b, m));

        return m.release().ptr();
    } catch (nb::python_error &e) {
        e.restore();
        nb::chain_error(PyExc_RuntimeError,
                        "%U.__mod__(): failed (see above)!",
                        nb::type_name(o[0].type()).ptr());
    } catch (const std::exception &e) {
        nb::chain_error(PyExc_RuntimeError, "%U.__mod__(): %s",
                        nb::type_name(o[0].type()).ptr(), e.what());
    }

    return nullptr;
}

static PyObject *nb_inplace_remainder(PyObject *h0, PyObject *h1) noexcept {
    if (!is_float(supp(nb::handle(h0).type())))
        return nb_inplace_remainder_base(h0, h1);

    PyObject *r = nb_remainder(h0, h1);
    if (!r || r == Py_NotImplemented)
        return r;

    if (Py_TYPE(r) == Py_TYPE(h0) && h0 != r) {
        nb::inst_replace_move(h0, r);
        Py_INCREF(h0);
        Py_DECREF(r);
        return h0;
    } else {
        return r;
    }
}

static PyObject *nb_power(PyObject *h0_, PyObject *h1_) noexcept {
    nb::handle h0 = h0_, h1 = h1_;

    try {
        Py_ssize_t i1 = 0;
        double d1 = 0.0;
        if (nb::try_cast(h1, i1) || (nb::try_cast(h1, d1) && (i1 = (Py_ssize_t) d1, (double) i1 == d1))) {
            if (i1 == PY_SSIZE_T_MIN)
                nb::raise("Negative exponent is too large!");

            Py_ssize_t u1 = (i1 < 0) ? -i1 : i1;

            nb::object result;
            if (supp(h0.type()).is_tensor) {
                nb::object shape_ = shape(h0);
                result = array_module.attr("ones")(h0.type(), shape_);
            } else if (is_matrix_v(h0)) {
                result = array_module.attr("identity")(h0.type(), width(h0));
            } else {
                size_t size = width(h0);
                result = array_module.attr("ones")(h0.type(), size);
            }

            nb::object x = nb::borrow(h0);

            while (u1) {
                if (u1 & 1)
                    result *= x;
                x = x * x;
                u1 >>= 1;
            }

            if (i1 < 0)
                result = array_module.attr("rcp")(result);

            return result.release().ptr();
        } else {
            nb::object log2 = array_module.attr("log2"),
                       exp2 = array_module.attr("exp2");

            return exp2(log2(h0) * h1).release().ptr();
        }
    } catch (nb::python_error &e) {
        e.restore();
        nb::chain_error(PyExc_RuntimeError,
                        "drjit.power(<%U>, <%U>): failed (see above)!",
                        nb::inst_name(h0).ptr(), nb::inst_name(h1).ptr());
    } catch (const std::exception &e) {
        nb::chain_error(PyExc_RuntimeError, "drjit.power(<%U>, <%U>): %s",
                        nb::inst_name(h0).ptr(), nb::inst_name(h1).ptr(), e.what());
    }

    return nullptr;
}

static PyObject *nb_inplace_power(PyObject *h0, PyObject *h1) noexcept {
    PyObject *r = nb_power(h0, h1);
    if (!r || r == Py_NotImplemented)
        return nullptr;

    if (Py_TYPE(r) == Py_TYPE(h0) && h0 != r) {
        nb::inst_replace_move(h0, r);
        Py_INCREF(h0);
        Py_DECREF(r);
        return h0;
    } else {
        return r;
    }
}

static nb::object matmul(nb::handle h0, nb::handle h1, bool At = false,
                         bool Bt = false);

static PyObject *nb_multiply(PyObject *h0, PyObject *h1) noexcept {
    if (!is_matrix_v(h0) && !is_matrix_v(h1)) {
        return nb_multiply_base(h0, h1);
    } else {
        try {
            return matmul(h0, h1).release().ptr();
        } catch (...) {
            Py_INCREF(Py_NotImplemented);
            return Py_NotImplemented;
        }
    }
}

static PyObject *nb_inplace_multiply(PyObject *h0, PyObject *h1) noexcept {
    if (!is_matrix_v(h0) && !is_matrix_v(h1)) {
        return nb_inplace_multiply_base(h0, h1);
    } else {
        PyObject *r;

        try {
            r = matmul(h0, h1).release().ptr();
        } catch (...) {
            Py_INCREF(Py_NotImplemented);
            return Py_NotImplemented;
        }

        if (Py_TYPE(r) == Py_TYPE(h0) && h0 != r) {
            nb::inst_replace_move(h0, r);
            Py_INCREF(h0);
            Py_DECREF(r);
            return h0;
        } else {
            return r;
        }
    }
}

static PyObject *nb_absolute(PyObject *h0) noexcept {
    nb::object o = nb::steal(nb_absolute_base(h0));
    if (o.is_valid()) {
        const ArraySupplement &s = supp(o.type());

        if (s.is_complex)
            o = o[0];
        else if (s.is_quaternion)
            o = o[3];
    }
    return o.release().ptr();
}


static nb::object rcp(nb::handle_t<ArrayBase> h0);

static bool needs_special_division(nb::handle h0, nb::handle h1) {
    return is_special_v(h0) || is_special_v(h1) ||
           (is_drjit_array(h0) && is_drjit_array(h1) &&
            supp(h0.type()).ndim > supp(h1.type()).ndim);
}

static PyObject *nb_true_divide(PyObject *h0, PyObject *h1) noexcept {
    if (!needs_special_division(h0, h1)) {
        return nb_true_divide_base(h0, h1);
    } else {
        try {
            return (nb::handle(h0) * array_module.attr("rcp")(nb::handle(h1))).release().ptr();
        } catch (...) {
            Py_INCREF(Py_NotImplemented);
            return Py_NotImplemented;
        }
    }
}

static PyObject *nb_inplace_true_divide(PyObject *h0, PyObject *h1) noexcept {
    if (!needs_special_division(h0, h1)) {
        return nb_inplace_true_divide_base(h0, h1);
    } else {
        PyObject *r = nb_true_divide(h0, h1);
        if (!r || r == Py_NotImplemented)
            return r;

        if (Py_TYPE(r) == Py_TYPE(h0) && h0 != r) {
            nb::inst_replace_move(h0, r);
            Py_INCREF(h0);
            Py_DECREF(r);
            return h0;
        } else {
            return r;
        }
    }
}

static PyObject *nb_matrix_multiply(PyObject *h0, PyObject *h1) noexcept {
    try {
        return matmul(h0, h1).release().ptr();
    } catch (...) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
}

static PyObject *nb_inplace_matrix_multiply(PyObject *h0, PyObject *h1) noexcept {
    try {
        PyObject *r = matmul(h0, h1).release().ptr();

        if (Py_TYPE(r) == Py_TYPE(h0) && h0 != r) {
            nb::inst_replace_move(h0, r);
            Py_INCREF(h0);
            Py_DECREF(r);
            return h0;
        } else {
            return r;
        }
    } catch (...) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
}

template<ApplyMode Mode>
PyObject *py_and(PyObject *h0, PyObject *h1) noexcept {
    ArrayMeta lhs_meta = meta_get(h0);
    ArrayMeta rhs_meta = meta_get(h1);

    if (lhs_meta.type == rhs_meta.type ||
        rhs_meta.type != (uint16_t) VarType::Bool) {
        return apply<Mode>(ArrayOp::And, Py_nb_and,
                           std::make_index_sequence<2>(), h0, h1);
    } else {
        // Zero out `False` indices in mask
        nb::handle self_tp = nb::handle(h0).type();
        nb::object zero =
            array_module.attr("zeros")(self_tp, ::shape(h0));
        nb::object result =
            select(nb::borrow(h1), nb::borrow(h0), nb::borrow(zero));
        return result.release().ptr();
    }
}

static PyObject *nb_and(PyObject *h0, PyObject *h1) noexcept {
    return py_and<Normal>(h0, h1);
}

static PyObject *nb_inplace_and(PyObject *h0, PyObject *h1) noexcept {
    return py_and<InPlace>(h0, h1);
}

static PyObject *tp_richcompare(PyObject *h0, PyObject *h1, int slot) noexcept {
    return apply<RichCompare>(ArrayOp::Richcmp, slot,
                              std::make_index_sequence<2>(), h0, h1);
}

// The following function implements swizzling without having to
// implement a huge number of properties.
static NB_NOINLINE nb::handle tp_getattro_fallback(nb::handle h0, nb::handle h1) noexcept {
    nb::object result;

    {
        nb::error_scope es;

        const ArraySupplement &s0 = supp(h0.type());
        const char *name = nb::borrow<nb::str>(h1).c_str();

        if (s0.ndim && s0.shape[0] != DRJIT_DYNAMIC &&
            (s0.is_vector || s0.is_quaternion)) {
            size_t in_size      = s0.shape[0],
                   swizzle_size = strlen(name);
            bool valid = true;

            for (size_t i = 0; i < swizzle_size; ++i) {
                switch (name[i]) {
                    case 'x': valid &= in_size >= 1; break;
                    case 'y': valid &= in_size >= 2; break;
                    case 'z': valid &= in_size >= 3; break;
                    case 'w': valid &= in_size >= 4; break;
                    default: valid = false; break;
                }
            }

            if (valid && swizzle_size > 0) {
                ArrayMeta m2 = s0;
                m2.shape[0] = (uint8_t) (swizzle_size <= 4 ? swizzle_size
                                                           : DRJIT_DYNAMIC);

                try {
                    nb::handle tp2 = swizzle_size == s0.shape[0] ?
                        h0.type() :
                        meta_get_type(m2);
                    const ArraySupplement &s2 = supp(tp2);

                    ArraySupplement::Item item = s0.item;
                    ArraySupplement::SetItem set_item = s2.set_item;

                    nb::object o2 = nb::inst_alloc_zero(tp2);
                    if (s2.shape[0] == DRJIT_DYNAMIC)
                        s2.init(swizzle_size, inst_ptr(o2));

                    for (size_t i = 0; i < swizzle_size; ++i) {
                        Py_ssize_t swizzle_index;

                        switch (name[i]) {
                            default:
                            case 'x': swizzle_index = 0; break;
                            case 'y': swizzle_index = 1; break;
                            case 'z': swizzle_index = 2; break;
                            case 'w': swizzle_index = 3; break;
                        }

                        nb::object tmp = nb::steal(item(h0.ptr(), swizzle_index));
                        if (!tmp.is_valid()) {
                            PyErr_Clear();
                            o2.reset();
                            break;
                        }

                        if (set_item(o2.ptr(), (Py_ssize_t) i, tmp.ptr())) {
                            PyErr_Clear();
                            o2.reset();
                            break;
                        }
                    }

                    result = std::move(o2);
                } catch (...) {
                    // Existing AttributeError will be re-raised.
                }
            }
        }
    }

    if (result.is_valid())
        PyErr_Clear();

    return result.release();
}

static NB_NOINLINE int tp_setattro_fallback(nb::handle h0, nb::handle h1, nb::handle h2) noexcept {
    int rv = -1;
    {
        nb::error_scope es;

        nb::handle tp0 = h0.type(), tp2 = h2.type();
        const ArraySupplement &s0 = supp(tp0);
        const char *name = nb::borrow<nb::str>(h1).c_str();

        if (s0.ndim && s0.shape[0] != DRJIT_DYNAMIC &&
            (s0.is_vector || s0.is_quaternion)) {
            size_t dst_size     = s0.shape[0],
                   swizzle_size = strlen(name);
            bool valid = swizzle_size > 0;

            for (size_t i = 0; i < swizzle_size; ++i) {
                switch (name[i]) {
                    case 'x': valid &= dst_size >= 1; break;
                    case 'y': valid &= dst_size >= 2; break;
                    case 'z': valid &= dst_size >= 3; break;
                    case 'w': valid &= dst_size >= 4; break;
                    default: valid = false; break;
                }
            }

            valid &= swizzle_size > 0;

            ArraySupplement::Item item = nullptr;

            if (valid && is_drjit_type(tp2)) {
                const ArraySupplement &s2 = supp(tp2);
                if (s2.ndim && s2.shape[0] != DRJIT_DYNAMIC && s2.item)
                    item = s2.item;

                if (item && s2.shape[0] != swizzle_size) {
                    rv = -2;
                    valid = false;
                }
            }

            if (valid) {
                ArraySupplement::SetItem set_item = s0.set_item;

                try {
                    bool fail = false;
                    for (size_t i = 0; i < swizzle_size; ++i) {
                        Py_ssize_t swizzle_index;

                        switch (name[i]) {
                            default:
                            case 'x': swizzle_index = 0; break;
                            case 'y': swizzle_index = 1; break;
                            case 'z': swizzle_index = 2; break;
                            case 'w': swizzle_index = 3; break;
                        }

                        nb::object tmp =
                            item ? nb::steal(item(h2.ptr(), (Py_ssize_t) i))
                                 : nb::borrow(h2);

                        if (!tmp.is_valid()) {
                            PyErr_Clear();
                            fail = true;
                            break;
                        }

                        if (set_item(h0.ptr(), swizzle_index, tmp.ptr())) {
                            PyErr_Clear();
                            fail = true;
                            break;
                        }
                    }

                    if (!fail)
                        rv = 0;
                } catch (...) {
                    // Existing AttributeError will be re-raised.
                }
            }
        }
    }

    if (rv == -2) {
        PyErr_Clear();
        PyErr_SetString(PyExc_IndexError, "Mismatched sizes in swizzle assignment.");
        rv = -1;
    } if (rv == 0) {
        PyErr_Clear();
    }

    return rv;
}

static PyObject *tp_getattro(PyObject *h0, PyObject *h1) noexcept {
    PyObject *o = PyObject_GenericGetAttr(h0, h1);
    if (NB_UNLIKELY(!o))
        o = tp_getattro_fallback(h0, h1).ptr();
    return o;
}

static int tp_setattro(PyObject *h0, PyObject *h1, PyObject *h2) noexcept {
    int rv = PyObject_GenericSetAttr(h0, h1, h2);
    if (NB_UNLIKELY(rv))
        rv = tp_setattro_fallback(h0, h1, h2);
    return rv;
}

static PyObject *tp_hash(PyObject *h) noexcept {
    return PyLong_FromSize_t((size_t) (((uintptr_t) h) / sizeof(void *)));
}

template <int Index> nb::object xyzw_getter(nb::handle_t<ArrayBase> h) {
    const ArraySupplement &s = supp(h.type());

    if (NB_UNLIKELY((!s.is_vector && !s.is_quaternion) || s.ndim == 0 ||
                    s.shape[0] == DRJIT_DYNAMIC || Index >= s.shape[0])) {
        nb::str name = nb::inst_name(h);
        nb::raise("%s does not have a '%c' component.", name.c_str(),
                  "xyzw"[Index]);
    }

    return nb::steal(s.item(h.ptr(), (Py_ssize_t) Index));
}

template <int Index>
void xyzw_setter(nb::handle_t<ArrayBase> h, nb::handle value) {
    const ArraySupplement &s = supp(h.type());

    if (NB_UNLIKELY((!s.is_vector && !s.is_quaternion) || s.ndim == 0 ||
                    s.shape[0] == DRJIT_DYNAMIC || Index >= s.shape[0])) {
        nb::str name = nb::inst_name(h);
        nb::raise("%s does not have a '%c' component.", name.c_str(),
                  "xyzw"[Index]);
    }

    if (s.set_item(h.ptr(), (Py_ssize_t) Index, value.ptr()))
        nb::raise_python_error();
}

template <int Index> nb::object complex_getter(nb::handle_t<ArrayBase> h) {
    const ArraySupplement &s = supp(h.type());

    if (NB_UNLIKELY(!s.is_complex)) {
        if constexpr (Index == 0) {
            return nb::borrow(h);
        } else {
            return array_module.attr("zeros")(h.type(), array_module.attr("shape")(h));
        }
    }

    return nb::steal(s.item(h.ptr(), (Py_ssize_t) Index));
}

template <int Index>
void complex_setter(nb::handle_t<ArrayBase> h, nb::handle value) {
    const ArraySupplement &s = supp(h.type());

    if (NB_UNLIKELY(!s.is_complex)) {
        nb::raise_type_error(
            "type '%s' is not complex-valued, cannot assign to '%s'.",
            nb::inst_name(h).c_str(), Index == 0 ? "real" : "imag");
    }

    if (s.set_item(h.ptr(), (Py_ssize_t) Index, value.ptr()))
        nb::raise_python_error();
}

// Specialized transpose/matrix multiplication implementations for scalar-mode
// arrays which cannot use the ``ad_var_*`` functionality.

/// Allocate an uninitialized flat array of the given type and length
static nb::object alloc_flat(const ArraySupplement &s, nb::handle tp, size_t size) {
    nb::object result = nb::inst_alloc(tp);
    s.init(size, inst_ptr(result));
    nb::inst_mark_ready(result);
    return result;
}

/// Reference GEMM. ``GemmBatch`` reduce dims are not implemented (AD only).
template <typename T>
static void gemm_ref(const T *a, const T *b, T *c, bool At, bool Bt, size_t M,
                     size_t N, size_t K, const GemmBatch *batch, size_t grid) {
    // Half precision inputs accumulate at single precision, as in the JIT kernels
    using Value = std::conditional_t<std::is_same_v<T, drjit::half>, float, T>;
    size_t n = batch ? batch->n_bdims : 0;

    for (size_t g = 0; g < grid; ++g) {
        size_t lin = g, oa = 0, ob = 0;
        for (size_t d = 0; d < n; ++d) {
            oa += (lin % batch->extent[d]) * batch->a_stride[d];
            ob += (lin % batch->extent[d]) * batch->b_stride[d];
            lin /= batch->extent[d];
        }

        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                Value accum = 0;
                for (size_t k = 0; k < K; ++k)
                    accum += Value(a[oa + (At ? k * M + i : i * K + k)]) *
                             Value(b[ob + (Bt ? j * K + k : k * N + j)]);
                c[(g * M + i) * N + j] = T(accum);
            }
        }
    }
}

/// Scalar-backend replacement for ``ad_var_batched_gemm()``, returns the flat
/// array of the output tensor
static nb::object gemm_scalar(nb::handle a, nb::handle b, bool At, bool Bt,
                              size_t M, size_t N, size_t K,
                              const GemmBatch *batch) {
    nb::handle tp = a.type();
    const ArraySupplement &s = supp(tp);

    size_t grid = 1;
    for (size_t d = 0, n = batch ? batch->n_bdims : 0; d < n; ++d)
        grid *= batch->extent[d];

    nb::object c = alloc_flat(s, tp, grid * M * N);

    #define DR_GEMM_REF(T)                                                     \
        gemm_ref((const T *) s.data(inst_ptr(a)),                              \
                 (const T *) s.data(inst_ptr(b)),                              \
                 (T *) s.data(inst_ptr(c)), At, Bt, M, N, K, batch, grid)

    switch ((VarType) s.type) {
        case VarType::Float16: DR_GEMM_REF(drjit::half); break;
        case VarType::Float32: DR_GEMM_REF(float); break;
        case VarType::Float64: DR_GEMM_REF(double); break;
        default:
            nb::raise("unsupported element type '%s'. The matrix "
                      "multiplication only supports the floating point types "
                      "Float16, Float32, and Float64.",
                      jit_type_name((VarType) s.type));
    }

    #undef DR_GEMM_REF

    return c;
}

/// Scalar-backend replacement for ``ad_var_transpose()``
static nb::object transpose_scalar(nb::handle a, size_t batch, size_t M,
                                   size_t N) {
    nb::handle tp = a.type();
    const ArraySupplement &s = supp(tp);
    nb::object c = alloc_flat(s, tp, batch * M * N);

    size_t tsize = jit_type_size((VarType) s.type), stride = tsize * M * N;
    const uint8_t *src = (const uint8_t *) s.data(inst_ptr(a));
    uint8_t *dst = (uint8_t *) s.data(inst_ptr(c));

    for (size_t b = 0; b < batch; ++b, src += stride, dst += stride)
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
                memcpy(dst + (j * M + i) * tsize, src + (i * N + j) * tsize,
                       tsize);

    return c;
}

// Transpose the last two dimensions of a row-major Dr.Jit tensor. The caller
// must ensure ``shape.size() >= 2``.
static nb::object tensor_transpose_mT(nb::handle_t<ArrayBase> h) {
    nb::handle tp = h.type();
    const ArraySupplement &s = supp(tp);
    const dr::vector<size_t> &shape = s.tensor_shape(inst_ptr(h));

    size_t r = shape.size();
    size_t M = shape[r - 2], N = shape[r - 1];
    size_t batch = 1;
    for (size_t i = 0; i < r - 2; ++i)
        batch *= shape[i];

    nb::tuple_builder shape_builder(r);
    for (size_t i = 0; i < r - 2; ++i)
        shape_builder.put(shape[i]);
    shape_builder.put(N);
    shape_builder.put(M);
    nb::tuple shape_out = shape_builder.commit();

    // Empty output: no underlying element, return a zero-valued tensor.
    // Also reached when either matrix dim is zero — the output is empty
    // regardless of the batch size.
    if (batch == 0 || M == 0 || N == 0)
        return array_module.attr("zeros")(tp, shape_out);

    nb::object array_in = nb::steal(s.tensor_array(h.ptr()));
    const ArraySupplement &sa = supp(array_in.type());

    if ((JitBackend) sa.backend == JitBackend::None)
        return tp(transpose_scalar(array_in, batch, M, N), shape_out);

    uint64_t i_out = ad_var_transpose(sa.index(inst_ptr(array_in)),
                                      (uint32_t) batch,
                                      (uint32_t) M, (uint32_t) N);

    nb::object array_out = nb::inst_alloc(array_in.type());
    sa.init_index(i_out, inst_ptr(array_out));
    nb::inst_mark_ready(array_out);
    ad_var_dec_ref(i_out);

    return tp(array_out, shape_out);
}

// Matrix-style transpose of a statically-shaped 2-D ``Matrix`` array: swaps
// the two leading dimensions by directly permuting the fixed-size entries.
static nb::object matrix_transpose(nb::handle_t<ArrayBase> h) {
    const ArraySupplement &s = supp(h.type());
    nb::object result = nb::inst_alloc_zero(h.type());
    for (size_t i = 0; i < s.shape[0]; ++i)
        for (size_t j = 0; j < s.shape[1]; ++j)
            result[i][j] = h[j][i];
    return result;
}

// ``.T`` — transpose. For fixed-size matrix types, reverses the two static
// dimensions. For tensors, follows PyTorch semantics: only 2-D tensors are
// accepted; higher-rank tensors must use ``.mT`` to transpose just the
// last two dimensions.
static nb::object transpose_getter(nb::handle_t<ArrayBase> h) {
    const ArraySupplement &s = supp(h.type());

    if (s.is_matrix)
        return matrix_transpose(h);

    if (s.is_tensor) {
        size_t r = s.tensor_shape(inst_ptr(h)).size();
        if (NB_UNLIKELY(r != 2))
            nb::raise_type_error(
                "'.T' is only defined for 2-D tensors (got rank %zu). "
                "For higher-rank tensors, use '.mT' to transpose the "
                "last two dimensions.", r);
        return tensor_transpose_mT(h);
    }

    nb::raise_type_error("'%s' is not a matrix or tensor type.",
                         nb::inst_name(h).c_str());
}

// ``.mT`` — matrix transpose. Swaps the last two dimensions of a tensor
// (batch dimensions are preserved) or of a fixed-size matrix. For
// fixed-size matrix types this is equivalent to ``.T``.
static nb::object matrix_transpose_getter(nb::handle_t<ArrayBase> h) {
    const ArraySupplement &s = supp(h.type());

    if (s.is_matrix)
        return matrix_transpose(h);

    if (s.is_tensor) {
        size_t r = s.tensor_shape(inst_ptr(h)).size();
        if (NB_UNLIKELY(r < 2))
            nb::raise_type_error(
                "'.mT' requires at least 2 dimensions (got rank %zu).",
                r);
        return tensor_transpose_mT(h);
    }

    nb::raise_type_error("'%s' is not a matrix or tensor type.",
                         nb::inst_name(h).c_str());
}

static int nb_bool(PyObject *o) noexcept {
    PyTypeObject *tp = Py_TYPE(o);
    const ArraySupplement &s = supp(tp);

    if (NB_UNLIKELY(s.type != (uint16_t) VarType::Bool)) {
        nb::str name = nb::type_name(tp);
        PyErr_Format(PyExc_TypeError,
                     "%U.__bool__(): implicit conversion to 'bool' is only "
                     "supported for scalar mask arrays.",
                     name.ptr());
        return -1;
    }

    if (s.is_tensor) {
        nb::object array = nb::steal(s.tensor_array(o));
        return nb_bool(array.ptr());
    }

    if (NB_UNLIKELY(s.ndim != 1)) {
        nb::str name = nb::type_name(tp);
        PyErr_Format(
            PyExc_RuntimeError,
            "%U.__bool__(): implicit conversion to 'bool' requires an "
            "array with at most 1 dimension (this one has %i dimensions).",
            name.ptr(), (int) s.ndim);
        return -1;
    }

    Py_ssize_t length = s.shape[0];
    if (length == DRJIT_DYNAMIC)
        length = (Py_ssize_t) s.len(inst_ptr(o));

    if (NB_UNLIKELY(length != 1)) {
        nb::str name = nb::type_name(tp);
        PyErr_Format(
            PyExc_RuntimeError,
            "%U.__bool__(): implicit conversion to 'bool' requires an "
            "array with at most 1 element (this one has %zd elements).",
            name.ptr(), length);
        return -1;
    }

    PyObject *result = s.item(o, 0);
    if (!result)
        return -1;
    Py_DECREF(result);

    if (result == Py_True) {
        return 1;
    } else if (result == Py_False) {
        return 0;
    } else {
        nb::str name = nb::type_name(tp);
        PyErr_Format(PyExc_RuntimeError, "%U.__bool__(): internal error!");
        return -1;
    }
}

static PyObject *nb_positive(PyObject *o) noexcept {
    Py_INCREF(o);
    return o;
}

#define DR_ARRAY_SLOT(name)                                                    \
    { Py_##name, (void *) name }

static PyType_Slot array_base_slots[] = {
    // Unary operations
    DR_ARRAY_SLOT(nb_absolute),
    DR_ARRAY_SLOT(nb_negative),
    DR_ARRAY_SLOT(nb_invert),
    DR_ARRAY_SLOT(nb_positive),

    /// Binary arithmetic operations
    DR_ARRAY_SLOT(nb_add),
    DR_ARRAY_SLOT(nb_inplace_add),
    DR_ARRAY_SLOT(nb_subtract),
    DR_ARRAY_SLOT(nb_inplace_subtract),
    DR_ARRAY_SLOT(nb_multiply),
    DR_ARRAY_SLOT(nb_inplace_multiply),
    DR_ARRAY_SLOT(nb_true_divide),
    DR_ARRAY_SLOT(nb_inplace_true_divide),
    DR_ARRAY_SLOT(nb_floor_divide),
    DR_ARRAY_SLOT(nb_inplace_floor_divide),
    DR_ARRAY_SLOT(nb_lshift),
    DR_ARRAY_SLOT(nb_inplace_lshift),
    DR_ARRAY_SLOT(nb_rshift),
    DR_ARRAY_SLOT(nb_inplace_rshift),
    DR_ARRAY_SLOT(nb_remainder),
    DR_ARRAY_SLOT(nb_inplace_remainder),
    DR_ARRAY_SLOT(nb_power),
    DR_ARRAY_SLOT(nb_inplace_power),
    DR_ARRAY_SLOT(nb_matrix_multiply),
    DR_ARRAY_SLOT(nb_inplace_matrix_multiply),

    /// Binary bit/mask operations
    DR_ARRAY_SLOT(nb_and),
    DR_ARRAY_SLOT(nb_inplace_and),
    DR_ARRAY_SLOT(nb_or),
    DR_ARRAY_SLOT(nb_inplace_or),
    DR_ARRAY_SLOT(nb_xor),
    DR_ARRAY_SLOT(nb_inplace_xor),

    /// Miscellaneous
    DR_ARRAY_SLOT(tp_iter),
    DR_ARRAY_SLOT(tp_hash),
    DR_ARRAY_SLOT(tp_repr),
    DR_ARRAY_SLOT(tp_richcompare),
    DR_ARRAY_SLOT(sq_length),
    DR_ARRAY_SLOT(mp_length),
    DR_ARRAY_SLOT(nb_bool),
    DR_ARRAY_SLOT(mp_subscript),
    DR_ARRAY_SLOT(mp_ass_subscript),
    DR_ARRAY_SLOT(tp_getattro),
    DR_ARRAY_SLOT(tp_setattro),

    { 0, nullptr }
};

namespace drjit {
    template <typename T> T fma(const T &a, const T &b, const T &c) {
        return fmadd(a, b, c);
    }
};

nb::object fma(nb::handle h0, nb::handle h1, nb::handle h2) {
    if (!is_drjit_array(h0) && !is_drjit_array(h1) && !is_drjit_array(h2))
        return nb::steal(NB_NEXT_OVERLOAD);

    PyObject *o =
        apply<Normal>(ArrayOp::Fma, "fma", std::make_index_sequence<3>(),
                      h0.ptr(), h1.ptr(), h2.ptr());

    if (!o)
        nb::raise_python_error();

    return nb::steal(o);
}

static nb::object rcp(nb::handle_t<ArrayBase> h0) {
    return nb::steal(apply<Normal>(
        ArrayOp::Rcp, "rcp", std::make_index_sequence<1>(), h0.ptr()));
}

nb::object matmul(nb::handle h0, nb::handle h1, bool At, bool Bt) {
    const nb::handle tp0 = h0.type(),
                     tp1 = h1.type();
    bool d0 = is_drjit_type(tp0), d1 = is_drjit_type(tp1);

    bool type_error = false, value_error = false;
    try {
        auto outer_static = [](const ArrayMeta &m) {
            return m.ndim > 0 && m.shape[0] != DRJIT_DYNAMIC;
        };

        if (d0 && d1) {
            const ArraySupplement &s0 = supp(tp0), &s1 = supp(tp1);

            if (s0.is_tensor || s1.is_tensor) {
                if (!s0.is_tensor || !s1.is_tensor || !tp0.is(tp1))
                    nb::raise(
                        "operands must share the same element type and backend "
                        "(got %s and %s).",
                        nb::type_name(tp0).c_str(),
                        nb::type_name(tp1).c_str());

                const dr::vector<size_t> &shape_a =
                    s0.tensor_shape(inst_ptr(h0));
                const dr::vector<size_t> &shape_b =
                    s1.tensor_shape(inst_ptr(h1));

                if (shape_a.size() == 0 || shape_b.size() == 0) {
                    value_error = true;
                    nb::raise("0-D (scalar) tensor inputs are not supported.");
                }

                // 1-D operands follow NumPy ``matmul`` semantics: ``A``
                // is treated as ``(1, K)`` (the prepended axis is dropped
                // from the output), ``B`` as ``(K, 1)`` (the appended
                // axis is dropped). Transpose flags are meaningless on a
                // 1-D operand and are rejected.
                size_t ra = shape_a.size(), rb = shape_b.size();
                bool a_is_1d = (ra == 1), b_is_1d = (rb == 1);

                if (a_is_1d && At) {
                    value_error = true;
                    nb::raise("At=True is invalid for a 1-D 'A' operand.");
                }
                if (b_is_1d && Bt) {
                    value_error = true;
                    nb::raise("Bt=True is invalid for a 1-D 'B' operand.");
                }

                // Reduce ``At == Bt == True`` to the single-transpose
                // case via the identity ``A^T @ B^T = (B @ A)^T``; the
                // underlying GEMM kernel only handles one transpose.
                if (At && Bt)
                    return matmul(h1, h0, false, false).attr("mT");

                // Last two dims are the matrix dims (subject to At/Bt
                // for ndim >= 2); leading dims are the batch prefix,
                // broadcast with NumPy rules.
                size_t M, K_a, K_b, N;
                if (a_is_1d) {
                    M = 1; K_a = shape_a[0];
                } else {
                    M   = At ? shape_a[ra - 1] : shape_a[ra - 2];
                    K_a = At ? shape_a[ra - 2] : shape_a[ra - 1];
                }
                if (b_is_1d) {
                    K_b = shape_b[0]; N = 1;
                } else {
                    K_b = Bt ? shape_b[rb - 1] : shape_b[rb - 2];
                    N   = Bt ? shape_b[rb - 2] : shape_b[rb - 1];
                }
                if (K_a != K_b) {
                    value_error = true;
                    nb::raise("shape mismatch: A has K=%zu (At=%s), "
                              "B has K=%zu (Bt=%s).",
                              K_a, At ? "True" : "False",
                              K_b, Bt ? "True" : "False");
                }

                // Right-aligned broadcast over the batch prefixes (``d=0``
                // is innermost; missing leading axes default to 1, NumPy
                // prepend rules). Per-operand strides are 0 along broadcast
                // dims and a running product of non-broadcast extents
                // otherwise, so the kernel can decode batch indices in
                // place without a separate broadcast pass.
                size_t na  = a_is_1d ? 0 : (ra - 2),
                       nb_ = b_is_1d ? 0 : (rb - 2);
                size_t n = na > nb_ ? na : nb_;

                if (n > DRJIT_GEMM_MAX_BDIMS) {
                    value_error = true;
                    nb::raise("tensor matmul: batch rank %zu exceeds the "
                              "maximum of %u.",
                              n, (unsigned) DRJIT_GEMM_MAX_BDIMS);
                }


                GemmBatch gb = { };
                gb.n_bdims = (uint32_t) n;
                gb.n_rdims = 0;

                size_t a_run = a_is_1d ? shape_a[0]
                                       : shape_a[ra - 2] * shape_a[ra - 1];
                size_t b_run = b_is_1d ? shape_b[0]
                                       : shape_b[rb - 2] * shape_b[rb - 1];
                size_t grid_count = 1;
                for (size_t d = 0; d < n; ++d) {
                    size_t ea = (d < na)  ? shape_a[na  - 1 - d] : 1;
                    size_t eb = (d < nb_) ? shape_b[nb_ - 1 - d] : 1;
                    if (ea != eb && ea != 1 && eb != 1) {
                        value_error = true;
                        nb::raise("cannot broadcast batch prefixes of "
                                  "A and B along dim %zu (got %zu vs %zu).",
                                  d, ea, eb);
                    }
                    size_t e = (ea > eb) ? ea : eb;
                    gb.extent[d] = (uint32_t) e;
                    grid_count  *= e;

                    if (ea == 1 && e != 1) {
                        gb.a_stride[d] = 0;
                    } else {
                        gb.a_stride[d] = (uint32_t) a_run;
                        a_run *= ea;
                    }
                    if (eb == 1 && e != 1) {
                        gb.b_stride[d] = 0;
                    } else {
                        gb.b_stride[d] = (uint32_t) b_run;
                        b_run *= eb;
                    }
                }

                // Output tensor shape: leading = out_batch (leftmost =
                // outermost = ``gb.extent[n-1]``), then ``M`` if A is
                // not 1-D, then ``N`` if B is not 1-D. Dropping the
                // inserted unit axes is purely a shape relabel — the
                // flat element count is unchanged.
                nb::object shape_out;
                {
                    size_t out_rank =
                        n + (a_is_1d ? 0 : 1) + (b_is_1d ? 0 : 1);
                    nb::tuple_builder builder(out_rank);
                    for (size_t d = 0; d < n; ++d)
                        builder.put((size_t) gb.extent[n - 1 - d]);
                    if (!a_is_1d)
                        builder.put(M);
                    if (!b_is_1d)
                        builder.put(N);
                    shape_out = builder.commit();
                }

                // Short-circuit cases that skip the kernel and return a
                // zero tensor: an empty grid batch (``grid_count == 0``),
                // an empty matrix dim (``M == 0`` or ``N == 0``), or an
                // empty contraction (``K == 0`` -- output is a sum over
                // zero terms).
                if (grid_count == 0 || M == 0 || N == 0 || K_a == 0) {
                    nb::object zero = array_module.attr("zeros")(tp0, shape_out);
                    return zero;
                }

                nb::object array_a = nb::steal(s0.tensor_array(h0.ptr())),
                           array_b = nb::steal(s1.tensor_array(h1.ptr()));
                const ArraySupplement &sa = supp(array_a.type());

                const GemmBatch *bp = (n == 0) ? nullptr : &gb;

                if ((JitBackend) sa.backend == JitBackend::None)
                    return tp0(
                        gemm_scalar(array_a, array_b, At, Bt, M, N, K_a, bp),
                        shape_out);

                // 1-D x 1-D inner product (M = N = 1, no batch): dispatch
                // to the fused multiply-and-reduce kernel instead of a
                // GEMM with degenerate matrix dims.
                uint64_t i_out;
                if (a_is_1d && b_is_1d) {
                    i_out = ad_var_reduce_dot(
                        sa.index(inst_ptr(array_a)),
                        sa.index(inst_ptr(array_b)));
                } else {
                    i_out = ad_var_batched_gemm(
                        sa.index(inst_ptr(array_a)),
                        sa.index(inst_ptr(array_b)),
                        (int) At, (int) Bt,
                        (uint32_t) M, (uint32_t) N, (uint32_t) K_a, bp);
                }

                nb::object array_out = nb::inst_alloc(array_a.type());
                sa.init_index(i_out, inst_ptr(array_out));
                nb::inst_mark_ready(array_out);
                ad_var_dec_ref(i_out);

                return tp0(array_out, shape_out);
            }

            if (s0.is_complex || s1.is_complex || s0.is_quaternion || s1.is_quaternion)
                nb::raise("complex/quaternion-valued inputs not supported.");

            // Resolve overloaded binding instead of calling fma() defined here
            nb::object fma = array_module.attr("fma");

            size_t n = s0.shape[0];

            auto is_dyn_1d = [](const ArrayMeta &m) {
                return m.ndim == 1 && m.shape[0] == DRJIT_DYNAMIC;
            };

            auto is_vector = [n](const ArrayMeta &m) {
                return (m.ndim == 1 || (m.ndim == 2 && m.shape[1] == DRJIT_DYNAMIC)) &&
                       m.shape[0] == n;
            };

            auto is_matrix = [n](const ArrayMeta &m) {
                return (m.is_matrix ||
                       (m.ndim == 2 || (m.ndim == 3 && m.shape[2] == DRJIT_DYNAMIC))) &&
                       m.shape[0] == n && m.shape[1] == n;
            };

            // Matrix-matrix product
            if (is_matrix(s0) && is_matrix(s1)) {
                nb::object result = expr_t(tp0, tp1)();

                for (size_t i = 0; i < n; ++i) {
                    nb::object h0i = h0[i], ri = result[i];
                    for (size_t j = 0; j < n; ++j) {
                        nb::object v = h0i[0] * h1[0][j];
                        for (size_t k = 1; k < n; ++k)
                            v = fma(h0i[k], h1[k][j], v);
                        ri[j] = v;
                    }
                }
                return result;
            }

            // Matrix-vector product
            if (is_matrix(s0) && is_vector(s1)) {
                nb::object result = expr_t(value_t(tp0), tp1)();
                for (size_t i = 0; i < n; ++i) {
                    nb::object h0i = h0[i],
                               v   = h0i[0] * h1[0];
                    for (size_t k = 1; k < n; ++k)
                        v = fma(h0i[k], h1[k], v);
                    result[i] = v;
                }
                return result;
            }

            // Vector-matrix product
            if (is_vector(s0) && is_matrix(s1)) {
                nb::object result = expr_t(tp0, value_t(tp1))();
                for (size_t i = 0; i < n; ++i) {
                    nb::object v = h0[0] * h1[0][i];
                    for (size_t k = 1; k < n; ++k)
                        v = fma(h0[k], h1[k][i], v);
                    result[i] = v;
                }
                return result;
            }

            // Inner product, case 1
            if (is_vector(s0) && is_vector(s1)) {
                nb::object result = h0[0] * h1[0];
                for (size_t k = 1; k < n; ++k)
                    result = fma(h0[k], h1[k], result);
                return result;
            }

            // Inner product, case 2
            if (is_dyn_1d(s0) && is_dyn_1d(s1) && nb::len(h0) == nb::len(h1))
                return ::dot(h0, h1);

            // Scalar product
            if (is_dyn_1d(s0) && outer_static(s1)) {
                nb::object result = expr_t(tp0, tp1)();
                size_t n2 = nb::len(h1);
                for (size_t i = 0; i < n2; ++i)
                    result[i] = h0 * h1[i];
                return result;
            } else if (is_dyn_1d(s1) && outer_static(s0)) {
                nb::object result = expr_t(tp0, tp1)();
                size_t n2 = nb::len(h0);
                for (size_t i = 0; i < n2; ++i)
                    result[i] = h0[i] * h1;
                return result;
            }
        }

        if (d0 && (tp1.is(&PyLong_Type) || tp1.is(&PyFloat_Type))) {
            const ArraySupplement &s0 = supp(tp0);

            if (outer_static(s0)) {
                nb::object result = expr_t(tp0, tp1)();
                for (size_t i = 0; i < s0.shape[0]; ++i)
                    result[i] = h0[i] * h1;
                return result;
            } else {
                return nb::steal(nb_multiply_base(h0.ptr(), h1.ptr()));
            }
        } else if (d1 && (tp0.is(&PyLong_Type) || tp0.is(&PyFloat_Type))) {
            const ArraySupplement &s1 = supp(tp1);

            if (outer_static(s1)) {
                nb::object result = expr_t(tp0, tp1)();
                for (size_t i = 0; i < s1.shape[0]; ++i)
                    result[i] = h0 * h1[i];
                return result;
            } else {
                return nb::steal(nb_multiply_base(h0.ptr(), h1.ptr()));
            }
        }

        type_error = true;
        nb::raise("unsupported input types.");
    } catch (nb::python_error &e) {
        PyObject *exc = (value_error || e.matches(PyExc_ValueError))
                            ? PyExc_ValueError
                            : ((type_error || e.matches(PyExc_TypeError))
                                   ? PyExc_TypeError
                                   : PyExc_RuntimeError);
        nb::raise_from(e, exc,
                       "drjit.matmul(<%U>, <%U>): failed (see above)!",
                       nb::inst_name(h0).ptr(), nb::inst_name(h1).ptr());
    } catch (const std::exception &e) {
        PyObject *exc = value_error ? PyExc_ValueError
                                    : (type_error ? PyExc_TypeError
                                                  : PyExc_RuntimeError);
        nb::chain_error(exc, "drjit.matmul(<%U>, <%U>): %s",
                        nb::inst_name(h0).ptr(), nb::inst_name(h1).ptr(),
                        e.what());
        nb::raise_python_error();
    }
}

nb::object select(nb::handle h0, nb::handle h1, nb::handle h2) {
    if (NB_UNLIKELY(!is_drjit_array(h0) && !is_drjit_array(h1) &&
                    !is_drjit_array(h2)))
        return nb::steal(NB_NEXT_OVERLOAD);

    nb::handle tp = h1.type();

    if (is_drjit_type(tp) || !tp.is(h2.type()) ||
        tp.is(&PyLong_Type) || tp.is(&PyFloat_Type) || tp.is(&PyBool_Type) ||
        PyIndex_Check(h1.ptr())) {
        PyObject *o = apply<Select>(ArrayOp::Select, "select",
            std::make_index_sequence<3>(), h0.ptr(), h1.ptr(), h2.ptr());

        if (!o)
            nb::raise_python_error();

        return nb::steal(o);
    }

    // Otherwise PyTree recurse
    // This has stricter pre-conditions regarding the select arguments being
    // consistent types so only perform as a last resort
    struct SelectCB : TransformPairCallback {
        SelectCB(nb::handle mask) : mask(mask) {}

        nb::object transform_unknown(nb::handle h1, nb::handle h2) const override {
            if (!h1.is(h2))
                nb::raise("select() encountered incompatible objects with an unknown type (not a Dr.Jit array, not a PyTree).");
            return nb::borrow(h1);
        }

        void operator()(nb::handle h1, nb::handle h2, nb::handle h3) override {
            PyObject *o = apply<Select>(ArrayOp::Select, "select",
                std::make_index_sequence<3>(), mask.ptr(), h1.ptr(), h2.ptr());

            if (!o)
                nb::raise_python_error();

            nb::inst_replace_copy(h3, nb::steal(o));
        }
        nb::handle mask;

    } select_cb(h0);

    return transform_pair("drjit.select", select_cb, h1, h2);
}

nb::object reinterpret_array(nb::type_object_t<dr::ArrayBase> t, nb::handle_t<dr::ArrayBase> h) {
    struct Reinterpret : TransformCallback {
        VarType source_type;
        VarType target_type;

        Reinterpret(VarType source_type, VarType target_type)
            : source_type(source_type), target_type(target_type) { }

        nb::handle transform_type(nb::handle tp) const override {
            ArrayMeta m = supp(tp);
            m.type = (uint8_t) target_type;
            return meta_get_type(m);
        }

        virtual void operator()(nb::handle h1, nb::handle h2) override {
            supp(h2.type()).cast(
                inst_ptr(h1), source_type, 1, inst_ptr(h2)
            );
        }
    };

    struct ReinterpretAsClass : Reinterpret {
        nb::type_object_t<dr::ArrayBase> target_tp;

        ReinterpretAsClass(VarType source_type, nb::type_object_t<dr::ArrayBase> t)
            : Reinterpret(source_type, (VarType) supp(t).type), target_tp(t) {}

        nb::handle transform_type(nb::handle tp) const override {
            (void) tp; // unused
            return target_tp;
        }
    };

    ArrayMeta mt = supp(t), ms = supp(h.type());
    if (mt == ms)
        return nb::borrow(h);

    VarType source_type = (VarType) ms.type,
            target_type = (VarType) mt.type;

    ms.type = mt.type;
    ms.is_class = mt.is_class;
    if (ms != mt)
        nb::raise("drjit.reinterpret_array(): input and target type are incompatible.");

    if (!mt.is_class) {
        Reinterpret r(source_type, target_type);
        return transform("drjit.reinterpret_array", r, h);
    } else {
        ReinterpretAsClass r(source_type, t);
        return transform("drjit.reinterpret_array", r, h);
    }
}

static VarState get_state(nb::handle h_) {
    struct GetState : TraverseCallback {
        VarState state = VarState::Invalid;
        size_t count = 0;

        void operator()(nb::handle h) override {
            const ArraySupplement &s = supp(h.type());
            if (!s.index)
                return;

            VarState vs = jit_var_state((uint32_t) s.index(inst_ptr(h)));
            if (count++ == 0)
                state = vs;
            if (state != vs)
                state = VarState::Mixed;
        }
    };

    GetState gs;
    traverse("drjit.ArrayBase.state", gs, h_);
    return gs.state;
}

nb::handle DR_STR(DRJIT_STRUCT);
nb::handle DR_STR(__dataclass_fields__);
nb::handle DR_STR(name);
nb::handle DR_STR(type);
nb::handle DR_STR(cell_contents);

/// Cache backing lazy_import(), indexed by LazyImport. Populated on demand and
/// released by lazy_import_shutdown().
static nb::object s_lazy_import_cache[(int) LazyImport::Count];

nb::handle lazy_import(LazyImport value) {
    nb::object &entry = s_lazy_import_cache[(int) value];
    if (!entry.is_valid()) {
        const char *module_name = nullptr, *attr_name = nullptr;
        switch (value) {
            case LazyImport::DataclassesFields:
                module_name = "dataclasses"; attr_name = "fields"; break;
            case LazyImport::TypingGetTypeHints:
                module_name = "typing"; attr_name = "get_type_hints"; break;
            case LazyImport::TypingGetArgs:
                module_name = "typing"; attr_name = "get_args"; break;
            case LazyImport::TypesMethodType:
                module_name = "types"; attr_name = "MethodType"; break;
            case LazyImport::DataclassesField:
                module_name = "dataclasses"; attr_name = "_FIELD"; break;
            default:
                nb::raise("lazy_import(): invalid index!");
        }
        entry = nb::module_::import_(module_name).attr(attr_name);
    }
    return entry;
}

void lazy_import_shutdown() {
    for (nb::object &entry : s_lazy_import_cache)
        entry.reset();
}

void export_base(nb::module_ &m) {
    // Create interned strings for a few very commonly used identifiers. This
    // cannot be done statically as the GIL might not have been acquired.
    DR_STR(DRJIT_STRUCT) = PyUnicode_InternFromString("DRJIT_STRUCT");
    DR_STR(__dataclass_fields__) = PyUnicode_InternFromString("__dataclass_fields__");
    DR_STR(name) = PyUnicode_InternFromString("name");
    DR_STR(type) = PyUnicode_InternFromString("type");
    DR_STR(cell_contents) = PyUnicode_InternFromString("cell_contents");

    // Generic type variable used in many places
    for (const char *name :
         { "T", "SelfT", "SelfCpT", "ValT", "ValCpT", "RedT", "PlainT", "MaskT" })
        m.attr(name) = nb::type_var(name);


    #if PY_VERSION_HEX >= 0x030B0000 // TypeVarTuple was introduced in v3.11
        m.attr("Ts") = nb::type_var_tuple("Ts");
    #else
        try {
            m.attr("Ts") = nb::module_::import_("typing_extensions").attr("TypeVarTuple")("Ts");
        } catch (...) { }
    #endif

    // Type variable referring specifically to an array subclass
    m.attr("ArrayT") = nb::type_var("ArrayT", "bound"_a = "ArrayBase");

    // The ArrayBase class is an abstract + generic Python type parameterized
    // by several auxiliary type parameters. They help static type checkers
    // like MyPy and PyRight make sense how subclasses of this type transform
    // when passed to various builtin operations. These auxiliary parameters
    // are:

    // - ``SelfT``: the type of the array subclass
    // - ``SelfCpT``: union of compatible types, for which ``self + other`` or ``self | other`` has type ``SelfT``.
    // - ``ValT``: the *value type* (i.e., the type of ``self[0]``)
    // - ``ValCpT``: union of compatible types, for which ``self[0] + other`` or ``self[0] | other`` has type ``ValT``.
    // - ``RedT``: type following reduction by 'dr.sum' or 'dr.all'
    // - ``PlainT``: the plain type underlying a specail array.
    // - ``MaskT``: type produced by comparisons such as ``__eq__``)";

    nb::class_<ArrayBase> ab(m, "ArrayBase",
                             nb::type_slots(array_base_slots),
                             nb::supplement<ArraySupplement>(),
                             nb::sig("class ArrayBase(typing.Generic[SelfT, SelfCpT, ValT, ValCpT, RedT, PlainT, MaskT])"),
                             nb::is_generic(),
                             doc_ArrayBase);

    nb::object at = nb::any_type();
    #if PY_VERSION_HEX >= 0x03090000
        m.attr("AnyArray") = ab[nb::make_tuple(at, at, at, at, at, at, at)];
    #else
        m.attr("AnyArray") = ab;
    #endif

    ab.def("__init__",
           [](ArrayBase &, nb::handle) {
                nb::raise("drjit.ArrayBase is not constructible.");
           }, nb::sig("def __init__(self, *args) -> None"),
           doc_ArrayBase_init
    );

    ab.def("__init__",
           [](ArrayBase &, nb::handle, nb::handle) {
                nb::raise("drjit.ArrayBase is not constructible.");
           }, nb::sig("def __init__(self, array : object, shape: tuple[int, ...]) -> None"),
           doc_ArrayBase_init_2);

    ab.def_prop_ro_static("__meta__", [](nb::type_object_t<ArrayBase> tp) {
        return meta_str(supp(tp));
    });

    ab.def_prop_ro("state", &get_state, doc_ArrayBase_state);
    ab.def_prop_ro("ndim", &ndim, doc_ArrayBase_ndim);
    ab.def_prop_ro("shape", &shape, doc_ArrayBase_shape,
                   nb::sig("def shape(self) -> tuple[int, ...]"));

    ab.def_prop_ro(
        "array",
        [](nb::handle_t<ArrayBase> h) -> nb::object {
            const ArraySupplement &s = supp(h.type());
            if (s.is_tensor)
                return nb::steal(s.tensor_array(h.ptr()));
            else if (s.is_matrix || s.is_quaternion || s.is_complex)
                return nb::handle(s.array)(h);
            else
                return nb::borrow(h);
        },
        nb::sig("def array(self) -> PlainT"),
        doc_ArrayBase_array);

    ab.def_prop_rw("x", xyzw_getter<0>, xyzw_setter<0>, doc_ArrayBase_x,
                   nb::for_getter(nb::sig("def x(self, /) -> ValT")),
                   nb::for_setter(nb::sig("def x(self, value: ValCpT, /) -> None")));

    ab.def_prop_rw("y", xyzw_getter<1>, xyzw_setter<1>, doc_ArrayBase_y,
                   nb::for_getter(nb::sig("def y(self, /) -> ValT")),
                   nb::for_setter(nb::sig("def y(self, value: ValCpT, /) -> None")));
    ab.def_prop_rw("z", xyzw_getter<2>, xyzw_setter<2>, doc_ArrayBase_z,
                   nb::for_getter(nb::sig("def z(self, /) -> ValT")),
                   nb::for_setter(nb::sig("def z(self, value: ValCpT, /) -> None")));
    ab.def_prop_rw("w", xyzw_getter<3>, xyzw_setter<3>, doc_ArrayBase_w,
                   nb::for_getter(nb::sig("def w(self, /) -> ValT")),
                   nb::for_setter(nb::sig("def w(self, value: ValCpT, /) -> None")));

    ab.def_prop_rw("real", complex_getter<0>, complex_setter<0>, doc_ArrayBase_real,
                   nb::for_getter(nb::sig("def real(self, /) -> ValT")),
                   nb::for_setter(nb::sig("def real(self, value: ValCpT, /) -> None")));
    ab.def_prop_rw("imag", complex_getter<1>, complex_setter<1>, doc_ArrayBase_imag,
                   nb::for_getter(nb::sig("def imag(self, /) -> ValT")),
                   nb::for_setter(nb::sig("def imag(self, value: ValCpT, /) -> None")));

    ab.def_prop_ro("T", transpose_getter, doc_ArrayBase_T, nb::sig("def T(self, /) -> SelfT"));
    ab.def_prop_ro("mT", matrix_transpose_getter, doc_ArrayBase_mT, nb::sig("def mT(self, /) -> SelfT"));

    ab.def_prop_rw(
        "grad", [](nb::handle_t<ArrayBase> h) { return ::grad(h); },
        [](nb::handle_t<ArrayBase> h, nb::handle h2) { ::set_grad(h, h2); },
        doc_ArrayBase_grad,
        nb::for_getter(nb::sig("def grad(self, /) -> SelfT")),
        nb::for_setter(nb::sig("def grad(self, value: SelfCpT, /) -> None"))
    );

    ab.def_prop_rw("label",
        [](nb::handle_t<dr::ArrayBase> h) -> nb::object {
            const ArraySupplement &s = supp(h.type());
            if ((JitBackend) s.backend != JitBackend::None) {
                const char *str = jit_var_label((uint32_t) s.index(inst_ptr(h)));
                if (str)
                    return nb::str(str);
            }
            return nb::none();
        },
        &set_label,
        doc_ArrayBase_label
    );

    ab.def_prop_ro(
        "index",
        [](nb::handle_t<dr::ArrayBase> h) -> uint32_t {
            const ArraySupplement &s = supp(h.type());
            if (s.is_tensor || !s.index)
                return 0;
            return (uint32_t) s.index(inst_ptr(h));
        },
        doc_ArrayBase_index);

    ab.def_prop_ro(
        "index_ad",
        [](nb::handle_t<dr::ArrayBase> h) -> uint32_t {
            const ArraySupplement &s = supp(h.type());
            if (s.is_tensor || !s.index)
                return 0;
            return s.index(inst_ptr(h)) >> 32;
        },
        doc_ArrayBase_index_ad);

    ab.def(
        "item",
        [](nb::handle_t<dr::ArrayBase> h) -> nb::object {
            const ArraySupplement &s = supp(h.type());

            if (s.is_tensor)
                return nb::steal(s.tensor_array(h.ptr())).attr("item")();

            Py_ssize_t length = s.shape[0];
            if (length == DRJIT_DYNAMIC)
                length = (Py_ssize_t) s.len(inst_ptr(h));

            if (length != 1 || s.ndim != 1)
                nb::raise("ArrayBase.item(): can only convert arrays of length 1 to Python scalars");

            return h[0];
        },
        doc_ArrayBase_item);

    m.def("abs",
          [](nb::handle_t<ArrayBase> h0) {
              return nb::steal(nb_absolute(h0.ptr()));
          }, doc_abs,
          nb::sig("def abs(arg: ArrayT, /) -> ArrayT"))
     .def("abs", [](Py_ssize_t v) { return dr::abs(v); })
     .def("abs", [](double v) { return dr::abs(v); });

    DR_MATH_UNOP(sqrt, ArrayOp::Sqrt);

    m.def("rcp", ::rcp, doc_rcp, nb::sig("def rcp(arg: ArrayT, /) -> ArrayT"))
     .def("rcp", [](double v0) { return dr::rcp(v0); });

    DR_MATH_UNOP(rsqrt, ArrayOp::Rsqrt);
    DR_MATH_UNOP(cbrt, ArrayOp::Cbrt);

    DR_MATH_UNOP(round, ArrayOp::Round);
    DR_MATH_UNOP(trunc, ArrayOp::Trunc);
    DR_MATH_UNOP(ceil, ArrayOp::Ceil);
    DR_MATH_UNOP(floor, ArrayOp::Floor);

    DR_MATH_UNOP_UINT32(popcnt, ArrayOp::Popcnt);
    DR_MATH_UNOP_UINT32(lzcnt, ArrayOp::Lzcnt);
    DR_MATH_UNOP_UINT32(tzcnt, ArrayOp::Tzcnt);
    DR_MATH_UNOP_UINT32(brev, ArrayOp::Brev);

    m.def("mul_hi", [](nb::handle h0, nb::handle h1) {
        if (NB_UNLIKELY(!is_drjit_array(h0) && !is_drjit_array(h1)))
            return nb::steal(NB_NEXT_OVERLOAD);
        return nb::steal(apply<Normal>(
            ArrayOp::MulHi, "mul_hi", std::make_index_sequence<2>(), h0.ptr(), h1.ptr()));
    }, doc_mul_hi);
    m.def("mul_hi", [](int32_t a, int32_t b) { return dr::mul_hi(a, b); });
    m.def("mul_hi", [](uint32_t a, uint32_t b) { return dr::mul_hi(a, b); });

    m.def("mul_wide", [](nb::handle h0, nb::handle h1) {
        if (NB_UNLIKELY(!is_drjit_array(h0) && !is_drjit_array(h1)))
            return nb::steal(NB_NEXT_OVERLOAD);
        return nb::steal(apply<MulWide>(
            ArrayOp::MulWide, "mul_wide", std::make_index_sequence<2>(), h0.ptr(), h1.ptr()));
    }, doc_mul_wide);
    m.def("mul_wide", [](int32_t a, int32_t b) { return dr::mul_wide(a, b); });
    m.def("mul_wide", [](uint32_t a, uint32_t b) { return dr::mul_wide(a, b); });

    DR_MATH_UNOP(exp, ArrayOp::Exp);
    DR_MATH_UNOP(exp2, ArrayOp::Exp2);
    DR_MATH_UNOP(expm1, ArrayOp::Expm1);
    DR_MATH_UNOP(log, ArrayOp::Log);
    DR_MATH_UNOP(log2, ArrayOp::Log2);
    DR_MATH_UNOP(log1p, ArrayOp::Log1p);

    DR_MATH_UNOP(sin, ArrayOp::Sin);
    DR_MATH_UNOP(cos, ArrayOp::Cos);
    DR_MATH_UNOP(tan, ArrayOp::Tan);
    DR_MATH_UNOP(asin, ArrayOp::Asin);
    DR_MATH_UNOP(acos, ArrayOp::Acos);
    DR_MATH_UNOP(atan, ArrayOp::Atan);

    DR_MATH_UNOP(sinh, ArrayOp::Sinh);
    DR_MATH_UNOP(cosh, ArrayOp::Cosh);
    DR_MATH_UNOP(tanh, ArrayOp::Tanh);
    DR_MATH_UNOP(asinh, ArrayOp::Asinh);
    DR_MATH_UNOP(acosh, ArrayOp::Acosh);
    DR_MATH_UNOP(atanh, ArrayOp::Atanh);

    DR_MATH_UNOP(erf, ArrayOp::Erf);
    DR_MATH_UNOP(erfinv, ArrayOp::ErfInv);
    DR_MATH_UNOP(lgamma, ArrayOp::LGamma);

    DR_MATH_UNOP_PAIR(sincos, ArrayOp::Sincos);
    DR_MATH_UNOP_PAIR(sincosh, ArrayOp::Sincosh);

    m.def("square", [](nb::handle h) { return h * h; }, doc_square,
          nb::sig("def square(arg: T, /) -> T"));
    m.def("matmul", &matmul, nb::arg("A"), nb::arg("B"),
          nb::arg("At") = false, nb::arg("Bt") = false, doc_matmul);

    m.def("minimum",
          [](Py_ssize_t a, Py_ssize_t b) { return dr::minimum(a, b); });
    DR_MATH_BINOP(minimum, ArrayOp::Minimum);

    m.def("maximum",
          [](Py_ssize_t a, Py_ssize_t b) { return dr::maximum(a, b); });
    DR_MATH_BINOP(maximum, ArrayOp::Maximum);

    m.def("fmin",
          [](Py_ssize_t a, Py_ssize_t b) { return dr::minimum(a, b); });
    DR_MATH_BINOP(fmin, ArrayOp::FMin);

    m.def("fmax",
          [](Py_ssize_t a, Py_ssize_t b) { return dr::maximum(a, b); });
    DR_MATH_BINOP(fmax, ArrayOp::FMax);

    m.def("copysign",
          [](Py_ssize_t a, Py_ssize_t b) { return dr::copysign(a, b); });
    DR_MATH_BINOP(copysign, ArrayOp::Copysign);

    DR_MATH_BINOP(atan2, ArrayOp::Atan2);

    m.def("fma", (nb::object (*)(nb::handle, nb::handle, nb::handle)) fma)
     .def("fma",
          [](Py_ssize_t a, Py_ssize_t b, Py_ssize_t c) {
              return dr::fma(a, b, c);
          }, doc_fma)
     .def("fma",
          [](double a, double b, double c) {
              return dr::fma(a, b, c);
          });

    m.def("select",
          nb::overload_cast<nb::handle, nb::handle, nb::handle>(&select),
          doc_select,
          nb::arg(), nb::arg().none(), nb::arg().none());

    m.def("select",
          [](bool mask, nb::handle a, nb::handle b) {
              return nb::borrow(mask ? a : b);
          }, nb::arg(), nb::arg().none(), nb::arg().none());

    m.def("power",
          [](Py_ssize_t arg0, Py_ssize_t arg1) { return std::pow(arg0, arg1); },
          doc_power);

    m.def("power", [](double arg0, double arg1) { return std::pow(arg0, arg1); });

    m.def("power",
          [](nb::handle h0, nb::handle h1) {
              if (NB_UNLIKELY(!is_drjit_array(h0) && !is_drjit_array(h1)))
                  return nb::steal(NB_NEXT_OVERLOAD);
              return nb::steal(nb_power(h0.ptr(), h1.ptr()));
          }
    );

    m.def("reinterpret_array", &reinterpret_array, doc_reinterpret_array);

    array_base = ab;
    array_module = m;
    array_submodules[0] = m.attr("scalar");

#if defined(DRJIT_ENABLE_CUDA)
    array_submodules[1] = m.attr("cuda");
    array_submodules[2] = array_submodules[1].attr("ad");
#endif

#if defined(DRJIT_ENABLE_LLVM)
    array_submodules[3] = m.attr("llvm");
    array_submodules[4] = array_submodules[3].attr("ad");
#endif

#if defined(DRJIT_ENABLE_METAL)
    array_submodules[5] = m.attr("metal");
    array_submodules[6] = array_submodules[5].attr("ad");
#endif
}
