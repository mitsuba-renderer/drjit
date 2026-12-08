/*
    extra/call.cpp -- Logic to dispatch virtual function calls, dr.switch(),
    and dr.dispatch() through one common interface with support for symbolic
    and evaluated execution styles along with automatic differentiation.

    Dr.Jit is a C++ template library for efficient vectorization and
    differentiation of numerical kernels on modern processor architectures.

    Copyright (c) 2023 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include <drjit/autodiff.h>
#include <drjit/custom.h>
#include <algorithm>
#include <string>
#include "common.h"

namespace dr = drjit;
using dr::vector;

/// RAII helper to temporarily push a mask onto the Dr.Jit mask stack
struct scoped_set_mask {
    scoped_set_mask(JitBackend backend, uint32_t index) : backend(backend) {
        jit_var_mask_push(backend, index);
        jit_var_dec_ref(index);
    }

    ~scoped_set_mask() {
        jit_var_mask_pop(backend);
    }

    JitBackend backend;
};

/// RAII helper to temporarily set the 'self' instance
struct scoped_set_self {
    scoped_set_self(JitBackend backend, uint32_t value, uint32_t self_index = 0)
        : m_backend(backend) {
        jit_var_self(backend, &m_self_value, &m_self_index);
        jit_var_inc_ref(m_self_index);
        jit_var_set_self(m_backend, value, self_index);
    }

    ~scoped_set_self() {
        jit_var_set_self(m_backend, m_self_value, m_self_index);
        jit_var_dec_ref(m_self_index);
    }

private:
    JitBackend m_backend;
    uint32_t m_self_value;
    uint32_t m_self_index;
};

using JitVar = GenericArray<void>;

// Forward declaration of a helper function full of checks (used by all strategies)
static void ad_call_check_rv(JitBackend backend, size_t size,
                             size_t callable_index,
                             vector<uint64_t> &rv,
                             const vector<uint64_t> &rv2);

// Strategy 0: devirtualize a symbolic call whose target is a known literal.
// The callable is inlined into the caller (i.e., it does not run within a
// symbolic scope of its own), and inactive lanes are zeroed afterwards.
static void ad_call_direct(JitBackend backend, const char *domain,
                           const char *name, size_t size, uint32_t index,
                           uint32_t mask_, uint32_t id, void *ptr,
                           const vector<uint64_t> &args, vector<uint64_t> &rv,
                           ad_call_func func, void *payload) {
    JitVar mask_in = mask_ ? JitVar::borrow(mask_)
                           : JitVar::steal(jit_var_bool(backend, true));
    JitVar mask_combined =
        JitVar::steal(jit_var_mask_apply(mask_in.index(), (uint32_t) size));

    jit_log(LogLevel::InfoSym,
            "ad_call_direct(\"%s%s%s\", index=r%u, id=%u, mask=r%u)",
            domain ? domain : "", domain ? "::" : "", name, index, id,
            mask_combined.index());

    vector<uint64_t> rv2;
    {
        scoped_push_mask mask_guard(backend, mask_combined.index());
        scoped_set_self set_self(backend, id, index);
        func(payload, ptr, args, rv2);
    }

    ad_call_check_rv(backend, size, id - 1, rv, rv2);
    bool has_mask = mask_ && jit_var_state(mask_) != VarState::Literal;
    for (size_t i = 0; i < rv2.size(); ++i) {
        uint64_t idx = rv2[i], out;
        ad_var_check_implicit(idx);
        if (has_mask)
            out = ad_var_select(mask_in.index(), idx, rv[i]);
        else if (jit_var_size((uint32_t) idx) == 1 && size != 1)
            out = (idx >> 32) ? ad_var_add(idx, rv[i])
                              : jit_var_resize((uint32_t) idx, size);
        else
            out = ad_var_copy(idx);
        jit_var_dec_ref((uint32_t) rv[i]);
        rv[i] = out;
    }
}

// Strategy 1: this is a getter. turn the call into a gather operation
static void ad_call_getter(JitBackend backend, const char *variant,
                           const char *domain, const char *name,
                           size_t size, uint32_t index, uint32_t mask_,
                           size_t callable_count, const vector<uint64_t> args,
                           vector<uint64_t> &rv, vector<bool> &rv_ad,
                           ad_call_func func, void *payload,
                           dr::vector<uint32_t> &implicit_in, bool ad) {

    index64_vector args2; // unused
    vector<uint64_t> rv2;
    index32_vector rv3;
    (void) args;

    JitVar null_instance = JitVar::steal(jit_var_u32(backend, 0)),
           is_non_null = JitVar::steal(jit_var_neq(index, null_instance.index())),
           mask = JitVar::steal(jit_var_and(mask_, is_non_null.index()));

    const char *domain_or_empty = domain ? domain : "",
               *separator = domain ? "::" : "";

    jit_log(LogLevel::InfoSym,
            "ad_call_getter(\"%s%s%s\", index=r%u, mask=r%u)", domain_or_empty,
            separator, name, index, mask.index());

    scoped_isolation_guard guard;
    {
        scoped_record rec(backend, name, true);

        for (size_t i = 0; i < callable_count; ++i) {
            rv2.clear();

            void *ptr;
            if (domain) {
                ptr = jit_registry_ptr(variant, domain, (uint32_t) i + 1);
                if (!ptr)
                    continue;
            } else {
                ptr = (void *) (uintptr_t) i;
            }

            rec.checkpoint_and_rewind(); // Don't need checkpoints, just reset scope
            func(payload, ptr, args2, rv2);
            for (uint64_t index2: rv2)
                ad_var_check_implicit(index2);

            // Perform some sanity checks on the return values
            ad_call_check_rv(backend, size, i, rv, rv2);

            // Preallocate memory in the first iteration
            if (rv_ad.empty()) {
                rv3.resize(rv2.size() * callable_count, 0);
                rv_ad.resize(rv2.size(), false);
            }

            // Move return values to a separate array storing them for all callables
            for (size_t j = 0; j < rv2.size(); ++j) {
                uint64_t index2 = rv2[j];
                rv_ad[j] |= (index2 >> 32) != 0;
                if (!index2)
                    jit_raise(
                        "ad_call_getter(\"%s%s%s\"): return value of callable %zu "
                        "is empty/uninitialized, which is not permitted!",
                        domain_or_empty, separator, name, i);
                size_t size2 = jit_var_size((uint32_t) index2);
                if (size2 != 1)
                    jit_raise("ad_call_getter(\"%s%s%s\"): return value of "
                              "callable %zu is not a scalar (r%u has size %zu).",
                              domain_or_empty, separator, name, i, (uint32_t) index2,
                              size2);
                rv3[j*callable_count+i] = (uint32_t) index2;
                jit_var_inc_ref((uint32_t) index2);
            }
        }

        rec.disarm();
    }

    if (ad)
        ad_copy_implicit_deps(implicit_in, true);
    guard.disarm();

    jit_new_scope(backend);

    for (size_t i = 0; i < rv2.size(); ++i) {
        // Deallocate previous entry
        jit_var_dec_ref((uint32_t) rv[i]);
        rv[i] = 0;

        // Find the first defined return value
        uint32_t first = 0;
        const uint32_t *values = rv3.data() + i * callable_count;
        for (size_t j = 0; j < callable_count; ++j) {
            first = values[j];
            if (first)
                break;
        }

        if (!first)
            jit_raise("ad_call_getter(\"%s%s%s\"): all return values are "
                      "uninitialized!", domain_or_empty, separator, name);

        // Check if this is a literal
        bool is_literal = true;
        for (size_t j = 0; j < callable_count; ++j) {
            uint32_t index3 = values[j];
            if (index3 && index3 != first)
                is_literal = false;
        }

        if (is_literal) {
            // Fast path for literals
            uint32_t out = jit_var_and(first, mask.index());
            rv[i] = out;
        } else {
            VarType type = jit_var_type((uint32_t) rv2[i]);
            rv[i] = jit_var_call_getter(type, (uint32_t) callable_count,
                                        values, index, mask.index());
        }
    }
}

// Strategy 2: perform indirection symbolically by tracing all callables
static void ad_call_symbolic(JitBackend backend, const char *variant,
                             const char *domain, const char *name, size_t size,
                             uint32_t index, uint32_t mask_,
                             size_t callable_count, const vector<uint64_t> args,
                             vector<uint64_t> &rv, vector<bool> &rv_ad,
                             ad_call_func func, void *payload,
                             dr::vector<uint32_t> &implicit_in, bool ad) {
    (void) domain;
    (void) size;

    JitVar mask;
    if (mask_)
        mask = JitVar::borrow(mask_);
    else
        mask = JitVar::steal(jit_var_bool(backend, true));

    index64_vector args2;
    vector<uint64_t> rv2;

    index32_vector args3, rv3;

    args2.reserve(args.size());
    args2.reserve(args.size());
    std::string combined(name);
    if (domain && combined.find("::") == std::string::npos)
        combined = std::string(domain) + "::" + combined;

    jit_new_scope(backend);
    bool symbolic = jit_flag(JitFlag::SymbolicScope);

    vector<uint32_t> checkpoints(callable_count + 1, 0),
                     inst_id(callable_count, 0);

    {
        /* Postponed operations captured by the isolation scope should only
         * be executed once we've exited the symbolic scope. We therefore
         * need to declare the AD isolation guard before the recording guard. */
        scoped_isolation_guard guard_1(1);

        scoped_record guard_2(backend, name, true);
        // Recording may fail due to recursion depth
        if (!guard_2.is_valid())
            return;

        // Wrap input arguments to clearly expose them as inputs of the vcall
        for (size_t i = 0; i < args.size(); ++i) {
            uint32_t wrapped = jit_var_call_input((uint32_t) args[i]);
            args3.push_back_steal(wrapped);

            if (args[i] >> 32)
                args2.push_back_steal(ad_var_new(wrapped));
            else
                args2.push_back_borrow(wrapped);
        }

        size_t callable_count_final = 0;
        {
            scoped_set_mask mask_guard(backend, jit_var_call_mask(backend));
            checkpoints[0] = guard_2.checkpoint_and_rewind();

            for (size_t i = 0; i < callable_count; ++i) {
                rv2.clear();

                void *ptr;
                if (domain) {
                    ptr = jit_registry_ptr(variant, domain, (uint32_t) i + 1);
                    if (!ptr)
                        continue;
                } else {
                    ptr = (void *) (uintptr_t) i;
                }

                // Populate 'rv2' with function return values. This may raise
                // an exception, in which case everything should be properly
                // cleaned up in this function's scope
                scoped_set_self set_self(backend, (uint32_t) i + 1);
                func(payload, ptr, args2, rv2);
                inst_id[callable_count_final] = (uint32_t) i + 1;

                for (uint64_t index2: rv2)
                    ad_var_check_implicit(index2);

                // Perform some sanity checks on the return values
                ad_call_check_rv(backend, size, i, rv, rv2);

                // Move return values to a separate array storing them for all callables
                if (rv_ad.empty()) {
                    // Preallocate memory in the first iteration
                    rv3.reserve(rv2.size() * callable_count);
                    rv_ad.resize(rv2.size(), false);
                }

                for (size_t j = 0; j < rv2.size(); ++j) {
                    uint64_t index2 = rv2[j];
                    rv_ad[j] |= (index2 >> 32) != 0;
                    rv3.push_back_borrow((uint32_t) index2);
                }

                checkpoints[++callable_count_final] = guard_2.checkpoint_and_rewind();
            }
        }

        vector<uint32_t> rv4;
        rv4.resize(rv.size());

        // Callables might have generated literals that are used by the output
        // and that have a higher scope value
        jit_new_scope(backend);

        jit_var_call(
            combined.c_str(), symbolic, index, mask.index(),
            (uint32_t) callable_count_final, (uint32_t) callable_count,
            inst_id.data(), (uint32_t) args3.size(), args3.data(),
            (uint32_t) rv3.size(), rv3.data(), checkpoints.data(), rv4.data());

        for (size_t i = 0; i < rv.size(); ++i) {
            ad_var_dec_ref(rv[i]);
            rv[i] = rv4[i];
        }

        guard_2.disarm();
        guard_1.disarm();

        if (ad)
            ad_copy_implicit_deps(implicit_in, true);
    }

    jit_new_scope(backend);
}

// Strategy 3: group the arguments and evaluate a kernel per callable
static void ad_call_reduce(JitBackend backend, const char *variant,
                           const char *domain, const char *name,
                           size_t size, uint32_t index_, uint32_t mask_,
                           size_t callable_count, const vector<uint64_t> args_,
                           vector<uint64_t> &rv, ad_call_func func,
                           void *payload) {
    (void) name; // unused
    const char *domain_or_empty = domain ? domain : "",
               *separator = domain ? "::" : "";

    JitVar index;

    // Apply mask stack
    JitVar mask_combined = {};
    {
        JitVar mask;
        if (mask_)
            mask = JitVar::borrow(mask_);
        else
            mask = JitVar::steal(jit_var_bool(backend, true));

        mask_combined = JitVar::steal(jit_var_mask_apply(mask.index(), (uint32_t) size));
    }

    index = JitVar::steal(jit_var_and(index_, mask_combined.index()));
    if (index.size() == 1)
        index.resize(size);

    jit_var_schedule(index.index());
    index64_vector args;
    args.reserve(args_.size());

    for (uint64_t idx : args_) {
        jit_var_schedule((uint32_t) idx);
        if (idx >> 32)
            args.push_back_steal(ad_var_copy(idx));
        else
            args.push_back_borrow(idx);
    }

    uint32_t n_inst = (uint32_t) callable_count;
    CallBucket *buckets =
        jit_var_call_reduce(backend, variant, domain, index.index(), &n_inst);

    index64_vector args2(args.size(), 0);
    args2.clear();

    vector<uint64_t> rv2;
    bool rv_initialized = false;
    size_t last_size = 0;
    JitVar memop_mask = JitVar::steal(jit_var_bool(backend, true));

    for (size_t i = 0; i < n_inst; ++i) {
        if (buckets[i].id == 0)
            continue;

        rv_initialized = true;

        uint32_t callable_index = buckets[i].id - 1,
                 index2 = buckets[i].index;

        size_t wavefront_size = jit_var_size(index2);

        // Don't merge subsequent wavefronts into the same kernel,
        // which could happen if they have the same size
        if (last_size == wavefront_size)
            jit_eval();
        last_size = wavefront_size;

        // Fetch arguments
        scoped_set_mask mask_guard(
            backend, jit_var_mask_default(backend, wavefront_size));
        for (size_t j = 0; j < args.size(); ++j)
            args2.push_back_steal(ad_var_gather(
                args[j], index2, memop_mask.index(), ReduceMode::Permute));

        // Populate 'rv2' with function return values. This may raise an
        // exception, in which case everything should be properly cleaned up in
        // this function's scope
        rv2.clear();

        void *ptr;
        if (domain) {
            ptr = jit_registry_ptr(variant, domain, buckets[i].id);
            if (!ptr)
                jit_raise(
                    "ad_call_reduce(\"%s%s%s\"): instance %u does not exist (or no longer exists).",
                    domain_or_empty, separator, name, buckets[i].id);
        } else {
            ptr = (void *) (uintptr_t) callable_index;
        }

        JitVar instance_id = JitVar::steal((uint32_t) ad_var_gather(
            index.index(), index2, memop_mask.index(), ReduceMode::Auto));

        scoped_set_self set_self(backend, (uint32_t) i + 1, instance_id.index());
        func(payload, ptr, args2, rv2);

        // Perform some sanity checks on the return values
        ad_call_check_rv(backend, size, i, rv, rv2);

        // Merge 'rv2' into 'rv' (main function return values)
        for (size_t j = 0; j < rv2.size(); ++j) {
            uint64_t r =
                ad_var_scatter(rv[j], rv2[j], index2, memop_mask.index(),
                               ReduceOp::Identity, ReduceMode::Permute);
            ad_var_dec_ref(rv[j]);
            rv[j] = r;
        }

        args2.release();
    }

    // All targets were fully masked, let's zero-initialize the return value
    if (!rv_initialized) {
        {
            // Suppress side effects
            scoped_record record_guard(backend);
            func(payload, nullptr, args, rv2);
        }
        rv.resize(rv2.size());
        for (size_t i = 0; i < rv2.size(); ++i) {
            uint64_t zero = 0;
            uint32_t idx = (uint32_t) rv2[i];
            if (idx)
                rv[i] = jit_var_literal(backend, jit_var_type(idx), &zero, size);
        }
        rv_initialized = true;
    }

    for (uint64_t r : rv)
        jit_var_schedule((uint32_t) r);
}

// Helper function full of checks (used by all strategies)
static void ad_call_check_rv(JitBackend backend, size_t size,
                              size_t callable_index,
                              vector<uint64_t> &rv,
                              const vector<uint64_t> &rv2) {
    // Examine return values
    if (rv.size() != rv2.size()) {
        if (!rv.empty())
            jit_raise(
                "ad_call(): callable %zu returned an unexpected "
                "number of return values (got %zu indices, expected %zu)",
                callable_index, rv2.size(), rv.size());

        // Allocate a zero-initialized output array in the first iteration
        rv.resize(rv2.size());

        uint64_t zero = 0;
        for (size_t i = 0; i < rv2.size(); ++i) {
            if (rv2[i] == 0)
                jit_raise("ad_call(): callable %zu returned an empty/uninitialized "
                          "Dr.Jit array, which is not allowed", callable_index);

            rv[i] = jit_var_literal(backend, jit_var_type((uint32_t) rv2[i]), &zero, size);
        }
    } else {
        // Some sanity checks
        for (size_t i = 0; i < rv.size(); ++i) {
            uint64_t i1 = rv[i], i2 = rv2[i];

            if (i2 == 0)
                jit_raise("ad_call(): callable %zu returned an empty/uninitialized "
                          "Dr.Jit array, which is not allowed", callable_index);

            VarInfo v1 = jit_set_backend((uint32_t) i1),
                    v2 = jit_set_backend((uint32_t) i2);

            if (v2.backend != backend)
                jit_raise("ad_call(): callable %zu returned an array "
                          "with an inconsistent backend", callable_index);

            if (v1.type != v2.type)
                jit_raise("ad_call(): callable %zu returned an array "
                          "with an inconsistent type (%s vs %s)",
                          callable_index, jit_type_name(v1.type),
                          jit_type_name(v2.type));
        }
    }
}

/// CustomOp that hooks a recorded virtual function call into the AD graph
struct CallOp : public dr::detail::CustomOpBase {
public:
    CallOp(JitBackend backend, std::string &&name, const char *variant,
           const char *domain, uint32_t index, uint32_t mask,
           size_t callable_count, const vector<uint64_t> &args, size_t rv_size,
           void *payload, ad_call_func func, ad_call_cleanup cleanup)
        : m_name(std::move(name)), m_variant(variant), m_domain(domain),
          m_index(index), m_mask(mask), m_callable_count(callable_count),
          m_payload(payload), m_func(func), m_cleanup(cleanup) {
        m_backend = backend;

        jit_var_inc_ref(m_index);
        jit_var_inc_ref(m_mask);

        m_args.reserve(args.size());
        m_args2.reserve(args.size());
        m_rv.reserve(rv_size);
        m_rv2.reserve(rv_size);

        m_input_offsets.reserve(args.size());
        m_output_offsets.reserve(rv_size);
        m_temp.reserve(std::max(args.size(), rv_size));

        for (size_t i = 0; i < args.size(); ++i)
            m_args.push_back_borrow((uint32_t) args[i]);

        m_mask_stack = jit_var_mask_peek(backend);
        if (!m_mask_stack) {
            // Find wavefront size, sizes are guaranteed to be compatible here
            size_t size = jit_var_size(index);

            size_t mask_size = jit_var_size(index);
            size = mask_size > size ? mask_size : size;

            for (uint64_t arg_i : args) {
                size_t arg_size = jit_var_size((uint32_t)arg_i);
                size = arg_size > size ? arg_size : size;
            }

            m_mask_stack = jit_var_mask_default(backend, size);
        }

        m_name_op = "Call: " + m_name;
    }

    ~CallOp() {
        jit_var_dec_ref(m_index);
        jit_var_dec_ref(m_mask);
        jit_var_dec_ref(m_mask_stack);
        if (m_cleanup)
            m_cleanup(m_payload);
    }

    uint64_t combine(uint32_t ad_index, uint32_t jit_index = 0) {
        return (((uint64_t) ad_index) << 32) + jit_index;
    }

    /// Implements f(arg..., grad(arg)...) -> grad(rv)...
    void forward() override {
        scoped_push_mask mask_guard(m_backend, m_mask_stack);
        std::string name = m_name + " [ad, fwd]";

        index64_vector args, rv;
        args.reserve(m_args.size() + m_input_offsets.size());
        rv.reserve(m_output_offsets.size());

        for (uint32_t index : m_args)
            args.push_back_borrow(index);
        for (size_t i = 0; i < m_input_offsets.size(); ++i)
            args.push_back_steal(ad_grad(combine(m_input_indices[i])));

        ad_call(
            m_backend, m_variant, m_domain, 1, m_callable_count,
            name.c_str(), false, m_index, m_mask, args, rv, this,
            [](void *ptr, void *self, const vector<uint64_t> &args,
               vector<uint64_t> &rv) {
                ((CallOp *) ptr)->forward_cb(self, args, rv);
            },
            nullptr, false);

        ad_assert(rv.size() == m_output_offsets.size(), "Size mismatch!");

        m_args2.release();
        m_rv2.clear();
        m_temp.release();

        for (size_t i = 0; i < m_output_offsets.size(); ++i)
            ad_accum_grad(combine(m_output_indices[i]), (uint32_t) rv[i]);
    }

    /// Implements f(arg..., grad(rv)...) -> grad(arg) ...
    void backward() override {
        scoped_isolation_guard isolation_guard;
        scoped_push_mask mask_guard(m_backend, m_mask_stack);

        std::string name = m_name + " [ad, bwd]";

        index64_vector args, rv;
        args.reserve(m_args.size() + m_output_offsets.size());
        rv.reserve(m_input_offsets.size());

        for (uint32_t index : m_args)
            args.push_back_borrow(index);
        for (size_t i = 0; i < m_output_offsets.size(); ++i)
            args.push_back_steal(ad_grad(combine(m_output_indices[i])));

        ad_call(
            m_backend, m_variant, m_domain, 1, m_callable_count,
            name.c_str(), false, m_index, m_mask, args, rv, this,
            [](void *ptr, void *self, const vector<uint64_t> &args,
               vector<uint64_t> &rv) {
                ((CallOp *) ptr)->backward_cb(self, args, rv);
            },
            nullptr, false);

        ad_assert(rv.size() == m_input_offsets.size(), "Size mismatch!");

        m_args2.release();
        m_rv2.clear();
        m_temp.release();

        for (size_t i = 0; i < m_input_offsets.size(); ++i)
            ad_accum_grad(combine(m_input_indices[i]), (uint32_t) rv[i]);
    }

    /// Forward AD callback (invoked by forward() once per callable)
    void forward_cb(void *self, const vector<uint64_t> &args,
                    vector<uint64_t> &rv) {
        m_args2.release();
        for (size_t i = 0; i < m_args.size(); ++i)
            m_args2.push_back_borrow(args[i]);

        for (size_t i = 0; i < m_input_offsets.size(); ++i) {
            uint64_t &index     = m_args2[m_input_offsets[i]],
                      index_new = ad_var_new((uint32_t) index);
            ad_var_dec_ref(index);
            index = index_new;
        }

        m_rv2.clear();

        {
            // Begin a recording session and abort it by not
            // calling .disarm(). This suppresses side effects.
            scoped_record record_guard(m_backend);

            m_func(m_payload, self, m_args2, m_rv2);
        }

        for (size_t i = 0; i < m_input_offsets.size(); ++i) {
            uint64_t index = m_args2[m_input_offsets[i]];
            ad_accum_grad(index, (uint32_t) args[m_args.size() + i]);
            ad_enqueue(dr::ADMode::Forward, index);
        }

        // Enqueue implicit dependencies
        for (size_t i = m_input_offsets.size(); i < m_input_indices.size(); ++i)
            ad_enqueue_scoped(dr::ADMode::Forward, combine(m_input_indices[i]));

        ad_traverse(dr::ADMode::Forward, (uint32_t) dr::ADFlag::ClearNone);

        m_temp.release();
        for (size_t i = 0; i < m_output_offsets.size(); ++i) {
            uint32_t index = ad_grad(m_rv2[m_output_offsets[i]]);
            m_temp.push_back_steal(index);
            rv.push_back(index);
        }
    }

    /// Backward AD callback (invoked by backward() once per callable)
    void backward_cb(void *self, const vector<uint64_t> &args,
                     vector<uint64_t> &rv) {
        m_args2.release();
        for (size_t i = 0; i < m_args.size(); ++i)
            m_args2.push_back_borrow(args[i]);

        for (size_t i = 0; i < m_input_offsets.size(); ++i) {
            uint64_t &index     = m_args2[m_input_offsets[i]],
                      index_new = ad_var_new((uint32_t) index);
            ad_var_dec_ref(index);
            index = index_new;
        }

        m_rv2.clear();

        {
            // Begin a recording session and abort it by not
            // calling .disarm(). This suppresses side effects.
            scoped_record record_guard(m_backend);
            m_func(m_payload, self, m_args2, m_rv2);
        }

        for (size_t i = 0; i < m_output_offsets.size(); ++i) {
            uint64_t index = m_rv2[m_output_offsets[i]],
                     index_new = ad_var_copy(index);
            ad_accum_grad(index_new, (uint32_t) args[m_args.size() + i]);
            ad_enqueue(dr::ADMode::Backward, index_new);
            ad_var_dec_ref(index_new);
        }

        ad_traverse(dr::ADMode::Backward, (uint32_t) dr::ADFlag::ClearNone);

        m_temp.release();
        for (size_t i = 0; i < m_input_offsets.size(); ++i) {
            uint32_t index = ad_grad(m_args2[m_input_offsets[i]]);
            m_temp.push_back_steal(index);
            rv.push_back(index);
        }
    }


    const char *name() const override { return m_name_op.c_str(); }

    void add_input(size_t i, uint64_t index) {
        if (add_index(m_backend, index >> 32, true))
            m_input_offsets.push_back((uint32_t) i);
    }

    void add_output(size_t i, uint64_t index) {
        if (add_index(m_backend, index >> 32, false)) {
            m_output_offsets.push_back((uint32_t) i);
            m_rv.push_back_borrow((index >> 32) << 32);
        }
    }

    void disable_deleter() { m_cleanup = nullptr; }

private:
    std::string m_name, m_name_op;
    const char *m_variant;
    const char *m_domain;
    uint32_t m_index, m_mask, m_mask_stack;
    size_t m_callable_count;
    index32_vector m_args;
    index64_vector m_args2;
    index64_vector m_rv;
    vector<uint64_t> m_rv2;
    index32_vector m_temp;
    vector<uint32_t> m_input_offsets;
    vector<uint32_t> m_output_offsets;
    void *m_payload;
    ad_call_func m_func;
    ad_call_cleanup m_cleanup;
};

// Generic checks, then forward to ad_call_direct, ad_call_getter,
// ad_call_symbolic, or ad_call_reduce
bool ad_call(JitBackend backend, const char *variant, const char *domain,
             int symbolic, size_t callable_count,
             const char *name, bool is_getter, uint32_t index, uint32_t mask,
             const vector<uint64_t> &args, vector<uint64_t> &rv, void *payload,
             ad_call_func func, ad_call_cleanup cleanup, bool ad) {
    try {
        const char *domain_or_empty = domain ? domain : "",
                   *separator = domain ? "::" : "";

        if ((callable_count != 0) == (domain != nullptr))
            jit_raise("ad_call(\"%s%s%s\"): please specify either the "
                      "'domain' parameter *or* 'callable_count', but not both",
                      domain_or_empty, separator, name);

        if (symbolic == -1) {
            if (jit_flag(JitFlag::SymbolicScope)) {
                // We're inside some other symbolic operation, cannot use evaluated mode
                if (!jit_flag(JitFlag::SymbolicCalls))
                    jit_log(LogLevel::Warn,
                            "ad_call(\"%s\"): currently inside some other symbolic "
                            "operation, forcefully running the vectorizd call "
                            "in symbolic " "mode even though the feature flag "
                            "was disabled.", name);
                symbolic = 1;
            } else {
                symbolic = jit_flag(JitFlag::SymbolicCalls);
            }
        }

        if (symbolic != 0 && symbolic != 1)
            jit_raise("ad_call(): 'symbolic' must be -1, 0, or 1!");

        if (domain)
            callable_count = jit_registry_id_bound(variant, domain);

        if (callable_count == (size_t) -1)
            jit_raise("ad_call(): 'callable_count' or 'domain' must be set!");

        size_t size = jit_var_size(index);
        if (mask) {
            size_t size_2 = jit_var_size(mask);

            if (size == 1)
                size = size_2;
            else if (size != size_2 && size_2 != 1)
                jit_raise("ad_call(\"%s%s%s\"): mismatched argument sizes "
                          "(%zu and %zu)",
                          domain_or_empty, separator, name, size, size_2);
        }

        bool needs_ad = false;
        for (uint64_t arg_i : args) {
            size_t size_2 = jit_var_size((uint32_t) arg_i);

            if (size == 1)
                size = size_2;
            else if (size != size_2 && size_2 != 1)
                jit_raise("ad_call(\"%s%s%s\"): some of the call arguments have incompatible sizes "
                          "(encountered arrays of length %zu and %zu)",
                          domain_or_empty, separator, name, size, size_2);

            needs_ad |= (arg_i >> 32) != 0;
        }

        if (index == 0 || size == 0 || jit_var_is_zero_literal(index) ||
            jit_var_is_zero_literal(mask) || callable_count == 0) {
            scoped_set_mask mask_guard(backend, jit_var_bool(backend, false));
            {
                // Suppress side effects
                scoped_record record_guard(backend);
                func(payload, nullptr, args, rv);
            }

            for (uint64_t &i : rv) {
                uint64_t zero = 0;
                if (i)
                    i = jit_var_literal(backend, jit_var_type((uint32_t) i), &zero, size);
            }

            return true;
        }

        VarInfo info = jit_var_info(index);
        if (symbolic && info.state == VarState::Literal &&
            info.literal <= callable_count && jit_flag(JitFlag::OptimizeCalls)) {
            uint32_t id = (uint32_t) info.literal;
            void *ptr = domain ? jit_registry_ptr(variant, domain, id)
                               : (void *) (uintptr_t) (id - 1);
            if (!domain || ptr) {
                ad_call_direct(backend, domain, name, size, index, mask, id,
                               ptr, args, rv, func, payload);
                return true;
            }
        }

        vector<bool> rv_ad;
        dr::detail::ad_index32_vector implicit_in;

        if (is_getter) {
            ad_call_getter(backend, variant, domain, name, size, index, mask,
                           callable_count, args, rv, rv_ad, func, payload,
                           implicit_in, ad);
        } else if (symbolic) {
            ad_call_symbolic(backend, variant, domain, name, size, index, mask,
                             callable_count, args, rv, rv_ad, func, payload,
                             implicit_in, ad);
        } else {
            if (jit_flag(JitFlag::SymbolicScope))
                jit_raise(
                    "Dr.Jit is currently recording symbolic computation and cannot perform an\n"
                    "array-based function call in *evaluated mode*. You will likely want to set\n"
                    "the Jit flag drjit.JitFlag.SymbolicCalls to True. Please review the Dr.Jit\n"
                    "documentation of drjit.JitFlag.SymbolicCalls and drjit.switch() for general\n"
                    "information on symbolic and evaluated calls, as well as their limitations.");

            ad_call_reduce(backend, variant, domain, name, size, index,
                           mask, callable_count, args, rv, func, payload);
            ad = false; // derivative already tracked, no CustomOp needed
        }

        for (bool b : rv_ad)
            needs_ad |= b;

        if (ad && needs_ad) {
            std::string combined(name);

            if (domain) {
                callable_count = 0;
                combined = std::string(domain) + "::" + combined;
            }

            nanobind::ref<CallOp> op = new CallOp(
                backend, std::move(combined), variant, domain, index,
                mask, callable_count, args, rv.size(), payload, func, cleanup);

            for (size_t i = 0; i < args.size(); ++i)
                op->add_input(i, args[i]);

            for (uint32_t index2: implicit_in)
                op->add_index(backend, index2, true);

            for (size_t i = 0; i < rv.size(); ++i) {
                if (!rv_ad[i])
                    continue;

                uint64_t index2 = ad_var_new((uint32_t) rv[i]);

                jit_var_dec_ref((uint32_t) rv[i]);
                rv[i] = index2;
                op->add_output(i, index2);
            }

            if (ad_custom_op(op.get())) {
                // CallOp will eventually call cleanup()
                return false;
            }

            // CustomOp was not needed, detach output again..
            op->disable_deleter();
            for (size_t i = 0; i < rv.size(); ++i) {
                uint64_t index2 = rv[i],
                         index2_d = (index2 << 32) >> 32;
                if (index2 == index2_d)
                    continue;
                jit_var_inc_ref((uint32_t) index2_d);
                ad_var_dec_ref(index2);
                rv[i] = index2_d;
            }
        }

        // Caller should directly call cleanup()
        return true;
    } catch (...) {
        if (cleanup)
            cleanup(payload);
        throw;
    }
}
