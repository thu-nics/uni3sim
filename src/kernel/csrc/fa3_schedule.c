/*
 * Optional C accelerator for Uni3Sim FA3 GQA capacity task schedule
 * (src.kernel.predictors.flash_attn._fa3_gqa_capacity_task_cost).
 *
 * Implements the exact IEEE-754 floating-point schedule and SS/EX2 fixed-point
 * iteration as the Python reference implementation, without -ffast-math.
 *
 * Build: cc -O3 -shared -fPIC -o build/fa3_schedule.so src/kernel/csrc/fa3_schedule.c -lm
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int has_ss_ex2;
    double loss_fraction;
    double cycle_s;
    double first_sfu_s;
    double first_post_s;
    double online_sfu_s;
    double online_post_s;
    double prefix_sfu_s;
    double prefix_post_s;
} SsEx2Params;

typedef struct {
    double producer;
    double memory;
    double tensor;
    double vector;
    double copy_bps;

    int record_trace;
    const SsEx2Params *ss_ex2;
    const double *scalar_extras;
    int has_scalar_extras;

    double *ss_start;
    double *ss_end;
    int n_ss;

    double *scalar_start;
    double *scalar_work;
    int n_scalar;

    int err;
} Fa3State;

static inline double fmax2(double a, double b) {
    return a > b ? a : b;
}

static inline double fmax3(double a, double b, double c) {
    return fmax2(fmax2(a, b), c);
}

static inline double fmax4(double a, double b, double c, double d) {
    return fmax2(fmax2(a, b), fmax2(c, d));
}

static inline double fa3_copy(
    Fa3State *st,
    double byte_count,
    double gate,
    double issue,
    double ready_latency,
    double bandwidth,
    double extra_l2_bytes
) {
    double start = fmax2(st->producer, gate);
    st->producer = start + issue;
    st->memory = fmax2(st->memory, start) + byte_count / bandwidth + extra_l2_bytes / st->copy_bps;
    return fmax2(st->memory, st->producer) + ready_latency;
}

static inline void fa3_mma(
    Fa3State *st,
    double request,
    double service,
    double completion,
    double prefix,
    int has_suffix,
    double suffix,
    int ss,
    double *out_done,
    double *out_enqueued
) {
    double start = fmax2(st->tensor, request);
    st->tensor = start + service;
    if (ss && st->record_trace) {
        st->ss_start[st->n_ss] = start;
        st->ss_end[st->n_ss] = st->tensor;
        st->n_ss++;
    }
    double done = fmax3(st->tensor, start + completion, request + prefix);
    double enqueued = request + prefix;
    if (has_suffix) {
        enqueued = fmax2(enqueued, done - suffix);
    }
    *out_done = done;
    *out_enqueued = enqueued;
}

/* ex2_kind: 0=None, 1=first, 2=online, 3=prefix, 4=tail */
static inline double fa3_scalar(
    Fa3State *st,
    double request,
    double service,
    int ex2_kind
) {
    if (!st->record_trace) {
        st->vector = fmax2(st->vector, request) + service;
        return st->vector;
    }
    double start = fmax2(st->vector, request);
    double work = 0.0, post = 0.0;
    const SsEx2Params *m = st->ss_ex2;
    if (ex2_kind == 1) {
        work = m->first_sfu_s;
        post = m->first_post_s;
    } else if (ex2_kind == 2) {
        work = m->online_sfu_s;
        post = m->online_post_s;
    } else if (ex2_kind == 3) {
        work = m->prefix_sfu_s;
        post = m->prefix_post_s;
    } else if (ex2_kind == 4) {
        work = m->online_sfu_s - m->prefix_sfu_s;
        post = m->online_post_s - m->prefix_post_s;
    }
    if (work + post > service * (1.0 + 1e-12)) {
        st->err = 1;
        return 0.0;
    }
    int idx = st->n_scalar;
    double extra = st->has_scalar_extras ? st->scalar_extras[idx] : 0.0;
    if (work == 0.0 && extra != 0.0) {
        st->err = 2;
        return 0.0;
    }
    st->scalar_start[idx] = start + service - post - work;
    st->scalar_work[idx] = work;
    st->n_scalar = idx + 1;
    st->vector = start + service + extra;
    return st->vector;
}

static double fa3_ss_ex2_delay(
    double start,
    double work,
    const double *ss_start,
    const double *ss_end,
    int n_ss,
    double loss
) {
    if (work == 0.0) {
        return 0.0;
    }
    double remaining = work;
    double now = start;
    double keep = 1.0 - loss;
    int lo = 0, hi = n_ss;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (ss_end[mid] <= start) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    for (int i = lo; i < n_ss; i++) {
        double begin = ss_start[i];
        double end = ss_end[i];
        if (begin >= now + remaining) {
            break;
        }
        if (begin > now) {
            remaining -= (begin - now);
            now = begin;
        }
        double available = end - now;
        if (available <= 0.0) {
            continue;
        }
        double needed = remaining / keep;
        double elapsed = available < needed ? available : needed;
        double rem_next = remaining - elapsed * keep;
        remaining = rem_next > 0.0 ? rem_next : 0.0;
        now += elapsed;
        if (remaining == 0.0) {
            break;
        }
    }
    double d = now + remaining - start - work;
    return d > 0.0 ? d : 0.0;
}

static double fa3_once(
    int panels,
    int q_rows,
    int first_kv_rows,
    double qk,
    double pv,
    double first_online,
    double online,
    double conversion,
    double rescale,
    double finalize,
    double copy_bps,
    double smem_bps,
    double latency,
    double page_lookup,
    double copy_issue,
    int full_kv_tiles,
    int warp_groups,
    int output_dtype_bytes,
    double qk_completion,
    int head_dim,
    int block_n,
    int online_after_pv_wait,
    double q_copy_issue_per_four_rows,
    double q_copy_fixed_issue,
    int value_head_dim,
    double kv_latency,
    double first_k_ready_s,
    double kv_copy_bps,
    double q_latency,
    double q_copy_bps,
    double first_q_ready_s,
    int has_pv_retirement_s,
    double pv_retirement_s,
    double kv_full_handoff_s,
    double kv_empty_handoff_s,
    double qk_enqueue_s,
    double pv_enqueue_s,
    int has_pv_async_tail_s,
    double pv_async_tail_s,
    double first_qk_cohort_s,
    int has_online_before_pv_wait_s,
    double online_before_pv_wait_s,
    double first_mask_s,
    double causal_mask_s,
    int causal_masked_panels,
    double range_setup_s,
    double causal_loop_setup_s,
    int q_extra_l2_rows,
    int first_kv_extra_l2_rows,
    Fa3State *st
) {
    if (panels == 0) {
        double output_bytes = (double)q_rows * (4.0 + (output_dtype_bytes == 2 ? (double)value_head_dim * 2.0 : 0.0));
        return range_setup_s + latency + output_bytes / copy_bps;
    }

    int rescale_before_pv = head_dim > 128;
    int scheduler_token = (head_dim <= 128) && (warp_groups >= 2);
    int p_shared = (head_dim == 64) && (warp_groups == 3) && (block_n == 160 || block_n == 192);
    double p_partition_bytes = p_shared ? (64.0 * (double)block_n * 2.0) : 0.0;
    double p_store_s = p_partition_bytes / smem_bps;
    double pv_completion = fmax3(pv, p_store_s, has_pv_retirement_s ? pv_retirement_s : 0.0);

    st->producer = range_setup_s;
    st->memory = range_setup_s;
    st->tensor = range_setup_s;
    st->vector = range_setup_s;
    st->copy_bps = copy_bps;
    st->n_ss = 0;
    st->n_scalar = 0;
    st->err = 0;

    double k_ready[2] = {0.0, 0.0};
    double v_ready[2] = {0.0, 0.0};
    double k_release[2] = {0.0, 0.0};
    double v_release[2] = {0.0, 0.0};
    double p_ready[4] = {0.0, 0.0, 0.0, 0.0};

    st->producer += page_lookup;
    double row_bytes = (double)head_dim * 2.0;
    double v_row_bytes = (double)value_head_dim * 2.0;
    double first_read_rows = (double)(full_kv_tiles ? block_n : first_kv_rows);
    double first_k_start = st->producer;
    k_ready[0] = fa3_copy(
        st,
        first_read_rows * row_bytes,
        0.0,
        copy_issue,
        kv_latency,
        kv_copy_bps,
        (double)first_kv_extra_l2_rows * row_bytes
    ) + kv_full_handoff_s;
    k_ready[0] = fmax2(k_ready[0], first_k_start + first_k_ready_s);

    double q_issue = (double)((q_rows + 3) / 4) * q_copy_issue_per_four_rows + q_copy_fixed_issue;
    double q_start = st->producer;
    double q_ready = fa3_copy(
        st,
        (double)q_rows * row_bytes,
        0.0,
        q_issue,
        q_latency,
        q_copy_bps,
        (double)q_extra_l2_rows * row_bytes
    );
    q_ready = fmax2(q_ready, q_start + first_q_ready_s);

    for (int wg = 0; wg < warp_groups; wg++) {
        double qk_done, qk_enq;
        double qk_req = fmax2(q_ready, k_ready[0]);
        fa3_mma(st, qk_req, qk, qk_completion, qk_enqueue_s, 0, 0.0, 1, &qk_done, &qk_enq);
        qk_done = fmax2(qk_done, qk_req + first_qk_cohort_s);
        k_release[0] = fmax2(k_release[0], qk_done);
        double first_done = fa3_scalar(st, qk_done, first_mask_s + first_online, 1);
        if (st->err) return 0.0;
        double converted = fa3_scalar(st, first_done, conversion, 0);
        if (st->err) return 0.0;
        p_ready[wg] = fmax2(converted, converted + p_store_s) + causal_loop_setup_s;
    }
    k_release[0] += kv_empty_handoff_s;

    double token = 0.0;
    for (int panel = 1; panel < panels; panel++) {
        int slot = panel & 1;
        int previous = (panel - 1) & 1;
        st->producer += page_lookup;
        k_ready[slot] = fa3_copy(
            st,
            (double)block_n * row_bytes,
            k_release[slot],
            copy_issue,
            kv_latency,
            kv_copy_bps,
            0.0
        ) + kv_full_handoff_s;
        double previous_rows = (panel == 1) ? first_read_rows : (double)block_n;
        double extra_v_l2 = (panel == 1) ? ((double)first_kv_extra_l2_rows * v_row_bytes) : 0.0;
        v_ready[previous] = fa3_copy(
            st,
            previous_rows * v_row_bytes,
            v_release[previous],
            copy_issue,
            kv_latency,
            kv_copy_bps,
            extra_v_l2
        ) + kv_full_handoff_s;
        double released_k = 0.0;
        double released_v = 0.0;
        for (int wg = 0; wg < warp_groups; wg++) {
            double request = fmax4(
                p_ready[wg],
                q_ready,
                k_ready[slot],
                scheduler_token ? token : 0.0
            );
            double qk_done, qk_enqueued;
            fa3_mma(st, request, qk, qk_completion, qk_enqueue_s, 0, 0.0, 1, &qk_done, &qk_enqueued);
            double pv_enqueue = fmax3(qk_enqueued, p_ready[wg], v_ready[previous]);
            if (rescale_before_pv) {
                double sc = fa3_scalar(st, qk_enqueued, rescale, 0);
                if (st->err) return 0.0;
                pv_enqueue = fmax2(pv_enqueue, sc);
            }
            double pv_done, pv_enqueued;
            fa3_mma(
                st,
                pv_enqueue,
                pv,
                pv_completion,
                pv_enqueue_s,
                has_pv_async_tail_s,
                pv_async_tail_s,
                0,
                &pv_done,
                &pv_enqueued
            );
            token = pv_enqueued;
            double wait1 = fmax2(qk_done, pv_enqueued);
            released_k = fmax2(released_k, wait1);
            if (panel <= causal_masked_panels) {
                wait1 = fa3_scalar(
                    st,
                    online_after_pv_wait ? fmax2(wait1, pv_done) : wait1,
                    causal_mask_s,
                    0
                );
                if (st->err) return 0.0;
            }
            double prefix_done = wait1;
            double online_done;
            if (!has_online_before_pv_wait_s) {
                online_done = fa3_scalar(
                    st,
                    online_after_pv_wait ? fmax2(wait1, pv_done) : wait1,
                    online,
                    2
                );
                if (st->err) return 0.0;
            } else {
                if (online_before_pv_wait_s != 0.0) {
                    prefix_done = fa3_scalar(st, wait1, online_before_pv_wait_s, 3);
                    if (st->err) return 0.0;
                }
                double tail = online - online_before_pv_wait_s;
                double gate = fmax2(prefix_done, pv_done);
                if (tail != 0.0) {
                    online_done = fa3_scalar(st, gate, tail, 4);
                    if (st->err) return 0.0;
                } else {
                    online_done = gate;
                }
            }
            released_v = fmax2(
                released_v,
                online_after_pv_wait ? fmax2(prefix_done, pv_done) : fmax2(online_done, pv_done)
            );
            double converted = fa3_scalar(st, fmax2(online_done, pv_done), conversion, 0);
            if (st->err) return 0.0;
            double pr = rescale_before_pv ? converted : fa3_scalar(st, converted, rescale, 0);
            if (st->err) return 0.0;
            p_ready[wg] = fmax2(pr, converted + p_store_s);
        }
        k_release[slot] = released_k + kv_empty_handoff_s;
        v_release[previous] = released_v + kv_empty_handoff_s;
    }

    int last = (panels - 1) & 1;
    double last_rows = (panels == 1) ? first_read_rows : (double)block_n;
    double last_extra_l2 = (panels == 1) ? ((double)first_kv_extra_l2_rows * v_row_bytes) : 0.0;
    v_ready[last] = fa3_copy(
        st,
        last_rows * v_row_bytes,
        v_release[last],
        copy_issue,
        kv_latency,
        kv_copy_bps,
        last_extra_l2
    ) + kv_full_handoff_s;

    double done = 0.0;
    for (int wg = 0; wg < warp_groups; wg++) {
        double request = fmax2(p_ready[wg], v_ready[last]);
        if (rescale_before_pv) {
            double sc = fa3_scalar(st, p_ready[wg], rescale, 0);
            if (st->err) return 0.0;
            request = fmax2(request, sc);
        }
        double pv_done, pv_enqueued;
        fa3_mma(
            st,
            request,
            pv,
            pv_completion,
            pv_enqueue_s,
            has_pv_async_tail_s,
            pv_async_tail_s,
            0,
            &pv_done,
            &pv_enqueued
        );
        double finalized = fa3_scalar(st, pv_enqueued, finalize, 0);
        if (st->err) return 0.0;
        double rescaled = fa3_scalar(st, fmax2(finalized, pv_done), rescale, 0);
        if (st->err) return 0.0;
        double stored = fa3_scalar(st, rescaled, conversion * (double)value_head_dim / (double)block_n, 0);
        if (st->err) return 0.0;
        done = fmax2(done, stored);
    }

    double staging_bytes = 64.0 * (double)warp_groups * (double)value_head_dim * 2.0;
    done += staging_bytes / smem_bps;
    if (output_dtype_bytes == 2) {
        done += staging_bytes / smem_bps;
    }
    double completed = fa3_copy(
        st,
        (double)q_rows * ((double)value_head_dim * (double)output_dtype_bytes + 4.0),
        done,
        0.0,
        latency,
        copy_bps,
        0.0
    );
    double shared_bytes = (2.0 * (double)panels * (double)warp_groups * p_partition_bytes
                           + staging_bytes * (output_dtype_bytes == 2 ? 2.0 : 1.0));
    return fmax2(completed, range_setup_s + shared_bytes / smem_bps);
}

int fa3_gqa_capacity_task_cost_c(
    int panels,
    int q_rows,
    int first_kv_rows,
    double qk,
    double pv,
    double first_online,
    double online,
    double conversion,
    double rescale,
    double finalize,
    double copy_bps,
    double smem_bps,
    double latency,
    double page_lookup,
    double copy_issue,
    int full_kv_tiles,
    int warp_groups,
    int output_dtype_bytes,
    double qk_completion,
    int head_dim,
    int block_n,
    int online_after_pv_wait,
    double q_copy_issue_per_four_rows,
    double q_copy_fixed_issue,
    int value_head_dim,
    double kv_latency,
    double first_k_ready_s,
    double kv_copy_bps,
    double q_latency,
    double q_copy_bps,
    double first_q_ready_s,
    int has_pv_retirement_s,
    double pv_retirement_s,
    double kv_full_handoff_s,
    double kv_empty_handoff_s,
    double qk_enqueue_s,
    double pv_enqueue_s,
    int has_pv_async_tail_s,
    double pv_async_tail_s,
    double first_qk_cohort_s,
    int has_online_before_pv_wait_s,
    double online_before_pv_wait_s,
    double first_mask_s,
    double causal_mask_s,
    int causal_masked_panels,
    double range_setup_s,
    double causal_loop_setup_s,
    int q_extra_l2_rows,
    int first_kv_extra_l2_rows,
    int has_ss_ex2,
    double loss_fraction,
    double cycle_s,
    double first_sfu_s,
    double first_post_s,
    double online_sfu_s,
    double online_post_s,
    double prefix_sfu_s,
    double prefix_post_s,
    double *out_result
) {
    Fa3State st;
    memset(&st, 0, sizeof(st));

    if (!has_ss_ex2 || loss_fraction == 0.0 || panels == 0) {
        st.record_trace = 0;
        *out_result = fa3_once(
            panels, q_rows, first_kv_rows, qk, pv, first_online, online,
            conversion, rescale, finalize, copy_bps, smem_bps, latency,
            page_lookup, copy_issue, full_kv_tiles, warp_groups,
            output_dtype_bytes, qk_completion, head_dim, block_n,
            online_after_pv_wait, q_copy_issue_per_four_rows, q_copy_fixed_issue,
            value_head_dim, kv_latency, first_k_ready_s, kv_copy_bps,
            q_latency, q_copy_bps, first_q_ready_s, has_pv_retirement_s,
            pv_retirement_s, kv_full_handoff_s, kv_empty_handoff_s, qk_enqueue_s,
            pv_enqueue_s, has_pv_async_tail_s, pv_async_tail_s, first_qk_cohort_s,
            has_online_before_pv_wait_s, online_before_pv_wait_s, first_mask_s,
            causal_mask_s, causal_masked_panels, range_setup_s, causal_loop_setup_s,
            q_extra_l2_rows, first_kv_extra_l2_rows, &st
        );
        return st.err;
    }

    SsEx2Params ss_params = {
        1, loss_fraction, cycle_s, first_sfu_s, first_post_s,
        online_sfu_s, online_post_s, prefix_sfu_s, prefix_post_s
    };
    int max_ss = panels * warp_groups + 4;
    int max_scalar = (6 * panels + 8) * warp_groups + 8;

    double *buf = (double *)malloc((size_t)(2 * max_ss + 4 * max_scalar) * sizeof(double));
    if (!buf) {
        return 99;
    }
    double *ss_start = buf;
    double *ss_end = ss_start + max_ss;
    double *scalar_start = ss_end + max_ss;
    double *scalar_work = scalar_start + max_scalar;
    double *extras = scalar_work + max_scalar;
    double *updated = extras + max_scalar;

    st.record_trace = 1;
    st.ss_ex2 = &ss_params;
    st.ss_start = ss_start;
    st.ss_end = ss_end;
    st.scalar_start = scalar_start;
    st.scalar_work = scalar_work;
    st.scalar_extras = extras;
    st.has_scalar_extras = 0;

    int prev_n_scalar = -1;
    double previous = 0.0;
    int iteration = 0;
    int rc = 0;

    while (1) {
        double result = fa3_once(
            panels, q_rows, first_kv_rows, qk, pv, first_online, online,
            conversion, rescale, finalize, copy_bps, smem_bps, latency,
            page_lookup, copy_issue, full_kv_tiles, warp_groups,
            output_dtype_bytes, qk_completion, head_dim, block_n,
            online_after_pv_wait, q_copy_issue_per_four_rows, q_copy_fixed_issue,
            value_head_dim, kv_latency, first_k_ready_s, kv_copy_bps,
            q_latency, q_copy_bps, first_q_ready_s, has_pv_retirement_s,
            pv_retirement_s, kv_full_handoff_s, kv_empty_handoff_s, qk_enqueue_s,
            pv_enqueue_s, has_pv_async_tail_s, pv_async_tail_s, first_qk_cohort_s,
            has_online_before_pv_wait_s, online_before_pv_wait_s, first_mask_s,
            causal_mask_s, causal_masked_panels, range_setup_s, causal_loop_setup_s,
            q_extra_l2_rows, first_kv_extra_l2_rows, &st
        );
        if (st.err) {
            rc = st.err;
            break;
        }
        int n_sc = st.n_scalar;
        if (n_sc == 0) {
            *out_result = result;
            break;
        }
        for (int i = 0; i < n_sc; i++) {
            updated[i] = fa3_ss_ex2_delay(
                scalar_start[i], scalar_work[i], ss_start, ss_end, st.n_ss, loss_fraction
            );
        }
        if (st.has_scalar_extras && prev_n_scalar != n_sc) {
            rc = 3;
            break;
        }
        double tolerance = cycle_s / (double)(n_sc + 1);
        if (st.has_scalar_extras) {
            double max_diff = 0.0;
            for (int i = 0; i < n_sc; i++) {
                double d = fabs(extras[i] - updated[i]);
                if (d > max_diff) max_diff = d;
            }
            if (max_diff <= tolerance && fabs(result - previous) <= cycle_s) {
                *out_result = result;
                break;
            }
        }
        iteration++;
        if (iteration > 64 + 4 * n_sc) {
            rc = 4;
            break;
        }
        if (!st.has_scalar_extras) {
            memcpy(extras, updated, (size_t)n_sc * sizeof(double));
            st.has_scalar_extras = 1;
            prev_n_scalar = n_sc;
        } else {
            for (int i = 0; i < n_sc; i++) {
                extras[i] = (extras[i] + updated[i]) / 2.0;
            }
        }
        previous = result;
    }

    free(buf);
    return rc;
}
