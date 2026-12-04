// src/models/qwen4exp/kernels/dec_moe_stats.cuh - DM_WAIT_STATS' device side (dec_moe.hpp): CUDA0's clock and one
// layer's times into the counters.  No kernel in it, so the combine's TU and the wait kernel's both include it.
#pragma once
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ unsigned long long dm_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The wait histogram's bucket: none, then under 4, 8, 16, 32, 64, 128 us, and the rest.
// A counter's add with no result used: a reduction the thread does not wait for.
__device__ __forceinline__ void dm_add(unsigned long long* p, unsigned long long v) { if (v != 0) atomicAdd(p, v); }

__device__ __forceinline__ int dm_stat_hist(unsigned long long w) {
    if (w == 0) return 0;
    int h = 1;
    for (unsigned long long lim = 4000; h < kDmStatHist - 1 && w >= lim; lim *= 2) ++h;
    return h;
}

// One layer's times (S[0] doorbell, S[1] CUDA0's work done, S[2] the peer landed, S[3] every tier landed, S[4] the CPU
// pool's word seen, S[5] the host's ns from the doorbell seen to that word raised, 0 unknown) into the counters; one
// thread, after every time is stored.
__device__ void dm_stat_record(unsigned long long* S, const DmPlan* plan, int layer) {
    const int np = plan->counts[2], nc = plan->counts[3];
    const unsigned long long tr = S[0], tc = S[1];
    const unsigned long long tp = np > 0 ? S[2] : tr, tl = (np > 0 || nc > 0) ? S[3] : tc;
    if (nc > 0) {
        unsigned long long* c = S + kDmStatCpu + 2 * min(nc, 7);
        dm_add(&c[0], 1); dm_add(&c[1], S[4] > tr ? S[4] - tr : 0ull);
    }
    const unsigned long long w = tl > tc ? tl - tc : 0ull;
    unsigned long long* b = S + kDmStatBucket + 8 * min(np, 15);
    const unsigned long long wp = np > 0 && tp > tc ? tp - tc : 0ull, wc = nc > 0 && S[4] > tc ? S[4] - tc : 0ull;
    dm_add(&b[0], 1); dm_add(&b[1], w > 0); dm_add(&b[2], w); dm_add(&b[3], tp > tr ? tp - tr : 0ull); dm_add(&b[4], tc > tr ? tc - tr : 0ull);
    dm_add(&b[5], nc > 0); dm_add(&b[6], wp); dm_add(&b[7], wc);
    if (layer >= 0 && layer < kDmStatLayers) {
        unsigned long long* l = S + kDmStatLayer + kDmStatPerLayer * layer;
        dm_add(&l[0], (unsigned long long) np); dm_add(&l[1], 1); dm_add(&l[2], w); dm_add(&l[3], wc); dm_add(&l[4], wp);
        dm_add(&l[5], tc > tr ? tc - tr : 0ull); dm_add(&l[6], np > 0 && tp > tr ? tp - tr : 0ull); dm_add(&l[7], np > 0);
        if (nc > 0) {
            dm_add(&l[8], 1);
            dm_add(&l[9], (unsigned long long) nc);
            dm_add(&l[10], S[4] > tr ? S[4] - tr : 0ull);
            if (S[5] > 0) {   // the word taken as raised at the doorbell plus the host's time
                const unsigned long long raised = tr + S[5];
                dm_add(&l[11], S[5]);
                if (raised < tc) { dm_add(&l[12], 1); dm_add(&l[13], tc - raised); }
                else { dm_add(&l[14], 1); dm_add(&l[15], S[4] > raised ? S[4] - raised : 0ull); }
            }
        }
        dm_add(&l[16 + dm_stat_hist(w)], 1);
    }
}

}  // namespace
}  // namespace basalt::kernels
