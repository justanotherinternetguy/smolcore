// moe_spec_verify.cu : MoE-Spec, a cap on the number of different experts one step may touch in one layer. INEXACT, off by default (ctl[2] = 0).
// Runs between the router and the expert kernels (engine/moe.py: MoE.add(..., pick=...)). The expert kernels need no budget logic: they see ids and weights with fewer different experts.
//   In : sel fp32 [M,128]  sigmoid + bias: what the router chooses by        sig fp32 [M,128]  sigmoid: what the weights are made of
//        ctl int32 [16]    [1] = m tokens in this step, [2] = C (0 = leave everything as it is), [6] = bit t set: token t is EXACT (the first, real token of every chat)
//                          [8] = bit t set: row t holds a real token (0 = all do). Padding rows neither score nor protect anything; they are given experts of S, so they load nothing extra
//   I/O: ids int32 [M,8], w fp32 [M,8] (sum 8)
// Rule: S = the 8 experts of every exact token + the best expert of every other token (these always stay; if they are more than C, S grows), then the experts with the largest sum over the step's tokens
//   of the token's normalised weight for the experts it chose, until S holds C. A guessed token then takes its best 8 inside S by sel, weights = sig / sum * 8. Exact tokens are not touched.
// Source: MoE-Spec (arXiv:2602.16052): eq. 5 (score = routing probability summed over the tokens, root included), eq. 8 ("substitution", its default). Differences, ours: sigmoid router (the paper says its
//   sum "may need adaptation": a sum of 128 sigmoids is dominated by experts nobody chose, so only chosen experts score), exact tokens and top experts protected.
// Launch: grid (1,1,1), block (128,1,1), shared=0 (2 KB declared here). Thread e owns expert e.
// build: M=2
// build: M=4
// build: M=8
// build: M=16
#ifndef M
#define M 8
#endif
extern "C" __global__ void moe_spec_pick(const float* __restrict__ sel, const float* __restrict__ sig, int* __restrict__ ids, float* __restrict__ w, const int* __restrict__ ctl) {
  __shared__ float key[128]; __shared__ int rank[128]; __shared__ int inS[128]; __shared__ float row[128];
  int C = ctl[2], m = ctl[1] < M ? ctl[1] : M, e = threadIdx.x; unsigned live = ctl[8] ? (unsigned)ctl[8] : ~0u, exact = (unsigned)ctl[6] & live;
  if (C <= 0 || m <= 1) return;
  // score of expert e; protected experts get +1e6 so that they rank first
  float s = 0; bool keep = false, any = false;
  for (int t = 0; t < m; t++) {
    if (!(live >> t & 1)) continue;
    bool ex = exact >> t & 1; float best = -1e30f; int arg = -1;
    for (int k = 0; k < 8; k++) { int i = ids[t * 8 + k]; float v = sel[t * 128 + i]; if (v > best || (v == best && i < arg)) { best = v; arg = i; } if (i == e) { s += w[t * 8 + k]; any = true; if (ex) keep = true; } }
    if (arg == e) keep = true;
  }
  key[e] = keep ? 1e6f + s : any ? s : -1.f; __syncthreads();
  int r = 0; for (int i = 0; i < 128; i++) r += key[i] > key[e] || (key[i] == key[e] && i < (int)e);
  inS[e] = keep || (any && r < C); __syncthreads();
  for (int t = 0; t < m; t++) {
    if (exact >> t & 1) continue;
    row[e] = inS[e] ? sel[t * 128 + e] : -1e30f; __syncthreads();
    int q = 0; for (int i = 0; i < 128; i++) q += row[i] > row[e] || (row[i] == row[e] && i < (int)e);
    rank[e] = inS[e] ? q : 128; __syncthreads();
    if (e == 0) {                                                                          // one thread gathers the 8 and normalises. Fewer than 8 in S (cannot happen when an exact token is present): the rest repeats the first with weight 0
      int id[8]; float v[8], sum = 0; for (int k = 0; k < 8; k++) id[k] = -1;
      for (int i = 0; i < 128; i++) if (rank[i] < 8) id[rank[i]] = i;
      for (int k = 0; k < 8; k++) { v[k] = id[k] >= 0 ? sig[t * 128 + id[k]] : 0.f; sum += v[k]; }
      for (int k = 0; k < 8; k++) { ids[t * 8 + k] = id[k] >= 0 ? id[k] : id[0]; w[t * 8 + k] = v[k] / sum * 8.f; }
    }
    __syncthreads();
  }
}
