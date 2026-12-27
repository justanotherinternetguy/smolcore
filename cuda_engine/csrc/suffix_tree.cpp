// suffix_tree.cpp : guesses copied from text seen before, on the CPU, plus token recycling. Plain C ABI for ctypes (engine/speculator.py).
// Build: python -m ziglang c++ -O3 -std=c++17 -shared -fPIC -o OUT.so suffix_tree.cpp
//
// Tree: a compressed suffix tree over everything appended (prompt, files, tool definitions, earlier turns, the answer so far), cut at DEPTH tokens. For every phrase of up to DEPTH tokens it knows how often
//   it was followed by which token. All suffixes of the current text of length 1..DEPTH are kept as live pointers into the tree, so appending moves at most DEPTH pointers one token on and a match needs no search.
//   In:  st_append(tokens), st_end() closes a document (nothing is copied across that border).  Out: st_propose() -> up to k tokens with the probability that each is right given that the ones before were.
// Probability of a step after a phrase of d known tokens: count(next) / (count(all) + a * d^-b). a, b are fitted on practice text (bench_phase3_spec.py fit). While copying, d grows with every copied token.
//   The phrase length (min..DEPTH) with the most expected right tokens wins.
// Recycling: for every token the k best followers the model itself named the last time it saw that token.
// Sources: SuffixDecoding (arXiv:2411.04975: suffix tree, counts, greedy expansion, cumulative probability), Token Recycling (arXiv:2408.08696: adjacency lists of top-k candidates). Written from the papers, no code taken.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
typedef int32_t i32; typedef uint64_t u64;
namespace {
struct Node { i32 pos, len, up, par, cnt, sum, best; };       // edge label = text[pos, pos+len); up = depth where the edge starts; cnt = suffixes that entered the edge; sum, best = over the children
struct Ptr { i32 n, off; };                                   // off tokens of the edge into n have been read
struct Map {                                                  // (node, token) -> child, open addressing
  std::vector<u64> k; std::vector<i32> v; u64 mask = 0, used = 0;
  void init(u64 cap) { u64 c = 1024; while (c < cap) c <<= 1; k.assign(c, ~0ull); v.assign(c, -1); mask = c - 1; used = 0; }
  static u64 h(u64 x) { x ^= x >> 32; x *= 0xd6e8feb86659fd93ull; x ^= x >> 32; x *= 0xd6e8feb86659fd93ull; return x ^ (x >> 32); }
  static u64 key(i32 n, i32 t) { return (u64)(uint32_t)n << 32 | (uint32_t)t; }
  i32 get(i32 n, i32 t) const { u64 q = key(n, t); for (u64 i = h(q) & mask;; i = (i + 1) & mask) { if (k[i] == q) return v[i]; if (k[i] == ~0ull) return -1; } }
  void put(i32 n, i32 t, i32 c) {
    if ((used + 1) * 2 > mask) { std::vector<u64> ok; std::vector<i32> ov; ok.swap(k); ov.swap(v); init(ok.size() * 2); for (u64 i = 0; i < ok.size(); i++) if (ok[i] != ~0ull) ins(ok[i], ov[i]); }
    ins(key(n, t), c);
  }
  void ins(u64 q, i32 c) { u64 i = h(q) & mask; while (k[i] != ~0ull && k[i] != q) i = (i + 1) & mask; if (k[i] == ~0ull) used++; k[i] = q; v[i] = c; }
};
struct Tree {
  i32 D, docs = 0; std::vector<i32> text; std::vector<Node> N; std::vector<Ptr> live; i32 nlive = 0; Map ch;   // live[d-1] = pointer of the suffix of length d
  Tree(i32 depth, i32 reserve) : D(depth) { text.reserve(reserve); N.reserve(2 * (size_t)reserve + 16); live.resize(D + 1); ch.init(4 * (u64)reserve + 1024); N.push_back({0, 0, 0, -1, 0, 0, -1}); }
  void bump(i32 p, i32 c, i32 t) { if (t < 0) return; N[p].sum++; if (N[p].best < 0 || N[c].cnt >= N[N[p].best].cnt) N[p].best = c; }     // a tie goes to the most recent follower
  Ptr leaf(i32 p, i32 at) { i32 id = (i32)N.size(), up = N[p].up + N[p].len; N.push_back({at, D - up, up, p, 1, 0, -1}); ch.put(p, text[at], id); bump(p, id, text[at]); return {id, 1}; }
  i32 split(i32 n, i32 off) {
    i32 u = (i32)N.size(), stay = 0; Node o = N[n]; i32 first = text[o.pos], next = text[o.pos + off];
    for (i32 i = 0; i < nlive; i++) if (live[i].n == n) { if (live[i].off <= off) { live[i].n = u; stay++; } else live[i].off -= off; }
    N.push_back({o.pos, off, o.up, o.par, o.cnt, next < 0 ? 0 : o.cnt - stay, next < 0 ? -1 : n});
    Node& m = N[n]; m.pos += off; m.len -= off; m.up += off; m.par = u; m.cnt = o.cnt - stay; ch.put(o.par, first, u); ch.put(u, next, n); if (N[o.par].best == n) N[o.par].best = u; return u;
  }
  void append(i32 c) {
    i32 p = (i32)text.size(); text.push_back(c); if (nlive == D) nlive--;                                                    // the longest suffix has reached the depth limit
    for (i32 i = nlive; i-- > 0;) {
      Ptr a = live[i]; const Node& n = N[a.n];
      if (a.off < n.len) { if (text[n.pos + a.off] == c) live[i].off++; else { i32 u = split(a.n, a.off); live[i] = leaf(u, p); } }
      else live[i] = step(a.n, c, p);
    }
    std::memmove(&live[1], &live[0], nlive * sizeof(Ptr)); live[0] = step(0, c, p); nlive++;
  }
  Ptr step(i32 n, i32 c, i32 p) { i32 k = ch.get(n, c); if (k < 0) return leaf(n, p); N[k].cnt++; bump(n, k, c); return {k, 1}; }
  void end() { if (!nlive) return; append(-2 - docs++); i32 z = (i32)text.size(); for (i32 i = 0; i < nlive; i++) if (N[live[i].n].pos + live[i].off == z) N[live[i].n].len = live[i].off; nlive = 0; }
  i32 walk(Ptr a, i32 d, i32 k, float A, float B, const float* lam, i32* out, float* pr) const {
    i32 z = (i32)text.size(), m = 0;
    while (m < k) {
      const Node* n = &N[a.n]; i32 t, c, s;
      if (a.off < n->len) { i32 q = n->pos + a.off; if (q < z) t = text[q]; else if (q - z < m) t = out[q - z]; else break; a.off++; c = s = n->cnt; }   // past the end of the text: a repeating phrase goes on with its own copy
      else { if (n->best < 0) break; c = N[n->best].cnt; s = n->sum; a = {n->best, 1}; t = text[N[a.n].pos]; }
      if (t < 0) break; i32 e = d + m < 255 ? d + m : 255; out[m] = t; pr[m++] = c / (s + lam[e]);
    }
    return m;
  }
  i32 propose(i32 k, i32 lo, float A, float B, i32* out, float* pr, i32* match) const {
    float lam[256]; for (i32 i = 0; i < 256; i++) lam[i] = A * std::pow((float)(i ? i : 1), -B);
    std::vector<i32> o(k); std::vector<float> p(k); float top = 0; i32 best = 0; *match = 0;
    for (i32 i = nlive; i-- > (lo > 0 ? lo - 1 : 0);) {
      i32 m = walk(live[i], i + 1, k, A, B, lam, o.data(), p.data()); float c = 1, s = 0; for (i32 j = 0; j < m; j++) s += c *= p[j];
      if (s > top) { top = s; best = m; *match = i + 1; std::memcpy(out, o.data(), m * 4); std::memcpy(pr, p.data(), m * 4); }
    }
    return best;
  }
  i32 count(const i32* s, i32 n) const {                                                                                      // exact number of times the phrase occurs (n <= DEPTH); for the tests
    i32 at = 0, off = 0;
    for (i32 i = 0; i < n; i++) if (off < N[at].len) { i32 q = N[at].pos + off; if (q >= (i32)text.size() || text[q] != s[i]) return 0; off++; } else { i32 k = ch.get(at, s[i]); if (k < 0) return 0; at = k; off = 1; }
    i32 c = N[at].cnt; for (i32 i = 0; i < nlive; i++) if (live[i].n == at && live[i].off < off) c--; return c;
  }
};
struct Recycle { i32 V, K; std::vector<i32> a; };
}
extern "C" {
void* st_new(i32 depth, i32 reserve) { return new Tree(depth, reserve); }
void st_free(void* h) { delete (Tree*)h; }
void st_append(void* h, const i32* t, i32 n) { Tree& T = *(Tree*)h; for (i32 i = 0; i < n; i++) T.append(t[i]); }
void st_end(void* h) { ((Tree*)h)->end(); }
i32 st_propose(void* h, i32 k, i32 lo, float a, float b, i32* out, float* pr, i32* match) { return ((Tree*)h)->propose(k, lo, a, b, out, pr, match); }
i32 st_count(void* h, const i32* s, i32 n) { return ((Tree*)h)->count(s, n); }
int64_t st_bytes(void* h) { Tree& T = *(Tree*)h; return T.text.capacity() * 4 + T.N.capacity() * sizeof(Node) + T.ch.k.size() * 12; }
void* rc_new(i32 vocab, i32 k) { return new Recycle{vocab, k, std::vector<i32>((size_t)vocab * k, -1)}; }
void rc_free(void* h) { delete (Recycle*)h; }
void rc_update(void* h, const i32* tok, const i32* top, i32 m) { Recycle& R = *(Recycle*)h; for (i32 i = 0; i < m; i++) if (tok[i] >= 0 && tok[i] < R.V) std::memcpy(&R.a[(size_t)tok[i] * R.K], top + (size_t)i * R.K, R.K * 4); }
i32 rc_chain(void* h, i32 last, i32 k, i32* out) { Recycle& R = *(Recycle*)h; i32 m = 0; while (m < k) { if (last < 0 || last >= R.V) break; i32 t = R.a[(size_t)last * R.K]; if (t < 0) break; out[m++] = last = t; } return m; }
i32 rc_get(void* h, i32 tok, i32* out) { Recycle& R = *(Recycle*)h; std::memcpy(out, &R.a[(size_t)tok * R.K], R.K * 4); return R.K; }
}
