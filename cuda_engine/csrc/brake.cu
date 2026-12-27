// brake.cu : the repetition brake on rows of logits, in place (engine/brake.py). Rule: CTRL paper, arXiv 1909.05858, in the form of the Hugging Face documentation (RepetitionPenaltyLogitsProcessor): a flagged word's logit is divided by the penalty if positive, multiplied by it if negative.
// in: x [rows][V] fp32, flag [rows][W] one byte a word, W = V rounded up to a multiple of 4, p [rows]. out: x. Logits are read only where a flag is set, so a row costs little more than its 200 KB of flags. Grid (any, rows).
extern "C" __global__ void brake(float* x, const unsigned char* flag, const float* p, int V, int W) {
    const int r = blockIdx.y, step = gridDim.x * blockDim.x; const float q = p[r]; if (q == 1.f) return; const unsigned* f = (const unsigned*)(flag + (size_t)r * W); x += (size_t)r * V;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < W / 4; i += step) {
        const unsigned a = f[i]; if (!a) continue;
        for (int b = 0; b < 4; b++) { const int v = i * 4 + b; if ((a >> (8 * b) & 255u) && v < V) { const float y = x[v]; x[v] = y < 0.f ? y * q : y / q; } }
    }
}
