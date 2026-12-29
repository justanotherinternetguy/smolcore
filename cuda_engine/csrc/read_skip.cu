// read_skip.cu : moves the rows of a prompt launch that are read in full beside those that leave out the deepest passes (docs/READ_SKIP.md, engine/dense.py: add_take, add_rest). Rows are 2,304 floats; one block a row, 288 threads x 2 x 4 floats
// table [rows] = (row in the big launch or -1, 1 = this row only lends its attention output, -, -)
// build: WIDTH=1 PREFILL=0 --maxrregcount=128
extern "C" __global__ void take(const unsigned long long* pairs, const int4* table) {
    const int from = table[blockIdx.x].x; if (from < 0) return; const float4* a = (const float4*)pairs[2 * blockIdx.y] + (size_t)from * 576; float4* b = (float4*)pairs[2 * blockIdx.y + 1] + (size_t)blockIdx.x * 576;
    for (int c = threadIdx.x; c < 576; c += blockDim.x) b[c] = a[c];
}
extern "C" __global__ void rest(const int4* table, float* moe, float* res, const float* state) {
    if (!table[blockIdx.x].y) return; const size_t at = (size_t)blockIdx.x * 576;
    for (int c = threadIdx.x; c < 576; c += blockDim.x) { ((float4*)moe)[at + c] = make_float4(0, 0, 0, 0); ((float4*)res)[at + c] = ((const float4*)state)[at + c]; }
}
