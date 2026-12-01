# Generates mali6.cl: attention-product variants (KQ, KQV without flash attention).
# D[h][n][m] = sum_k A[h/r2][m][k] * B[h][n][k];  A half, B float or half.
# Variants:  f = f32 math on float4 (current att2),  hb = half math, B converted on load,
#            hh = half math, B already half (converted by a separate kernel).
# Tile TM (rows of A) x TN (rows of B) per work-item, explicit scalar accumulators.
import sys
tiles = [(4, 4), (4, 2), (2, 4), (8, 2), (2, 8), (4, 8)]
o = ["#pragma OPENCL EXTENSION cl_khr_fp16 : enable"]
for var in ("f", "hb", "hh"):
    BT = "half" if var == "hh" else "float"
    for TM, TN in tiles:
        L = [f"kernel void a_{var}_{TM}x{TN}(global const half *A, global const {BT} *B, global float *D, int K, int M, int N, int r2) {{",
             f"  const int m0 = get_global_id(0)*{TM}, n0 = get_global_id(1)*{TN}, h = get_global_id(2); if (m0>=M||n0>=N) return;",
             "  global const half *Ah = A + (size_t)(h/r2)*M*K; global const " + BT + " *Bh = B + (size_t)h*N*K;"]
        for i in range(TM): L.append(f"  global const half *p{i} = Ah + (size_t)min(m0+{i},M-1)*K;")
        for j in range(TN): L.append(f"  global const {BT} *q{j} = Bh + (size_t)min(n0+{j},N-1)*K;")
        L.append("  " + " ".join(f"float s{i}_{j}=0.0f;" for i in range(TM) for j in range(TN)))
        if var == "f":
            L.append("  for (int k=0; k<K; k+=4) {")
            for i in range(TM): L.append(f"    const float4 a{i} = vload_half4(0, p{i}+k);")
            for j in range(TN): L.append(f"    const float4 b{j} = vload4(0, q{j}+k);")
            for i in range(TM):
                L.append("    " + " ".join(f"s{i}_{j} += dot(a{i}, b{j});" for j in range(TN)))
        else:
            L.append("  for (int k=0; k<K; k+=8) {")
            for i in range(TM): L.append(f"    const half8 a{i} = vload8(0, p{i}+k);")
            for j in range(TN):
                L.append(f"    const half8 b{j} = " + ("convert_half8(vload8(0, q%d+k));" % j if var == "hb" else "vload8(0, q%d+k);" % j))
            for i in range(TM):
                L.append("    " + " ".join(f"s{i}_{j} += (float)(dot(a{i}.lo, b{j}.lo) + dot(a{i}.hi, b{j}.hi));" for j in range(TN)))
        L.append("  }")
        L.append("  global float *Dh = D + (size_t)h*N*M;")
        for j in range(TN):
            L.append(f"  if (n0+{j}<N) {{ " + " ".join(f"if (m0+{i}<M) Dh[(size_t)(n0+{j})*M + m0+{i}] = s{i}_{j};" for i in range(TM)) + " }")
        L.append("}")
        o += L
o.append("kernel void cvt_h(global const float *x, global half *y, int n) { const int i = get_global_id(0)*8; if (i < n) vstore8(convert_half8(vload8(0, x+i)), 0, y+i); }")
open(sys.argv[1] if len(sys.argv) > 1 else "mali6.cl", "w").write("\n".join(o) + "\n")
