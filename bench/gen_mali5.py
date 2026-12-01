# Generates mali5.cl: ARM-Compute-Library-style Q8_0 GEMM for Mali-G76.
# Weights are repacked once ("reshaped RHS"): for a group of RW feature rows,
# each 16-byte slice of K is stored contiguously, groups interleaved by H0 so
# neighbouring work-items read neighbouring bytes. Tile = RW features x RT tokens,
# K0 = 16, int8 dot (arm_dot), per-32 block scales folded into float accumulators.
# Layout:  Wr[(g/H0)][K/16][RW][H0][16] int8,  wdr[g][K/32][RW] half
# dst[N][M] float = sum_k W[m][k]*X[n][k]
import sys
tiles = [(4, 4), (4, 2), (2, 4), (2, 8), (8, 2), (4, 1)]
o = ["#pragma OPENCL EXTENSION cl_khr_fp16 : enable",
     "#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable",
     "#ifndef H0\n#define H0 1\n#endif",
     "#define D16(a,b) (arm_dot((a).s0123,(b).s0123)+arm_dot((a).s4567,(b).s4567)+arm_dot((a).s89ab,(b).s89ab)+arm_dot((a).scdef,(b).scdef))"]
for RW, RT in tiles:
    L = []
    L.append(f"kernel void r_i8_{RW}x{RT}(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {{")
    L.append(f"  const int g = get_global_id(0), t0 = get_global_id(1)*{RT}; const int r0 = g*{RW}; if (r0>=M||t0>=N) return;")
    L.append("  const int KB = K/32, K16 = K/16;")
    L.append(f"  global const char *wp = Wr + ((size_t)(g/H0)*K16*{RW}*H0 + (g%H0))*16;")
    L.append(f"  global const half *dp = wdr + (size_t)g*KB*{RW};")
    for t in range(RT):
        L.append(f"  global const char *x{t}p = X + (size_t)min(t0+{t},N-1)*K; global const float *e{t}p = xd + (size_t)min(t0+{t},N-1)*KB;")
    L.append("  " + " ".join(f"float a{r}_{t}=0.0f;" for r in range(RW) for t in range(RT)))
    L.append("  for (int kb=0; kb<KB; kb++) {")
    L.append("    " + " ".join(f"int s{r}_{t}=0;" for r in range(RW) for t in range(RT)))
    L.append("    for (int h=0; h<2; h++) { const int k16 = kb*2+h;")
    for t in range(RT):
        L.append(f"      const char16 x{t} = vload16(k16, x{t}p);")
    for r in range(RW):
        L.append(f"      {{ const char16 w = vload16(0, wp + ((size_t)k16*{RW}*H0 + {r}*H0)*16);")
        for t in range(RT):
            L.append(f"        s{r}_{t} += D16(w, x{t});")
        L.append("      }")
    L.append("    }")
    if RW == 4:
        L.append("    const float4 ws = vload_half4(kb, dp);")
        wsn = lambda r: "ws.s" + "0123"[r]
    elif RW == 2:
        L.append("    const float2 ws = vload_half2(kb, dp);")
        wsn = lambda r: "ws.s" + "01"[r]
    else:
        L.append(f"    const float8 ws = vload_half8(kb, dp);")
        wsn = lambda r: "ws.s" + "01234567"[r]
    for t in range(RT):
        L.append(f"    const float xs{t} = e{t}p[kb];")
    for r in range(RW):
        for t in range(RT):
            L.append(f"    a{r}_{t} = mad((float)s{r}_{t}, {wsn(r)}*xs{t}, a{r}_{t});")
    L.append("  }")
    for t in range(RT):
        if RW == 4:
            L.append(f"  if (t0+{t}<N) {{ if (r0+3<M) vstore4((float4)(a0_{t},a1_{t},a2_{t},a3_{t}), 0, dst + (size_t)(t0+{t})*M + r0); else {{ "
                     + " ".join(f"if (r0+{r}<M) dst[(size_t)(t0+{t})*M + r0+{r}] = a{r}_{t};" for r in range(RW)) + " } }")
        else:
            L.append(f"  if (t0+{t}<N) {{ " + " ".join(f"if (r0+{r}<M) dst[(size_t)(t0+{t})*M + r0+{r}] = a{r}_{t};" for r in range(RW)) + " }")
    L.append("}")
    o += L
open(sys.argv[1] if len(sys.argv) > 1 else "mali5.cl", "w").write("\n".join(o) + "\n")
