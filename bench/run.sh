#!/bin/sh
# Build and run the Mali microbenchmarks on the phone.
# Usage: sh run.sh [all|peaks|gemm]   (needs gcc, ocl-icd-opencl-dev, opencl-headers)
set -e
cd "$(dirname "$0")"
: "${OCL_ICD_VENDORS:=/opt/mali-opencl-hybris/vendors}"
export OCL_ICD_VENDORS
gcc -O2 -w -o mali-bench bench.c -lOpenCL -lm
./mali-bench . "${1:-all}"
