# q4_gemv

`Q4_0 x Q8_0` matrix by vector, the inner loop of a quantized language model on the CPU.

- `ggml_baseline` (C++): the AVX2 kernel of llama.cpp b13717, MIT, with its notice in the file.
- `c_candidate` (C): the same bytes with turns of 4 bytes, unsigned nibbles and one 16-bit sum per block. It converts the layout itself, and that time counts.

```bash
python3 examples/kernels/q4_gemv/gen_corpus.py /tmp/q4_corpus
cargo run --release -p redforge-cli -- arena --name q4_gemv \
  --target examples/kernels/q4_gemv/ggml_baseline/src/main.cpp \
  --entry cpp:clang:examples/kernels/q4_gemv/ggml_baseline/src/main.cpp \
  --entry c:clang:examples/kernels/q4_gemv/c_candidate/src/main.c \
  --security-profile strict --corpus-dir /tmp/q4_corpus --bench-scale 4
```

Both need a CPU with AVX2, FMA and F16C.
