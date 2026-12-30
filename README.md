# cpuinfer

A CPU inference engine for GGUF large language models, built from scratch in modern C++.

`cpuinfer` reads GGUF model files directly, memory-maps their tensor data for
zero-copy access, and executes the transformer on the CPU — implementing the
tokenizer, model graph, and backend kernels itself while using llama.cpp only
for its GGUF parser and vocabulary handling.

> **Status:** work in progress. GGUF loading is implemented; model execution
> is under active development.

## Design

- **mmap everywhere** — model files are mapped with `mmap` + `MADV_SEQUENTIAL`
  and never copied. Tensor pointers point straight into the mapping, so a
  multi-GB model stays resident on disk, not in RAM.
- **llama.cpp as a library, not a runtime** — the dependency is trimmed to
  `ggml-base` + `llama` with the CPU, Metal, BLAS, and OpenMP backends
  disabled. `cpuinfer` owns model execution; llama.cpp provides GGUF reads and
  the shared vocabulary only.
- **Pinned, reproducible dependencies** — all third-party sources are fetched
  at configure time with fixed URLs, SHA-256 hashes, and a patch when needed
  (`cmake/llama-startup.patch`).

## Dependencies

Fetched automatically by CMake via `FetchContent`:

| Library | Purpose |
| --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | GGUF parsing, vocabulary, tensor metadata |
| [CLI11](https://github.com/CLIUtils/CLI11) | Command-line interface |
| [unordered_dense](https://github.com/martinus/unordered_dense) | Fast contiguous hash maps |

You only need CMake 3.20+ and a C++20 compiler with Git set up locally.

## Building

```sh
cmake -B build
cmake --build build
```

The first configure downloads and unpacks the pinned dependencies under
`build/_deps/`, then compiles a static `cpuinfer_core` library and the
`cpuinfer` executable.

## Project layout

```
├── CMakeLists.txt            # Build definition for the library and executable
├── cmake/
│   ├── Dependencies.cmake    # FetchContent declarations (pinned + hashed)
│   └── llama-startup.patch   # Patch applied to the pinned llama.cpp tarball
├── include/cpuinfer/
│   ├── gguf.hpp              # GGUF file reader: metadata, tensor lookup
│   └── mapped_bytes.hpp      # RAII memory mapping wrapper
└── src/
    ├── gguf.cpp              # mmap + validated GGUF open, typed metadata access
    ├── tokenizer.cpp         # Vocabulary tokenizer (in progress)
    ├── model.cpp             # Transformer model graph (in progress)
    ├── backend_scalar.cpp    # Scalar CPU kernels (in progress)
    ├── engine.cpp            # Generation engine (in progress)
    └── main.cpp              # CLI entry point
```

## Roadmap

- [x] Memory-mapped GGUF loading with bounds-checked tensor access
- [x] Typed GGUF metadata access (strings, integers, floats)
- [x] CMake build system with pinned dependencies
- [ ] Keyed-vocabulary tokenizer
- [ ] Transformer model graph execution (Qwen3-style decoder)
- [ ] Scalar CPU backend kernels
- [ ] Generation engine: prompt processing loop, sampling, streaming output
- [ ] CLI for running inference on a local `.gguf` checkpoint
