# GGML namespace transformation (Windows/MSVC)

## Why

`llama-cpp-sys-2` vendors llama.cpp, which compiles its own copy of GGML
(ggml 0.29.0 at the pinned revision). When a second GGML-bearing static
library — specifically whisper.cpp (ggml 0.9.5, vendored by `whisper-rs-sys`)
— is linked into the same Windows/MSVC executable, the two GGML copies
collide on identical external symbol names:

- 735 duplicate `ggml_*` / `gguf_*` C definitions (hard `rust-lld` errors),
- 72 duplicate unprefixed C quant kernels (`quantize_*`, `dequantize_row_*`,
  `iq2xs_*`, `iq3xs_*`),
- 204 duplicate ggml/gguf-namespace-scoped C++ symbols
  (`ggml::cpu::repack` traits, vtables, ctors/dtors, RTTI descriptors),
  which COMDAT folding would silently merge across **different
  implementations** (0.9.5 vs 0.29.0) — a correctness hazard even when the
  link succeeds,
- further mangled C++ symbols carrying ggml/gguf names or namespace
  markers (global variables such as `?ggml_critical_section_mutex@@…`,
  global-namespace ggml functions, lambdas/thread-static guards inside
  ggml functions, string literals, and std template instantiations over
  ggml types).

Sharing one GGML between whisper.cpp 1.8.3 and llama.cpp at this revision is
not possible: the backend interface ABI has diverged
(`GGML_BACKEND_API_VERSION` 2 vs 3, mid-struct vtable insertions in
`ggml_backend_buffer_type_i`, changed `graph_optimize` signature). The
whisper side must therefore stay untouched, and the llama side gets a
complete, deterministic symbol namespace.

## What

`build.rs` (via `ggml_namespace.rs`) post-processes the installed static
libraries on `x86_64-pc-windows-msvc` only:

1. Every member object of each linked static library is rewritten with
   `rust-objcopy --redefine-syms` (LLVM objcopy, shipped with the Rust
   toolchain) using `ggml-namespace-map.txt`.
2. The map renames **all** ggml-owned external symbols with the `llama_`
   prefix (7,940 entries at the pinned revision):
   - 947 `ggml_*` / `gguf_*` C functions and data,
   - 105 unprefixed quant/dequant/iq kernels,
   - 362 ggml/gguf-namespace-scoped C++ mangled symbols,
   - ~6,500 further mangled symbols carrying a ggml/gguf name or namespace
     marker (globals, lambdas, guards, string literals, std instantiations
     over ggml types). Renaming these removes **all** cross-engine COMDAT
     folding for ggml-adjacent symbols; only pure-CRT/std symbols without
     any ggml marker (identical code, COMDAT) are left to fold.
3. The ggml-family library *files* are also renamed to unique names
   (`ggml.lib` → `llama_ggml.lib`, `ggml-base.lib` → `llama_ggml-base.lib`,
   `ggml-cpu.lib` → `llama_ggml-cpu.lib`) so the linker can never resolve
   the `ggml` library name against whisper.cpp's identically-named
   `ggml.lib`. `llama.lib`, `llama-common.lib`, the cc-built
   `llama_cpp_sys_2_common_wrapper.lib` and (with `mtmd`) `vendor-hash.lib`
   are transformed in place; their file names are already unique.
4. The Rust FFI declarations in `src/ggml.rs`, `src/gguf.rs` and the manual
   `ggml_abort` extern in `src/lib.rs` carry matching
   `#[link_name = "llama_…"]` attributes. The public Rust API of
   `llama-cpp-2` / `llama-cpp-sys-2` is unchanged.

## Fail-loud guarantees

The transformation aborts the build (with the offending symbols listed)
when any of the following holds:

- the map's `old` names are not all present in the pre-transformation
  symbol tables (pinned revision / feature configuration drift — the map
  must be regenerated),
- a target name (`llama_…`) already exists in any transformed library,
- after transformation: any symbol carrying a ggml/gguf name or namespace
  marker (`ggml_`, `gguf_`, `@ggml@`, `@gguf@`, quant-kernel prefixes)
  survives unmapped,
- a map `old` name survives or a map target is missing,
- any library's symbol set changed in any way other than exactly by the
  map (checked per library, pre vs post),
- `dumpbin`, `lib.exe` or `rust-objcopy` cannot be located.

Verification of the transformed archives happens **before** the Rust link
step; a successful final link is necessary but not sufficient.

## Provenance and regeneration

- Map generated from `dumpbin /SYMBOLS` of the libraries built from this
  exact revision (`row-faithful-compat-162` line @ `83b331c`, vendored
  llama.cpp @ `f0cd984afdb46e763256429ba7a0ee3a86bc0e70`, GGML 0.29.0), CPU
  configuration (no CUDA/OpenMP/MTMD/server), MSVC x86_64, dynamic CRT.
- Scope: the CPU configuration. Enabling `cuda`, `vulkan`, `mtmd`, `server`
  or similar adds further ggml-owned symbols that are **not** in the map;
  the fail-loud checks above will stop the build. Regenerate the map from
  the new configuration's symbol tables (same procedure) before building.
- Regeneration procedure: build once with the transformation disabled
  (`LLAMA_GGML_NAMESPACE_SKIP=1`), enumerate external symbols of the
  untransformed build-tree libraries (`out/build/**/<config>/*.lib`) plus
  the wrapper library with `dumpbin /SYMBOLS`, select every symbol that
  starts with `ggml_`/`gguf_`/a quant-kernel prefix or contains
  `ggml_`/`gguf_`/`@ggml@`/`@gguf@`, prefix each with `llama_`, and replace
  `ggml-namespace-map.txt`. Then re-run the build.
- **Volatile symbols**: MSVC mangles lambda closures with a
  per-compilation content hash (`<lambda_<hex>>`), so lambda symbol names
  change on every build and CANNOT be pinned in the committed map. The
  transformation therefore renames every external symbol carrying the
  `<lambda_` marker **by rule**, enumerating them from the
  pre-transformation symbol tables of the current build and prefixing them
  like the mapped families. The committed map must never contain
  `<lambda_` entries (the fail-loud presence check would reject them on
  the next build). Anonymous-namespace (`?A0x…`) symbols are internal
  (Static) and never collide; they are not renamed.
- The transformation is idempotent across build-script reruns: cmake's
  install step re-copies only changed archives, so `out/lib` can be fresh,
  fully transformed, or mixed; the state is classified per library and
  every fresh archive is transformed and verified.
- lib.exe extraction notes (encoded in `ggml_namespace.rs`): member names
  are reported and extracted with backslash subdirectory paths, extraction
  lands FLAT by basename in the working directory, and basenames can
  repeat across subdirectories — each extraction is staged under a unique
  name before the next runs.
- std/CRT template instantiations that carry **no** ggml marker (e.g.
  `std::bad_array_new_length` support code, `_CT??_R0…` CRT type-info
  thunks, `__real@…`/`__xmm@…` constants) are intentionally NOT renamed:
  they are identical code compiled from the same MSVC CRT/STL, emitted as
  COMDAT, and folding them is semantically neutral. Only ggml-*owned*
  symbol families are namespaced.

## Licences

This change adds no third-party code; it transforms symbols of the already
vendored llama.cpp/GGML sources. All existing licence notices (MIT for
llama.cpp/GGML) are preserved.
