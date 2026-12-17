# libplacebo-rs

[![Actions Status](https://github.com/rust-av/libplacebo-rs/workflows/libplacebo/badge.svg)](https://github.com/rust-av/libplacebo-rs/actions)

[libplacebo](https://github.com/haasn/libplacebo) bindings for Rust.

## License

Copyright 2019 The [Rust AV](https://github.com/rust-av) Contributors. Released under the [MIT License](LICENSE).

## Zarevo integration boundary

This snapshot starts at rust-av/libplacebo-rs revision
`bafd0f0792090c30dabd3a145cc19b61a21a32d4`. The original API targets an old
libplacebo release. `src/modern.rs` is the compiled API here; historical source
modules and examples remain as upstream provenance, and are not compiled.

The sys crate generates bindings against installed libplacebo >= 7.351 and
Vulkan development headers. The modern wrapper owns Vulkan, GBM, textures and
semaphores; callers only see checked value types and frame leases. It imports
linear decoder NV15 without CPU mapping, unpacks samples in compute shaders,
and renders resolved Profile 5 metadata into full-range BT.2020/PQ RGB10.
Outputs use opaque XB30 with AFBC 16x16/YTR/SPARSE, an explicit RK3588
scanout layout. Linear RGB10 is not scanout-capable on this target. Vulkan
imports the same allocation and modifier using its A2B10G10R10 view; KMS
ignores the unused alpha bits. There is no implicit layout fallback.

Output slots cannot be reused until all external frame leases are dropped.
Every successful conversion transfers Vulkan image ownership to the external
queue family and confirms its timeline semaphore before returning. Dropping
an input borrow is safe after either success or an ordinary error because GPU
reads finish before returning. The context outlives all output leases. Native
access and destruction are serialized by the context mutex; the selected GPU
must report thread safety and match the supplied GBM render node.

This API does not change KMS, decode video, parse container files, or resolve
RPU references. The caller must retire output leases on replacing page flips.
It must keep the decoder allocation stable for the duration of `render`.
No CPU renderer or FFmpeg playback dependency is included. Hardware failures
and exhausted output pools return errors instead of overwriting live output.

Checks:

```sh
cargo test --lib
cargo test --lib gpu_unpack -- --include-ignored
cargo clippy --lib -- -D warnings
```

The optional GPU test runs on llvmpipe too and compares every sample from
padded, non-workgroup-aligned NV15 planes. It does not establish real decoder
DMA-BUF interoperability, RGB10 KMS acceptance, or the TV's displayed colors;
those need the ROCK playback acceptance run.
