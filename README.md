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
`submit` returns a pending frame that owns the decoder input while the GPU
works. CPU overlay preparation can run before `wait` confirms the output
ownership semaphore and input-buffer export. Dropping a pending frame also
waits before releasing decoder ownership. Only one conversion may be pending;
`render` remains a synchronous convenience wrapper. Native access and
resource destruction are serialized by the context mutex, which outlives all
pending and finished frames. The selected GPU must report thread safety and
match the supplied GBM render node.

Decoder imports are cached by device/inode, with capacity supplied from the
allocated capture pool. Retained descriptors keep allocation identities alive
without holding decoded-picture leases. Input buffers are exported back to
external ownership after each use, allowing safe decoder writes before the
next implicit Vulkan acquisition. Explicit cache cleanup releases idle imports
and defers any pending input release until its GPU work completes.

`gpu_timing_snapshot` copies bounded asynchronous GPU timing summaries for
NV15 luma, interleaved chroma and individual renderer shaders. Each summary
describes a delayed rolling window of at most 256 results, not the current
picture or a cumulative GPU duration. Missing timer results are explicit.
The callback stores at most 16 shader variants and counts further dispatches
without growing storage. Snapshots perform no GPU operation or wait, and the
separate callback state remains alive through native resource destruction.

This API does not change KMS, decode video, parse container files, or resolve
RPU references. The caller must retire output leases on replacing page flips.
It must supply an input owner that prevents decoder reuse until the pending
frame releases it, or keep the allocation stable throughout `render`.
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
