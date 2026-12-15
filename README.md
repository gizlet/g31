# G31

Experimental Linux AArch64 userspace graphics stack for the Mali-G31 on RK3326
and H700. This is development code. No graphics API version or board has passed
qualification. Do not install it over a production runtime.

## Host checks

Install Rust using rustup, a C11 compiler and the AArch64 GNU Linux standard
library selected in rust-toolchain.toml. Run from a clean checkout.

```console
cargo fetch --locked
cargo xtask verify
```

The command checks formatting, runs the host test suites, compiles the C ABI
assertions and type checks the Linux target. These tests do not require DRM
access and cannot establish GPU correctness.

## Layout

- crates/abi and abi/include define the private, size-checked C interface.
- crates/linux owns Panfrost file descriptions and kernel resources.
- crates/bifrost encodes and decodes v7 hardware data.
- crates/execution validates object lifetime and submission dependencies.
- tools/xtask is the local and CI entry point. Keep automation in Rust.
