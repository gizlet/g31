# Linux ARM64 graphics SDK

This is a development build. The header and pkg-config versions describe
the interfaces available at compile time. Check the selected implementation
at runtime before using a feature. No device or API has been qualified.

## Application builds

Extract the SDK into a dedicated development prefix. Set `SDK` to that
directory and `RUNTIME` to the matching Runtime 1 prefix containing
`lib/libgbm.so.1`. Use the Linux target compiler and sysroot. The public
GLVND and Vulkan loaders, `GL/gl.h`, `GL/glx.h`, Xlib and any selected
window system's development headers come from the target distribution.
For cross builds use that sysroot's pkg-config setup and compiler.

On native AArch64 Linux, the following commands build the applications
and test their public linkage without opening a display or render node.

```console
export PKG_CONFIG_PATH="$SDK/lib/pkgconfig"
cc -std=c11 "$SDK/examples/egl-gles.c" -o egl-gles $(pkg-config --cflags --libs egl glesv2 gbm) -L"$RUNTIME/lib" -Wl,-rpath-link,"$RUNTIME/lib"
cc -std=c11 "$SDK/examples/glx.c" -o glx $(pkg-config --cflags --libs glx opengl) -lX11
cc -std=c11 "$SDK/examples/vulkan.c" -o vulkan $(pkg-config --cflags --libs vulkan)
LD_LIBRARY_PATH="$RUNTIME/lib" ./egl-gles
./glx
./vulkan
```

The seven unversioned `lib/*.so` files are GNU ld input scripts. They
resolve versioned public libraries from the target search path. Keep
the SDK out of the runtime loader path. The runtime and Weston archives
from the same manifest contain the G31 implementation. The application
selects a vendor through standard loaders. Application binaries should
have no direct dependency on a private G31 vendor or core library.

The examples also have explicit device modes. `egl-gles --render-node PATH`
and `glx --display NAME` attempt a pbuffer clear and pixel readback.
`vulkan --enumerate` asks the active Vulkan loader for physical devices.
These modes may select other installed vendors. Check the actual device
and mapped libraries independently before attributing a result to G31.
Unavailable prerequisites return 2. An operation failure returns 1.

## Provenance and driver tests

`share/doc/g31/headers.lock` records the SHA-256 and source URL for the
Khronos C headers and license texts. `registry.lock` also pins the GBM
header. The original headers retain their notices. Use the GL core header
and legacy GL headers in separate translation units. Vulkan platform
macros require their respective platform development packages.

`examples/check.c` and the three `g31_*.h` headers exercise the private
driver ABI. They are for driver maintainers. The application examples
above only include standard public headers.
