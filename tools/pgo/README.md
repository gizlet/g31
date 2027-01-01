# Profile of the driver

`driver.profdata` says how often each piece of the driver runs in real
programs. `cargo xtask build` hands it to the compiler, which then keeps
code together that runs together, puts the rest elsewhere and spends inlining
where it pays. A Cortex-A35 has 32 KiB for instructions, and all four share
256 KiB with a game, so this matters more than any single function.

It changes no behavior. Functions that are new or have changed since the
profile was made are compiled as without one, so there is no need for a new
profile with every change. Make one after larger changes to the paths of a
draw, and with every new compiler: the names of all functions depend on its
version, which `rustc.txt` records. A build with another compiler stops with
a message instead of ignoring the profile. The names do not depend on the
machine that builds the driver, although Cargo would make them so.

## Making a new one

1. `rustup component add llvm-tools`, or set `LLVM_PROFDATA` to an
   `llvm-profdata` of the same LLVM version as rustc has.
2. `cargo xtask build-recorder` leaves a driver that counts in
   `target/profile/g31`. It is about half as fast.
3. Run programs with it on a board. `LLVM_PROFILE_FILE` says where the counts
   go, for example `/tmp/counts/game/%p-%m.profraw`. The driver writes them
   every five seconds and at the end. Use one folder for each kind of work.
4. `cargo xtask merge-profile FOLDER...` replaces `driver.profdata`. Each
   folder counts the same, whether it ran for a second or an hour.

The kinds of work in the current one, all on an RK3326 with 1024x768:

| Folder | Work |
| --- | --- |
| game-gl, game-vk | Two scenes of a 3D game in PPSSPP, with OpenGL ES and with Vulkan |
| suite-gles2, suite-gles3, suite-vulkan | A synthetic suite that uses most features |
| loops | Many draws that change uniforms, textures, blending, programs, buffers or targets in turn |
| streams | Many draws with new vertices, handed over in each of the usual ways, small ones most of all; loading textures of all formats, and changing parts of large ones |
| shaders | Compiling and drawing with 217 shaders of games and of RetroArch |
| waits | Small passes and dispatches whose results the CPU waits for |

Code that none of them runs is optimized for size. Add a kind of work rather
than leave out one when a profile is made anew.
