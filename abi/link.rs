//! Use cargo xtask build for the two link stages, including all non-core DSOs.
use std::env;
fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    println!("cargo::rerun-if-env-changed=G31_CORE_DIR");
    println!("cargo::rerun-if-changed=../../abi/link.rs");
    let name = env::var("CARGO_PKG_NAME").unwrap();
    let soname = match name.as_str() {
        "g31-core" => "libg31_core.so.1",
        "g31-egl" => "libEGL_g31.so.0",
        "g31-glx" => "libGLX_g31.so.0",
        "g31-gbm" => "libgbm.so.1",
        "g31-vulkan" => "libvulkan_g31.so",
        _ => panic!("unknown G31 artifact"),
    };
    for arg in [
        format!("-Wl,-soname,{soname}"),
        "-Wl,--build-id=sha1".into(),
        "-Wl,-z,defs".into(),
        "-Wl,-z,relro,-z,now".into(),
    ] {
        println!("cargo::rustc-link-arg-cdylib={arg}");
    }
    if name == "g31-core" {
        println!("cargo::rustc-link-arg-cdylib=-Wl,-z,nodelete");
    } else if let Ok(dir) = env::var("G31_CORE_DIR") {
        println!("cargo::rustc-link-arg-cdylib=-L{dir}");
        println!("cargo::rustc-link-arg-cdylib=-Wl,-l:libg31_core.so.1");
        println!("cargo::rerun-if-changed={dir}/libg31_core.so.1");
    }
}
