//! Allow the generator to bootstrap a missing requirements file while
//! keeping the reviewed catalog embedded in standalone verifier binaries.
fn main() {
    let catalog = "../../profiles/requirements.json";
    println!("cargo:rerun-if-changed={catalog}");
    println!("cargo:rustc-check-cfg=cfg(has_requirements)");
    if std::path::Path::new(catalog).is_file() {
        println!("cargo:rustc-cfg=has_requirements");
    }
}
