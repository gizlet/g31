//! Read a staged compute program from the original C fixture.
pub(super) fn shader(version: u16, name: &str) -> String {
    let src = include_str!("../../../egl/tests/images.c");
    let text = src
        .split_once(&format!("static const char {name}[] ="))
        .unwrap()
        .1
        .split_once("\";")
        .unwrap()
        .0;
    let mut shader = format!("#version {version} es\n");
    for part in text.split('"').skip(1).step_by(2) {
        shader.push_str(&part.replace("\\n", "\n"));
    }
    shader
}
