use super::*;

const VERTEX: &str = "in vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }";

/// A context that uses a program of these two shaders.
fn using(client: Client, header: &str, fragment: &str) -> Binding {
    let mut gl = Binding::new(client, Group::default());
    let mut table = lock(&gl.objects);
    let p = table.new_program().unwrap();
    for (stage, body) in [(Stage::Vertex, VERTEX), (Stage::Fragment, fragment)] {
        let id = table.new_shader(stage).unwrap();
        let shader = table.shader_mut(id).unwrap();
        shader.source = Arc::from(format!("{header}{body}"));
        shader.compile(client);
        assert!(shader.compiled(), "{}", shader.log);
        table.attach(p, id, client).unwrap();
    }
    drop(table);
    gl.link(p).unwrap();
    gl.use_program(p).unwrap();
    gl
}

impl Binding {
    fn executable(&self) -> &Executable {
        self.bound.as_ref().unwrap().1.graphics().unwrap()
    }
    fn index(&self, name: &str) -> usize {
        let program = &self.executable().program;
        let uniforms = program.uniforms();
        let samplers = (0..program.sampler_count()).map(|i| program.sampler_at(i).unwrap());
        let mut names = uniforms.iter().map(|u| &u.name[..]).chain(samplers);
        names.position(|n| n == name).unwrap()
    }
    fn location(&self, name: &str) -> i32 {
        let bin = self.executable();
        bin.places.public(self.index(name) as i32)
    }
    /// The words of a uniform.
    fn words(&self, name: &str) -> Vec<u32> {
        let bin = self.executable();
        let u = &bin.program.uniforms()[self.index(name)];
        let count = usize::from(u.components) * usize::from(u.array_len);
        let values = lock(&bin.values);
        let words = &values.numeric[usize::from(u.word)..][..count];
        words.iter().map(|v| v.to_bits()).collect()
    }
    fn numbers(&self, name: &str) -> Vec<f32> {
        self.words(name).into_iter().map(f32::from_bits).collect()
    }
}

#[test]
fn uniforms_start_with_the_values_of_the_shader() {
    let gl = using(
        Client::Desktop,
        "#version 330 core\n",
        "uniform float gain = 0.5, plain; uniform vec3 tint = vec3(1, 2.5, -1.0) * 2.0;
        uniform float list[3] = float[](1.0, 2.0, 4.0); uniform ivec2 cell = ivec2(3, -4);
        uniform bool on = true; uniform mat2 turn = mat2(3.0); out vec4 color;
        void main() {
            color = vec4(tint * turn[0].x, gain + plain) * list[cell.x & 1] * float(on);
            color.x += float(cell.y);
        }",
    );
    assert_eq!(gl.numbers("gain"), [0.5]);
    assert_eq!(gl.numbers("plain"), [0.0]);
    assert_eq!(gl.numbers("tint"), [2.0, 5.0, -2.0]);
    assert_eq!(gl.numbers("list"), [1.0, 2.0, 4.0]);
    assert_eq!(gl.words("cell"), [3, -4i32 as u32]);
    assert_eq!(gl.numbers("on"), [1.0]);
    assert_eq!(gl.numbers("turn"), [3.0, 0.0, 0.0, 3.0]);
    // OpenGL ES has no such values.
    let mut table = Objects::default();
    let id = table.new_shader(Stage::Fragment).unwrap();
    let shader = table.shader_mut(id).unwrap();
    shader.source = Arc::from(
        "#version 300 es\nprecision highp float; uniform float gain = 0.5; out vec4 color;
        void main() { color = vec4(gain); }",
    );
    shader.compile(Client::Es);
    assert!(!shader.compiled());
}

#[test]
fn every_type_takes_the_functions_that_belong_to_it() {
    let gl = using(
        Client::Es,
        "#version 300 es\nprecision highp float; precision highp int;\n",
        "uniform ivec3 cell; uniform uvec2 bits[3]; uniform bvec2 flags; uniform mat3x2 turn[2];
        uniform float gain; uniform sampler2D images[3], other; out vec4 color;
        void main() {
            color = vec4(cell, bits[cell.x & 1].y) + vec4(turn[cell.y & 1][2], flags) * gain;
            color += texture(images[1], color.xy) + texture(other, color.xy);
        }",
    );
    let at = |name: &str, element: i32| gl.location(name) + element;
    let wrong = |result: Result<()>| assert_eq!(result, Err(INVALID_OPERATION));

    gl.set_integers(at("cell", 0), 3, true, &[1, 2, !0])
        .unwrap();
    assert_eq!(gl.words("cell"), [1, 2, !0]);
    wrong(gl.set_integers(at("cell", 0), 2, true, &[1, 2]));
    wrong(gl.set_integers(at("cell", 0), 3, false, &[1, 2, 3]));
    wrong(gl.set_integers(at("cell", 0), 3, true, &[0; 6]));
    wrong(gl.uniform(at("cell", 0), &[1.0; 3]));

    // What does not fit into the array is left out.
    gl.set_integers(at("bits", 1), 2, false, &[5, 6, 7, 8, 9, 10])
        .unwrap();
    assert_eq!(gl.words("bits"), [0, 0, 5, 6, 7, 8]);
    wrong(gl.set_integers(1000, 2, false, &[1, 2]));

    for (signed, words) in [(true, [7, 0]), (false, [0, 7])] {
        gl.set_integers(at("flags", 0), 2, signed, &words).unwrap();
        assert_eq!(gl.numbers("flags"), words.map(|w| f32::from(w != 0)));
    }
    gl.uniform(at("flags", 0), &[0.5, 0.0]).unwrap();
    assert_eq!(gl.numbers("flags"), [1.0, 0.0]);

    let numbers = [1., 2., 3., 4., 5., 6.];
    gl.set_matrices(at("turn", 1), [3, 2], false, &numbers)
        .unwrap();
    assert_eq!(gl.numbers("turn")[6..], numbers);
    gl.set_matrices(at("turn", 0), [3, 2], true, &numbers)
        .unwrap();
    assert_eq!(gl.numbers("turn")[..6], [1., 4., 2., 5., 3., 6.]);
    wrong(gl.set_matrices(at("turn", 0), [2, 3], false, &numbers));
    wrong(gl.set_matrices(at("gain", 0), [3, 2], false, &numbers));

    // An array of samplers has all of its units, although one is in use.
    let samplers = || lock(&gl.executable().values).samplers;
    let first = at("images[0]", 0);
    gl.set_integers(first, 1, true, &[4, 5, 6]).unwrap();
    gl.set_integers(at("other", 0), 1, true, &[9]).unwrap();
    assert_eq!(samplers()[..4], [4, 5, 6, 9]);
    gl.set_integers(first + 1, 1, true, &[1, 2, 3]).unwrap();
    assert_eq!(samplers()[..4], [4, 1, 2, 9]);
    wrong(gl.set_integers(at("other", 0), 1, true, &[1, 2]));
    wrong(gl.set_integers(first, 1, false, &[1]));
    gl.set_integers(-1, 1, true, &[1]).unwrap();
}

#[test]
fn elements_of_an_array_have_locations_in_a_row() {
    for head in ["", "layout(location = 5) uniform float named;"] {
        let gl = using(
            Client::Es,
            "#version 310 es\nprecision highp float; precision highp int; ",
            &format!(
                "{head} uniform vec2 first; uniform mat2 list[4]; uniform ivec2 last;
                uniform sampler2D images[3]; uniform sampler2D other; out vec4 color;
                void main() {{
                    color = vec4(first, last) * list[last.x][1].xyxy + texture(images[2], first);
                    color += texture(other, first);
                }}"
            ),
        );
        let link = |name: &[u8]| {
            let table = lock(&gl.objects);
            let link = table.program(gl.current()).unwrap();
            crate::gl::dispatch::uniform_location_of(link, name).unwrap()
        };
        let first = link(b"first").unwrap();
        let expected: [(&[u8], i32); 9] = [
            (b"list", 1),
            (b"list[0]", 1),
            (b"list[1]", 2),
            (b"list[3]", 4),
            (b"last", 5),
            (b"images", 6),
            (b"images[1]", 7),
            (b"images[2]", 8),
            (b"other", 9),
        ];
        for (name, place) in expected {
            assert_eq!(link(name), Some(first + place), "{name:?}");
        }
        for name in [
            &b"list[4]"[..],
            b"list[01]",
            b"list[+1]",
            b"list[]",
            b"last[0]",
        ] {
            assert_eq!(link(name), None, "{name:?}");
        }
        gl.set_matrices(first + 3, [2, 2], false, &[1., 2., 3., 4., 5., 6., 7., 8.])
            .unwrap();
        assert_eq!(gl.numbers("list")[..8], [0.0; 8]);
        assert_eq!(gl.numbers("list")[8..], [1., 2., 3., 4., 5., 6., 7., 8.]);
        gl.set_integers(first + 5, 2, true, &[3, 4]).unwrap();
        assert_eq!(gl.words("last"), [3, 4]);
        gl.set_integers(first + 7, 1, true, &[8, 9]).unwrap();
        assert_eq!(lock(&gl.executable().values).samplers[..4], [0, 8, 9, 0]);
        assert_eq!(
            gl.set_integers(first + 10, 1, true, &[1]),
            Err(INVALID_OPERATION)
        );
    }
}

#[test]
fn locations_of_the_shader_are_those_of_the_commands() {
    let gl = using(
        Client::Es,
        "#version 310 es\nprecision highp float; ",
        "layout(location = 1) uniform vec4 list[2]; uniform vec4 free; uniform int one;
        layout(location = 9, binding = 4) uniform sampler2D image; out vec4 color;
        layout(location = 3) uniform float unused;
        void main() { color = list[one] + free + texture(image, vec2(0)); }",
    );
    let link = |name: &[u8]| {
        let table = lock(&gl.objects);
        let link = table.program(gl.current()).unwrap();
        let own = crate::gl::interface::find_uniform(link.binary().unwrap(), name).unwrap();
        link.public_location(own)
    };
    assert_eq!([link(b"list"), link(b"image")], [1, 9]);
    let free = link(b"free");
    assert!(free > 1024 && free != link(b"one"));
    let bin = gl.executable();
    let units = || lock(&bin.values).samplers[0];
    assert_eq!(units(), 4);
    gl.uniform(2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    gl.uniform(free, &[5.0; 4]).unwrap();
    gl.set_integers(9, 1, true, &[6]).unwrap();
    // The shader has no use for the first one, and nobody knows the other one.
    gl.uniform(3, &[7.0]).unwrap();
    gl.uniform(500, &[7.0]).unwrap();
    assert_eq!(gl.numbers("list"), [0., 0., 0., 0., 1., 2., 3., 4.]);
    assert_eq!(gl.numbers("free"), [5.0; 4]);
    assert_eq!(units(), 6);
    assert_eq!(gl.uniform(1, &[1.0]), Err(INVALID_OPERATION));
    // SAFETY: eight numbers for two elements.
    unsafe { gl.uniform_array_ptr(1, 4, 2, [8.0f32; 8].as_ptr()) }.unwrap();
    assert_eq!(gl.numbers("list"), [8.0; 8]);
    let table = lock(&gl.objects);
    let value = |location| table.program(gl.current()).unwrap().uniform_value(location);
    assert!(matches!(value(2), Ok(UniformValue::Numeric(v, 4)) if v[..4] == [8.0; 4]));
    assert!(matches!(value(9), Ok(UniformValue::Sampler(6))));
    assert!(value(3).is_err());
}

#[test]
fn an_array_of_one_element_is_an_array() {
    let gl = using(
        Client::Es,
        "#version 310 es\nprecision highp float; ",
        "uniform ivec3 cell[1]; uniform float gain; uniform vec2 table[2][3];
        uniform int i; out vec4 color;
        void main() { color = vec4(vec3(cell[0]), gain) + table[i][i + 1].xyxy; }",
    );
    let link = |name: &[u8]| {
        let table = lock(&gl.objects);
        let link = table.program(gl.current()).unwrap();
        crate::gl::interface::find_uniform(link.binary().unwrap(), name)
    };
    let table = lock(&gl.objects);
    let program = table.program(gl.current()).unwrap();
    let mut names: Vec<_> = crate::gl::interface::linked_uniforms(program)
        .map(|u| {
            (
                u.name.to_string(),
                crate::gl::interface::array_size(program, &u),
            )
        })
        .collect();
    drop(table);
    names.sort();
    let expected = [
        ("cell[0]", 1),
        ("gain", 1),
        ("i", 1),
        ("table[0][0]", 3),
        ("table[1][0]", 3),
    ];
    assert_eq!(names, expected.map(|(name, size)| (name.to_string(), size)));
    let [cell, gain] = [b"cell".as_slice(), b"gain"].map(|name| link(name).unwrap());
    assert_eq!(link(b"cell[0]"), Some(cell));
    assert_eq!(link(b"gain[0]"), None);
    assert_eq!(link(b"table[1]"), link(b"table[1][0]"));
    assert_eq!(link(b"table"), None);
    // More values than an array has are no mistake, more than one for a single
    // uniform are.
    gl.set_integers(cell, 3, true, &[1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(gl.words("cell"), [1, 2, 3]);
    // SAFETY: two numbers for two elements.
    let refused = unsafe { gl.uniform_array_ptr(gain, 1, 2, [8.0f32; 2].as_ptr()) };
    assert_eq!(refused, Err(INVALID_OPERATION));
}
