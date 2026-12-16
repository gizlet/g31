//! Run the exact compute producers used by the EGL indirect draw scene.
//! Decode both the address and value of every physical JS1 STORE.
use super::*;
use g31_compiler::graphics::{self, Stage};

#[path = "indirect_stream.rs"]
mod stream;

const APP: &str = include_str!("../../../egl/tests/indirect.c");

fn after(marker: &str) -> &'static str {
    APP.split_once(marker)
        .unwrap_or_else(|| panic!("missing fixture field {marker}"))
        .1
}

// C concatenates adjacent literals before passing each part to glShaderSource.
// The fixture uses newline escapes only. Fail if its syntax changes.
fn source(name: &str) -> String {
    let mut tail = after(&format!("static const char {name}[] =")).trim_start();
    let mut out = String::new();
    while let Some(s) = tail.strip_prefix('"') {
        let (part, rest) = s.split_once('"').unwrap();
        let text = part.replace("\\n", "\n");
        assert!(!text.contains('\\'));
        out.push_str(&text);
        tail = rest.trim_start();
    }
    assert!(!out.is_empty() && tail.starts_with(';'), "{name}");
    out
}

#[derive(Clone, Copy)]
struct Case {
    state: usize,
    phase: i32,
    indexed: bool,
}

impl Case {
    fn words(self) -> usize {
        if self.indexed { 5 } else { 4 }
    }

    // Only the conditional expressions in emit() and the post-draw
    // oracle are recognized. Do not duplicate the producer polynomial.
    fn value(self, s: &str) -> u32 {
        if let Some((condition, arms)) = s.split_once('?') {
            let (yes, no) = arms.split_once(':').unwrap();
            let test = condition.split("&&").all(|part| match part.trim() {
                "state == ACTIVE" => self.state == 0,
                "state == ZERO_COUNT" => self.state == 1,
                "state == ZERO_INSTANCE" => self.state == 2,
                "indexed" => self.indexed,
                "!indexed" => !self.indexed,
                "phase" => self.phase != 0,
                "!phase" => self.phase == 0,
                _ => panic!("unexpected condition {part}"),
            });
            return self.value(if test { yes } else { no });
        }
        match s.trim() {
            "UINT32_MAX" => u32::MAX,
            "words - 1" => self.words() as u32 - 1,
            n => n
                .trim_start_matches("(GLuint)")
                .trim_end_matches('u')
                .parse::<i32>()
                .unwrap() as u32,
        }
    }

    fn inputs(self) -> [u32; 5] {
        let emit = after("static void emit(").split_once("\n}").unwrap().0;
        let mut args = [None; 5];
        for call in emit.split("glUniform1ui(").skip(1) {
            let (where_, expr) = call.split_once(");").unwrap().0.split_once(',').unwrap();
            let index = where_.parse::<usize>().unwrap();
            assert!(args[index].replace(self.value(expr)).is_none());
        }
        args.map(Option::unwrap)
    }

    fn expected(self) -> Vec<u32> {
        let marker = if self.indexed {
            "const GLuint elements[][5] = {"
        } else {
            "const GLuint arrays[][4] = {"
        };
        let table = after(marker).split_once("};").unwrap().0;
        let row = table
            .split('{')
            .nth(self.state + 1)
            .unwrap()
            .split_once('}')
            .unwrap()
            .0;
        row.split(',').map(|word| self.value(word)).collect()
    }
}

#[test]
fn emitted_commands_match_the_egl_replay_and_guarded_byte_offsets() {
    let compact = APP.split_whitespace().collect::<String>();
    for call in [
        "enum{ACTIVE,ZERO_COUNT,ZERO_INSTANCE};",
        "{header,i?lanes5:lanes4,producer}",
        "constunsignedwords=indexed?5:4;",
        "constGLintptrat=4*(indexed?INDEX_AT:ARRAY_AT);",
        "glUseProgram(s->compute[indexed]);",
        "glBindBufferRange(GL_SHADER_STORAGE_BUFFER,2,s->bo[COMMANDS],at,words*4);",
        "glDispatchCompute(1,1,1);",
        "emit(s,0,state,phase);emit(s,1,state,phase);",
        "glMemoryBarrier(GL_COMMAND_BARRIER_BIT);GL_OK();",
        "GL_OK();glDrawArraysIndirect(GL_TRIANGLES,OFFSET(4*ARRAY_AT));if(s->reference)glEndQuery(GL_PRIMITIVES_GENERATED);GL_OK();",
        "GL_OK();glDrawElementsIndirect(GL_TRIANGLES,s->type,OFFSET(4*INDEX_AT));if(s->reference)glEndQuery(GL_PRIMITIVES_GENERATED);GL_OK();",
        "CHECK(step(s,ZERO_COUNT,-1));",
        "intphase=frame==1;",
        "CHECK(step(s,ACTIVE,phase));CHECK(step(s,ZERO_COUNT,phase));CHECK(step(s,ZERO_INSTANCE,phase));",
    ] {
        assert!(compact.contains(call), "fixture changed at {call}");
    }
    let constant = |name: &str| {
        after(&format!("{name} = "))
            .split([',', ' ', '}'])
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap()
    };
    let words = constant("WORDS");
    let at = [constant("ARRAY_AT"), constant("INDEX_AT")];
    assert_eq!((words, at), (160, [64, 128]));
    let guard = u32::from_str_radix(
        after("static const GLuint guard = 0x")
            .split_once("u;")
            .unwrap()
            .0,
        16,
    )
    .unwrap();
    let shader =
        ["lanes4", "lanes5"].map(|name| source("header") + &source(name) + &source("producer"));
    let modules = shader
        .each_ref()
        .map(|text| glsl::compile_compute(text).unwrap());
    for (i, m) in modules.iter().enumerate() {
        assert_eq!(
            (m.version, m.local_size, m.binding),
            (310, [4 + i as u32, 1, 1], 2)
        );
        assert_eq!(
            (m.block, m.instance, m.member, m.member_type),
            ("Output", Some("dst"), "value", U32)
        );
        assert!(m.indexed && m.kernel.indexed());
        assert_eq!(m.kernel.stats().input_words, 5);
        assert_eq!(
            m.uniforms
                .iter()
                .map(|u| (u.name, u.location, u.ty))
                .collect::<Vec<_>>(),
            [
                ("c", 0, U32),
                ("m", 1, U32),
                ("n", 2, U32),
                ("d", 3, U32),
                ("top", 4, U32)
            ]
        );
    }
    let mut actual = vec![guard; words];
    let mut steps = [0usize; 3];
    let mut stores = 0;
    let mut primitives = 0;
    let mut observed = 0;
    for width in [1, 2, 4] {
        let frames = [0, 1, 0]
            .into_iter()
            .flat_map(|phase| (0..3).map(move |s| (s, phase)));
        for (state, phase) in std::iter::once((1, -1)).chain(frames) {
            steps[state] += 1;
            let mut want = vec![guard; words];
            for (i, m) in modules.iter().enumerate() {
                let case = Case {
                    state,
                    phase,
                    indexed: i == 1,
                };
                let count = case.words();
                let begin = at[i];
                let dst = OUT + 4 * begin as u64;
                assert_eq!(dst - OUT, [256, 512][i]);
                let job = m
                    .kernel
                    .job_1d(JOB, CODE, dst, &case.inputs(), 1, count as u32)
                    .unwrap();
                let shift = (load(&job, 36) >> 10) & 63;
                let shape = load(&job, 32);
                assert_eq!((shape & ((1 << shift) - 1)) + 1, count as u32);
                assert_eq!(shape >> shift, 0);
                for lane in 0..count {
                    let (address, value) = execute_store(&m.kernel, &job, Some(lane as u32));
                    assert_eq!(address, dst + 4 * lane as u64);
                    actual[((address - OUT) / 4) as usize] = value;
                    stores += 1;
                }
                let record = &actual[begin..begin + count];
                want[begin..begin + count].copy_from_slice(&case.expected());
                assert_eq!(record.last(), Some(&0));
                assert_eq!(record[0] == 0, state == 1);
                assert_eq!(record[1] == 0, state == 2);
                primitives += record[0] / 3 * record[1];
                observed += stream::replay(
                    dst,
                    record,
                    if case.indexed { width } else { 0 },
                    state == 0,
                    phase == 1,
                );
                if state == 0 && i == 1 {
                    assert_eq!(record[2] * width, 2 * width);
                    assert_eq!(record[3] as i32, if phase == 0 { -5 } else { 1 });
                }
            }
            assert_eq!(actual, want, "width {width}, phase {phase}, state {state}");
        }
    }
    assert_eq!(
        (steps, stores, primitives, observed),
        ([9, 12, 9], 270, 45, 45)
    );
}

#[test]
fn all_three_fragment_variants_link_with_the_required_vertex_stream() {
    assert!(APP.contains("const char *vs = vertex, *body[] = {red, green, white};"));
    assert!(APP.contains("const char *fs[] = {fragment, body[i]};"));
    assert!(APP.contains(
        "glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(struct vertex), OFFSET(4));"
    ));
    let text = source("vertex");
    let vertex = graphics::compile_shader(Stage::Vertex, &text).unwrap();
    let codes = ["red", "green", "white"].map(|color| {
        let fragment = source("fragment") + &source(color);
        let fs = graphics::compile_shader(Stage::Fragment, &fragment).unwrap();
        let p = graphics::link(&vertex, &fs).unwrap();
        assert_eq!(p.position_components(), 2);
        assert_eq!(p.attribute_locations(), [Some(0), None, None]);
        assert_eq!(p.active_attribute(), Some("position"));
        assert_eq!(p.output_mask(), 1);
        assert_eq!(p.target(), Some("result"));
        assert_eq!(p.uniform_words(), 0);
        assert_eq!(p.draw_slots(), [None; 3]);
        assert!(!p.vertex_only() && !p.dual_source() && p.sampler().is_none());
        p.code().to_vec()
    });
    assert!(codes[0] != codes[1] && codes[0] != codes[2] && codes[1] != codes[2]);
}
