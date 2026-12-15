//! The same public fixture exercised with llvmpipe in probe-gles-reference.
//! This test interprets the emitted v7 vertex clauses and descriptor bytes
//! offline. It never calls a renderer or supplies an implementation to GL.
use g31_bifrost::feedback::{Job, Stream, Varying};
use g31_compiler::graphics::{FeedbackProgram, Stage, compile_shader, link_with_feedback};

const APP: &str = include_str!("../../egl/tests/feedback.c");
const JOB: u64 = 0x0400_0000;
const INPUT: u64 = 0x0500_0000;
const OUTPUT: u64 = 0x0600_0000;
const GUARD: u8 = 0xa5;
const BYTES: usize = 1024;

fn after(mark: &str) -> &'static str {
    APP.split_once(mark)
        .unwrap_or_else(|| panic!("missing fixture: {mark}"))
        .1
}
fn values(s: &str) -> impl Iterator<Item = &str> {
    s.split_once("};")
        .unwrap()
        .0
        .split([',', '{', '}'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
}
fn floats<const N: usize>(mark: &str) -> [f32; N] {
    let mut data = values(after(mark)).map(|v| v.trim_end_matches('f').parse().unwrap());
    let out = std::array::from_fn(|_| data.next().unwrap());
    assert!(data.next().is_none());
    out
}
fn indices(case: &str, name: &str) -> Vec<usize> {
    let data = after(case).split_once(name).unwrap().1;
    data.split_once('}')
        .unwrap()
        .0
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect()
}
fn source(version: &str, declaration: &str) -> String {
    let lines = after(declaration)
        .lines()
        .map(str::trim)
        .take_while(|s| s.starts_with('"'));
    let mut text = String::from(version);
    for line in lines {
        text.push_str(line.split('"').nth(1).unwrap());
    }
    text.replace("\\n", "\n")
}
fn linked(es: bool, interleaved: bool, raster: bool) -> g31_compiler::graphics::Program {
    let headers = after("const char *parts[] = {")
        .split('"')
        .nth(if es { 1 } else { 3 })
        .unwrap();
    let vertex = source(headers, "static const char vertex[] =\n");
    let fragment = source(headers, "static const char fragment[] =\n");
    let vs = compile_shader(Stage::Vertex, &vertex).unwrap();
    let fs = compile_shader(Stage::Fragment, &fragment).unwrap();
    let names: Vec<_> = values(after("const names[FIELDS] = {"))
        .map(|s| s.trim_matches('"'))
        .collect();
    assert_eq!(names, ["scalar", "gl_Position", "coord", "tri"]);
    let program = link_with_feedback(
        &vs,
        (es || raster).then_some(&fs),
        0,
        &[],
        1,
        &names,
        interleaved,
    )
    .unwrap();
    assert_eq!(program.uniform_words(), 4);
    assert_eq!(program.uniforms()[0].name, "shift");
    assert_eq!(program.vertex_only(), !es && !raster);
    program
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn ptr(bytes: &[u8], at: usize) -> u64 {
    u64::from(word(bytes, at)) | (u64::from(word(bytes, at + 4)) << 32)
}
fn row(va: u64) -> usize {
    usize::try_from(va.checked_sub(JOB).unwrap()).unwrap()
}

/// Read v7 ATTRIBUTE and ATTRIBUTE_BUFFER, including the signed field
/// offset and six-bit type tag. Extract the number of float channels
/// from the actual memory format, independently of compiler metadata.
fn address(job: &[u8], input: bool, slot: usize, id: u32) -> (u64, u32) {
    let field = if input { 128 } else { 144 };
    let attr = row(ptr(job, field + 8)) + slot * 8;
    let desc = word(job, attr);
    let index = (desc & 511) as usize;
    assert_eq!((desc >> 9) & 1, u32::from(input));
    let width = match desc >> 22 {
        167 => 1,
        175 => 2,
        183 => 3,
        191 => 4,
        f => panic!("unexpected v7 transfer format {f}"),
    };
    assert_eq!((desc >> 10) & 0xfff, if width == 4 { 0 } else { 16 });
    let base = row(ptr(job, field)) + 16 * index;
    let gpu = ptr(job, base);
    assert_eq!(gpu & 63, 1);
    let stride = word(job, base + 8);
    let size = word(job, base + 12);
    let offset = word(job, attr + 4) as i32;
    let at = (u64::from(stride) * u64::from(id))
        .checked_add_signed(i64::from(offset))
        .unwrap();
    assert!(at + 4 * width as u64 <= u64::from(size));
    // The third LEA result carries the v7 memory format and register
    // type. The program uses f32 registers for each conversion.
    ((gpu & !63) + at, 1 << 24 | (desc >> 10))
}

/// Decode the subset emitted for feedback.c. Data moves through actual
/// register ports. A store consumes the address and conversion issued by
/// LEA_ATTR_IMM, and never assumes r0..3 are all active.
fn execute(job: &[u8], code: &[u8], input: &[u8], buffers: &mut [[u8; BYTES]]) {
    assert_eq!(word(job, 16), 0x1000b);
    assert_eq!(ptr(job, 24), 0);
    assert_eq!(word(job, 36), 0x2800_0000);
    assert_eq!(word(job, 68), 0);
    let rsd = row(ptr(job, 120));
    assert_eq!(word(job, rsd + 12), 0x0004_0001);
    let preload = word(job, rsd + 48);
    assert_eq!(preload & 0x7fff, 0x6000);
    let push = row(ptr(job, 112));
    let last = code.len() - 112;
    assert_eq!(code[last..], [0; 112]);
    for id in 0..=word(job, 32) {
        let mut r = [f32::NAN.to_bits(); 64];
        r[61] = id;
        r[62] = 0;
        let mut announced = 0;
        let mut stored = 0;
        for (i, &chunk) in code[..last].as_chunks::<16>().0.iter().enumerate() {
            let v = u128::from_le_bytes(chunk);
            let bits = |start: u32, n: u32| ((v >> start) & ((1 << n) - 1u128)) as usize;
            let msg = bits(118, 5);
            if i != 0 {
                assert_eq!(msg, announced);
            }
            announced = bits(123, 5);
            let end = (i + 1) * 16 == last;
            assert_eq!(bits(94, 3), if end { 0 } else { 3 });
            assert_eq!(bits(107, 8), usize::from(msg != 0 && !end));
            assert_eq!(bits(100, 1), usize::from(msg == 6 && !end));
            let (a, b, mode) = (bits(28, 5), bits(33, 6), bits(39, 4));
            let mut ports = [a, b, bits(22, 6)];
            if mode == 0 {
                ports[0] |= (b & 1) << 5;
            } else if a > b {
                ports[0] = 63 - a;
                ports[1] = 63 - b;
            }
            let dst = bits(16, 6);
            let sr = bits(101, 6);
            let add = (bits(0, 3) << 17) | bits(66, 17);
            let fma = bits(43, 23);
            let slot = (add >> 6) & 15;
            if msg == 2 {
                assert_eq!(fma, 0x701963);
                assert_eq!(&ports[..2], &[61, 62]);
                assert_eq!(r[ports[1]], 0);
                match add & !0x3c0 {
                    0x43808 => {
                        assert_eq!((sr, slot), (8, 0));
                        let (va, format) = address(job, true, slot, r[ports[0]]);
                        assert_eq!(format, 0x010b_f000);
                        for j in 0..4 {
                            r[sr + j] = word(input, (va - INPUT) as usize + 4 * j);
                        }
                    }
                    0xc0808 => {
                        assert_eq!((sr, slot, announced), (4, stored, 6));
                        let (va, conversion) = address(job, false, slot, r[ports[0]]);
                        r[sr] = va as u32;
                        r[sr + 1] = (va >> 32) as u32;
                        r[sr + 2] = conversion;
                    }
                    _ => panic!("unexpected attribute operation {add:x}"),
                }
            } else if msg == 6 {
                assert_eq!((add & !0x600, sr, mode, ports), (0xc9888, 0, 12, [4, 5, 6]));
                let count = 1 + ((add >> 9) & 3);
                let formats = [0x010a_7010, 0x010a_f010, 0x010b_7010, 0x010b_f000];
                assert_eq!(r[ports[2]], formats[count - 1]);
                let va = u64::from(r[ports[0]]) | (u64::from(r[ports[1]]) << 32);
                let index = (va - OUTPUT) as usize;
                let buffer = &mut buffers[index / 65536];
                for j in 0..count {
                    let at = index % 65536 + 4 * j;
                    assert_eq!(buffer[at..at + 4], [GUARD; 4], "duplicate store");
                    buffer[at..at + 4].copy_from_slice(&r[sr + j].to_le_bytes());
                }
                stored += 1;
            } else {
                assert_eq!((msg, add), (0, 0x3d964));
                assert_eq!(if mode == 0 { b >> 2 } else { mode }, 9);
                let arg = |selector| match selector & 7usize {
                    p @ 0..=1 => r[ports[p]],
                    p @ 4..=5 => {
                        let pair = bits(8, 8).checked_sub(128).unwrap();
                        assert!(pair < ((preload >> 15) & 127) as usize);
                        word(job, push + pair * 8 + (p & 1) * 4)
                    }
                    _ => panic!("invalid shader port"),
                };
                let x = arg(fma);
                r[dst] = if fma & !7 == 0x701968 {
                    x
                } else {
                    let (x, y) = (f32::from_bits(x), f32::from_bits(arg(fma >> 3)));
                    match fma & !63 {
                        0x2c0000 => x + y,
                        0x0400c0 => x * y,
                        _ => panic!("unexpected transform or ALU instruction {fma:x}"),
                    }
                    .to_bits()
                };
            }
        }
        assert_eq!((stored, announced), (4, 0));
    }
}

fn start(slot: usize) -> usize {
    12 + 8 * slot
}
fn outputs(point: [f32; 2], k: [f32; 4]) -> [f32; 10] {
    let [x, y] = point;
    [
        x + k[3],
        x + k[0],
        y + k[1],
        k[2],
        1. + k[3],
        y,
        x,
        x * k[0],
        y * k[1],
        k[2],
    ]
}

/// The caller supplies expanded primitives, as the standalone VS job
/// only sees dense per-vertex IDs. The independent reference uses the
/// expected index arrays in the public C test.
fn capture(
    f: &FeedbackProgram,
    draws: &[&[usize]],
    primitive: usize,
    capacity: [usize; 4],
    order: &[usize],
    shift: [f32; 4],
    padding: usize,
) {
    let coords = floats::<16>("points[][2] = {");
    let point = |i: usize| [coords[2 * i], coords[2 * i + 1]];
    let streams = if f.interleaved() { 1 } else { 4 };
    assert_eq!(f.strides().len(), streams);
    let widths = indices("static const int widths", "[FIELDS] = {");
    let starts = indices("static const int starts", "[FIELDS] = {");
    assert_eq!(widths, [1, 4, 2, 3]);
    assert_eq!(starts, [0, 1, 5, 7]);
    let stride = |b: usize| 4 * (if f.interleaved() { 10 } else { widths[b] }) + padding;
    let mut got = vec![[GUARD; BYTES]; streams];
    let mut expected = got.clone();
    let mut first = 0;
    let limit = *capacity[..streams].iter().min().unwrap();
    let fields = f
        .outputs()
        .iter()
        .map(|v| Varying {
            buffer: v.buffer,
            offset: v.offset,
            components: v.components,
        })
        .collect::<Vec<_>>();
    let push = f.push(&shift).unwrap();
    for &draw in draws {
        let vertices = draw.len().min(limit - first) / primitive * primitive;
        if vertices == 0 {
            continue;
        }
        let input = draw[..vertices]
            .iter()
            .flat_map(|&i| {
                let [x, y] = point(i);
                [x, y, 0., 1.].into_iter().flat_map(f32::to_le_bytes)
            })
            .collect::<Vec<_>>();
        let target = f
            .strides()
            .iter()
            .enumerate()
            .map(|(i, &step)| {
                let step = step + padding as u32;
                let begin = start(i) + first * step as usize;
                assert_ne!(begin % 64, 0);
                Stream {
                    gpu: OUTPUT + ((i << 16) + begin) as u64,
                    bytes: ((capacity[i] - first) * stride(i)) as u64,
                    stride: step,
                }
            })
            .collect::<Vec<_>>();
        let job = Job {
            vertices: vertices as u32,
            attributes: 1,
            input: INPUT,
            code: 0x03000000,
            code_bytes: f.code().len() as u64,
            push: &push,
            streams: &target,
            varyings: &fields,
        };
        let image = job.encode(JOB).unwrap();
        let mut misaligned = target.clone();
        misaligned.last_mut().unwrap().gpu += 1;
        assert!(
            Job {
                streams: &misaligned,
                ..job
            }
            .encode(JOB)
            .is_err()
        );
        job.validate_shader(f.code()).unwrap();
        execute(&image, f.code(), &input, &mut got);
        first += vertices;
    }
    assert_eq!(first, order.len());
    for (i, &vertex) in order.iter().enumerate() {
        for (j, v) in outputs(point(vertex), shift).into_iter().enumerate() {
            let (buffer, lane) = if f.interleaved() {
                (0, j)
            } else {
                let b = match j {
                    0 => 0,
                    1..=4 => 1,
                    5..=6 => 2,
                    _ => 3,
                };
                (b, j - starts[b])
            };
            let at = start(buffer) + i * stride(buffer) + 4 * lane;
            expected[buffer][at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
        if let Some(at) = a.iter().zip(b).position(|(x, y)| x != y) {
            panic!(
                "stream {i} byte {at}: got {:#04x}, expected {:#04x}",
                a[at], b[at]
            );
        }
    }
}

#[test]
fn public_shader_writes_each_raw_clip_and_user_channel_in_primitive_order() {
    assert!(APP.contains("return 12 + 8 * slot;"));
    assert!(APP.contains("BUFFER_BYTES = 1024, GUARD = 0xa5"));
    let shifted = floats("shifted[4] = {");
    let identity = floats("identity[4] = {");
    let strips = indices("static bool triangles(", "expanded[] = {");
    let points = indices("static bool instances(", "order[] = {");
    let lines = indices("static bool lines(", "order[] = {");
    let raster = indices("static bool simultaneous(", "order[] = {");
    for es in [false, true] {
        let p = linked(es, true, false);
        let f = p.feedback().unwrap();
        let strip: Vec<_> = (0..2)
            .flat_map(|i| [i + i % 2, i + 1 - i % 2, i + 2])
            .collect();
        let fan: Vec<_> = (5..7).flat_map(|i| [4, i, i + 1]).collect();
        capture(f, &[&strip, &fan], 3, [15; 4], &strips, shifted, 0);
        capture(f, &[&[2, 3, 4].repeat(2)], 1, [8; 4], &points, shifted, 0);
        if es {
            let resumed = indices("static bool pause_and_resume(", "resumed[] = {");
            let parked = indices("static bool pause_and_resume(", "parked[] = {");
            capture(f, &[&[0, 1], &[6, 7]], 1, [6; 4], &resumed, shifted, 0);
            capture(f, &[&[4, 5]], 1, [3; 4], &parked, shifted, 0);
        }
        let p = linked(es, true, true);
        capture(
            p.feedback().unwrap(),
            &[&strip],
            3,
            [8; 4],
            &raster,
            identity,
            0,
        );
        let p = linked(es, false, false);
        let marker = if es { 255 } else { 3 };
        let raw = values(after("indices[] = {"))
            .map(|s| match s {
                "s->es ? 255 : 3" => marker,
                _ => s.parse().unwrap(),
            })
            .collect::<Vec<usize>>();
        let expanded = raw[1..7]
            .split(|&v| v == marker)
            .flat_map(|part| part.windows(2).flatten().copied())
            .collect::<Vec<_>>();
        for padding in [0, 12] {
            // Additional per-record guard lanes catch a scalar or vec3
            // store accidentally consuming the rest of its staging vector.
            capture(
                p.feedback().unwrap(),
                &[&expanded],
                2,
                [8; 4],
                &lines,
                shifted,
                padding,
            );
        }
    }
}

#[test]
fn partial_primitives_and_all_bytes_beyond_the_shortest_binding_stay_untouched() {
    let shift = floats("shifted[4] = {");
    let order = indices("static bool overflow(", "order[] = {");
    for es in [false, true] {
        let p = linked(es, true, false);
        capture(
            p.feedback().unwrap(),
            &[&[0, 1, 2, 3, 4], &[3, 4, 5]],
            3,
            [5; 4],
            &order,
            shift,
            0,
        );
        let p = linked(es, false, false);
        capture(
            p.feedback().unwrap(),
            &[&[0, 1, 2, 3, 4, 5]],
            3,
            [8, 8, 5, 8],
            &order,
            shift,
            0,
        );
    }
}
