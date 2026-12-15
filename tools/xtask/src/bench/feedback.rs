//! Host-side costs for constructing the stages and the actual v7 job image.
//! Synthetic GPU addresses are checked by the encoder. No ioctl is issued.
use super::*;
use g31_bifrost::feedback::{JOB_BYTES, Job, Stream, Varying};
use g31_compiler::graphics::{self, Stage};
const APP: &str = include_str!("../../../../crates/egl/tests/feedback.c");
const VERTICES: u32 = 65520;
const JOB: u64 = 0x400_0000;

fn source(name: &str) -> Result<String> {
    let key = format!("static const char {name}[] =");
    let lines = APP
        .split_once(&key)
        .context("missing stage")?
        .1
        .split_once("\";")
        .context("unterminated stage")?
        .0;
    let mut text = String::from("#version 320 es\nprecision highp float;\n");
    for line in format!("{lines}\"").trim().lines() {
        text.push_str(
            &line
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .context("feedback shader literal")?
                .replace(r"\n", "\n"),
        );
    }
    Ok(text)
}

pub(super) fn measure(iterations: usize) -> Result<Vec<Value>> {
    let vs = source("vertex")?;
    let fs = source("fragment")?;
    let names = ["scalar", "gl_Position", "coord", "tri"];
    let mut cases = Vec::new();
    for interleaved in [true, false] {
        let compile = || {
            let v = graphics::compile_shader(Stage::Vertex, black_box(&vs))?;
            let f = graphics::compile_shader(Stage::Fragment, black_box(&fs))?;
            graphics::link_with_feedback(&v, Some(&f), 0, &[], 1, &names, interleaved)
        };
        let reference = compile().map_err(|e| anyhow::anyhow!("{e}"))?;
        let capture = reference.feedback().context("missing feedback code")?;
        let push = capture
            .push(&[0.25, -0.5, 0.25, 1.])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let streams = capture
            .strides()
            .iter()
            .enumerate()
            .map(|(i, &stride)| Stream {
                gpu: 0x600_0000 + i as u64 * 0x40_0000 + 12 + 8 * i as u64,
                bytes: u64::from(VERTICES) * u64::from(stride),
                stride,
            })
            .collect::<Vec<_>>();
        let outputs = capture
            .outputs()
            .iter()
            .map(|v| Varying {
                buffer: v.buffer,
                offset: v.offset,
                components: v.components,
            })
            .collect::<Vec<_>>();
        let job = Job {
            vertices: VERTICES,
            attributes: 1,
            input: 0x500_0000,
            code: 0x410_0000,
            code_bytes: capture.code().len() as u64,
            push: &push,
            streams: &streams,
            varyings: &outputs,
        };
        let image = job.encode(JOB)?;
        let mut build = Vec::with_capacity(iterations);
        let mut encode = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let now = Instant::now();
            let program = compile().map_err(|e| anyhow::anyhow!("{e}"))?;
            build.push(now.elapsed().as_nanos() as f64);
            let tf = program.feedback().context("missing feedback program")?;
            ensure!(
                capture.code() == tf.code() && capture.strides() == tf.strides(),
                "different feedback program"
            );
            let now = Instant::now();
            let bytes = black_box(&job).encode(JOB)?;
            encode.push(now.elapsed().as_nanos() as f64);
            ensure!(bytes == image, "unstable feedback descriptor");
            job.validate(JOB, &bytes)?;
        }
        cases.push(json!({
            "layout":if interleaved{"interleaved"}else{"separate"},
            "input_vertices":VERTICES,"strides":capture.strides(),"job_bytes":JOB_BYTES,
            "feedback_bytes":streams.iter().map(|s|s.bytes).sum::<u64>(),
            "shader_bytes":capture.code().len(),"code_sha256":crate::build::digest(capture.code()),
            "compile_and_link_ns":distribution(&build)?,"encode_job_ns":distribution(&encode)?
        }));
    }
    Ok(cases)
}
#[test]
fn plans_preserve_output_bytes_across_stream_counts() {
    let cases = measure(3).unwrap();
    assert_eq!(cases[0]["strides"], json!([40]));
    assert_eq!(cases[1]["strides"], json!([4, 16, 8, 12]));
    for case in cases {
        assert_eq!(case["feedback_bytes"], 40 * VERTICES);
        for key in ["compile_and_link_ns", "encode_job_ns"] {
            assert_eq!(case[key]["raw_ns"].as_array().unwrap().len(), 3);
        }
    }
}
