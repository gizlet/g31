//! Cross-check the marker slots against trace data before publishing
//! any interval. The Linux layer has already checked all three guards
//! and excluded clock discontinuities over the combined interval.
use super::{Stage, Submission, Value, invalid, io, json};
use g31_linux::{SYSTEM_TIMESTAMP_BITS, TriangleTiming};

fn check_ticks(t: &TriangleTiming) -> io::Result<()> {
    let mask = (1u64 << SYSTEM_TIMESTAMP_BITS) - 1;
    if t.frequency_hz == 0 || t.ticks.iter().any(|v| v & !mask != 0) {
        return Err(invalid());
    }
    for i in 0..2 {
        let delta = t.ticks[i + 1].wrapping_sub(t.ticks[i]) & mask;
        let ns = u128::from(delta) * 1_000_000_000 / u128::from(t.frequency_hz);
        if t.delta_ticks[i] != delta || u128::from(t.elapsed_ns[i]) != ns {
            return Err(invalid());
        }
    }
    if t.delta_ticks[0] + t.delta_ticks[1] > mask / 2 {
        return Err(invalid());
    }
    Ok(())
}

pub(super) fn verify(group: &[Submission<'_>], sample: &TriangleTiming) -> io::Result<()> {
    let [start, vertex, middle, fragment, end] = group else {
        return Err(invalid());
    };
    let [a, v, b, f, _] = sample.submit_ids;
    if !group
        .iter()
        .map(|r| r.attempt.submit_id)
        .eq(sample.submit_ids)
        || !start.attempt.predecessors.is_empty()
        || vertex.attempt.predecessors != [a]
        || middle.attempt.predecessors != [v]
        || fragment.attempt.predecessors != [v, b]
        || end.attempt.predecessors != [f]
    {
        return Err(invalid());
    }
    for pair in group.windows(2) {
        if pair[0].published.ok_or_else(invalid)?.ns > pair[1].published.ok_or_else(invalid)?.ns {
            return Err(invalid());
        }
    }
    for r in [start, middle, end] {
        let j = r.attempt;
        if j.stage != Stage::VertexTiler || j.requirements != 2 || j.buffers.len() != 2 {
            return Err(invalid());
        }
        // All three markers live through readback. Neither the job nor
        // its result storage may share an allocation with another chain.
        for bo in &j.buffers {
            if group
                .iter()
                .flat_map(|q| &q.attempt.buffers)
                .filter(|x| x.generation == bo.generation || x.reservation == bo.reservation)
                .count()
                != 1
            {
                return Err(invalid());
            }
        }
    }
    check_ticks(sample)
}

pub(super) fn report(samples: &[TriangleTiming]) -> io::Result<Value> {
    let hz = samples.first().ok_or_else(invalid)?.frequency_hz;
    let mut rows = Vec::new();
    rows.try_reserve_exact(samples.len())
        .map_err(io::Error::other)?;
    for (i, s) in samples.iter().enumerate() {
        if s.frequency_hz != hz {
            return Err(invalid());
        }
        check_ticks(s)?;
        rows.push(json!({
            "frame_id":i+1,"submit_ids":s.submit_ids,"ticks":s.ticks,
            "delta_ticks":s.delta_ticks,"elapsed_ns":s.elapsed_ns
        }));
    }
    Ok(json!({
        "domain":"SYSTEM_TIMESTAMP","valid_bits":SYSTEM_TIMESTAMP_BITS,
        "frequency_hz":hz,"perturbing":true,
        "intervals":["start_to_after_vertex_tiler","after_vertex_tiler_to_after_fragment"],
        "includes":"scheduling, dependency and marker overhead",
        "frames":rows
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> TriangleTiming {
        TriangleTiming {
            submit_ids: [1, 2, 3, 4, 5],
            frequency_hz: 24_000_000,
            ticks: [(1u64 << SYSTEM_TIMESTAMP_BITS) - 1, 2, 2],
            delta_ticks: [3, 0],
            elapsed_ns: [125, 0],
        }
    }

    #[test]
    fn the_two_marker_intervals_share_one_clock_and_have_no_cpu_fallback() {
        let s = sample();
        let obj = report(&[s, s]).unwrap();
        assert_eq!(obj["frames"][1]["elapsed_ns"], json!([125, 0]));
        assert_eq!(obj["frequency_hz"], 24_000_000);
        for i in 0..5 {
            let mut damaged = s;
            match i {
                0 => damaged.ticks[0] |= 1 << SYSTEM_TIMESTAMP_BITS,
                1 => damaged.delta_ticks[1] = 1,
                2 => damaged.elapsed_ns[1] = 1,
                3 => damaged.frequency_hz = 0,
                _ => {
                    damaged.frequency_hz *= 2;
                    damaged.elapsed_ns[0] = 62;
                }
            }
            assert!(report(&[s, damaged]).is_err());
        }
    }
}
