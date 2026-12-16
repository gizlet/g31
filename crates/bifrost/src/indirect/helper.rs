//! One GPU lane loads VkDispatchIndirectCommand. The terminal job receives
//! four header words and two packed invocation words. This specific shape
//! always depends on job 1 and has no successor. Never copy command data
//! into an address, hardware link, header status or dependency field.
use super::*;
use crate::polygon::Builder;
use std::sync::OnceLock;

const FIXED: usize = 4;
const EMPTY_Y: usize = FIXED + 17;
const PARAMS: usize = EMPTY_Y + 1;

pub fn kernel() -> Result<&'static Kernel, Error> {
    static TEMPLATE: OnceLock<Result<Kernel, Error>> = OnceLock::new();
    TEMPLATE.get_or_init(compile).as_ref().map_err(|e| *e)
}

fn compile() -> Result<Kernel, Error> {
    let b = Builder::new(ARGUMENT_BYTES as u32, PATCH_BYTES as u32, 1)?;
    let zero = b.literal(0.);
    let one = b.literal(1.);
    let [x, y, z] = [0, 4, 8].map(|at| b.load_u32(at));
    // Reject invalid input even when another dimension is zero.
    let in_range = b.ge(b.literal(GROUP_MAX as f32), x, one, zero);
    // Use the advertised Y limit only where no lane can execute.
    let y_limit = b.gt(b.min(x, z), zero, one, b.uniform(EMPTY_Y as u8));
    let in_range = b.ge(y_limit, y, in_range, zero);
    let in_range = b.ge(one, z, in_range, zero);
    let nonzero = b.gt(x, zero, one, zero);
    let nonzero = b.eq(y, one, nonzero, zero);
    let nonzero = b.eq(z, one, nonzero, zero);
    let fits = b.ge(b.uniform(2), x, one, zero);
    let valid = b.eq(nonzero, zero, in_range, b.mul(in_range, fits));
    let run = b.mul(valid, nonzero);
    let groups = b.min(x, b.uniform(3));
    // Accepted X fits 16 bits, local exponent <=6. All arithmetic for
    // the dynamic packed invocation word stays exact in binary32.
    let packed = b.fma(b.sub(groups, one), b.uniform(1), b.uniform(0));
    let packed = b.eq(
        run,
        one,
        packed,
        b.eq(valid, one, zero, b.literal(FAULT as f32)),
    );
    // This second word can be wider than 24 bits. Select the raw bit pattern
    // via the CSEL data operands. Never convert its value to a numeric float.
    let mut dimensions = b.uniform(FIXED as u8);
    for bit in 0..16 {
        dimensions = b.gt(
            groups,
            b.literal((1u32 << bit) as f32),
            b.uniform((FIXED + bit + 1) as u8),
            dimensions,
        );
    }
    let dimensions = b.eq(run, one, dimensions, zero);
    let header = b.eq(run, one, b.literal(COMPUTE as f32), b.literal(NULL as f32));
    b.store(0, b.bits_u32(header));
    b.store(4, b.bits_u32(one));
    b.store(8, zero);
    b.store(12, zero);
    b.store(16, b.bits_u32(packed));
    b.store(20, dimensions);
    let k = b.finish()?;
    if k.tls_per_thread() != 0
        || k.uniform_words() != PARAMS
        || k.uses_counter()
        || k.gathers_records()
        || k.gathers_words()
    {
        return Err(Error::InvalidJob);
    }
    Ok(k)
}

impl Plan {
    // No indirect arguments enter this table. The only per-submit
    // inputs are known from the typed shader and the descriptor span.
    pub(super) fn params(self) -> [f32; PARAMS] {
        let (groups, local) = self.grid.dimensions();
        let mut p = [0.; PARAMS];
        let x = local.next_power_of_two().ilog2();
        p[..FIXED].copy_from_slice(&[
            (local - 1) as f32,
            (1u32 << x) as f32,
            self.limit as f32,
            groups as f32,
        ]);
        for (k, out) in p[FIXED..EMPTY_Y].iter_mut().enumerate() {
            let y = x + k as u32;
            *out = f32::from_bits(x | x << 5 | x << 10 | y << 16 | y << 22 | x << 28);
        }
        p[EMPTY_Y] = self.empty_y_limit as f32;
        p
    }
}
