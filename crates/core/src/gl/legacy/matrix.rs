//! Fixed-function transforms use column vectors and postmultiplication.
//! Matrix arguments are copied during recording. Stack selection and all
//! composition happen at execution time, including display-list replay.
use super::{INVALID_ENUM, INVALID_VALUE, OUT_OF_MEMORY, Result};

pub(super) type Matrix = [f64; 16];
const MV: u32 = 0x1700;
const PROJ: u32 = 0x1701;
const TEX: u32 = 0x1702;
const DEPTH: [usize; 3] = [32, 8, 8];
pub(super) const IDENTITY: Matrix = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

fn transform(m: &Matrix, v: [f64; 4]) -> [f64; 4] {
    std::array::from_fn(|row| (0..4).map(|col| m[4 * col + row] * v[col]).sum())
}
pub(super) fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut result = [0.; 16];
    for col in 0..4 {
        let base = col * 4;
        result[base..base + 4].copy_from_slice(&transform(
            a,
            [b[base], b[base + 1], b[base + 2], b[base + 3]],
        ));
    }
    result
}

#[derive(Clone, Copy)]
pub(super) enum Op {
    Select(u32),
    Push,
    Pop,
    Load(Matrix),
    Multiply(Matrix),
    Translation(f64, f64, f64),
    Scale(f64, f64, f64),
    Rotation(f64, f64, f64, f64),
    Ortho([f64; 6]),
    Frustum([f64; 6]),
}

struct Stack {
    top: Matrix,
    saved: Vec<Matrix>,
}
impl Default for Stack {
    fn default() -> Self {
        Self {
            top: IDENTITY,
            saved: Vec::new(),
        }
    }
}

#[derive(Default)]
pub(super) struct Stacks {
    active: usize,
    stacks: [Stack; 2],
    textures: [Stack; super::OLD_UNITS],
    pub(super) unit: usize,
}

impl Stacks {
    pub fn mvp(&self) -> [f32; 16] {
        mul(&self.stacks[1].top, &self.stacks[0].top).map(|x| x as f32)
    }

    pub fn texcoord(&self, unit: usize, value: [f32; 4]) -> [f32; 4] {
        transform(&self.textures[unit].top, value.map(f64::from)).map(|v| v as f32)
    }

    fn stack(&self, index: usize) -> &Stack {
        if index == 2 {
            &self.textures[self.unit]
        } else {
            &self.stacks[index]
        }
    }

    pub fn integer(&self, name: u32) -> Result<i32> {
        match name {
            0x0ba0 => Ok((MV + self.active as u32) as i32),
            0x0ba3..=0x0ba5 => Ok((self.stack((name - 0x0ba3) as usize).saved.len() + 1) as i32),
            0x0d36 => Ok(DEPTH[0] as i32),
            0x0d38 => Ok(DEPTH[1] as i32),
            0x0d39 => Ok(DEPTH[2] as i32),
            _ => Err(INVALID_ENUM),
        }
    }
    pub fn matrix(&self, name: u32) -> Result<&Matrix> {
        match name {
            0x0ba6..=0x0ba8 => Ok(&self.stack((name - 0x0ba6) as usize).top),
            _ => Err(INVALID_ENUM),
        }
    }

    pub fn apply(&mut self, op: Op) -> Result<()> {
        let stack = if self.active == 2 {
            &mut self.textures[self.unit]
        } else {
            &mut self.stacks[self.active]
        };
        let rhs = match op {
            Op::Select(mode @ (MV | PROJ | TEX)) => {
                self.active = (mode - MV) as usize;
                return Ok(());
            }
            Op::Select(_) => return Err(INVALID_ENUM),
            Op::Push => {
                if stack.saved.len() + 1 >= DEPTH[self.active] {
                    return Err(0x503);
                }
                stack.saved.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
                stack.saved.push(stack.top);
                return Ok(());
            }
            Op::Pop => {
                stack.top = stack.saved.pop().ok_or(0x504u32)?;
                return Ok(());
            }
            Op::Load(m) => {
                stack.top = m;
                return Ok(());
            }
            Op::Multiply(m) => m,
            Op::Translation(x, y, z) => {
                let mut m = IDENTITY;
                m[12..15].copy_from_slice(&[x, y, z]);
                m
            }
            Op::Scale(x, y, z) => [x, 0., 0., 0., 0., y, 0., 0., 0., 0., z, 0., 0., 0., 0., 1.],
            Op::Rotation(degrees, x, y, z) => {
                let length = x.hypot(y).hypot(z);
                if length == 0. {
                    return Ok(());
                }
                let (x, y, z) = (x / length, y / length, z / length);
                let (s, c) = degrees.to_radians().sin_cos();
                let t = 1. - c;
                [
                    x * x * t + c,
                    x * y * t + z * s,
                    x * z * t - y * s,
                    0.,
                    x * y * t - z * s,
                    y * y * t + c,
                    y * z * t + x * s,
                    0.,
                    x * z * t + y * s,
                    y * z * t - x * s,
                    z * z * t + c,
                    0.,
                    0.,
                    0.,
                    0.,
                    1.,
                ]
            }
            Op::Ortho([l, r, b, t, n, f]) => {
                if l == r || b == t || n == f {
                    return Err(INVALID_VALUE);
                }
                [
                    2. / (r - l),
                    0.,
                    0.,
                    0.,
                    0.,
                    2. / (t - b),
                    0.,
                    0.,
                    0.,
                    0.,
                    -2. / (f - n),
                    0.,
                    -(r + l) / (r - l),
                    -(t + b) / (t - b),
                    -(f + n) / (f - n),
                    1.,
                ]
            }
            Op::Frustum([l, r, b, t, n, f]) => {
                if l == r || b == t || n == f || n <= 0. || f <= 0. {
                    return Err(INVALID_VALUE);
                }
                [
                    2. * n / (r - l),
                    0.,
                    0.,
                    0.,
                    0.,
                    2. * n / (t - b),
                    0.,
                    0.,
                    (r + l) / (r - l),
                    (t + b) / (t - b),
                    -(f + n) / (f - n),
                    -1.,
                    0.,
                    0.,
                    -2. * f * n / (f - n),
                    0.,
                ]
            }
        };
        stack.top = mul(&stack.top, &rhs);
        Ok(())
    }
}
