//! Prove a full overwrite for a rectangular grid without enumerating
//! invocations. Unknown expressions always retain the original contents.
use super::{Op, Space};

// Nonnegative coefficients for c + x * dx + y * dy. Reject any overflow
// instead of inferring a contiguous range from a wrapped coefficient.
#[derive(Clone, Copy, Debug)]
pub(super) struct Affine(u32, u32, u32);
impl Affine {
    fn scale(self, n: u32) -> Option<Self> {
        Some(Self(
            self.0.checked_mul(n)?,
            self.1.checked_mul(n)?,
            self.2.checked_mul(n)?,
        ))
    }
    pub(super) fn dense(self, [w, h]: [u32; 2]) -> bool {
        let Self(base, dx, dy) = self;
        base == 0
            && w.checked_mul(h).is_some()
            && ((w == 1 || dx == 1) && (h == 1 || dy == w)
                || (w == 1 || dx == h) && (h == 1 || dy == 1))
    }
}
fn affine(op: Op, space: Space, v: &[Option<Affine>]) -> Option<Affine> {
    use Op::*;
    match (space, op) {
        (Space::Storage, X) | (Space::Shared, LocalX) => Some(Affine(0, 1, 0)),
        (Space::Storage, Y) | (Space::Shared, LocalY) => Some(Affine(0, 0, 1)),
        (_, Literal(n)) => Some(Affine(n, 0, 0)),
        (_, Add(x, y)) => {
            let (a, b) = (v[x]?, v[y]?);
            Some(Affine(
                a.0.checked_add(b.0)?,
                a.1.checked_add(b.1)?,
                a.2.checked_add(b.2)?,
            ))
        }
        (_, Mul(x, y)) => match (v[x]?, v[y]?) {
            (Affine(n, 0, 0), a) | (a, Affine(n, 0, 0)) => a.scale(n),
            _ => None,
        },
        _ => None,
    }
}
pub(super) fn output(ops: &[Op]) -> Option<Affine> {
    let Op::Store(Space::Storage, index, _) = *ops.last()? else {
        return None;
    };
    let mut v = Vec::with_capacity(index + 1);
    for &op in &ops[..=index] {
        v.push(affine(op, Space::Storage, &v));
    }
    v[index]
}
pub(super) fn clear_needed(ops: &[Op], local: [u32; 2], shared: u32) -> bool {
    if shared == 0 {
        return false;
    }
    if local[0] * local[1] != shared {
        return true;
    }
    let mut v = Vec::with_capacity(ops.len());
    let mut complete = false;
    for &op in ops {
        v.push(affine(op, Space::Shared, &v));
        match op {
            Op::Load(Space::Shared, ..) => return true,
            Op::Store(Space::Shared, i, _) => complete |= v[i].is_some_and(|a| a.dense(local)),
            Op::Barrier if complete => return false,
            _ => (),
        }
    }
    true
}
