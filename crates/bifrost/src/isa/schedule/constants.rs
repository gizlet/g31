//! EC0 is included in the instruction words. One further format-12
//! quadword at position 9 can hold EC1 and EC2. All three pairs carry
//! their low four bits in the referencing tuple's FAU index.
use super::{Tuple, Word};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Banks {
    pub data: [u64; 3],
    pub extra: bool,
}
impl Banks {
    pub fn size(self) -> usize {
        6 + usize::from(self.extra)
    }
    pub fn payload(self) -> Option<Word> {
        self.extra.then(|| {
            (0x79 | (u128::from(self.data[1] >> 4) << 8) | (u128::from(self.data[2] >> 4) << 68))
                .to_le_bytes()
        })
    }
}
#[derive(Default)]
pub(super) struct Literals {
    values: [u32; 6],
    count: usize,
    indices: [Option<usize>; 8],
}
impl Literals {
    pub fn add(&mut self, i: usize, value: u32, extended: bool) -> Option<()> {
        let index = if let Some(index) = self.values[..self.count].iter().position(|&x| x == value)
        {
            index
        } else {
            if self.count == 2 && !extended {
                return None;
            }
            *self.values.get_mut(self.count)? = value;
            self.count += 1;
            self.count - 1
        };
        self.indices[i] = Some(index);
        Some(())
    }
    pub fn assign(mut self, ops: &mut [Tuple; 8]) -> Banks {
        let mut data = std::array::from_fn(|i| {
            u64::from(self.values[2 * i]) | u64::from(self.values[2 * i + 1]) << 32
        });
        let extra = self.count > 2;
        if extra {
            // bi_apply_constant_modifiers in Mesa 26.2.8. Values 1..7
            // select a modification. Mirror the nibble into an unused
            // pair or swap the complete pair and its FAU indices.
            let m1 = (16 + (data[1] >> 60) - (data[2] >> 60)) & 15;
            if self.count <= 4 {
                data[2] = data[1] & 0xf000_0000_0000_0000;
            } else if (1..8).contains(&m1) {
                data.swap(1, 2);
                for index in self.indices.iter_mut().flatten() {
                    if *index >= 2 {
                        *index ^= 6;
                    }
                }
            }
        }
        for (t, k) in ops.iter_mut().zip(self.indices) {
            if let Some(k) = k {
                t.select(k / 2, data[k / 2] as u32, k % 2 != 0);
            }
        }
        Banks { data, extra }
    }
}
