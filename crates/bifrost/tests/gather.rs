//! Check actual v7 memory messages against independent signed offset
//! arithmetic, with no host-side adjustment of the index contents.
use g31_bifrost::{COMPUTE_BYTES, Error, gather::*};
#[path = "gather/bounds.rs"]
mod bounds;
#[path = "gather/decode.rs"]
mod decode;

const LIMIT: u64 = 1 << 32;
const DEFAULT: Addresses = Addresses {
    job: 0x0200_0000,
    code: 0x0300_0000,
    indices: Span {
        va: 0x0400_0000,
        bytes: 64,
    },
    vertices: Span {
        va: 0x0600_0000,
        bytes: 256,
    },
    scratch: 0x0500_0000,
};

fn read(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn addr(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
fn retired(p: &Prepared) -> [u8; COMPUTE_BYTES] {
    let mut job = *p.job();
    job[..4].copy_from_slice(&1u32.to_le_bytes());
    job
}

#[test]
fn every_device_address_and_byte_is_bound_to_the_batch() {
    for width in [2, 4] {
        let plan = Plan::new(width, 3, -1, 0, 8, true).unwrap();
        let a = Addresses {
            indices: Span {
                va: DEFAULT.indices.va + 3 * u64::from(width),
                bytes: 64 - 3 * u64::from(width),
            },
            ..DEFAULT
        };
        let p = plan.prepare(a).unwrap();
        assert_eq!(p.vertices(), Some(a.vertices));
        assert_eq!(
            p.indices(),
            Span {
                va: a.indices.va,
                bytes: u64::from(width) * 3
            }
        );
        let job = p.job();
        for (index, expected) in [
            (112, a.job + 320),
            (120, a.job + 192),
            (176, a.job + 256),
            (192, a.code),
            (320, a.scratch + 64),
            (328, a.indices.va),
            (336, a.scratch),
            (360, a.vertices.va),
            (376, a.scratch + 192),
        ] {
            assert_eq!(addr(job, index), expected);
        }
        assert_eq!((read(job, 344), read(job, 348)), (1, 32));
        assert_eq!((read(job, 352), read(job, 356)), (8, width));
        assert_eq!(
            p.stream(),
            Span {
                va: a.scratch + 64,
                bytes: 24
            }
        );
        assert_eq!(
            p.status(),
            Span {
                va: a.scratch + 192,
                bytes: 12
            }
        );
        p.validate(job, p.code()).unwrap();
        assert!(p.validate(&job[..575], p.code()).is_err());
        assert!(p.validate(job, &p.code()[..CODE_BYTES - 1]).is_err());
        for i in 0..COMPUTE_BYTES {
            let mut changed = *job;
            changed[i] ^= 1;
            assert!(p.validate(&changed, p.code()).is_err());
        }
        for i in 0..CODE_BYTES {
            let mut changed = *p.code();
            changed[i] ^= 1;
            assert!(p.validate(job, &changed).is_err());
        }
        // The index width changes code. Relocation changes only the job.
        let moved = plan
            .prepare(Addresses {
                job: a.job + 64,
                code: a.code + 16,
                scratch: a.scratch + 64,
                ..a
            })
            .unwrap();
        assert_eq!(moved.code(), p.code());
        assert!(p.validate(moved.job(), moved.code()).is_err());
    }
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    width: u32,
    base: i32,
    attribute: u32,
    stride: u32,
    robust: bool,
}
impl Shape {
    fn prepare(self, a: Addresses, n: usize) -> Prepared {
        Plan::new(
            self.width,
            n as u32,
            self.base,
            self.attribute,
            self.stride,
            self.robust,
        )
        .unwrap()
        .prepare(a)
        .unwrap()
    }

    fn replay(self, batch: &Prepared, a: Addresses, raw: &[u32]) -> usize {
        let indices: Vec<u8> = raw
            .iter()
            .flat_map(|x| x.to_le_bytes().into_iter().take(self.width as usize))
            .collect();
        let mut scratch = vec![0xcc; SCRATCH_BYTES as usize];
        batch.initialize(&mut scratch).unwrap();
        let loads = decode::run(batch, &indices, &mut scratch, a.scratch);
        assert_eq!(loads.len(), raw.len());
        let mut faults = 0;
        for (i, &element) in raw.iter().enumerate() {
            let index = if self.width == 2 {
                element & 0xffff
            } else {
                element
            };
            let effective = i128::from(index) + i128::from(self.base);
            let offset = effective * i128::from(self.stride) + i128::from(self.attribute);
            let legal = offset >= 0 && offset + 8 <= i128::from(a.vertices.bytes);
            faults += usize::from(!legal);
            let va = if legal {
                a.vertices.va + offset as u64
            } else {
                a.scratch
            };
            assert_eq!(loads[i], [va, va + 4], "{self:?} {a:?} raw {index}");
            for component in 0..2 {
                let expected = if legal {
                    decode::data(va + 4 * component as u64)
                } else {
                    0
                };
                assert_eq!(read(&scratch, 64 + i * 8 + component * 4), expected);
            }
            let status = (batch.status().va - a.scratch) as usize;
            assert_eq!(read(&scratch, status + i * 4), u32::from(!legal));
        }
        assert_eq!(
            batch.completed(&retired(batch), &scratch),
            if faults == 0 || self.robust {
                Ok(())
            } else {
                Err(Error::InvalidAddress)
            }
        );
        faults
    }
}

#[test]
fn fresh_packed_indices_and_signed_offsets_at_the_edges_of_the_aperture() {
    let mut good = 0;
    let mut bad = 0;
    for width in [2u32, 4] {
        for base in [
            0,
            1,
            -1,
            -15,
            -65535,
            -98_304,
            -0x1000001,
            i32::MIN,
            i32::MAX,
        ] {
            for (i, (stride, attribute)) in [(0, 0), (0, 4), (4, 8), (8, 0), (12, 4), (2048, 2044)]
                .into_iter()
                .enumerate()
            {
                for bytes in [1u64, 7, 8, 11, 12, 15, 16, 32, 255, 4096] {
                    let edge = base.wrapping_neg() as u32;
                    let mut raw = [
                        0,
                        1,
                        2,
                        0x7fff,
                        0x8000,
                        0xffff,
                        0x10000,
                        0x1000001,
                        0x7fff_ffff,
                        0x8000_0000,
                        0x8000_0001,
                        u32::MAX,
                        edge.wrapping_sub(1),
                        edge,
                        edge.wrapping_add(1),
                    ];
                    let n = raw.len() as u64 * u64::from(width);
                    let a = Addresses {
                        indices: Span {
                            va: LIMIT - n,
                            bytes: n,
                        },
                        vertices: Span {
                            va: DEFAULT.vertices.va,
                            bytes,
                        },
                        ..DEFAULT
                    };
                    let shape = Shape {
                        width,
                        base,
                        stride,
                        attribute,
                        robust: (i + bytes as usize).is_multiple_of(2),
                    };
                    let p = shape.prepare(a, raw.len());
                    for _ in 0..2 {
                        let faults = shape.replay(&p, a, &raw);
                        good += raw.len() - faults;
                        bad += faults;
                        raw.rotate_left(2);
                    }
                }
            }
        }
    }
    assert_eq!(good + bad, 32_400);
    assert!(good > 1000 && bad > 1000);
}

#[test]
fn both_restoration_budgets_and_the_last_split_triangle() {
    for count in [MAX_VERTICES, 3048, 3] {
        for width in [2u32, 4] {
            let bytes = u64::from(count) * u64::from(width);
            let a = Addresses {
                indices: Span {
                    va: 0x9000_0000 + 3 * u64::from(width),
                    bytes,
                },
                vertices: Span {
                    va: LIMIT - 128,
                    bytes: 128,
                },
                scratch: DEFAULT.scratch + 0x80000,
                ..DEFAULT
            };
            let shape = Shape {
                width,
                base: if width == 2 { -32768 } else { -98304 },
                attribute: 4,
                stride: 12,
                robust: false,
            };
            let p = shape.prepare(a, count as usize);
            let mut raw: Vec<_> = (0..count)
                .map(|x| shape.base.unsigned_abs() + (x % 6))
                .collect();
            assert_eq!(shape.replay(&p, a, &raw), 0);
            *raw.last_mut().unwrap() = u32::MAX;
            assert_eq!(shape.replay(&p, a, &raw), 1);
        }
    }
}
