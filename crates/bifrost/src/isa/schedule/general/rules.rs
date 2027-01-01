//! Tests of the rules that make shaders shorter: what they leave in the registers, and
//! how many tuples and clauses there are in the end.
use super::{
    model::{Model, value},
    *,
};

/// Constants of the draw.
const PUSH: [f32; 4] = [0.25, 3.0, -2.0, 1.0];

/// What instructions leave in the registers, one after the other.
fn run(ops: &[AluInst], mut regs: [u32; 64]) -> [u32; 64] {
    for op in ops {
        let mut values = [0; 4];
        for (value, src) in values.iter_mut().zip(op.srcs()) {
            *value = match *src {
                Src::Reg(reg) => regs[usize::from(reg)],
                Src::Lit(bits) => bits,
                Src::Push(word) => PUSH[usize::from(word)].to_bits(),
            };
        }
        regs[usize::from(op.dst)] = value(op.kind, values, op.clamp, op.abs);
    }
    regs
}

fn instruction(op: GraphicsOp) -> AluInst {
    match lower_op(op) {
        Some(Lowered::Alu(inst)) => inst,
        _ => panic!("{op:?} is no arithmetic"),
    }
}

fn arithmetic(dst: u8, op: Alu) -> GraphicsOp {
    GraphicsOp::Arithmetic { dst, op }
}

fn literal(dst: u8, v: f32) -> GraphicsOp {
    GraphicsOp::Literal {
        dst,
        bits: v.to_bits(),
    }
}

struct Random(u64);
impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }
}

/// Registers with integers, floats and conditions.
const WHOLE: [u8; 4] = [0, 1, 2, 3];
const FLOATS: [u8; 6] = [4, 5, 6, 7, 8, 9];
const FLAGS: [u8; 4] = [10, 11, 12, 13];

/// Any instruction with operands that it makes sense for.
fn any_operation(random: &mut Random) -> GraphicsOp {
    use FloatCmp::*;
    let floats = [Eq, Gt, Ge];
    let integers = [IEq, SGt, SGe, UGt, UGe];
    let bits = [
        Bitwise::And,
        Bitwise::Or,
        Bitwise::Xor,
        Bitwise::Shl,
        Bitwise::Shr,
    ];
    let to = random.of(&FLOATS);
    let [a, b, c] = [(); 3].map(|_| random.of(&FLOATS));
    let [x, y] = [(); 2].map(|_| random.of(&WHOLE));
    let (flag, other) = (random.of(&FLAGS), random.of(&FLAGS));
    let whole = random.of(&WHOLE);
    match random.below(25) {
        0 | 1 => literal(to, random.of(&[0.0, 1.0, -1.0, 0.5, 2.0, 255.0])),
        2 => GraphicsOp::Literal {
            dst: whole,
            bits: random.of(&[0, 1, 8, 16, 24, 255, 0xffff, u32::MAX]),
        },
        3 => GraphicsOp::Push {
            dst: to,
            word: random.below(4) as u8,
        },
        4 => GraphicsOp::Move { dst: to, src: a },
        5 => arithmetic(to, Alu::FAdd(a, b)),
        6 => arithmetic(to, Alu::FSub(a, b)),
        7 => arithmetic(to, Alu::FMul(a, b)),
        8 => arithmetic(to, Alu::Fma(a, b, c)),
        9 => arithmetic(to, Alu::FMin(a, b)),
        10 => arithmetic(to, Alu::FMax(a, b)),
        11 => arithmetic(to, Alu::FAbs(a)),
        12 => arithmetic(to, Alu::Floor(a)),
        13 => arithmetic(whole, Alu::Add(x, y)),
        14 => arithmetic(whole, Alu::Sub(x, y)),
        15 | 16 => arithmetic(
            whole,
            Alu::Bitwise {
                left: x,
                right: y,
                op: random.of(&bits),
            },
        ),
        17 => arithmetic(
            to,
            Alu::IntegerToFloat {
                src: x,
                signed: random.below(2) == 0,
            },
        ),
        18 | 19 => arithmetic(flag, Alu::FCompare(random.of(&floats), a, b)),
        20 => arithmetic(flag, Alu::FCompare(random.of(&integers), x, y)),
        21 => arithmetic(flag, Alu::FMin(flag, other)),
        22 => arithmetic(flag, Alu::FMax(flag, other)),
        23 => arithmetic(
            to,
            Alu::FSelect {
                cond: flag,
                yes: a,
                no: b,
            },
        ),
        _ => arithmetic(
            to,
            Alu::Pick {
                cond: flag,
                yes: a,
                no: b,
            },
        ),
    }
}

/// Registers with something of the right kind to start with.
fn any_registers(random: &mut Random) -> [u32; 64] {
    let mut regs = [0; 64];
    for reg in WHOLE {
        regs[usize::from(reg)] = random.of(&[0, 1, 2, 7, 255, 0x1234_5678, 0x8000_0001, u32::MAX]);
    }
    for reg in FLOATS {
        let v: f32 = random.of(&[0.0, 1.0, -1.0, 0.3, -2.7, 5.0, 100.0, 0.5]);
        regs[usize::from(reg)] = v.to_bits();
    }
    for reg in FLAGS {
        regs[usize::from(reg)] = f32::from(random.below(2) as u8).to_bits();
    }
    regs
}

#[test]
fn shorter_blocks_leave_the_same_in_the_registers() {
    // The sign of a zero can change, and no bit of a NaN means anything.
    let same = |a: u32, b: u32| {
        let [v, w] = [a, b].map(f32::from_bits);
        a == b || v == 0. && w == 0. || v.is_nan() && w.is_nan()
    };
    let random = &mut Random(0x9e37_79b9_7f4a_7c15);
    let mut saved = 0;
    for round in 0..40_000 {
        let count = 2 + random.below(11);
        let ops: Vec<_> = (0..count).map(|_| any_operation(random)).collect();
        let before: Vec<_> = ops.iter().map(|&op| instruction(op)).collect();
        // Somebody needs a few of the registers that the block writes.
        let written = before.iter().fold(0, |all, op| all | 1u64 << op.dst);
        let live = written & (random.below(1 << 14) | 1 << before[before.len() - 1].dst);
        let mut after = before.clone();
        peephole_block(&mut after, live);
        saved += before.len() - after.len();
        for _ in 0..4 {
            let regs = any_registers(random);
            let (want, found) = (run(&before, regs), run(&after, regs));
            for reg in (0..64).filter(|reg| live >> reg & 1 != 0) {
                assert!(
                    same(want[reg], found[reg]),
                    "round {round}: r{reg} is {:#x}, not {:#x}\n{ops:#?}\n{after:#?}",
                    found[reg],
                    want[reg]
                );
            }
        }
    }
    assert!(saved > 100_000, "{saved}");
}

/// Tuples and clauses of a pixel shader.
fn size(ops: &[GraphicsOp]) -> (usize, usize) {
    let mut code = Vec::new();
    let end = [GraphicsOp::AlphaTest, GraphicsOp::Blend];
    let whole: Vec<_> = ops.iter().chain(&end).copied().collect();
    let found = encode(&whole, true, &mut code).unwrap().unwrap();
    assert_eq!(Model::new(&whole, true).unwrap().tuples(), found.tuples);
    (found.tuples, found.clauses)
}

fn compare(dst: u8, cmp: FloatCmp, a: u8, b: u8) -> GraphicsOp {
    arithmetic(dst, Alu::FCompare(cmp, a, b))
}

#[test]
fn a_selection_on_two_comparisons_needs_no_third_instruction() {
    for either in [true, false] {
        // The joined result can have a register of its own or that of a comparison.
        for joined in [12, 10, 11] {
            let join = match either {
                true => Alu::FMax(10, 11),
                false => Alu::FMin(10, 11),
            };
            let select = Alu::Pick {
                cond: joined,
                yes: 4,
                no: 5,
            };
            let ops = [
                literal(14, 0.5),
                compare(10, FloatCmp::Gt, 6, 14),
                literal(15, 3.0),
                compare(11, FloatCmp::Eq, 7, 15),
                arithmetic(joined, join),
                arithmetic(0, select),
            ];
            let before: Vec<_> = ops.iter().map(|&op| instruction(op)).collect();
            let mut after = before.clone();
            peephole_block(&mut after, 1);
            let kinds: Vec<_> = after.iter().map(|op| op.kind).collect();
            assert!(
                matches!(
                    kinds[..],
                    [AluKind::FCondSelect(_), AluKind::FCondSelect(_)]
                ),
                "{kinds:?}"
            );
            for case in 0..4 {
                let mut regs = [0; 64];
                for (reg, v) in (4..).zip([1., 2., [0., 9.][case & 1], [3., 4.][case >> 1]]) {
                    regs[reg] = f32::to_bits(v);
                }
                assert_eq!(run(&before, regs)[0], run(&after, regs)[0], "{case}");
            }
        }
    }
}

#[test]
fn several_selections_on_one_comparison_use_both_pipes() {
    let select = |dst, yes, no| arithmetic(dst, Alu::Pick { cond: 12, yes, no });
    let some = |count: usize| {
        let all = [select(0, 4, 5), select(1, 4, 6), select(2, 4, 7)];
        let mut ops = vec![compare(12, FloatCmp::Gt, 4, 8)];
        ops.extend(&all[..count]);
        size(&ops).0
    };
    let nothing = size(&[]).0;
    // The comparison is a part of a single selection, and beside the first one of
    // several. Two of them share a tuple if they read three registers together.
    assert_eq!(some(1) - nothing, 1);
    assert_eq!(some(2) - nothing, 2);
    assert_eq!(some(3) - nothing, 2);
}

fn lookup(at: [u8; 2], dst: u8) -> GraphicsOp {
    GraphicsOp::Sample2DInto {
        unit: 0,
        dst_base: dst,
        uv: at,
        skip: true,
    }
}

#[test]
fn a_lookup_takes_its_coordinates_from_the_instructions_before_it() {
    let scaled = [
        arithmetic(8, Alu::FMul(4, 6)),
        arithmetic(9, Alu::FMul(5, 6)),
        lookup([8, 9], 0),
    ];
    let plain = size(&[lookup([4, 5], 0)]);
    // One product has a tuple of its own. The other one is beside the lookup.
    assert_eq!(size(&scaled), (plain.0 + 1, plain.1));
}

#[test]
fn a_lookup_with_a_level_is_a_part_of_the_clause_before_it() {
    let level = |with_level: &[GraphicsOp]| {
        let describe = GraphicsOp::Literal {
            dst: 9,
            bits: 0xf448_7800,
        };
        let fetch = GraphicsOp::Texc {
            dst_base: 48,
            uv: [4, 5],
            desc_reg: 9,
            sr_count: 1,
            implicit_lod: false,
        };
        let last = arithmetic(0, Alu::FAdd(48, 6));
        size(&[with_level, &[describe, fetch, last]].concat())
    };
    // The level has to be in its register a tuple earlier.
    let found = level(&[GraphicsOp::Literal { dst: 48, bits: 256 }]);
    let other = level(&[arithmetic(48, Alu::FMul(6, 7))]);
    assert_eq!(found, other);
    let plain = size(&[lookup([4, 5], 48), arithmetic(0, Alu::FAdd(48, 6))]);
    assert_eq!(found, (plain.0 + 1, plain.1));
}

#[test]
fn a_discard_shares_the_tuple_of_what_it_tests() {
    let discard = |right| GraphicsOp::Discard(DiscardComparison::Less, 8, right);
    let nothing = size(&[]);
    let product = arithmetic(8, Alu::FMul(4, 5));
    let found = size(&[product, literal(9, 0.5), discard(9)]);
    assert_eq!(found, (nothing.0 + 1, nothing.1 + 1));
    assert_eq!(size(&[product, discard(6)]), found);
}

#[test]
fn instructions_move_across_a_message_to_fill_its_tuple() {
    let square = |dst, a| arithmetic(dst, Alu::FMul(a, a));
    let lookup = lookup([4, 5], 48);
    let some =
        |front: &[GraphicsOp], behind: &[GraphicsOp]| size(&[front, &[lookup], behind].concat());
    let without = some(&[], &[square(0, 48)]);
    // One product fits beside the lookup, no matter on which side it comes from.
    assert_eq!(some(&[square(3, 6)], &[square(0, 48)]), without);
    assert_eq!(some(&[], &[square(0, 48), square(3, 6)]), without);
    // Of three behind the lookup, two would need a tuple of their own.
    let all = [square(0, 48), square(1, 49), square(3, 6)];
    assert_eq!(some(&[], &all).0, without.0 + 1);
}
