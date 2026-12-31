use super::{ADD_NOP, FMA_NOP, STORE, clause, global_x_ports};

/// One lane transfers one word or one byte. u0 is the destination, u1
/// the source or pattern, u2.lo the element width. All VAs fit 32 bits
/// on this GPU. Blit validates both *full* ranges before address addition.
pub(crate) fn blit_program(copy: bool, byte: bool) -> [u8; crate::blit::CODE_BYTES] {
    const NEXT: u128 = 3 << 11 | 1 << 16;
    const LOAD: u128 = 5;
    const WAIT: u128 = 1 << 24;
    let mut code = [0u8; crate::blit::CODE_BYTES];
    let mut records = code.as_chunks_mut::<16>().0.iter_mut();
    let mut emit = |regs, fma, add, header| {
        *records.next().unwrap() = clause(regs, fma, add, header);
    };
    // MOV.i32 r0, r60 (global invocation X). The top bit of a single
    // read lives in the spare bit of the disabled second read port.
    emit(global_x_ports(0), 0x701968, ADD_NOP, NEXT);
    let write = |dst: u128| (dst << 8) | (dst << 14);
    // MOV r1,u2.lo; IMUL r0,r0,r1; IADD r1,r0,u0.lo
    emit(write(1) | 0x82 | (38 << 25), 0x70196c, ADD_NOP, NEXT);
    emit((1 << 25) | (9 << 31), 0x73c0c8, ADD_NOP, NEXT);
    emit(write(1) | 0x80 | (52 << 25), FMA_NOP, 0xbc620, NEXT);
    if copy {
        // IADD r2,r0,u1.lo. LOAD.zext.i8 or LOAD.i32 r3, [r2,u1.hi].
        emit(
            write(2) | 0x81 | (52 << 25),
            FMA_NOP,
            0xbc620,
            NEXT | WAIT | LOAD << 40,
        );
        emit(
            0x81 | (2 << 20) | (32 << 25),
            FMA_NOP,
            if byte { 0x63668 } else { 0x60c68 },
            NEXT | (3 << 18) | WAIT | LOAD << 35 | STORE << 40,
        );
    } else {
        emit(
            write(3) | 0x81 | (38 << 25),
            0x70196c,
            ADD_NOP,
            NEXT | WAIT | STORE << 40,
        );
    }
    // STORE.{i8,i32} r3, [r1,u0.hi]. Slot zero has retired the load.
    *records.next().unwrap() = clause(
        0x80 | (1 << 20) | (32 << 25),
        FMA_NOP,
        if byte { 0x62068 } else { 0x62c68 },
        (3 << 18) | STORE << 35,
    );
    code
}
