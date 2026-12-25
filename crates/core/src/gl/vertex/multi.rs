//! One desktop command can describe several independent primitive streams.
//! Copy only the active parameter rows. No caller-owned table, client index
//! pointer or mutable buffer name may escape the synchronous capture path.
use super::*;

enum Source {
    Arrays(*const i32),
    Elements {
        ty: u32,
        offsets: *const *const c_void,
        bases: Option<*const i32>,
    },
}

// SAFETY: a positive draw count requires a readable client parameter table.
// Its actual allocation is owned by the GL caller, as for glBufferData.
unsafe fn slot<T: Copy>(table: *const T, i: usize) -> Result<T> {
    let end = (i + 1).checked_mul(size_of::<T>()).ok_or(INVALID_VALUE)?;
    if table.addr() < vao::CLIENT_MIN
        || table.addr().checked_add(end).is_none()
        || end > isize::MAX as usize
    {
        return Err(INVALID_VALUE);
    }
    // SAFETY: the table is borrowed only through this call.
    Ok(unsafe { table.add(i).read_unaligned() })
}

unsafe fn submit(mode: u32, counts: *const i32, n: i32, source: Source) {
    command(|c| {
        if c.client != Client::Desktop
            || c.compatibility && matches!(source, Source::Elements { bases: Some(_), .. })
        {
            return Err(INVALID_OPERATION);
        }
        if n < 0 {
            return Err(INVALID_VALUE);
        }
        let width = match source {
            Source::Arrays(_) => None,
            Source::Elements { ty, .. } => Some(index_width(ty)?),
        };
        // Validate mode, VAO, geometry and feedback state and all mappings
        // even for zero draws, without touching any parameter tables.
        let empty = Draw {
            first: 0,
            count: 0,
            index: width.map(|w| (0, w)),
            instances: 1,
            base: 0,
            range_hint: None,
        };
        // SAFETY: no client data can be fetched by a zero-length draw.
        unsafe {
            empty.record(c, mode)?;
        }
        let arrays = &c.inputs.vaos;
        let capacity = if width.is_some() {
            arrays
                .active()?
                .element
                .as_ref()
                .map(|bo| lock(bo).data.len())
        } else {
            None
        };
        let mut draws = Vec::new();
        for i in 0..n as usize {
            // SAFETY: counts has n entries. Empty rows consume no other
            // parameters, but retain their ordinal in every other table.
            let count = unsafe { slot(counts, i)? };
            if count < 0 {
                return Err(INVALID_VALUE);
            }
            if count == 0 {
                continue;
            }
            let mut draw = Draw {
                first: 0,
                count,
                index: None,
                instances: 1,
                base: 0,
                range_hint: None,
            };
            match source {
                Source::Arrays(first) => {
                    // SAFETY: entry i of the live first-vertex table.
                    draw.first = unsafe { slot(first, i)? };
                    if draw.first < 0 {
                        return Err(INVALID_VALUE);
                    }
                }
                Source::Elements { offsets, bases, .. } => {
                    let bytes = width.ok_or(INVALID_ENUM)?;
                    // SAFETY: only the pointer table lives in client memory
                    // when an EBO is bound. Its entries are byte offsets.
                    let at = unsafe { slot(offsets, i)? } as usize;
                    let end = (count as usize)
                        .checked_mul(bytes)
                        .and_then(|len| at.checked_add(len))
                        .ok_or(INVALID_OPERATION)?;
                    match capacity {
                        Some(cap) if end > cap => return Err(INVALID_OPERATION),
                        None if arrays.bound != 0 || at < vao::CLIENT_MIN => {
                            return Err(INVALID_OPERATION);
                        }
                        _ => (),
                    }
                    draw.index = Some((at, bytes));
                    if let Some(table) = bases {
                        // SAFETY: one signed base per draw, including gaps.
                        draw.base = unsafe { slot(table, i)? };
                    }
                }
            }
            if draws.len() >= LIMIT / size_of::<Draw>() {
                return Err(OUT_OF_MEMORY);
            }
            draws.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            draws.push(draw);
        }
        // All table and EBO bounds are checked before recording the first
        // item. Each new record resets strip parity and primitive assembly.
        for draw in draws {
            // SAFETY: the caller retains enabled arrays and any client
            // index streams for the entire multi-draw call.
            unsafe {
                draw.record(c, mode)?;
            }
        }
        Ok(())
    })
}

pub(super) unsafe extern "C" fn arrays(mode: u32, first: *const i32, counts: *const i32, n: i32) {
    // SAFETY: GL supplies parallel arrays of n parameter values.
    unsafe { submit(mode, counts, n, Source::Arrays(first)) }
}
pub(super) unsafe extern "C" fn elements(
    mode: u32,
    counts: *const i32,
    ty: u32,
    offsets: *const *const c_void,
    n: i32,
) {
    // SAFETY: GL supplies n counts and a table of n index pointers.
    unsafe {
        submit(
            mode,
            counts,
            n,
            Source::Elements {
                ty,
                offsets,
                bases: None,
            },
        )
    }
}
pub(super) unsafe extern "C" fn base_elements(
    mode: u32,
    counts: *const i32,
    ty: u32,
    offsets: *const *const c_void,
    n: i32,
    bases: *const i32,
) {
    // SAFETY: GL supplies the additional n signed base vertices.
    unsafe {
        submit(
            mode,
            counts,
            n,
            Source::Elements {
                ty,
                offsets,
                bases: Some(bases),
            },
        )
    }
}
