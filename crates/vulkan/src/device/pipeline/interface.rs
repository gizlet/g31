//! Detect maintenance4's relaxed matching in the existing single-entry,
//! location-zero graphics profile. The compiler validates all instructions
//! and types, including any unsupported shapes ignored by this feature gate.
fn width(words: &[u32], storage: u32) -> Option<u32> {
    let mut code = words.get(5..)?;
    let instructions = std::iter::from_fn(move || {
        let head = *code.first()?;
        let n = (head >> 16) as usize;
        let args = code.get(1..n)?;
        code = code.get(n..)?;
        Some((head as u16, args))
    });
    let mut locations = [None; 2];
    let mut count = 0;
    let mut pointer = None;
    for (op, args) in instructions.clone() {
        match (op, args) {
            (71, [id, 30, 0]) => {
                *locations.get_mut(count)? = Some(*id);
                count += 1;
            }
            (59, [ty, id, class]) if *class == storage && locations.contains(&Some(*id)) => {
                pointer = Some(*ty);
                break;
            }
            _ => (),
        }
    }
    let pointer = pointer?;
    let vector = instructions.clone().find_map(|inst| match inst {
        (32, [p, class, ty]) if *p == pointer && *class == storage => Some(*ty),
        _ => None,
    })?;
    let mut scan = instructions;
    scan.find_map(|inst| match inst {
        (23, [ty, _, n]) if *ty == vector => Some(*n),
        _ => None,
    })
}

pub(in crate::device) fn needs_maintenance4(v: &[u32], f: &[u32]) -> bool {
    matches!((width(v,3),width(f,1)),(Some(out),Some(input)) if out>input)
}
