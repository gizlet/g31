//! Member indices and byte offsets are independent. Store one entry per
//! decoration, including for sparse blocks with a very large last offset.
use super::{Id, MAX_NODES};

#[derive(Default)]
pub(super) struct Offsets(Vec<(u32, u32, u32)>);

impl Offsets {
    pub fn add(&mut self, block: u32, member: u32, offset: u32) -> Option<()> {
        if member as usize >= MAX_NODES || !offset.is_multiple_of(4) {
            return None;
        }
        offset.checked_add(4)?;
        self.0.try_reserve(1).ok()?;
        self.0.push((block, member, offset));
        Some(())
    }

    pub fn finish(&mut self) -> Option<()> {
        // Reject duplicate offsets first. Full interval and padding checks
        // run once the member types have been declared.
        self.0
            .sort_unstable_by_key(|&(block, _, offset)| (block, offset));
        if self
            .0
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].2 == w[1].2)
        {
            return None;
        }
        self.0.sort_unstable();
        let (mut previous, mut next) = (0, 0);
        for &(block, member, _) in &self.0 {
            if previous != block {
                previous = block;
                next = 0;
            }
            if member != next {
                return None;
            }
            next += 1;
        }
        Some(())
    }

    pub fn get(&self, block: u32, index: usize) -> Option<u32> {
        let i = self
            .0
            .binary_search_by_key(&(block, index), |&(b, m, _)| (b, m as usize))
            .ok()?;
        Some(self.0[i].2)
    }
}

// glslang without -g0 retains names. Verify the IDs and strings while
// keeping the names completely independent of resource selection.
pub(super) fn debug(ids: &mut [Id<'_>], op: u16, args: &[u32]) -> Option<()> {
    let text = match (op, args) {
        (3, [_, _]) => return Some(()),
        (4 | 330, s) => s,
        (5, [n, s @ ..]) if *n != 0 => {
            ids.get_mut(*n as usize)?.decorations.named = true;
            s
        }
        (6, [n, member, s @ ..]) if *n != 0 && (*member as usize) < MAX_NODES => {
            let d = &mut ids.get_mut(*n as usize)?.decorations;
            d.named_members = d.named_members.max(*member as usize + 1);
            s
        }
        _ => return None,
    };
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(text.len() * 4).ok()?;
    bytes.extend(text.iter().flat_map(|word| word.to_le_bytes()));
    let end = bytes.iter().position(|b| *b == 0)?;
    if bytes.len() - end > 4 || bytes[end..].iter().any(|b| *b != 0) {
        return None;
    }
    std::str::from_utf8(&bytes[..end]).ok()?;
    Some(())
}
