//! The numbers of a draw. A direct draw brings them along, and those that follow
//! it without any change of the state share its place. For an indirect draw they
//! are read when its pass is about to go to the core. Buffer copies and copies
//! out of images that come before it have ended by then, and the session waits
//! for passes and dispatches that use the same memory.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::device) struct Numbers {
    pub(in crate::device) count: u32,
    pub(in crate::device) instances: u32,
    /// The first vertex or index.
    pub(in crate::device) first: u32,
    pub(in crate::device) vertex_offset: i32,
    pub(in crate::device) first_instance: u32,
}

impl Numbers {
    /// Whether nobody can tell that the draw is missing.
    fn empty(self) -> bool {
        self.count == 0 || self.instances == 0
    }

    /// One `VkDrawIndirectCommand` or `VkDrawIndexedIndirectCommand`.
    fn parse(bytes: &[u8], indexed: bool) -> Self {
        let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        Self {
            count: word(0),
            instances: word(1),
            first: word(2),
            vertex_offset: if indexed { word(3) as i32 } else { 0 },
            first_instance: word(if indexed { 4 } else { 3 }),
        }
    }
}

/// Where the device finds draws, and perhaps how many of them.
#[derive(Clone)]
pub(in crate::device) struct Place<M> {
    pub(in crate::device) buffer: M,
    pub(in crate::device) start: u64,
    pub(in crate::device) stride: u32,
    pub(in crate::device) draws: u32,
    pub(in crate::device) indexed: bool,
    pub(in crate::device) counter: Option<(M, u64)>,
}

#[derive(Clone)]
pub(in crate::device) enum Arguments<M> {
    Direct(Numbers),
    /// Draws one after the other.
    Several(Vec<Numbers>),
    Indirect(Box<Place<M>>),
}

impl Arguments<Weak<memory::Backing>> {
    pub(super) fn resolve(&self) -> std::result::Result<Arguments<Arc<memory::Allocation>>, Error> {
        let memory = |b: &Weak<memory::Backing>| {
            b.upgrade()
                .filter(|b| b.memory.live())
                .map(|b| b.memory.clone())
                .ok_or(Error::StaleObject)
        };
        Ok(match self {
            Self::Direct(numbers) => Arguments::Direct(*numbers),
            Self::Several(all) => Arguments::Several(all.clone()),
            Self::Indirect(place) => Arguments::Indirect(Box::new(Place {
                buffer: memory(&place.buffer)?,
                start: place.start,
                stride: place.stride,
                draws: place.draws,
                indexed: place.indexed,
                counter: match &place.counter {
                    Some((buffer, at)) => Some((memory(buffer)?, *at)),
                    None => None,
                },
            })),
        })
    }
}

impl<M> Arguments<M> {
    pub(super) fn is_indirect(&self) -> bool {
        matches!(self, Self::Indirect(_))
    }

    /// Another draw behind these. False if the device knows them only.
    pub(super) fn push(&mut self, next: Numbers) -> bool {
        match self {
            Self::Direct(first) => *self = Self::Several(vec![*first, next]),
            Self::Several(all) => all.push(next),
            Self::Indirect(_) => return false,
        }
        true
    }

    /// How many draws there are at most.
    pub(super) fn most(&self) -> usize {
        match self {
            Self::Direct(_) => 1,
            Self::Several(all) => all.len(),
            Self::Indirect(place) => place.draws as usize,
        }
    }

    /// Whether some draw may have fragments.
    pub(super) fn may_draw(&self) -> bool {
        let draws = |numbers: &Numbers| !numbers.empty();
        match self {
            Self::Direct(numbers) => draws(numbers),
            Self::Several(all) => all.iter().any(draws),
            Self::Indirect(_) => true,
        }
    }
}

impl Arguments<Arc<memory::Allocation>> {
    pub(super) fn memories(&self) -> impl Iterator<Item = &Arc<memory::Allocation>> {
        let place = match self {
            Self::Direct(_) | Self::Several(_) => None,
            Self::Indirect(place) => Some(place),
        };
        place.into_iter().flat_map(|place| {
            std::iter::once(&place.buffer).chain(place.counter.iter().map(|(m, _)| m))
        })
    }

    /// All draws of the command that can have an effect.
    pub(super) fn numbers(
        &self,
        read: impl Fn(&memory::Allocation, u64, &mut [u8]) -> std::result::Result<(), Error>,
        mut each: impl FnMut(Numbers),
    ) -> std::result::Result<(), Error> {
        let place = match self {
            Self::Direct(numbers) => {
                each(*numbers);
                return Ok(());
            }
            Self::Several(all) => {
                all.iter().copied().for_each(each);
                return Ok(());
            }
            Self::Indirect(place) => place,
        };
        let mut draws = place.draws;
        if let Some((buffer, at)) = &place.counter {
            let mut count = [0; 4];
            read(buffer, *at, &mut count)?;
            draws = draws.min(u32::from_le_bytes(count));
        }
        if draws == 0 {
            return Ok(());
        }
        let record = if place.indexed { 20 } else { 16 };
        let stride = place.stride as usize;
        // Close records together, others one by one: this memory is slow.
        if draws == 1 || stride > 4 * record {
            let mut bytes = [0; 20];
            for i in 0..u64::from(draws) {
                read(
                    &place.buffer,
                    place.start + i * u64::from(place.stride),
                    &mut bytes[..record],
                )?;
                let numbers = Numbers::parse(&bytes, place.indexed);
                if !numbers.empty() {
                    each(numbers);
                }
            }
            return Ok(());
        }
        let mut bytes = Vec::new();
        let len = (draws as usize - 1) * stride + record;
        bytes
            .try_reserve_exact(len)
            .map_err(|_| Error::OutOfMemory)?;
        bytes.resize(len, 0);
        read(&place.buffer, place.start, &mut bytes)?;
        for i in 0..draws as usize {
            let numbers = Numbers::parse(&bytes[i * stride..][..record], place.indexed);
            if !numbers.empty() {
                each(numbers);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(draws: u32, stride: u32, indexed: bool, counted: bool) -> Vec<Numbers> {
        let memory = |size| unsafe { memory::fixture(size).get() }.unwrap().clone();
        let arguments = Arguments::Indirect(Box::new(Place {
            buffer: memory(4096),
            start: 32,
            stride,
            draws,
            indexed,
            counter: counted.then(|| (memory(64), 8)),
        }));
        let mut all = Vec::new();
        // The memory holds the number of each word, and the counter a 3.
        let read = |memory: &memory::Allocation, start: u64, out: &mut [u8]| {
            for (i, word) in out.chunks_mut(4).enumerate() {
                let value = match memory.size {
                    64 => 3,
                    _ => start as u32 / 4 + i as u32,
                };
                word.copy_from_slice(&value.to_le_bytes());
            }
            Ok(())
        };
        arguments.numbers(read, |n| all.push(n)).unwrap();
        all
    }

    #[test]
    fn every_record_is_read_with_its_stride() {
        let first = Numbers {
            count: 8,
            instances: 9,
            first: 10,
            vertex_offset: 0,
            first_instance: 11,
        };
        // The stride of a single draw does not matter.
        assert_eq!(place(1, 0, false, false), [first]);
        for stride in [16, 20, 64, 68, 400] {
            let all = place(3, stride, false, false);
            for (i, n) in all.iter().enumerate() {
                let by = i as u32 * stride / 4;
                assert_eq!((n.count, n.first_instance), (8 + by, 11 + by), "{stride}");
            }
            assert_eq!(all.len(), 3);
        }
        for stride in [20, 80, 84] {
            let all = place(2, stride, true, false);
            let by = stride / 4;
            assert_eq!(all[1].vertex_offset, (11 + by) as i32);
            assert_eq!(all[1].first_instance, 12 + by);
        }
    }

    #[test]
    fn the_counter_limits_the_number_of_draws() {
        assert_eq!(place(5, 16, false, true).len(), 3);
        assert_eq!(place(2, 16, false, true).len(), 2);
        assert_eq!(place(0, 16, false, true).len(), 0);
    }
}
