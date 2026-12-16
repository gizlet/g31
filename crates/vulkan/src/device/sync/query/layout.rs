//! Timestamp rows shared by vkGetQueryPoolResults and vkCmdCopyQueryPoolResults.
//! The pool owns synchronization and masks raw ticks to timestampValidBits.
//! This layout only describes the bytes to write after resolving a slot.
use crate::device::{INVALID, Result};
use ash::vk::{self, QueryResultFlags as Flags};
use std::{ffi::c_void, ptr};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    count: u32,
    stride: u64,
    bytes: u64,
    width: usize,
    availability: bool,
    wait: bool,
}

/// A single contiguous write relative to pData or dstOffset. When an
/// unavailable query has an availability word, only that word is included.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    pub(crate) offset: u64,
    data: [u8; 16],
    len: usize,
}

impl Row {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

impl Layout {
    pub(crate) fn new(count: u32, stride: u64, flags: Flags) -> Result<Self> {
        // PARTIAL is invalid for timestamps. Status is specific to other
        // query types. Reject unknown bits before looking at any output.
        if !(Flags::TYPE_64 | Flags::WITH_AVAILABILITY | Flags::WAIT).contains(flags) {
            return Err(INVALID);
        }
        let width = if flags.contains(Flags::TYPE_64) { 8 } else { 4 };
        let availability = flags.contains(Flags::WITH_AVAILABILITY);
        let record = width * (1 + u64::from(availability));
        // Stride is ignored for a singleton. The last row never requires
        // trailing padding, even when the application supplied a large stride.
        let bytes = match count {
            0 => 0,
            1 => record,
            _ if stride < record || !stride.is_multiple_of(width) => return Err(INVALID),
            _ => u64::from(count - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(record))
                .ok_or(INVALID)?,
        };
        Ok(Self {
            count,
            stride,
            bytes,
            width: width as usize,
            availability,
            wait: flags.contains(Flags::WAIT),
        })
    }

    pub(crate) fn wait(self) -> bool {
        self.wait
    }

    pub(crate) fn bytes(self) -> u64 {
        self.bytes
    }

    pub(crate) fn check_host(self, data: *mut c_void, size: usize) -> Result {
        if data.is_null()
            || !data.addr().is_multiple_of(self.width)
            || size == 0
            || size > isize::MAX as usize
            || data.addr().checked_add(size).is_none()
            || self.bytes() > size as u64
        {
            return Err(INVALID);
        }
        Ok(())
    }

    /// Both offset and size are relative to VkBuffer, before adding the
    /// allocation's binding offset. Even an empty copy needs a valid offset.
    pub(crate) fn check_copy(self, offset: u64, size: u64) -> Result {
        if !offset.is_multiple_of(self.width as u64)
            || offset >= size
            || self.bytes() > size - offset
        {
            return Err(INVALID);
        }
        Ok(())
    }

    pub(crate) fn row(self, index: u32, value: Option<u64>) -> Result<Option<Row>> {
        if index >= self.count {
            return Err(INVALID);
        }
        // new() checked the last row's end, including its availability word.
        let mut row = Row {
            offset: u64::from(index) * self.stride,
            data: [0; 16],
            len: self.width,
        };
        if let Some(tick) = value {
            // For a 32-bit request, use the low bits of the same raw tick.
            if self.width == 8 {
                row.data[..8].copy_from_slice(&tick.to_ne_bytes());
            } else {
                row.data[..4].copy_from_slice(&(tick as u32).to_ne_bytes());
            }
            if self.availability {
                row.len += self.width;
                if self.width == 8 {
                    row.data[8..].copy_from_slice(&1u64.to_ne_bytes());
                } else {
                    row.data[4..8].copy_from_slice(&1u32.to_ne_bytes());
                }
            }
        } else if self.availability {
            // Leave the unavailable result untouched and write only zero.
            row.offset += self.width as u64;
        } else {
            return Ok(None);
        }
        Ok(Some(row))
    }

    /// The caller resolves WAIT before passing a snapshot here. Non-waiting
    /// reads still write every available result, including after a missing one.
    ///
    /// # Safety
    /// On valid input, data must identify size writable bytes disjoint from
    /// slots and live for this call. The output may be uninitialized.
    pub(crate) unsafe fn write_host(
        self,
        data: *mut c_void,
        size: usize,
        slots: &[Option<u64>],
    ) -> Result {
        self.check_host(data, size)?;
        if slots.len() != self.count as usize {
            return Err(INVALID);
        }
        let mut ready = true;
        for (index, &value) in slots.iter().enumerate() {
            ready &= value.is_some();
            if let Some(row) = self.row(index as u32, value)? {
                let bytes = row.bytes();
                // SAFETY: the checked span covers all writes. No slice or
                // reference is formed over the caller's output or padding.
                unsafe {
                    ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        data.cast::<u8>().add(row.offset as usize),
                        bytes.len(),
                    );
                }
            }
        }
        if ready {
            Ok(())
        } else {
            Err(vk::Result::NOT_READY)
        }
    }
}
