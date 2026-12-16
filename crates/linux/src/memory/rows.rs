//! A tightly packed image updates one pitched rectangle in one CPU lease.
//! No prefix is published to a second reader between successive rows.
use super::{Buffer, invalid, io};

struct Rows<'a> {
    data: &'a [u8],
    width: usize,
    stride: usize,
    span: usize,
}

impl<'a> Rows<'a> {
    fn new(stride: u32, width: u32, data: &'a [u8]) -> io::Result<Self> {
        let (width, stride) = (width as usize, stride as usize);
        if width == 0 || width > stride || !data.len().is_multiple_of(width) {
            return Err(invalid("invalid texture transfer pitch or row count"));
        }
        let height = data.len() / width;
        let span = if height == 0 {
            0
        } else {
            (height - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(width))
                .filter(|&n| n <= u32::MAX as usize && n <= isize::MAX as usize)
                .ok_or_else(|| invalid("texture destination span overflow"))?
        };
        Ok(Self {
            data,
            width,
            stride,
            span,
        })
    }

    /// # Safety
    /// The caller holds the exclusive mapping of at least span bytes.
    /// The input cannot alias this mutable CPU mapping.
    unsafe fn copy(&self, ptr: *mut u8) {
        // Copy adjacent rows together. Never read or write row padding.
        if self.width == self.stride {
            // SAFETY: span equals the length of the packed input.
            unsafe { std::ptr::copy_nonoverlapping(self.data.as_ptr(), ptr, self.span) };
        } else {
            for (n, row) in self.data.chunks_exact(self.width).enumerate() {
                // SAFETY: the last row ends exactly at the checked span.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        ptr.add(n * self.stride),
                        self.width,
                    )
                };
            }
        }
    }
}

impl Buffer {
    /// Update packed rows at a byte offset. One WAIT_BO and one pair of
    /// cache operations cover the entire range including the final row.
    pub fn write_rows(
        &self,
        offset: u64,
        stride: u32,
        row_bytes: u32,
        data: &[u8],
    ) -> io::Result<()> {
        let rows = Rows::new(stride, row_bytes, data)?;
        self.access(offset, rows.span, true, None, |ptr| {
            // SAFETY: access validates the whole span and keeps the
            // mapping and image writer live through the last byte.
            unsafe { rows.copy(ptr) }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_touched_bytes_change_even_with_no_padding_after_the_last_row() {
        for height in [0, 1, 2, 3, 37] {
            for width in [1, 4, 7, 16, 91] {
                let data: Vec<u8> = (0..width * height).map(|i| (i * 7) as u8).collect();
                for stride in [width, width + 1, width + 64, 4096] {
                    let rows = Rows::new(stride, width, &data).unwrap();
                    let mut dest = vec![0xac; rows.span + 2];
                    let mut expected = dest.clone();
                    for (i, &byte) in data.iter().enumerate() {
                        expected[1 + (i / width as usize) * stride as usize + i % width as usize] =
                            byte;
                    }
                    // SAFETY: one checked span between two guard bytes.
                    unsafe { rows.copy(dest[1..].as_mut_ptr()) };
                    assert_eq!(expected, dest);
                }
            }
        }
    }

    #[test]
    fn validate_all_rows_before_attempting_an_image_write() {
        for (pitch, row, data) in [(8, 9, 9), (8, 0, 0), (8, 4, 9), (u32::MAX, 1, 2)] {
            assert!(Rows::new(pitch, row, &vec![0u8; data]).is_err());
        }
        let device = crate::submit::faults::fixture();
        let bo = Buffer::retirement_fixture(&device);
        assert!(bo.write_rows(bo.size() - 1, 64, 1, &[0u8; 2]).is_err());
        assert!(bo.write_rows(u64::MAX, 64, 1, &[1]).is_err());
        assert!(bo.write_rows(bo.size(), 64, 8, &[]).is_ok());
        assert!(!bo.image_failed());
        drop(bo.image_read().unwrap());
    }
}
