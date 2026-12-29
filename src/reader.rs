//! Numbers from a binary file, one after the other, the lowest byte first.

/// Goes through a binary file from the beginning on, or from where it is told. `None`: there is no more.
pub struct Reader<'a> {
    pub d: &'a [u8],
    pub at: usize,
}

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let out = self.d.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(out)
    }

    pub fn long(&mut self) -> Option<u64> {
        self.take(8).map(|b| u64::from_le_bytes(b.try_into().unwrap_or_default()))
    }

    pub fn size(&mut self) -> Option<usize> {
        usize::try_from(self.long()?).ok()
    }

    pub fn whole(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn double(&mut self) -> Option<f64> {
        self.long().map(f64::from_bits)
    }

    /// A text behind its length.
    pub fn text(&mut self) -> Option<&'a [u8]> {
        let n = self.whole()? as usize;
        self.take(n)
    }
}
