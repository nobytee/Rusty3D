//! Unpacks LZ4 blocks: what binary USD files and OpenVDB (inside Blosc) are packed with. (Of our own for the same reason as `zstd.rs`.)

/// Appends what is in `data` to `out`, which gets `size` bytes more at most. `None`: it is broken, or there is more.
pub fn unpack(data: &[u8], size: usize, out: &mut Vec<u8>) -> Option<()> {
    let end = out.len().checked_add(size)?;
    let begin = out.len();
    let mut at = 0;
    let long = |at: &mut usize, first: usize| {
        let mut n = first;
        if first == 15 {
            loop {
                let b = *data.get(*at)?;
                *at += 1;
                n += b as usize;
                if b < 255 {
                    break;
                }
            }
        }
        Some(n)
    };
    while at < data.len() {
        let token = data[at] as usize;
        at += 1;
        let n = long(&mut at, token >> 4)?;
        let letters = data.get(at..at.checked_add(n)?)?;
        if n > end - out.len() {
            return None;
        }
        out.extend_from_slice(letters);
        at += n;
        if at == data.len() {
            break;
        }
        let back = data.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize)?;
        at += 2;
        let n = long(&mut at, token & 15)? + 4;
        if back == 0 || back > out.len() - begin || n > end - out.len() {
            return None;
        }
        let mut left = n;
        // (what it copies may reach into what it makes: then the piece there is becomes longer each time)
        while left > 0 {
            let from = out.len() - back;
            let some = left.min(back);
            out.extend_from_within(from..from + some);
            left -= some;
        }
    }
    Some(())
}

/// Letters only, for the tests of what is packed with it.
#[cfg(test)]
pub fn pack(data: &[u8]) -> Vec<u8> {
    let mut out = vec![(data.len().min(15) << 4) as u8];
    if data.len() >= 15 {
        let mut left = data.len() - 15;
        while left >= 255 {
            out.push(255);
            left -= 255;
        }
        out.push(left as u8);
    }
    out.extend(data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_and_copies() {
        let open = |d: &[u8], n| {
            let mut out = b"x".to_vec();
            unpack(d, n, &mut out).map(|_| out[1..].to_vec())
        };
        // "abc", then nine from three back, then "de"
        let d = [0x35, b'a', b'b', b'c', 3, 0, 0x20, b'd', b'e'];
        assert_eq!(open(&d, 14).unwrap(), b"abcabcabcabcde");
        assert!(open(&d, 13).is_none() && open(&d[..5], 14).is_none());
        assert!(open(&[0x10, b'a', 2, 0], 9).is_none(), "from before the beginning");
        for n in [0, 14, 15, 269, 270, 5000] {
            let all: Vec<u8> = (0..n).map(|i| (i * 7) as u8).collect();
            assert_eq!(open(&pack(&all), n).unwrap(), all);
        }
    }
}
