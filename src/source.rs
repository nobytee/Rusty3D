//! What is written in a model's file, for who wants to read it instead of seeing it. Most formats are text, or bytes that say nothing to
//! anybody; a few are text in a package, and that text is taken out here.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use memchr::{memchr, memchr_iter, memmem};
use zip::ZipArchive;

use crate::gcode;

/// The most that is unpacked. A longer text ends there.
pub const MOST: u64 = 256 << 20;

#[derive(Debug, PartialEq)]
pub enum Source {
    /// The file itself is the text.
    File,
    /// The text that was packed in it.
    Text(Vec<u8>),
    /// No text at all.
    Binary,
}

/// (It reads the file, and unpacks up to [`MOST`]: not on the interface thread.)
pub fn source(path: &Path) -> std::io::Result<Source> {
    Ok(source_of(&crate::ext_of(path), std::fs::File::open(path)?))
}

/// The same of a file that is not on a disk. (`ext` in lower case)
pub fn source_of(ext: &str, mut file: impl Read + Seek) -> Source {
    let mut head = Vec::new();
    let _ = file.by_ref().take(4096).read_to_end(&mut head);
    let again = |file: &mut dyn Seek| file.seek(SeekFrom::Start(0)).is_ok();
    let packed = match ext {
        "3mf" | "amf" if head.starts_with(b"PK\x03\x04") => again(&mut file).then(|| in_zip(file)).flatten(),
        "bgcode" | "gcode" | "gco" | "g" if head.starts_with(b"GCDE") => {
            let mut data = Vec::new();
            (again(&mut file) && file.take(MOST).read_to_end(&mut data).is_ok()).then(|| gcode::text(&data)).flatten()
        }
        "glb" | "gltf" if head.starts_with(b"glTF") => again(&mut file).then(|| in_glb(file)).flatten(),
        _ => None,
    };
    match packed {
        Some(t) => Source::Text(in_lines(t)),
        // (two zeros side by side are in no text, also not in one of two bytes a letter)
        None if head.windows(2).any(|w| w == [0, 0]) || loose(&head) => Source::Binary,
        None => Source::File,
    }
}

/// Whether more than a few of the bytes are ones no text has.
fn loose(head: &[u8]) -> bool {
    let wide = head.starts_with(&[0xff, 0xfe]) || head.starts_with(&[0xfe, 0xff]);
    !wide && head.iter().filter(|b| **b < 0x20 && !matches!(**b, b'\t' | b'\n' | b'\r' | 0x0c)).count() * 50 > head.len()
}

/// The largest model of the package; of one that has only finished plates in it, the first of these.
fn in_zip(file: impl Read + Seek) -> Option<Vec<u8>> {
    let mut zip = ZipArchive::new(file).ok()?;
    let (mut model, mut plate): (Option<(u64, usize)>, Option<(String, usize)>) = (None, None);
    for i in 0..zip.len() {
        let Ok(f) = zip.by_index_raw(i) else { continue };
        let Ok(name) = f.name().map(|n| n.to_ascii_lowercase()) else { continue };
        if (name.ends_with(".model") || name.ends_with(".amf") || name.ends_with(".xml") && !name.starts_with('[')) && model.is_none_or(|(size, _)| f.size() > size) {
            model = Some((f.size(), i));
        } else if name.ends_with(".gcode") && plate.as_ref().is_none_or(|(n, _)| (name.len(), &name) < (n.len(), n)) {
            plate = Some((name, i));
        }
    }
    let mut read = |i: usize| {
        let mut out = Vec::new();
        // (what can be read of a broken one is shown)
        let _ = zip.by_index(i).ok()?.take(MOST).read_to_end(&mut out);
        Some(out)
    };
    let text = model.and_then(|(_, i)| read(i));
    match plate {
        Some((_, i)) if text.as_ref().is_none_or(|t| memmem::find(t, b"triangle ").is_none()) => read(i),
        _ => text,
    }
}

/// The scene's description in a packed glTF, spread over lines; what follows it are bare numbers.
fn in_glb(mut file: impl Read) -> Option<Vec<u8>> {
    let mut head = [0; 20];
    file.read_exact(&mut head).ok()?;
    let len = u32::from_le_bytes(head[12..16].try_into().ok()?) as u64;
    let mut text = Vec::new();
    file.take(len.min(MOST)).read_to_end(&mut text).ok()?;
    if text.len() > 16 << 20 {
        return Some(text);
    }
    let read = serde_json::from_slice::<serde_json::Value>(&text).ok().and_then(|v| serde_json::to_vec_pretty(&v).ok());
    read.or(Some(text))
}

/// XML without line ends, as programs write it, gets one before each tag: nobody can read a line of a hundred megabytes.
fn in_lines(text: Vec<u8>) -> Vec<u8> {
    if memchr(b'<', &text[..text.len().min(256)]).is_none() || text.len() < 4096 || memchr_iter(b'\n', &text).count() * 1000 > text.len() {
        return text;
    }
    let mut out = Vec::with_capacity(text.len() + text.len() / 16);
    let mut from = 0;
    for i in memmem::find_iter(&text, b"><") {
        out.extend_from_slice(&text[from..=i]);
        out.push(b'\n');
        from = i + 1;
    }
    out.extend_from_slice(&text[from..]);
    out
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use super::*;

    fn of(ext: &str, data: &[u8]) -> Source {
        source_of(ext, Cursor::new(data))
    }

    fn zip(parts: &[(&str, &[u8])]) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (n, d) in parts {
            z.start_file(*n, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(d).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn text_is_the_file_and_bytes_are_none() {
        for t in ["solid a\n facet", "v 0 0 0\r\nf 1 2 3", "ISO-10303-21;\n", "G28 ; über alles\n", ""] {
            assert_eq!(of("obj", t.as_bytes()), Source::File, "{t}");
        }
        assert_eq!(of("obj", b"\xff\xfev\0 \x000\0"), Source::File);
        assert_eq!(of("stl", &[7; 84]), Source::Binary);
        assert_eq!(of("fbx", b"Kaydara FBX Binary  \0\x1a\0\0\0"), Source::Binary);
        assert_eq!(of("blend", b"\x1f\x8b\x08\0\0\0\0\0\x02\x03"), Source::Binary);
        // a package that is none
        assert_eq!(of("3mf", b"PK\x03\x04\0\0\0\0\0\0"), Source::Binary);
    }

    #[test]
    fn the_text_in_a_package() {
        let big = format!("<model>{}</model>", "<triangle v1=\"0\"/>".repeat(400));
        let file = zip(&[("[Content_Types].xml", &[b'x'; 9999]), ("3D/3dmodel.model", b"<model/>"), ("3D/Objects/a.model", big.as_bytes()), ("Metadata/plate_1.gcode", b"G1")]);
        let Source::Text(t) = of("3mf", &file) else { panic!() };
        assert!(t.starts_with(b"<model>\n<triangle v1=\"0\"/>\n<tri") && t.iter().filter(|b| **b != b'\n').eq(big.as_bytes().iter()));
        // only finished plates: the first
        let file = zip(&[("3D/3dmodel.model", b"<model/>"), ("Metadata/plate_10.gcode", b"G10"), ("Metadata/plate_2.gcode", b"G2")]);
        assert_eq!(of("3mf", &file), Source::Text(b"G2".to_vec()));
        let mut glb = b"glTF\x02\0\0\0\0\0\0\0\x08\0\0\0JSON".to_vec();
        glb.extend(b"{\"a\":1} \0\0\0");
        assert_eq!(of("glb", &glb), Source::Text(b"{\n  \"a\": 1\n}".to_vec()));
    }
}
