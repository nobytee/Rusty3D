//! The colours of filaments a file only gives numbers for.
//!
//! A painted model says "this triangle is printed with filament 3"; which colour that is stands in the project it was painted in. When
//! the file has it, it is used. A file that was made to be put into a project does not have it, and then nothing in the world can say it
//! but the user: they give each number its colour once, as in a slicer, and it is so for every such file. Until then each number has a
//! colour of its own.
//!
//! The choice is kept in a file of its own, not in a program's settings: the preview, the viewer with a window of its own and the VS Code
//! extension read and write the same one, so a colour is given once and not three times.

use std::path::PathBuf;
use std::sync::RwLock;

static OWN: RwLock<Vec<Option<u32>>> = RwLock::new(Vec::new());

/// First the colours of a usual set (two greys, bone, caramel, red, gold, green, blue, two browns), then six that differ from them.
const USUAL: [u32; 16] = [
    0x757575, 0x9b9ea0, 0xcbc6b8, 0xae835b, 0xbb3d43, 0xe4bd68, 0x3f8e43, 0x0078bf, 0x7d6556, 0x4d3324, 0x8c63c7, 0xe89a35, 0x35b3b0, 0xe583b5, 0xa8cf5b,
    0x2b2f36,
];

/// What a filament is offered besides a colour of the user's own: those most of them are sold in. Three rows of eight, the same in every
/// program.
pub const FILAMENT_COLOURS: [u32; 24] = [
    0xffffff, 0xcbc6b8, 0xc4c8cc, 0x9b9ea0, 0x757575, 0x474d57, 0x111111, 0x4d3324, 0x7d6556, 0xae835b, 0xe4bd68, 0xf7d9c4, 0xf0d44a, 0xf0852d, 0xbb3d43, 0xe83c4b,
    0xe583b5, 0x8c63c7, 0x2850a8, 0x0078bf, 0x35b3b0, 0x3f8e43, 0x5fb04a, 0xa8cf5b,
];

/// Where the colours are kept: `filaments.txt` in `RUSTY3D_DIR` or `RUSTYFILES_CONFIG_DIR` when one of them is set (a copy that is only
/// tried must not change the user's), else in the user's own folder for programs. `extension.js` of the VS Code extension looks for it in
/// the same way.
fn file() -> Option<PathBuf> {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    let dir = var("RUSTY3D_DIR").or_else(|| var("RUSTYFILES_CONFIG_DIR")).or_else(|| {
        let own = if cfg!(windows) { var("APPDATA") } else { var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|h| h.join(".config"))) };
        own.map(|d| d.join("Rusty3D"))
    })?;
    Some(dir.join("filaments.txt"))
}

fn saved() -> String {
    file().and_then(|f| std::fs::read_to_string(f).ok()).unwrap_or_default()
}

/// Takes the colours from the disk, as another of the programs may have changed them. Says whether they were others before. (It asks the
/// disk.)
pub fn read_filaments() -> bool {
    set_filaments(&filaments_from(&saved()))
}

/// Gives filament `n` (from 1) another colour, here and on the disk; `None`: the program's own again.
pub fn save_filament(n: u32, colour: Option<u32>) -> std::io::Result<()> {
    let text = filaments_with(&saved(), n, colour);
    set_filaments(&filaments_from(&text));
    let file = file().ok_or(std::io::ErrorKind::NotFound)?;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // (written beside it first: another program never reads half of it)
    let new = file.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&new, text)?;
    std::fs::rename(&new, &file).inspect_err(|_| {
        let _ = std::fs::remove_file(&new);
    })
}

/// A colour as hue, saturation and brightness, each 0 to 1: the strip and the field a colour is chosen on.
pub fn hsv(colour: u32) -> [f32; 3] {
    let [r, g, b] = [16, 8, 0].map(|s| (colour >> s & 0xff) as f32 / 255.0);
    let (most, least) = (r.max(g).max(b), r.min(g).min(b));
    let d = most - least;
    let hue = if d == 0.0 {
        0.0
    } else if most == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if most == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    [hue / 6.0, if most == 0.0 { 0.0 } else { d / most }, most]
}

pub fn rgb([hue, saturation, brightness]: [f32; 3]) -> u32 {
    let part = |n: f32| {
        let k = (n + hue * 6.0).rem_euclid(6.0);
        let v = brightness - brightness * saturation * k.min(4.0 - k).clamp(0.0, 1.0);
        (v * 255.0).round() as u32
    };
    part(5.0) << 16 | part(3.0) << 8 | part(1.0)
}

/// The colours the user gave the filaments, from the first on (`None`: none for this one). They count for the models read from now on.
/// Says whether they were others before.
pub fn set_filaments(colours: &[Option<u32>]) -> bool {
    let new: Vec<_> = colours.iter().map(|c| c.map(|c| c & 0xff_ffff)).collect();
    let mut own = OWN.write().unwrap_or_else(|e| e.into_inner());
    let other = *own != new;
    *own = new;
    other
}

/// The colour of filament `n`, counted from 1.
pub fn filament(n: u32) -> u32 {
    let i = n.max(1) as usize - 1;
    if let Some(Some(c)) = OWN.read().unwrap_or_else(|e| e.into_inner()).get(i) {
        return *c;
    }
    USUAL.get(i).copied().unwrap_or_else(|| {
        // around the circle of colours in steps that never meet again
        let hue = (i as f32 * 0.618_034).fract() * 6.0;
        let part = |shift: f32| {
            let k = (hue + shift) % 6.0;
            let v = (k - 3.0).abs() - 1.0;
            (90.0 + 130.0 * v.clamp(0.0, 1.0)) as u32
        };
        part(0.0) << 16 | part(4.0) << 8 | part(2.0)
    })
}

/// `#RRGGBB, , #RRGGBB`: how the colours are kept. An empty place is one the user gave none for.
pub fn filaments_from(text: &str) -> Vec<Option<u32>> {
    let one = |t: &str| {
        let hex = t.trim().trim_start_matches('#');
        (hex.len() == 6).then(|| u32::from_str_radix(hex, 16).ok()).flatten()
    };
    let mut all: Vec<Option<u32>> = text.split(',').take(256).map(one).collect();
    while all.last() == Some(&None) {
        all.pop();
    }
    all
}

/// The same back, with filament `n` (from 1) in another colour; `None`: the program's own again.
pub fn filaments_with(text: &str, n: u32, colour: Option<u32>) -> String {
    let mut all = filaments_from(text);
    let i = n.clamp(1, 256) as usize - 1;
    all.resize(all.len().max(i + 1), None);
    all[i] = colour;
    while all.last() == Some(&None) {
        all.pop();
    }
    all.iter().map(|c| c.map_or(String::new(), |c| format!("#{:06X}", c & 0xff_ffff))).collect::<Vec<_>>().join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_colour_is_the_same_after_the_strip_and_the_field() {
        for c in FILAMENT_COLOURS.into_iter().chain([0, 0xff0000, 0x00ff00, 0x0000ff, 0xffff00, 0xff00ff, 0x00ffff, 0x010203]) {
            assert_eq!(rgb(hsv(c)), c, "{c:06x}");
        }
        assert_eq!((rgb([0.0, 1.0, 1.0]), rgb([1.0, 1.0, 1.0]), rgb([1.0 / 3.0, 1.0, 1.0])), (0xff0000, 0xff0000, 0x00ff00));
    }

    #[test]
    fn every_number_has_a_colour_and_the_users_goes_first() {
        let all: std::collections::HashSet<u32> = (1..=48).map(filament).collect();
        assert!(all.len() == 48 && all.iter().all(|c| *c <= 0xff_ffff));
        let t = filaments_with("", 60, Some(0x12ab34));
        assert_eq!(t, format!("{}#12AB34", ",".repeat(59)));
        // (a number no other test asks for: they run side by side)
        assert!(set_filaments(&filaments_from(&t)) && !set_filaments(&filaments_from(&t)));
        assert_eq!((filament(60), filament(1)), (0x12ab34, USUAL[0]));
        set_filaments(&[]);
        assert_eq!(filaments_from("#FF0000, nonsense,00ff00,,"), [Some(0xff0000), None, Some(0x00ff00)]);
        assert_eq!(filaments_with("#FF0000,,#00FF00", 3, None), "#FF0000");
    }
}
