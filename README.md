# Rusty3D

[![CI](https://github.com/nobytee/Rusty3D/actions/workflows/ci.yml/badge.svg)](https://github.com/nobytee/Rusty3D/actions/workflows/ci.yml)

The crate `rf-mesh`: reads 3D models and draws them on the CPU. Written in Rust for file previews: 13 kinds of files, no graphics card, no window, no `unsafe`.

![A gear from a 3MF file, a coloured knot from a PLY file and a half printed vase from G-code, all drawn by rf-mesh](docs/models.png)

- **Colours included.** Materials, textures, colours at the corners, and what was painted in Bambu Studio, OrcaSlicer or PrusaSlicer.
- **Fast enough to turn by hand.** The vase above, 181,000 triangles of G-code, is read in 7 ms and drawn in 16 ms (640 × 640, smooth
  edges, on a PC with 16 threads).
- **Stops at once.** Reading and drawing can be cancelled at any time, so a click on the next file gives the memory back.
- **Leaves the interface alone.** The work runs on threads of its own and never on all cores.
- **The same picture everywhere.** It needs no graphics driver, and the picture does not depend on the number of cores.

## Formats

| Files | What is read | What is not |
|---|---|---|
| STL | binary and text | |
| OBJ | with MTL materials and textures, or a colour at each point | |
| 3MF | materials, colours, textures, assemblies, filaments and painted spots of the slicers | projects saved only as sliced plates show the finished plates |
| PLY | text and binary, colours at the points or faces | point clouds without faces |
| OFF, AMF | colours; AMF also zipped | colours AMF gives as a formula |
| glTF, GLB | version 2, materials and textures | files packed with Draco or meshopt, version 1 |
| DAE, 3DS | materials and textures | |
| FBX | binary and text, materials and textures | |
| STEP | solids, curved faces, assemblies, colours | |
| Blender (`.blend`) | versions 2.4 to 5, materials, mirror, array and smoothing | other modifiers, geometry nodes, curves, texts |
| G-code | `.gcode`, `.gco`, `.g`, `.nc`, `.ngc` and Prusa's `.bgcode`; the colours of the filaments or of the parts of a print | |

Models are drawn solid and with flat shading. There is no transparency, no animation and no light to set.

## Using it

It is not on crates.io. Add it from this repository:

```sh
cargo add --git https://github.com/nobytee/Rusty3D rf-mesh
```

```rust,no_run
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), rf_mesh::Error> {
    let stop = AtomicBool::new(false); // set it from another thread and the reading ends
    let mesh = rf_mesh::load("part.3mf".as_ref(), rf_mesh::MAX_FILE, &stop)?;

    let mut camera = rf_mesh::Camera::framed(&mesh, 800, 600);
    camera.orbit(0.1, 0.0);

    let picture = rf_mesh::render(&mesh, &camera, 800, 600, rf_mesh::Quality::Fine);
    assert_eq!(picture.data.len(), 800 * 600 * 4); // BGRA, top row first
    Ok(())
}
```

Both calls block, so make them on a thread of your own and not on the one of the interface.

| | |
|---|---|
| `handles`, `is_mesh` | whether a file is a model, by its name and by its first bytes |
| `load`, `Mesh::from_bytes`, `Mesh::with` | read a model from the disk or from memory |
| `glimpse` | a rough look at a very large STL while the whole is read |
| `saved_picture` | the small picture a slicer or Blender left in the file |
| `render`, `render_until`, `Camera` | draw it, turn it, zoom it |
| `source` | the text in a file, also of a packed one |
| `pace` | when to draw a quick picture and when a fine one, for a viewer that is turned by hand |

`cargo doc --open` shows all of it.

### Colours of the filaments

Some painted 3MF and G-code files say only "filament 3" and not which colour that is. Each number then has a colour of its own, until the
user gives it another with `save_filament`. That choice is kept in one file, so all programs that use this crate share it:
`%APPDATA%\Rusty3D\filaments.txt` on Windows, `~/.config/Rusty3D/filaments.txt` elsewhere. The environment variable `RUSTY3D_DIR` names
another folder. Nothing else is ever written.

## Trying it

```sh
cargo run --release --example shot -- part.3mf 1000 part.png
```

draws a model into a picture and says how long each step took. `cargo test` runs the tests; they need a C compiler, as they check the
unpacking of Zstandard against the original library. The crate itself needs none.

## Where it runs

Rust 1.89 or newer. Windows and Linux on x86-64 are tested and give the same picture, byte for byte. It is also built for WebAssembly.
macOS and ARM64 compile.

## Files you did not make

A preview opens whatever is clicked on, so the reader expects broken and hostile files: it has no `unsafe` code, limits how much is
unpacked, and takes the files a model names only from the model's own folder, a `textures` folder in it or one beside it. It never
opens a network path that stands in a model. If a file makes it crash or hang, please open an issue; attach the file only if you may
share it.

## Contributing

Issues and pull requests are welcome. Please run `cargo test`, and leave the lines as they are: the code is not formatted with `rustfmt`.

## License

[MIT](LICENSE)
