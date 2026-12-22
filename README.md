# rf-mesh

Reads 3D models and draws them on the CPU, for the 3D preview of rustyfiles, the viewer with a window of its own and the extension for
VS Code. It knows nothing of any of them: no window, no graphics card, no settings of theirs.

It reads STL, OBJ, 3MF (with painted colours), PLY, OFF, AMF, glTF and GLB, DAE, 3DS, FBX, STEP, Blender files and G-code (text and
`.bgcode`). It runs on Windows and Linux; for macOS and WebAssembly it is known to compile, and the extension uses it as WebAssembly.

```rust
let stop = std::sync::atomic::AtomicBool::new(false); // set to true, it gives up at once
let mesh = rf_mesh::load("part.3mf".as_ref(), rf_mesh::MAX_FILE, &stop)?;
let camera = rf_mesh::Camera::framed(&mesh, 800, 600);
let picture = rf_mesh::render(&mesh, &camera, 800, 600, rf_mesh::Quality::Fine);
```

The colours the user gave the filaments (`src/filament.rs`) are in one file for every program: `%APPDATA%\Rusty3D\filaments.txt`, on Linux
and macOS `~/.config/Rusty3D/filaments.txt`. `RUSTY3D_DIR` names another folder, for tests.

## Who uses it

By a path, so the folders have to lie beside each other:

- `../rustyfiles`: `rf-mesh` in the `[workspace.dependencies]` of its `Cargo.toml`
- `../standalone`
- `../vscode/reader`

After a change here the tests of all of them are worth a run, as they are built with it.

## Trying it

```
cargo test
cargo run --release --example shot -- part.3mf 1000 out.pam
```

The second one draws a file into a picture and says how long each step took.
