//! Draws a model into a picture and says how long each step took: `shot <file> [size] [out.png]`.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use rf_mesh::{Camera, Kind, Quality, glimpse, load, render};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a file");
    let size: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1000);
    let t = Instant::now();
    if let Some(m) = glimpse(path.as_ref(), &AtomicBool::new(false)) {
        let read = t.elapsed();
        std::hint::black_box(render(&m, &Camera::framed(&m, size, size), size, size, Quality::Fine));
        println!("glimpse: {read:.1?}, on the screen {:.1?}", t.elapsed());
    }
    let t = Instant::now();
    let mesh = load(path.as_ref(), u64::MAX, &AtomicBool::new(false)).unwrap();
    println!("read: {:.1} ms, {} {:?}, size {:?}", t.elapsed().as_secs_f64() * 1e3, mesh.count, mesh.kind(), mesh.size());
    let t = Instant::now();
    if mesh.polish(&AtomicBool::new(false)) {
        println!("rounded: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    let t = Instant::now();
    let mut cam = Camera::framed(&mesh, size, size);
    println!("frame: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    for q in [Quality::Fast, Quality::Fine] {
        let mut best = f64::MAX;
        for i in 0..7 {
            let mut c = cam;
            c.orbit(i as f32 * 0.1, 0.0);
            let t = Instant::now();
            std::hint::black_box(render(&mesh, &c, size, size, q));
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        println!("{q:?} at {size}x{size}: {best:.1} ms");
    }
    if mesh.kind() == Kind::Triangles {
        let t = Instant::now();
        let coarse = mesh.coarse();
        println!("coarse: {} triangles in {:.1} ms", coarse.tris.len(), t.elapsed().as_secs_f64() * 1e3);
        let best = (0..7).map(|i| {
            let mut c = cam;
            c.orbit(i as f32 * 0.1, 0.0);
            let t = Instant::now();
            std::hint::black_box(render(&coarse, &c, size, size, Quality::Fast));
            t.elapsed().as_secs_f64() * 1e3
        });
        println!("coarse, Fast: {:.1} ms", best.fold(f64::MAX, f64::min));
    }
    if let Some(out) = args.next() {
        cam.up = mesh.up;
        let mut p = render(&mesh, &cam, size, size, Quality::Fine);
        p.data.chunks_exact_mut(4).for_each(|c| c.swap(0, 2));
        image::save_buffer(out, &p.data, size, size, image::ColorType::Rgba8).unwrap();
    }
}
