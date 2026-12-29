//! Bodies as USD and Alembic keep them: a list of points, how many corners each face has, and the corners of all faces one after the other.

use rayon::prelude::*;

use crate::near::Near;
use crate::paint::{Canvas, Picture, Run, Skin};
use crate::space::{HERE, Place, V, put};
use crate::{Error, PLAIN, going};

/// What a list of colours or picture places has one entry for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Per {
    Body,
    Face,
    Point,
    Corner,
}

pub struct Spread<T> {
    pub all: Vec<T>,
    /// Which of them each place has; empty: one after the other.
    pub order: Vec<i32>,
    pub per: Per,
}

impl<T: Copy> Spread<T> {
    #[inline(always)]
    fn at(&self, face: usize, point: usize, corner: usize) -> Option<T> {
        let i = match self.per {
            Per::Body => 0,
            Per::Face => face,
            Per::Point => point,
            Per::Corner => corner,
        };
        let i = if self.order.is_empty() { i } else { usize::try_from(*self.order.get(i)?).ok()? };
        self.all.get(i).copied()
    }
}

#[derive(Clone)]
pub struct Look {
    pub colour: u32,
    pub picture: Option<Picture>,
}

impl Look {
    pub const NONE: Look = Look { colour: PLAIN, picture: None };
}

/// Not drawn at all, in [`Cage::which`].
pub const HOLE: u16 = u16::MAX;

pub struct Cage<'a> {
    pub points: &'a [V],
    pub counts: &'a [i32],
    pub corners: &'a [i32],
    pub looks: &'a [Look],
    /// Which of the looks each face has; empty: all have the first.
    pub which: &'a [u16],
    pub colours: Option<Spread<u32>>,
    pub uv: Option<Spread<[f32; 2]>>,
}

impl Cage<'_> {
    pub fn lay(&self, place: &Place, canvas: &mut Canvas, near: &Near) -> Result<(), Error> {
        const RUN: usize = 1 << 12;
        near.go_on()?;
        let cancel = near.cancel;
        let placed: Vec<V>;
        let points = if *place == HERE {
            self.points
        } else {
            placed = self.points.par_iter().with_min_len(RUN).map(|p| put(place, *p)).collect();
            &placed
        };
        let corners = self.corners;
        let point = |i: usize| usize::try_from(*corners.get(i)?).ok().and_then(|i| points.get(i)).copied();
        let first = self.looks.first().unwrap_or(&Look::NONE);
        let pictures = self.uv.is_some() && self.looks.iter().any(|l| l.picture.is_some());
        let plain = self.which.is_empty() && self.colours.is_none() && !pictures;
        let same = self.counts.first().copied().filter(|n| matches!(n, 3 | 4) && self.counts.par_iter().with_min_len(1 << 14).all(|c| c == n));
        if plain && same == Some(3) {
            return canvas.many(self.counts.len().min(corners.len() / 3), first.colour, |t| Some([point(t * 3)?, point(t * 3 + 1)?, point(t * 3 + 2)?]));
        }
        let mut starts = Vec::with_capacity(self.counts.len() / RUN + 1);
        let mut all = 0usize;
        for run in self.counts.chunks(RUN) {
            starts.push(all);
            all += run.iter().map(|n| usize::try_from(*n).unwrap_or(0)).sum::<usize>();
        }
        if all.saturating_sub(self.counts.len()) / 2 > canvas.room() {
            return Err(Error::TooBig);
        }
        let runs: Vec<Run> = self
            .counts
            .par_chunks(RUN)
            .zip(starts)
            .enumerate()
            .map(|(r, (counts, mut from))| {
                let mut run = Run::default();
                let (mut at, mut uv, mut own) = (Vec::new(), Vec::new(), Vec::new());
                if going(cancel).is_err() {
                    return run;
                }
                run.reserve(counts.len() * 2);
                for (i, n) in counts.iter().enumerate() {
                    let (face, n) = (r * RUN + i, usize::try_from(*n).unwrap_or(0));
                    let begin = from;
                    from += n;
                    let which = self.which.get(face).copied().unwrap_or(0);
                    if n < 3 || from > corners.len() || which == HOLE {
                        continue;
                    }
                    at.clear();
                    at.extend((begin..from).map_while(point));
                    if at.len() < n {
                        continue;
                    }
                    let look = self.looks.get(which as usize).unwrap_or(&Look::NONE);
                    let mut skin = Skin::plain(look.colour);
                    if let (Some(picture), Some(on)) = (&look.picture, &self.uv) {
                        uv.clear();
                        uv.extend((begin..from).map(|c| on.at(face, corners[c] as usize, c).unwrap_or_default()));
                        skin.picture = Some((picture, &uv));
                    } else if let Some(colours) = &self.colours {
                        own.clear();
                        own.extend((begin..from).map(|c| colours.at(face, corners[c] as usize, c).unwrap_or(PLAIN)));
                        skin.corners = Some(&own);
                    }
                    run.face(&at, skin);
                }
                run
            })
            .collect();
        near.go_on()?;
        canvas.runs(runs)
    }
}

/// Numbers in threes as points.
pub fn threes(all: &[f32]) -> Vec<V> {
    all.par_chunks_exact(3).with_min_len(1 << 14).map(|p| [p[0], p[1], p[2]]).collect()
}

/// The light a surface gives back is kept as an amount; a screen takes how bright it looks.
pub fn seen(c: [f32; 3]) -> u32 {
    crate::paint::rgb_of(c.map(|v| if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }))
}
