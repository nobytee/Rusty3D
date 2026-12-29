//! When which picture of a model is drawn, so that it follows the hand and is a fine one at rest: the same in every program that shows
//! one. (No clock and no thread in here: the caller says how long the model has not moved.)

use std::time::Duration;

use crate::{Camera, Quality};

/// How long after the last movement the smooth picture is drawn.
pub const REST: Duration = Duration::from_millis(140);
/// A model whose smooth picture takes no longer than this is drawn smooth while it moves, too.
pub const SMOOTH_WHILE_MOVING: Duration = Duration::from_millis(10);
/// A model that takes longer than this, and has this many triangles, turns as its coarse stand-in (`Mesh::coarse`), or it would miss
/// frames of the screen; at rest it is always drawn whole.
pub const SLOW: Duration = Duration::from_millis(14);
pub const MANY: usize = 300_000;
/// From this many on the stand-in is made first, and is the first picture: the whole takes some tenths of a second to draw.
pub const HUGE: usize = 3_000_000;
/// A model of up to this many triangles is rounded (`Mesh::polish`) before its first picture: that takes a few milliseconds. A larger
/// one is shown first and rounded behind it.
pub const ROUND_FIRST: usize = 200_000;

/// What a picture was, or is to be, drawn from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub camera: Camera,
    pub size: (u32, u32),
    pub quality: Quality,
    /// From all triangles, not from the stand-in.
    pub whole: bool,
}

#[derive(Debug, PartialEq)]
pub enum Next {
    Draw(Shot),
    /// The smooth picture is due in this time, unless the model moves again.
    Wait(Duration),
    Done,
}

/// The models there are to draw from.
#[derive(Clone, Copy)]
pub struct Have {
    pub whole: bool,
    /// A rough look or the coarse stand-in.
    pub rough: bool,
    /// What the last smooth picture of the whole took.
    pub cost: Option<Duration>,
}

/// What to draw next: `shown` is on the screen, `still` is how long the model has not moved.
pub fn next_shot(shown: Option<Shot>, camera: Camera, size: (u32, u32), still: Duration, have: Have) -> Next {
    let current = shown.filter(|s| s.camera == camera && s.size == size);
    let best = Shot { camera, size, quality: Quality::Fine, whole: have.whole };
    if current.is_some_and(|s| s.quality == Quality::Fine && (s.whole || !have.whole)) {
        return Next::Done;
    }
    if have.whole && have.cost.is_some_and(|c| c <= SMOOTH_WHILE_MOVING) {
        return Next::Draw(best);
    }
    let resting = still >= REST || shown.is_none();
    if current.is_some() {
        return if resting { Next::Draw(best) } else { Next::Wait(REST - still) };
    }
    // something at once, the best one after it
    let whole = have.whole && !(have.rough && have.cost.is_none_or(|c| c > SLOW));
    Next::Draw(Shot { quality: if resting { Quality::Fine } else { Quality::Fast }, whole, ..best })
}

/// A length with four digits that count: `12.5`, `0.0375`, `1234`. The file does not say its unit.
pub fn length(v: f32) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let places = (3 - v.abs().log10().floor() as i32).clamp(0, 6) as usize;
    let s = format!("{v:.places$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// 1234567 as `1 234 567` (narrow spaces: a dot or a comma means something else in half of the languages).
pub fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push('\u{202f}');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Up;

    #[test]
    fn a_moving_model_is_drawn_fast_and_smooth_once_it_rests() {
        let (cam, size) = (Camera::new(Up::Z), (800, 600));
        let shot = |quality| Shot { camera: cam, size, quality, whole: true };
        let ms = Duration::from_millis;
        let have = |cost: u64| Have { whole: true, rough: false, cost: Some(ms(cost)) };
        // the first picture is the smooth one at once
        assert_eq!(next_shot(None, cam, size, ms(0), Have { cost: None, ..have(0) }), Next::Draw(shot(Quality::Fine)));
        let mut turned = cam;
        turned.orbit(0.1, 0.0);
        let after = |camera, quality| Next::Draw(Shot { camera, ..shot(quality) });
        assert_eq!(next_shot(Some(shot(Quality::Fine)), turned, size, ms(5), have(60)), after(turned, Quality::Fast));
        assert_eq!(next_shot(Some(shot(Quality::Fast)), cam, size, ms(40), have(60)), Next::Wait(REST - ms(40)));
        assert_eq!(next_shot(Some(shot(Quality::Fast)), cam, size, REST, have(60)), Next::Draw(shot(Quality::Fine)));
        assert_eq!(next_shot(Some(shot(Quality::Fine)), cam, size, REST, have(60)), Next::Done);
        // one that is quick to draw is smooth all along
        assert_eq!(next_shot(Some(shot(Quality::Fine)), turned, size, ms(5), have(4)), after(turned, Quality::Fine));
        // a window of another size asks for another picture
        assert_ne!(next_shot(Some(shot(Quality::Fine)), cam, (801, 600), REST, have(60)), Next::Done);
    }

    #[test]
    fn a_large_model_is_shown_roughly_first_and_turns_as_its_stand_in() {
        let (cam, size) = (Camera::new(Up::Z), (800, 600));
        let shot = |quality, whole| Shot { camera: cam, size, quality, whole };
        let ms = Duration::from_millis;
        let (glimpse, both) = (Have { whole: false, rough: true, cost: None }, Have { whole: true, rough: true, cost: None });
        // before the file is read: the rough one, and nothing after it until the whole is there
        assert_eq!(next_shot(None, cam, size, ms(0), glimpse), Next::Draw(shot(Quality::Fine, false)));
        assert_eq!(next_shot(Some(shot(Quality::Fine, false)), cam, size, REST, glimpse), Next::Done);
        assert_eq!(next_shot(Some(shot(Quality::Fine, false)), cam, size, REST, both), Next::Draw(shot(Quality::Fine, true)));
        let mut turned = cam;
        turned.orbit(0.1, 0.0);
        let after = |quality, whole| Next::Draw(Shot { camera: turned, ..shot(quality, whole) });
        for cost in [None, Some(ms(400))] {
            assert_eq!(next_shot(Some(shot(Quality::Fine, true)), turned, size, ms(5), Have { cost, ..both }), after(Quality::Fast, false));
        }
        // (one that turned out to be quick enough moves whole)
        assert_eq!(next_shot(Some(shot(Quality::Fine, true)), turned, size, ms(5), Have { cost: Some(ms(12)), ..both }), after(Quality::Fast, true));
        // a kept picture of the whole is as good as it gets while the file is not read
        assert_eq!(next_shot(Some(shot(Quality::Fine, true)), cam, size, REST, glimpse), Next::Done);
    }

    #[test]
    fn lengths_and_counts_are_short() {
        for (v, s) in [(0.0, "0"), (12.5, "12.5"), (100.0, "100"), (1234.4, "1234"), (0.0375, "0.0375"), (25.396, "25.4"), (90210.0, "90210")] {
            assert_eq!(length(v), s);
        }
        assert_eq!(grouped(7), "7");
        assert_eq!(grouped(1234567), "1\u{202f}234\u{202f}567");
    }
}
