//! USD as text: the tree of things in it. The numbers stay where they are until somebody asks for them.

use std::ops::Range;

use crate::usd::{Drawn, Prim, Property, Reference, Tree, Value};
use crate::Error;

/// So many things in each other, and no more: each needs its own piece of the stack.
const DEEP: usize = 200;

struct Reader<'a> {
    d: &'a [u8],
    at: usize,
}

fn in_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 128 || matches!(b, b'_' | b':' | b'.' | b'[' | b']' | b'!' | b'-' | b'+' | b'|')
}

impl<'a> Reader<'a> {
    fn peek(&self) -> u8 {
        self.d.get(self.at).copied().unwrap_or(0)
    }

    /// Over spaces, ends of lines, remarks, and what only separates.
    fn skip(&mut self) {
        loop {
            match self.peek() {
                b' ' | b'\t' | b'\r' | b'\n' | b',' | b';' => self.at += 1,
                b'#' => self.at = memchr::memchr(b'\n', &self.d[self.at..]).map_or(self.d.len(), |i| self.at + i),
                _ => return,
            }
        }
    }

    fn is(&mut self, b: u8) -> bool {
        self.skip();
        let is = self.peek() == b;
        self.at += is as usize;
        is
    }

    fn word(&mut self) -> &'a [u8] {
        let from = self.at;
        while in_word(self.peek()) {
            self.at += 1;
        }
        &self.d[from..self.at]
    }

    /// Over a text in quotes; the text.
    fn text(&mut self) -> Option<&'a [u8]> {
        let quote = Some(self.peek()).filter(|b| matches!(b, b'"' | b'\''))?;
        let rest = &self.d[self.at..];
        let long = rest.starts_with(&[quote; 3]);
        let n = if long { 3 } else { 1 };
        let mut i = n;
        loop {
            match *rest.get(i)? {
                b'\\' => i += 2,
                b if b == quote && (!long || rest[i..].starts_with(&[quote; 3])) => break,
                _ => i += 1,
            }
        }
        self.at += i + n;
        Some(&rest[n..i])
    }

    /// Over one value of any kind.
    fn value(&mut self) -> Option<Range<usize>> {
        self.skip();
        let from = self.at;
        match self.peek() {
            b'"' | b'\'' => _ = self.text()?,
            b'@' => {
                let mark: &[u8] = if self.d[self.at..].starts_with(b"@@@") { b"@@@" } else { b"@" };
                let n = memchr::memmem::find(&self.d[self.at + mark.len()..], mark)?;
                self.at += n + 2 * mark.len();
                // (a place in that file follows it)
                if self.peek() == b'<' {
                    self.value()?;
                }
            }
            b'<' => self.at += memchr::memchr(b'>', &self.d[self.at..])? + 1,
            b'[' | b'(' | b'{' => self.nested()?,
            b if in_word(b) => _ = self.word(),
            _ => return None,
        }
        Some(from..self.at)
    }

    /// Over everything up to the bracket that closes this one.
    fn nested(&mut self) -> Option<()> {
        let first = self.d[self.at + 1..].iter().find(|b| !b.is_ascii_whitespace())?;
        // (a list of numbers, which may have a hundred million letters, has nothing else in it)
        if self.peek() == b'[' && matches!(first, b'(' | b'-' | b'.' | b'0'..=b'9') {
            self.at += memchr::memchr(b']', &self.d[self.at..])? + 1;
            return Some(());
        }
        let mut deep = 0;
        loop {
            match self.d.get(self.at)? {
                b'"' | b'\'' => {
                    self.text()?;
                    continue;
                }
                b'@' => {
                    self.value()?;
                    continue;
                }
                b'#' => {
                    self.skip();
                    continue;
                }
                b'[' | b'(' | b'{' => deep += 1,
                b']' | b')' | b'}' => deep -= 1,
                _ => {}
            }
            self.at += 1;
            if deep == 0 {
                return Some(());
            }
        }
    }

    /// `( name = value ... )`, if it is there.
    fn notes(&mut self, mut each: impl FnMut(&[u8], &[u8])) -> Option<()> {
        if !self.is(b'(') {
            return Some(());
        }
        loop {
            self.skip();
            match self.peek() {
                b')' => {
                    self.at += 1;
                    return Some(());
                }
                b'"' | b'\'' => _ = self.text()?,
                _ => {
                    let mut name = self.word();
                    if name.is_empty() {
                        return None;
                    }
                    let mut gone = false;
                    if matches!(name, b"prepend" | b"append" | b"add" | b"delete" | b"reorder") {
                        gone = matches!(name, b"delete" | b"reorder");
                        self.skip();
                        name = self.word();
                    }
                    if self.is(b'=') {
                        let v = self.value()?;
                        if !gone {
                            each(name, &self.d[v]);
                        }
                    }
                }
            }
        }
    }

    fn prim(&mut self, how: &[u8], deep: usize) -> Option<Prim> {
        self.skip();
        let mut p = Prim { drawn: if how == b"def" { Drawn::Yes } else if how == b"class" { Drawn::Never } else { Drawn::Unsaid }, ..Prim::default() };
        p.kind = word_of(self.word());
        self.skip();
        p.name = word_of(self.text()?);
        self.about(&mut p)?;
        self.body(&mut p, deep)?;
        Some(p)
    }

    fn about(&mut self, p: &mut Prim) -> Option<()> {
        self.notes(|name, v| match name {
            b"references" | b"payload" => p.references.extend(references(v)),
            b"inherits" | b"specializes" => p.inherits.extend(paths(v)),
            b"active" => p.active = Some(!matches!(v, b"false" | b"0")),
            b"variants" => {
                let mut r = Reader { d: v, at: 1 };
                loop {
                    r.skip();
                    r.word();
                    r.skip();
                    // (its name may stand in quotes)
                    let name = if matches!(r.peek(), b'"' | b'\'') { r.text() } else { Some(r.word()) };
                    let Some(name) = name.filter(|n| !n.is_empty() && r.is(b'=')) else { break };
                    r.skip();
                    let Some(v) = r.text() else { break };
                    p.chosen.push((word_of(name), word_of(v)));
                }
            }
            _ => {}
        })
    }

    /// `{ ... }`
    fn body(&mut self, p: &mut Prim, deep: usize) -> Option<()> {
        if deep > DEEP || !self.is(b'{') {
            return None;
        }
        loop {
            self.skip();
            if self.peek() == b'}' {
                self.at += 1;
                return Some(());
            }
            let mut word = self.word();
            match word {
                b"def" | b"over" | b"class" => {
                    p.children.push(self.prim(word, deep + 1)?);
                    continue;
                }
                b"variantSet" => {
                    self.skip();
                    let set = word_of(self.text()?);
                    if !(self.is(b'=') && self.is(b'{')) {
                        return None;
                    }
                    while !self.is(b'}') {
                        let mut one = Prim { name: word_of(self.text()?), ..Prim::default() };
                        self.about(&mut one)?;
                        self.body(&mut one, deep + 1)?;
                        p.variants.push((set.clone(), one));
                    }
                    continue;
                }
                b"" => return None,
                _ => {}
            }
            // `uniform token[] xformOpOrder = [...] (...)`: the last word before the value is the name
            let mut gone = false;
            loop {
                gone |= matches!(word, b"delete" | b"reorder");
                while matches!(self.peek(), b' ' | b'\t') {
                    self.at += 1;
                }
                if !in_word(self.peek()) {
                    break;
                }
                word = self.word();
            }
            let value = if self.peek() == b'=' {
                self.at += 1;
                Some(self.value()?)
            } else {
                None
            };
            while matches!(self.peek(), b' ' | b'\t') {
                self.at += 1;
            }
            let mut per = String::new();
            if self.peek() == b'(' {
                self.notes(|name, v| {
                    if name == b"interpolation" {
                        per = word_of(v.trim_ascii().trim_ascii_start().strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")).unwrap_or(v));
                    }
                })?;
            }
            if gone {
                continue;
            }
            let (name, what) = match word {
                w if w.ends_with(b".connect") => (&w[..w.len() - 8], 1),
                w if w.ends_with(b".timeSamples") => (&w[..w.len() - 12], 2),
                w => (w, 0),
            };
            let own = p.properties.entry(word_of(name)).or_insert_with(Property::default);
            if !per.is_empty() {
                own.per = per;
            }
            let Some(v) = value.filter(|v| &self.d[v.clone()] != b"None") else { continue };
            let text = &self.d[v.clone()];
            // (a path is all that a relation and a connection have)
            if what == 1 || text.starts_with(b"<") || text.strip_prefix(b"[").is_some_and(|t| t.trim_ascii_start().starts_with(b"<")) {
                own.paths = paths(text);
            } else if what == 2 {
                // the first of the moments
                let mut r = Reader { d: self.d, at: v.start + 1 };
                r.at += memchr::memchr(b':', text).unwrap_or(0);
                if own.value.is_none() {
                    own.value = r.value().filter(|w| w.end < v.end).map(Value::Text);
                }
            } else {
                own.value = Some(Value::Text(v));
            }
        }
    }
}

pub fn word_of(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// Every `<...>` in a text.
fn paths(v: &[u8]) -> Vec<String> {
    let mut rest = v;
    std::iter::from_fn(|| {
        let from = memchr::memchr(b'<', rest)? + 1;
        let to = from + memchr::memchr(b'>', &rest[from..])?;
        let one = word_of(&rest[from..to]);
        rest = &rest[to..];
        Some(one)
    })
    .collect()
}

/// `@file@</Prim>`, `@file@`, `</Prim>`, or a list of them.
fn references(v: &[u8]) -> Vec<Reference> {
    let mut out = Vec::new();
    let mut r = Reader { d: v, at: 0 };
    r.is(b'[');
    loop {
        r.skip();
        match r.peek() {
            b'@' | b'<' => {
                let Some(v) = r.value() else { break };
                let v = &r.d[v];
                out.push(Reference { file: assets(v).into_iter().next().unwrap_or_default(), prim: paths(v).into_iter().next().unwrap_or_default() });
            }
            // (how it is moved in time)
            b'(' if r.value().is_some() => {}
            _ => break,
        }
    }
    out
}

/// Every `@...@`, or what stands in quotes.
pub fn assets(v: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut r = Reader { d: v, at: 0 };
    while let Some(b) = r.d.get(r.at) {
        match b {
            b'@' => {
                let n = if r.d[r.at..].starts_with(b"@@@") { 3 } else { 1 };
                let from = r.at + n;
                let Some(to) = memchr::memmem::find(&r.d[from..], &b"@@@"[..n]) else { break };
                out.push(word_of(&r.d[from..from + to]));
                r.at = from + to + n;
            }
            b'"' | b'\'' => match r.text() {
                Some(t) => out.push(word_of(t)),
                None => break,
            },
            _ => r.at += 1,
        }
    }
    out
}

pub fn read(d: &[u8]) -> Result<Tree, Error> {
    let mut r = Reader { d, at: 0 };
    let mut tree = Tree::default();
    r.notes(|name, v| match name {
        b"upAxis" => tree.z_up = v.windows(1).any(|b| b == b"Z"),
        b"defaultPrim" => tree.first = assets(v).into_iter().next().unwrap_or_default(),
        b"subLayers" => tree.below = references(v).into_iter().map(|r| r.file).collect(),
        _ => {}
    })
    .ok_or(Error::Unsupported)?;
    loop {
        r.skip();
        match r.word() {
            how @ (b"def" | b"over" | b"class") => match r.prim(how, 0) {
                Some(p) => tree.root.children.push(p),
                // (one that was cut off shows what it has)
                None => break,
            },
            b"reorder" => {
                r.skip();
                r.word();
                if !r.is(b'=') || r.value().is_none() {
                    break;
                }
            }
            _ => break,
        }
    }
    if tree.root.children.is_empty() && tree.below.is_empty() { Err(Error::Empty) } else { Ok(tree) }
}
