//! Safe Rust boundary of the estimation crates.

use std::{fs, path::Path};

const CRATES: [&str; 6] = [
    "vio-math",
    "vio-camera",
    "vio-imu",
    "vio-frontend",
    "vio-backend",
    "vio-loop",
];

fn read(name: &str, file: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    fs::read_to_string(root.join(name).join(file)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Returns the text after leading whitespace and (nested) comments.
fn skip_trivia(mut text: &str) -> &str {
    loop {
        text = text.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '\u{200e}' | '\u{200f}')
        });
        if text.starts_with("//") {
            text = text.find('\n').map_or("", |end| &text[end..]);
        } else if text.starts_with("/*") {
            let mut depth = 0;
            while let Some(c) = text.chars().next() {
                let open = text.starts_with("/*");
                let close = text.starts_with("*/");
                depth += i32::from(open) - i32::from(close);
                text = &text[if open || close { 2 } else { c.len_utf8() }..];
                if depth == 0 {
                    break;
                }
            }
        } else {
            return text;
        }
    }
}

/// Splits an attribute body at its closing bracket, ignoring brackets in strings.
/// A raw string is skipped whole; an unclosed one yields `None`.
fn split_attribute(text: &str) -> Option<(&str, &str)> {
    let (mut depth, mut quoted, mut escaped) = (0, false, false);
    let identifier = |c: char| {
        let space = c.is_whitespace() || matches!(c, '\u{200e}' | '\u{200f}');
        c.is_alphanumeric() || c == '_' || !c.is_ascii() && !space
    };
    let mut resume = 0;
    for (i, c) in text.char_indices() {
        match c {
            _ if i < resume => {}
            '/' if !quoted && (text[i..].starts_with("//") || text[i..].starts_with("/*")) => {
                resume = text.len() - skip_trivia(&text[i..]).len();
            }
            '\'' if !quoted => {
                let rest = &text[i + 1..];
                let body = rest.strip_prefix('\\').unwrap_or(rest);
                let tail = &body[body.chars().next()?.len_utf8()..];
                match tail.find('\'') {
                    Some(end) if end == 0 || body.len() < rest.len() => {
                        resume = text.len() - tail.len() + end + 1;
                    }
                    _ => {
                        if let Some(name) = rest.strip_prefix("r#") {
                            resume = text.len() - name.trim_start_matches(identifier).len();
                        }
                    }
                }
            }
            'r' if !quoted
                && !text[..i]
                    .strip_suffix(['b', 'c'])
                    .unwrap_or(&text[..i])
                    .ends_with(|c| identifier(c) || c == '\'' || c == '"') =>
            {
                let rest = &text[i + 1..];
                let hashes = rest.len() - rest.trim_start_matches('#').len();
                if let Some(raw) = rest[hashes..].strip_prefix('"') {
                    let close = format!("\"{}", &rest[..hashes]);
                    resume = text.len() - raw.len() + raw.find(&close)? + close.len();
                    let after = &text[resume..];
                    resume += after.len() - after.trim_start_matches(identifier).len();
                } else if let Some(name) = rest.strip_prefix('#') {
                    resume = text.len() - name.trim_start_matches(identifier).len();
                }
            }
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' => quoted = !quoted,
            '[' if !quoted => depth += 1,
            ']' if !quoted && depth == 0 => return Some((&text[..i], &text[i + 1..])),
            ']' if !quoted => depth -= 1,
            _ => {}
        }
    }
    None
}

/// Only the inner attributes ahead of the first item apply to the whole crate.
fn forbids_unsafe(mut source: &str) -> bool {
    while let Some(rest) = skip_trivia(source).strip_prefix("#![") {
        let Some((body, tail)) = split_attribute(rest) else {
            break;
        };
        if body.split_whitespace().collect::<String>() == "forbid(unsafe_code)" {
            return true;
        }
        source = tail;
    }
    false
}

/// Cuts a TOML line at the first `#` outside a quoted string.
fn strip_comment(line: &str) -> &str {
    let (mut quote, mut escaped) = (None, false);
    for (i, c) in line.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' if quote == Some('"') => escaped = true,
            '"' | '\'' if quote.is_none() => quote = Some(c),
            _ if quote == Some(c) => quote = None,
            '#' if quote.is_none() => return &line[..i],
            _ => {}
        }
    }
    line
}

/// Whether any dependency table or dotted dependency key mentions the FFI crate.
fn names_ffi(manifest: &str) -> bool {
    let mut table = "";
    manifest.lines().any(|line| {
        let line = strip_comment(line).trim();
        if line.starts_with('[') {
            table = line;
        }
        let entry = format!("{table} {line}");
        entry.contains("dependencies") && entry.contains("vio-ffi")
    })
}

#[test]
fn estimation_crates_forbid_unsafe_code() {
    assert!(forbids_unsafe("#![no_std]\n#![forbid(unsafe_code)]"));
    assert!(!forbids_unsafe("// #![forbid(unsafe_code)]"));
    let gated = "#![cfg_attr(feature = \"std\", forbid(unsafe_code))]";
    assert!(!forbids_unsafe(gated));
    assert!(!forbids_unsafe("#![deny(unsafe_code)]"));
    assert!(!forbids_unsafe("/* #![forbid(unsafe_code)] */"));
    assert!(!forbids_unsafe("mod a {\n    #![forbid(unsafe_code)]\n}"));
    let hidden = r##"#![doc = r#"x" ] #![forbid(unsafe_code)] "#]"##;
    assert!(!forbids_unsafe(hidden));
    let backslash = "#![doc = r\"C:\\\"]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(backslash));
    let comment = "#![allow(dead_code /* ] #![forbid(unsafe_code)] */)]";
    assert!(!forbids_unsafe(comment));
    let quote = "#![allow(dead_code /* \" */)]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(quote));
    let slashes = "#![doc = \"// ]\"]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(slashes));
    let byte = r##"#![cfg_attr(any(), foo = br#"x" ] #![forbid(unsafe_code)] "#)]"##;
    assert!(!forbids_unsafe(byte));
    let c_raw = "#![cfg_attr(any(), foo = cr\"C:\\\")]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(c_raw));
    let literal = "#![cfg_attr(any(), a = '\"', b = \"] #![forbid(unsafe_code)] \")]";
    assert!(!forbids_unsafe(literal));
    let brackets = "#![cfg_attr(any(), a = b'\\'', b = ']', c = '\"')]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(brackets));
    let lifetime = "#![cfg_attr(any(), a('x, \"]\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(lifetime));
    let prefix = "#![cfg_attr(any(), a('r\"\\\"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(prefix));
    let suffix = "#![cfg_attr(any(), a(\"x\"r\"\\\"]\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(suffix));
    let mark = "#![cfg_attr(any(), a('e\u{301}r\"\\\"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(mark));
    let accent = "#![cfg_attr(any(), a('e\u{301}r\"\\\"]\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(accent));
    let hashed = "#![cfg_attr(any(), a(r#\"a\"#r\"\\\"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(hashed));
    let tagged = "#![cfg_attr(any(), a(r#\"a\"#r\"\\\"]\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(tagged));
    let token = "#![cfg_attr(any(), a(#r\"]\\\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(token));
    let marker = "#![cfg_attr(any(), a(\u{200e}r\"]\\\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(marker));
    let masked = "#![cfg_attr(any(), a(\u{200f}r\"\\\", \"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(masked));
    assert!(forbids_unsafe("\u{200e}#![forbid(unsafe_code)]"));
    assert!(forbids_unsafe("#![no_std]\u{200f}#![forbid(unsafe_code)]"));
    let raw_name = "#![cfg_attr(any(), a(r#r\"\\\"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(raw_name));
    let raw_byte = "#![cfg_attr(any(), a(r#br\"\\\"]\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(raw_byte));
    let number = "#![cfg_attr(any(), a(1r#r\"\\\", \"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(number));
    let string = "#![cfg_attr(any(), a(\"x\"r#r\"]\\\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(string));
    let character = "#![cfg_attr(any(), a('x'r#r\"]\\\"))]\n#![forbid(unsafe_code)]";
    assert!(forbids_unsafe(character));
    let raw_lifetime = "#![cfg_attr(any(), a('r#r\"\\\"] #![forbid(unsafe_code)] \"))]";
    assert!(!forbids_unsafe(raw_lifetime));
    for name in CRATES {
        let source = read(name, "src/lib.rs");
        assert!(forbids_unsafe(&source), "{name}: unsafe code not forbidden");
    }
}

#[test]
fn estimation_crates_do_not_depend_on_ffi() {
    let bad = "[dependencies]\nvio-ffi = { path = \"../vio-ffi\" }";
    assert!(names_ffi(bad));
    assert!(names_ffi("[dev-dependencies.vio-ffi]"));
    assert!(names_ffi(
        "[target.'cfg(unix)'.dependencies]\nffi = { package = \"vio-ffi\" }"
    ));
    assert!(names_ffi("dependencies.vio-ffi.path = \"../vio-ffi\""));
    assert!(!names_ffi("[dependencies]\n# vio-ffi is not allowed"));
    let hash = "[target.'cfg(feature = \"a#b\")'.dependencies]\nvio-ffi = \"1\"";
    assert!(names_ffi(hash));
    assert!(!names_ffi("[package]\ndescription = \"used by vio-ffi\""));
    for name in CRATES {
        let manifest = read(name, "Cargo.toml");
        assert!(!names_ffi(&manifest), "{name}: depends on vio-ffi");
    }
}
