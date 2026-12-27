use crate::{interpolate_ground_truth, TimedPose};
use std::path::{Path, PathBuf};
use vio_imu::MotionSample;
use vio_math::{Matrix, Se3, So3, Vec3, VioError};

// A local choice, not a published dataset value. Motion capture runs near 120 Hz,
// a period of 8.33 ms. One dropped sample (16.7 ms) is still interpolated; two
// dropped samples (25 ms) make a recording gap. Exactly 20 ms is not a gap.
const MAX_TRUTH_SPACING_NS: i64 = 20_000_000;

/// A typed failure while reading a TUM VI sequence directory.
#[derive(Debug)]
pub enum TumViError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A malformed, non-finite or out-of-order CSV record.
    InvalidRecord {
        path: PathBuf,
        line: usize,
    },
    InvalidCalibration {
        path: PathBuf,
        error: VioError,
    },
}

impl std::fmt::Display for TumViError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::InvalidRecord { path, line } => {
                write!(f, "{}:{line}: invalid record", path.display())
            }
            Self::InvalidCalibration { path, error } => {
                write!(f, "{}: {error:?}", path.display())
            }
        }
    }
}

impl std::error::Error for TumViError {}

/// Kannala-Brandt (equidistant) fisheye calibration of one TUM VI camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FisheyeCalibration {
    pub resolution: [usize; 2],
    /// `[fx, fy, cx, cy]` in pixels.
    pub intrinsics: [f64; 4],
    /// Angular polynomial coefficients `[k1, k2, k3, k4]`.
    pub coefficients: [f64; 4],
    /// Row-major transform mapping IMU coordinates into camera coordinates.
    pub t_cam_imu: [[f64; 4]; 4],
}

/// One `cam0` image inside the time span covered by inertial samples.
#[derive(Debug, Clone)]
pub struct TumViImage {
    pub timestamp_ns: i64,
    /// Encoded PNG file contents.
    pub bytes: Vec<u8>,
    /// IMU pose in the motion capture frame, or `None` where truth is missing.
    pub truth: Option<TimedPose>,
}

/// Records loaded from a TUM VI sequence directory.
#[derive(Debug, Clone)]
pub struct TumViSequence {
    pub camera: FisheyeCalibration,
    /// Every inertial sample, in rad/s and m/s^2 as recorded.
    pub imu: Vec<MotionSample<f64>>,
    pub images: Vec<TumViImage>,
}

fn read(path: &Path) -> Result<Vec<u8>, TumViError> {
    std::fs::read(path).map_err(|source| TumViError::Io {
        path: path.to_path_buf(),
        source,
    })
}

// Parses every data row and requires strictly increasing timestamps.
fn records<T>(
    path: &Path,
    parse: impl Fn(&str) -> Option<(i64, T)>,
) -> Result<Vec<(i64, T)>, TumViError> {
    let mut records: Vec<(i64, T)> = Vec::new();
    let bytes = read(path)?;
    let text = String::from_utf8_lossy(&bytes);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    for (index, row) in text.lines().enumerate() {
        if row.trim().is_empty() || row.starts_with('#') {
            continue;
        }
        let record = parse(row.trim())
            .filter(|next| records.last().is_none_or(|last| last.0 < next.0))
            .ok_or_else(|| TumViError::InvalidRecord {
                path: path.to_path_buf(),
                line: index + 1,
            })?;
        records.push(record);
    }
    Ok(records)
}

fn imu_record(row: &str) -> Option<(i64, MotionSample<f64>)> {
    let sample = crate::parse_imu(&row.replace(',', " ")).ok()?;
    (row.matches(',').count() == 6).then_some((sample.timestamp_ns, sample))
}

// Columns are time, position, then a unit quaternion in `w, x, y, z` order.
fn truth_record(row: &str) -> Option<(i64, TimedPose)> {
    let (stamp, rest) = row.split_once(',')?;
    let timestamp_ns = stamp.trim().parse().ok()?;
    let v = rest.split(',').map(|field| field.trim().parse::<f64>());
    let v: [f64; 7] = v.collect::<Result<Vec<_>, _>>().ok()?.try_into().ok()?;
    let [x, y, z, w, i, j, k] = v;
    let norm = w * w + i * i + j * j + k * k;
    if !v.iter().all(|value| value.is_finite()) || (norm - 1.0).abs() > 1e-6 {
        return None;
    }
    let s = 2.0 / norm;
    let rot = So3::normalize(Matrix::from_rows([
        [
            1.0 - s * (j * j + k * k),
            s * (i * j - k * w),
            s * (i * k + j * w),
        ],
        [
            s * (i * j + k * w),
            1.0 - s * (i * i + k * k),
            s * (j * k - i * w),
        ],
        [
            s * (i * k - j * w),
            s * (j * k + i * w),
            1.0 - s * (i * i + j * j),
        ],
    ]))
    .ok()?;
    let trans = Vec3::from_rows([[x], [y], [z]]);
    let pose = Se3 { rot, trans };
    Some((timestamp_ns, TimedPose { timestamp_ns, pose }))
}

// Samples truth at each image time, leaving it `None` inside recording gaps.
fn attach_truth(path: &Path, images: &mut [TumViImage]) -> Result<(), TumViError> {
    let truth: Vec<_> = records(path, truth_record)?
        .into_iter()
        .map(|(_, pose)| pose)
        .collect();
    let gaps: Vec<_> = truth
        .windows(2)
        .map(|pair| pair[0].timestamp_ns..pair[1].timestamp_ns)
        .filter(|span| span.end.saturating_sub(span.start) > MAX_TRUTH_SPACING_NS)
        .collect();
    for image in images {
        image.truth =
            interpolate_ground_truth(&truth, &gaps, image.timestamp_ns).map_err(|_| {
                TumViError::InvalidRecord {
                    path: path.to_path_buf(),
                    line: 0,
                }
            })?;
    }
    Ok(())
}

fn image_record(row: &str) -> Option<(i64, String)> {
    let (stamp, name) = row.split_once(',')?;
    let name = name.trim();
    let plain = !name.is_empty() && !name.contains(['/', '\\']);
    plain.then_some((stamp.trim().parse().ok()?, name.to_string()))
}

// Keeps only images between the first and last inertial timestamps.
fn load_images(cam0: &Path, imu: &[MotionSample<f64>]) -> Result<Vec<TumViImage>, TumViError> {
    let covered = |stamp| {
        imu.first().is_some_and(|first| first.timestamp_ns <= stamp)
            && imu.last().is_some_and(|last| stamp <= last.timestamp_ns)
    };
    records(&cam0.join("data.csv"), image_record)?
        .into_iter()
        .filter(|(stamp, _)| covered(*stamp))
        .map(|(timestamp_ns, name)| {
            let bytes = read(&cam0.join("data").join(name))?;
            Ok(TumViImage {
                timestamp_ns,
                bytes,
                truth: None,
            })
        })
        .collect()
}

const BLANK: [char; 4] = [' ', '\t', '\r', '\n'];

// Returns the text after the colon of a `name` key that opens `rest`, a line
// without its indentation. YAML allows quotes and blanks before the colon.
fn after_key<'a>(rest: &'a str, name: &str) -> Option<&'a str> {
    let after = match rest.strip_prefix(['"', '\'']) {
        // The closing quote has to match the opening one.
        Some(quoted) => quoted.strip_prefix(name)?.strip_prefix(&rest[..1]),
        None => rest.strip_prefix(name),
    };
    after?.trim_start_matches([' ', '\t']).strip_prefix(':')
}

// The block is what follows the `cam0:` line, up to the next line that is neither
// indented deeper than it, blank nor a comment. A later `cam0:` key at the same
// or a shallower indentation is rejected.
fn mapping(text: &str) -> Result<&str, VioError> {
    let mut lines = text.split_inclusive('\n');
    let mut start = 0;
    // The indentation of a line that opens a `cam0:` key.
    let cam0 = |line: &str| {
        let line = line.trim_start_matches('\u{feff}');
        let key = line.trim_start_matches([' ', '\t']);
        after_key(skip_properties(key), "cam0").map(|_| line.len() - key.len())
    };
    let indent = lines
        .by_ref()
        .find_map(|line| {
            start += line.len();
            cam0(line)
        })
        .ok_or(VioError::InvalidParameter)?;
    let inside = |line: &&str| {
        let rest = line.trim_start_matches([' ', '\t']);
        line.len() - rest.len() > indent || rest.is_empty() || rest.starts_with(['#', '\r', '\n'])
    };
    let length: usize = lines.take_while(inside).map(str::len).sum();
    let (block, rest) = text[start..].split_at(length);
    if rest
        .lines()
        .any(|line| cam0(line).is_some_and(|depth| depth <= indent))
    {
        return Err(VioError::InvalidParameter);
    }
    let text_above = text[..start].trim_start_matches('\u{feff}');
    // The nearest shallower line above the key cannot hold a value of its own.
    let parent = text_above.lines().rev().skip(1).find(|above| {
        let rest = above.trim_start_matches(BLANK);
        !rest.is_empty() && !rest.starts_with('#') && indent_of(above) < indent
    });
    // `? a: 1` and `: a: 1` open a mapping in the column of `a`, as `- a: 1` does.
    let beside = |line: &str| {
        let rest = line[key_column(line)..].strip_prefix(['?', ':']);
        rest.filter(|rest| rest.starts_with(' '))
            .is_some_and(|rest| {
                let key = rest.trim_start_matches(' ');
                line.len() - key.len() == indent && opens_key(key)
            })
    };
    if parent.is_some_and(|line| {
        let (column, text) = (key_column(line), &line[key_column(line)..]);
        // The block may follow a `?` marker, so only the text after it can be a value.
        let after = text
            .strip_prefix('?')
            .filter(|rest| !rest.starts_with(|c| !BLANK.contains(&c)));
        let inner = after.unwrap_or(text).trim_start_matches(BLANK);
        // The text of a sequence entry that opens no key is a value as well.
        let entry = column > indent_of(line) && !is_entry(inner) && !opens_key(inner);
        // So is a line that is only a value, inside a sequence or not.
        let scalar = (entry && holds_text(inner)) || is_scalar(text);
        // After `-` and a tab, only a comment, an anchor or a tag may stand above a block.
        let tabbed = text.strip_prefix("-\t").is_some_and(holds_text);
        // After `---` as well, and no key can open on that line.
        let marker = line
            .strip_prefix("---")
            .filter(|rest| rest.starts_with(BLANK));
        let document = marker.is_some_and(holds_text);
        let value = has_value(text) || tabbed || scalar || document;
        // Between a dash and the text after it no key can stand.
        let left = indent < column && holds_text(text);
        // Neither can one stand in the column of a nested dash or left of it.
        let nested = (indent..line.len()).any(|at| opens_entry_at(line, at));
        // A plain or quoted value is no key that the block could stand beside.
        let plain = !text.starts_with(['?', ':', '{', '[']) && !opens_key(text);
        let value_beside = column == indent && plain && holds_text(text);
        left || nested || value_beside || (column < indent && value && !beside(line))
    }) {
        return Err(VioError::InvalidParameter);
    }
    // An entry in the column of the block has to belong to a key in that column.
    let mut entries = false;
    let owner = text_above.lines().rev().skip(1).find(|above| {
        let rest = above.trim_start_matches(BLANK);
        let entry = indent_of(above) == indent && is_entry(rest);
        entries |= entry;
        !rest.is_empty() && !rest.starts_with('#') && !entry && indent_of(above) <= indent
    });
    let owned = owner.is_some_and(|line| {
        let column = key_column(line);
        let marker = line[column..].starts_with(['?', ':']);
        let text = &line[column..];
        // Only a key without a value of its own can own the entries.
        let key = opens_key(text) || text.starts_with(['{', '[']);
        // No key can follow a document marker on its line.
        let document = matches!(line.split([' ', '\t']).next(), Some("---" | "..."));
        marker || (column == indent && !document && key && !has_value(text))
    });
    if entries && !owned {
        return Err(VioError::InvalidParameter);
    }
    // The line that ends the block has to be a key, a document marker or an entry
    // of an enclosing sequence.
    let stray = rest.lines().next().is_some_and(|line| {
        let marker = matches!(line.split([' ', '\t']).next(), Some("---" | "..."));
        let text = line.trim_start_matches([' ', '\t']);
        // A sequence entry can only end the block where it continues an enclosing sequence.
        if is_entry(text) {
            let above = text_above.lines().rev().find(|above| {
                let rest = above.trim_start_matches(BLANK);
                !rest.is_empty() && !rest.starts_with('#') && indent_of(above) <= indent_of(line)
            });
            return !above.is_some_and(|above| opens_entry_at(above, indent_of(line)));
        }
        // A shallower key has to stand in the column of a key that encloses the block.
        let enclosed = || {
            let depth = indent_of(line);
            let above = text_above.lines().rev().find(|above| {
                let rest = above.trim_start_matches(BLANK);
                let comment = rest.is_empty() || rest.starts_with('#');
                let entry = indent_of(above) == depth && is_entry(rest);
                !comment && !entry && indent_of(above) <= depth
            });
            // No key above the start of the document encloses the block.
            above.is_some_and(|above| {
                key_column(above) == depth
                    && above.split([' ', '\t']).next() != Some("---")
                    && opens_key(&above[depth..])
            })
        };
        // `?` opens a key as well.
        !(marker || ((is_explicit(text) || opens_key(text)) && enclosed()))
    });
    if stray {
        return Err(VioError::InvalidParameter);
    }
    Ok(block)
}

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start_matches([' ', '\t']).len()
}

// The column of the first text of `line` after its indentation and `- ` markers.
fn key_column(line: &str) -> usize {
    let mut rest = line.trim_start_matches([' ', '\t']);
    while let Some(tail) = rest.strip_prefix("- ") {
        rest = tail.trim_start_matches([' ', '\t']);
    }
    line.len() - rest.len()
}

// Whether `text`, a line without its indentation, opens a sequence entry.
fn is_entry(text: &str) -> bool {
    text.split([' ', '\t']).next() == Some("-")
}

// Whether `text`, a line without its indentation, opens a key with a `?` marker.
fn is_explicit(text: &str) -> bool {
    text.split([' ', '\t']).next() == Some("?")
}

// Whether `text` opens the key `name` with a `?` marker, as `? name` does.
fn is_explicit_key(text: &str, name: &str) -> bool {
    let Some(key) = text.strip_prefix('?').filter(|_| is_explicit(text)) else {
        return false;
    };
    let end = key.find(" #").into_iter().chain(key.find("\t#")).min();
    let key = key[..end.unwrap_or(key.len())].trim();
    after_key(&format!("{}:", skip_properties(key)), name) == Some("")
}

// Returns `text` without the anchors and tags that open it.
fn skip_properties(mut text: &str) -> &str {
    while text.starts_with(['&', '!']) {
        let rest = text.split_once([' ', '\t']).map_or("", |(_, rest)| rest);
        text = rest.trim_start_matches([' ', '\t']);
    }
    text
}

// Whether `line` opens a sequence entry whose `-` stands at `column`, as the
// second `-` of `- - a` does at column 2.
fn opens_entry_at(line: &str, column: usize) -> bool {
    let mut rest = line.trim_start_matches([' ', '\t']);
    while is_entry(rest) {
        if line.len() - rest.len() == column {
            return true;
        }
        rest = rest[1..].trim_start_matches([' ', '\t']);
    }
    false
}

// The indentation of the first line of the block that is not blank or a comment.
fn block_depth(block: &str) -> usize {
    block
        .lines()
        .find(|line| {
            let rest = line.trim_start_matches(BLANK);
            !rest.is_empty() && !rest.starts_with('#')
        })
        .map_or(0, indent_of)
}

// Returns the text after `key` and its colon where they open exactly one line of
// the block at its own indentation, so keys of a nested mapping are not matched.
fn entry<'a>(block: &'a str, key: &str) -> Result<&'a str, VioError> {
    let name = key.trim_end_matches(':');
    let depth = block_depth(block);
    let mut end = 0;
    let mut found = None;
    for line in block.split_inclusive('\n') {
        end += line.len();
        let mut text = line.trim().to_string();
        // The key may stand on a line of its own below the marker.
        if is_explicit(&text) && !holds_text(&text[1..]) {
            let mut below = block[end..].lines().map(str::trim);
            let next = below.find(|text| !text.is_empty() && !text.starts_with('#'));
            text = format!("? {}", next.unwrap_or(""));
        }
        if indent_of(line) == depth && is_explicit_key(&text, name) {
            return Err(VioError::InvalidParameter);
        }
        let value = (indent_of(line) == depth)
            .then(|| line.trim_start_matches(BLANK))
            .and_then(|rest| after_key(skip_properties(rest), name));
        if let Some(value) = value {
            if found.replace(&block[end - value.len()..]).is_some() {
                return Err(VioError::InvalidParameter);
            }
        }
    }
    found.ok_or(VioError::InvalidParameter)
}

// The length of the quoted scalar that opens `text`, or 0 if no quote opens and closes.
fn quoted_length(text: &str) -> usize {
    let Some(quote @ ('"' | '\'')) = text.chars().next() else {
        return 0;
    };
    let mut chars = text.char_indices().skip(1).peekable();
    while let Some((at, next)) = chars.next() {
        // `\` escapes in double quotes, and a doubled quote in single quotes.
        if quote == '"' && next == '\\' {
            chars.next();
        } else if next == quote && (quote == '"' || chars.next_if(|c| c.1 == quote).is_none()) {
            return at + 1;
        }
    }
    0
}

// Whether `text`, a line without its indentation, opens a key.
fn opens_key(text: &str) -> bool {
    // Neither a flow collection nor a comment is a key.
    if text.starts_with(['{', '[', '#']) {
        return false;
    }
    // An anchor or a tag may precede a quoted key.
    let key = skip_properties(text);
    let quoted = key.starts_with(['"', '\'']);
    let text = if quoted { key } else { text };
    // A `#` opens a comment only after a blank, and not inside quotes.
    let tail = &text[quoted_length(text)..];
    let end = tail.find(" #").into_iter().chain(tail.find("\t#")).min();
    let code = &tail[..end.unwrap_or(tail.len())];
    // Only the first colon after a quoted key counts, and only blanks may precede it.
    if quoted_length(text) != 0 {
        let value = code.trim().strip_prefix(':');
        return value.is_some_and(|value| value.is_empty() || value.starts_with([' ', '\t']));
    }
    // A key needs a blank or the end of the line after its colon.
    code.trim_end().ends_with(':') || code.contains(": ") || code.contains(":\t")
}

// Whether `text`, a line without its indentation, opens a key with a value on its
// line. A comment, an anchor or a tag is not a value.
fn has_value(text: &str) -> bool {
    // An anchor or a tag may precede the key.
    if text.starts_with(['&', '!']) {
        let rest = text.split_once([' ', '\t']).map_or("", |(_, rest)| rest);
        return has_value(rest.trim_start_matches([' ', '\t']));
    }
    let tail = &text[quoted_length(text)..];
    // The first colon counts, whether a space or a tab follows it.
    let colon = tail.find(": ").into_iter().chain(tail.find(":\t")).min();
    opens_key(text) && colon.is_some_and(|colon| holds_text(&tail[colon + 1..]))
}

// Whether `text` holds more than a comment, an anchor or a tag.
fn holds_text(text: &str) -> bool {
    let mut words = text
        .split_whitespace()
        .take_while(|word| !word.starts_with('#'));
    words.any(|word| !word.starts_with(['&', '!']))
}

// Whether `text`, a line without its indentation, is a value that opens no key.
fn is_scalar(text: &str) -> bool {
    // An anchor or a tag may precede the text.
    if text.starts_with(['&', '!']) {
        let rest = text.split_once([' ', '\t']).map_or("", |(_, rest)| rest);
        return is_scalar(rest.trim_start_matches([' ', '\t']));
    }
    // `[a]:` opens a key, although `opens_key` never takes a flow collection for one.
    let flow_key = |(at, _)| {
        let value = text[at + 1..].trim_start_matches(BLANK).strip_prefix(':');
        value.is_some_and(|rest| (rest.is_empty() || rest.starts_with(BLANK)) && !holds_text(rest))
    };
    if text.starts_with(['{', '[']) && text.match_indices(['}', ']']).any(flow_key) {
        return false;
    }
    // Document markers, directives and bare `-`, `?` and `:` markers hold no value.
    let first = text.split_whitespace().next();
    let marker = matches!(first, Some("---" | "..." | "-" | "?" | ":"));
    !marker && !text.starts_with('%') && !opens_key(text) && holds_text(text)
}

// An indented line under a closed list or a model name may only open the next key,
// at `depth`, the indentation of the keys of the block.
fn continues_list(rest: &str, depth: usize) -> bool {
    let next = rest.lines().skip(1).find(|line| {
        let line = line.trim();
        !line.is_empty() && !line.starts_with('#')
    });
    next.is_some_and(|line| {
        let text = line.trim_start_matches([' ', '\t']);
        let row = text.starts_with("- ") || text.starts_with("-\t");
        indent_of(line) != depth || row || !(is_explicit(text) || opens_key(text))
    })
}

// Parses a `[...]` list alone on its line bar a comment, and returns the text after it.
fn row<const N: usize>(text: &str) -> Result<([f64; N], &str), VioError> {
    let (body, rest) = text
        .trim_start_matches(BLANK)
        .strip_prefix('[')
        .and_then(|body| body.split_once(']'))
        .ok_or(VioError::InvalidParameter)?;
    let tail = rest.lines().next().unwrap_or("").trim();
    if !(tail.is_empty() || tail.starts_with('#')) {
        return Err(VioError::InvalidParameter);
    }
    let values = body
        .split(',')
        .map(|field| field.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| VioError::InvalidParameter)?;
    if !values.iter().all(|value| value.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let values = values.try_into().map_err(|_| VioError::InvalidParameter)?;
    Ok((values, rest))
}

// Parses a list that no matrix row or stray value may follow.
fn list<const N: usize>(text: &str, depth: usize) -> Result<[f64; N], VioError> {
    let (values, rest) = row(text)?;
    if continues_list(rest, depth) {
        return Err(VioError::InvalidParameter);
    }
    Ok(values)
}

// Returns the text from the first character that is neither blank nor in a comment.
fn skip_comments(mut text: &str) -> &str {
    loop {
        text = text.trim_start_matches(BLANK);
        if !text.starts_with('#') {
            return text;
        }
        text = text.find('\n').map_or("", |end| &text[end..]);
    }
}

// Every entry of R*R^T - I and |det(R) - 1| must be at most 1e-5, which admits
// a rotation written with 6 decimals.
fn is_rotation(rows: &[[f64; 4]; 4]) -> bool {
    let [a, b, c] = [0, 1, 2].map(|i| [rows[i][0], rows[i][1], rows[i][2]]);
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let det = dot(
        a,
        [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ],
    );
    let gram = [(a, a), (b, b), (c, c), (a, b), (a, c), (b, c)];
    let ideal = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let close = |value: f64, target: f64| (value - target).abs() <= 1e-5;
    close(det, 1.0)
        && gram
            .iter()
            .zip(ideal)
            .all(|(&(u, v), t)| close(dot(u, v), t))
}

// Reads four consecutive `- [...]` rows that end in the homogeneous row.
fn transform(mut text: &str, depth: usize) -> Result<[[f64; 4]; 4], VioError> {
    let mut rows = [[0.0; 4]; 4];
    for values in &mut rows {
        let value = skip_comments(text)
            .strip_prefix('-')
            .map(|value| value.trim_start_matches([' ', '\t']))
            .filter(|value| value.starts_with('['))
            .ok_or(VioError::InvalidParameter)?;
        (*values, text) = row(value)?;
    }
    let fifth = skip_comments(text).starts_with('-');
    if fifth || continues_list(text, depth) || rows[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(VioError::InvalidParameter);
    }
    if !is_rotation(&rows) {
        return Err(VioError::InvalidParameter);
    }
    Ok(rows)
}

fn parse_camchain(text: &str) -> Result<FisheyeCalibration, VioError> {
    let block = mapping(text)?;
    let depth = block_depth(block);
    let has = |key: &str, model: &str| {
        entry(block, key).map(|value| {
            let line = value.lines().next().unwrap_or("");
            // A `#` opens a comment only after a blank.
            let end = line.find(" #").into_iter().chain(line.find("\t#")).min();
            let plain = line[..end.unwrap_or(line.len())].trim();
            line.starts_with([' ', '\t']) && plain == model && !continues_list(value, depth)
        })
    };
    let resolution = list::<2>(entry(block, "resolution:")?, depth)?;
    let intrinsics = list::<4>(entry(block, "intrinsics:")?, depth)?;
    if !has("camera_model:", "pinhole")?
        || !has("distortion_model:", "equidistant")?
        || resolution.iter().any(|v| *v < 1.0 || v.fract() != 0.0)
        || intrinsics[0] <= 0.0
        || intrinsics[1] <= 0.0
    {
        return Err(VioError::InvalidParameter);
    }
    Ok(FisheyeCalibration {
        resolution: resolution.map(|v| v as usize),
        intrinsics,
        coefficients: list(entry(block, "distortion_coeffs:")?, depth)?,
        t_cam_imu: transform(entry(block, "T_cam_imu:")?, depth)?,
    })
}

/// Loads a TUM VI sequence from the directory holding `mav0` and `dso`.
///
/// Ground truth is interpolated between rows at most 20 ms apart; an image
/// inside a wider spacing has no truth. The limit is a local choice, not a
/// published dataset value: at a rate near 120 Hz (8.33 ms period) one dropped
/// sample (16.7 ms) is still interpolated and two (25 ms) are a gap.
pub fn load_tum_vi(root: impl AsRef<Path>) -> Result<TumViSequence, TumViError> {
    let path = root.as_ref().join("dso/camchain.yaml");
    let text = String::from_utf8_lossy(&read(&path)?).into_owned();
    let camera =
        parse_camchain(&text).map_err(|error| TumViError::InvalidCalibration { path, error })?;
    let imu = records(&root.as_ref().join("mav0/imu0/data.csv"), imu_record)?;
    let imu: Vec<_> = imu.into_iter().map(|(_, sample)| sample).collect();
    let mut images = load_images(&root.as_ref().join("mav0/cam0"), &imu)?;
    attach_truth(&root.as_ref().join("mav0/mocap0/data.csv"), &mut images)?;
    Ok(TumViSequence {
        camera,
        imu,
        images,
    })
}
