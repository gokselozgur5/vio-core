#![forbid(unsafe_code)]
use std::{error::Error, io, num::NonZeroU64, process::ExitCode};
use vio_cli::{parse_frame, parse_imu, replay, require_clean_streams, write_poses};
use vio_cli::{DatasetAuditError, DatasetAuditReport, Frame, RecordError};
fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let period_ns = match args.as_slice() {
        [command] if command == "replay" => Some(None),
        [command, option, value] if command == "replay" && option == "--image-period-ns" => value
            .to_str()
            .and_then(|value| value.parse().ok())
            .map(Some),
        _ => None,
    };
    let Some(period_ns) = period_ns else {
        return Err(concat!(
            "usage: vio-cli replay [--image-period-ns N] < INPUT\n",
            "imu T WX WY WZ AX AY AZ (ns, rad/s, m/s²)\n",
            "frame T WIDTH HEIGHT PIXEL... (ns, decimal grayscale bytes in row order)"
        )
        .into());
    };
    let input = io::read_to_string(io::stdin().lock())?;
    let mut imu = Vec::new();
    let mut images = Vec::new();
    let mut imu_lines = Vec::new();
    // One leading byte order mark is not part of the first record.
    let records = input.strip_prefix('\u{feff}').unwrap_or(&input);
    for (index, line) in records.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (tag, payload) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let context = |error| format!("input line {}: {error:?}", index + 1);
        match tag {
            "imu" => {
                imu.push(parse_imu(payload).map_err(context)?);
                imu_lines.push(index + 1);
            }
            "frame" => images.push((parse_frame(payload).map_err(context)?, index + 1)),
            _ => return Err(context(RecordError::UnknownRecord).into()),
        }
    }
    let frames = images
        .iter()
        .map(|(image, line)| {
            image
                .as_frame()
                .map_err(|error| format!("input line {line}: {error:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(period_ns) = period_ns {
        let image_ns: Vec<_> = frames
            .iter()
            .map(|frame: &Frame| frame.timestamp_ns)
            .collect();
        let inertial_ns: Vec<_> = imu.iter().map(|sample| sample.timestamp_ns).collect();
        // No gap limit: the command line offers none.
        require_clean_streams(&image_ns, &inertial_ns, period_ns, NonZeroU64::MAX).map_err(
            |error| match error {
                DatasetAuditError::Anomalies(report) => {
                    let line =
                        first_finding_line(&report, |row| images[row].1, |row| imu_lines[row]);
                    format!("{report}\nfirst finding at input line {line}").into()
                }
                error => Box::<dyn Error>::from(error),
            },
        )?;
    }
    let mut output = io::stdout().lock();
    write_poses(&mut output, &replay(&imu, &frames)?)?;
    io::Write::flush(&mut output)?;
    Ok(())
}
/// The earliest input line among the rows that keep a report from being clean.
fn first_finding_line(
    report: &DatasetAuditReport,
    image_line: impl Fn(usize) -> usize,
    inertial_line: impl Fn(usize) -> usize,
) -> usize {
    let images = [
        report.first_missing_row,
        report.first_image_duplicate_row,
        report.first_image_unordered_row,
        report.first_uncovered_image_row,
    ];
    let inertial = [
        report.first_inertial_duplicate_row,
        report.first_inertial_unordered_row,
        report.first_excessive_inertial_gap_row,
    ];
    let images = images.into_iter().flatten().map(image_line);
    let inertial = inertial.into_iter().flatten().map(inertial_line);
    // A report that is not clean names at least one row.
    images.chain(inertial).min().unwrap_or_default()
}
fn main() -> ExitCode {
    if let Err(error) = run() {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
