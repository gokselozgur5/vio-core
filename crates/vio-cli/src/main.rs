#![forbid(unsafe_code)]
use std::{error::Error, ffi::OsString, fs::File, io, io::BufReader, io::Write, num::NonZeroU64};
use std::{path::Path, process::ExitCode};
use vio_cli::{compare_reports, read_metrics_csv, SequenceMetrics};
use vio_cli::{evaluate_tracks, read_poses, write_metrics_csv, write_metrics_json};
use vio_cli::{parse_frame, parse_imu, replay, require_clean_streams, write_poses};
use vio_cli::{Alignment, TimedPose};
use vio_cli::{DatasetAuditError, DatasetAuditReport, Frame, RecordError};
const USAGE: &str = concat!(
    "usage: vio-cli replay [--image-period-ns N] < INPUT\n",
    "imu T WX WY WZ AX AY AZ (ns, rad/s, m/s²)\n",
    "frame T WIDTH HEIGHT PIXEL... (ns, decimal grayscale bytes in row order)\n",
    "       vio-cli evaluate ESTIMATE REFERENCE se3|sim3 INTERVAL_NS [--json]\n",
    "       vio-cli compare BASELINE CANDIDATE (CSV metrics as written by evaluate)\n",
    "ESTIMATE and REFERENCE are CSV files as written by replay"
);
/// Summarizes the first trajectory file against the second on standard output.
fn evaluate(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let [estimate, reference, alignment, interval, options @ ..] = args else {
        return Err(USAGE.into());
    };
    let alignment = match alignment.to_str() {
        Some("se3") => Alignment::Se3,
        Some("sim3") => Alignment::Sim3,
        _ => return Err(USAGE.into()),
    };
    let interval = interval.to_str().and_then(|value| value.parse().ok());
    let json = match options {
        [] => false,
        [option] if option == "--json" => true,
        _ => return Err(USAGE.into()),
    };
    let Some(interval_ns) = interval else {
        return Err(USAGE.into());
    };
    let (estimate, reference) = (Path::new(estimate), Path::new(reference));
    let sequence = estimate.file_stem().unwrap_or_default().to_string_lossy();
    let record = evaluate_tracks(
        &sequence,
        &read_track(estimate)?,
        &read_track(reference)?,
        alignment,
        interval_ns,
    )
    .map_err(|error| format!("{error:?}"))?;
    let mut output = io::stdout().lock();
    let write = if json {
        write_metrics_json
    } else {
        write_metrics_csv
    };
    write(&mut output, &[record]).map_err(|error| format!("{error:?}"))?;
    io::Write::flush(&mut output)?;
    Ok(())
}
fn read_track(path: &Path) -> Result<Vec<TimedPose>, String> {
    let context = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    let file = File::open(path).map_err(|error| context(&error))?;
    read_poses(BufReader::new(file)).map_err(|error| context(&error))
}
/// Prints what changed from the first metrics file to the second.
fn compare(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let [baseline, candidate] = args else {
        return Err(USAGE.into());
    };
    let baseline = read_report(Path::new(baseline))?;
    let report = compare_reports(&baseline, &read_report(Path::new(candidate))?)?;
    let mut output = io::stdout().lock();
    for change in &report.changes {
        writeln!(
            output,
            "{:?} ate_rmse_m={} rpe_translation_rmse_m={} rpe_rotation_rmse_rad={}",
            change.sequence,
            change.ate_rmse_m,
            change.rpe_translation_rmse_m,
            change.rpe_rotation_rmse_rad
        )?;
    }
    for (names, status) in [
        (&report.only_in_baseline, "only_in_baseline"),
        (&report.only_in_candidate, "only_in_candidate"),
        (&report.not_comparable, "not_comparable"),
    ] {
        for name in names {
            writeln!(output, "{name:?} {status}")?;
        }
    }
    output.flush()?;
    Ok(())
}
fn read_report(path: &Path) -> Result<Vec<SequenceMetrics>, String> {
    let name = path.display();
    let text = std::fs::read_to_string(path).map_err(|error| format!("{name}: {error}"))?;
    read_metrics_csv(&text).map_err(|error| format!("{name}: {error:?}"))
}
fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let Some((command, rest)) = args.split_first() {
        if command == "evaluate" {
            return evaluate(rest);
        }
        if command == "compare" {
            return compare(rest);
        }
    }
    let period_ns = match args.as_slice() {
        [command] if command == "replay" => Some(None),
        [command, option, value] if command == "replay" && option == "--image-period-ns" => value
            .to_str()
            .and_then(|value| value.parse().ok())
            .map(Some),
        _ => None,
    };
    let Some(period_ns) = period_ns else {
        return Err(USAGE.into());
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
