#![forbid(unsafe_code)]
use std::{error::Error, io, num::NonZeroU64, process::ExitCode};
use vio_cli::{parse_frame, parse_imu, replay, require_clean_streams, write_poses};
use vio_cli::{Frame, RecordError};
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
    for (index, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (tag, payload) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let context = |error| format!("input line {}: {error:?}", index + 1);
        match tag {
            "imu" => imu.push(parse_imu(payload).map_err(context)?),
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
        require_clean_streams(&image_ns, &inertial_ns, period_ns, NonZeroU64::MAX)?;
    }
    let mut output = io::stdout().lock();
    write_poses(&mut output, &replay(&imu, &frames)?)?;
    io::Write::flush(&mut output)?;
    Ok(())
}
fn main() -> ExitCode {
    if let Err(error) = run() {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
