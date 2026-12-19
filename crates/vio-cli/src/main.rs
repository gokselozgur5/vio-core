#![forbid(unsafe_code)]
use std::{error::Error, io, process::ExitCode};
use vio_cli::{parse_frame, parse_imu, replay, write_poses, RecordError};
fn run() -> Result<(), Box<dyn Error>> {
    if !std::env::args_os().skip(1).eq(["replay"]) {
        return Err(concat!(
            "usage: vio-cli replay < INPUT\n",
            "imu T WX WY WZ AX AY AZ (ns, rad/s, m/s²)\n",
            "frame T WIDTH HEIGHT PIXEL... (ns, decimal grayscale bytes in row order)"
        )
        .into());
    }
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
