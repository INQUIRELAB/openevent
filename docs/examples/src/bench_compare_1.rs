use std::process::Command;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Exercise the real CLI, then print the stable fields of its JSON report.
    // Time, memory, and the installed-reader set vary between machines.
    let path = std::env::temp_dir().join(format!("event-vision-sdk-book-compare-{}.raw", std::process::id()));
    std::fs::write(&path, b"% evt 3.0\n% format EVT3;width=4;height=4\n% end\n\x00\x80\x00\x00\x00\x28")?;
    let cli = std::env::current_exe()?.parent().ok_or("example has no directory")?.join(if cfg!(windows) { "event_vision_sdk.exe" } else { "event-vision-sdk" });
    let output = Command::new(cli).args(["bench", "--compare"]).arg(&path).args(["--reps", "1", "--json"]).output();
    std::fs::remove_file(&path)?;
    let output = output?;
    if !output.status.success() { return Err(String::from_utf8_lossy(&output.stderr).into_owned().into()); }
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let native = &report["readers"][0];
    if report["schema"] != "event_vision_sdk.bench-compare.v1" || native["reader"] != "event-vision-sdk" || native["events"] != 1 || native["same_output"] != "same" {
        return Err(format!("unexpected comparison report: {report}").into());
    }
    println!("reader: event-vision-sdk");
    println!("events: 1");
    println!("same output: same");
    println!("rival discovery: {} adapters", report["readers"].as_array().ok_or("missing readers")?.len() - 1);
    Ok(())
}
