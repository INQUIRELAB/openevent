fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = unievent_cli::cli_main(&args, None);
    if code != 0 {
        std::process::exit(code);
    }
}
