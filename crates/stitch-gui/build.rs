//! Embeds the Windows `.ico` application icon into `rustorama-gui.exe` via Windows SDK `rc.exe`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/rustorama.rc");
    println!("cargo:rerun-if-changed=assets/rustorama_icon.ico");

    #[cfg(target_os = "windows")]
    {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let res_file = out_dir.join("rustorama.res");
        let rc_input = PathBuf::from("assets/rustorama.rc");

        let rc_exe = find_rc_exe().unwrap_or_else(|| PathBuf::from("rc.exe"));
        let status = Command::new(&rc_exe)
            .args(["/fo", res_file.to_str().unwrap(), rc_input.to_str().unwrap()])
            .status();

        if let Ok(s) = status
            && s.success()
        {
            println!("cargo:rustc-link-arg-bin=rustorama-gui={}", res_file.display());
        } else {
            println!("cargo:warning=Could not compile Windows icon resource with rc.exe");
        }
    }
}

#[cfg(target_os = "windows")]
fn find_rc_exe() -> Option<PathBuf> {
    let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let entries = std::fs::read_dir(kits).ok()?;
    let mut versions: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    for dir in versions.into_iter().rev() {
        let candidate = dir.join("x64").join("rc.exe");
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}
