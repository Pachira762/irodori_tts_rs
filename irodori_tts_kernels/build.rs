use std::path::PathBuf;

use cudaforge::Result;

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/snake.cu");
    println!("cargo:rerun-if-changed=src/swiglu.cu");
    println!("cargo:rerun-if-changed=src/rms_norm.cu");
    println!("cargo:rerun-if-changed=src/rope.cu");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let bindings = cudaforge::KernelBuilder::new()
        .source_glob("src/*.cu")
        .arg("-O3")
        .arg("-std=c++17")
        .arg("--use_fast_math")
        .build_ptx()?;
    bindings.write(out_dir.join("ptx.rs"))
}
