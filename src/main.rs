fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        env_logger::init();
        if let Err(error) = voxels_engine::run() {
            eprintln!("voxels_engine failed: {error}");
        }
    }
}
