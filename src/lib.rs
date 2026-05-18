mod app;
mod camera;
mod renderer;
mod voxel;

pub use app::run;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn wasm_start() -> Result<(), JsValue> {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    run().map_err(|error| JsValue::from_str(&error.to_string()))
}
