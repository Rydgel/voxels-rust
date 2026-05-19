use winit::window::Window;

use crate::renderer::DebugStats;

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn update_debug_hud(window: &Window, fps: f32, stats: &DebugStats) {
    window.set_title(&format_debug_title(fps, stats));
}

#[cfg(target_arch = "wasm32")]
pub(super) fn update_debug_hud(window: &Window, fps: f32, stats: &DebugStats) {
    window.set_title(&format_debug_title(fps, stats));

    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let Some(overlay) = document.get_element_by_id("debug-overlay") else {
        return;
    };

    overlay.set_inner_html(&format_debug_overlay(fps, stats));
}

fn format_debug_title(fps: f32, stats: &DebugStats) -> String {
    format!(
        "Voxels Engine | {:.0} FPS | {}{}{} | env {} t:{:.2} rain:{:.2} bolt:{:.2} | biome {} | block {} | chunks {}/{}/{} | state GQ:{} G:{} L:{} MQ:{} M:{} R:{} U:{} | gen {} | mesh jobs {} ready {} | mesh {}v/{}t | LOD F:{} S2:{} S4:{} | eye {:.0},{:.0},{:.0} c({},{}) -> target {:.0},{:.0},{:.0} c({},{}) | stream c({},{})",
        fps,
        if stats.free_fly { "free-fly" } else { "player" },
        if stats.grounded { " grounded" } else { "" },
        if stats.swimming { " swimming" } else { "" },
        stats.environment_label,
        stats.time_of_day,
        stats.rain_strength,
        stats.lightning,
        stats.biome.label(),
        stats.selected_block.label(),
        stats.loaded_chunks,
        stats.drawable_chunks,
        stats.visible_chunks,
        stats.runtime_queued_generation_chunks,
        stats.runtime_generating_chunks,
        stats.runtime_loaded_chunks,
        stats.runtime_queued_mesh_chunks,
        stats.runtime_meshing_chunks,
        stats.runtime_ready_cpu_mesh_chunks,
        stats.runtime_uploaded_gpu_mesh_chunks,
        stats.pending_generation_jobs,
        stats.pending_mesh_jobs,
        stats.ready_mesh_uploads,
        stats.vertices,
        stats.triangles,
        stats.full_lod_chunks,
        stats.surface_step_2_chunks,
        stats.surface_step_4_chunks,
        stats.camera_eye.x,
        stats.camera_eye.y,
        stats.camera_eye.z,
        stats.camera_chunk.x,
        stats.camera_chunk.z,
        stats.camera_target.x,
        stats.camera_target.y,
        stats.camera_target.z,
        stats.target_chunk.x,
        stats.target_chunk.z,
        stats.stream_chunk.x,
        stats.stream_chunk.z
    )
}

#[cfg(target_arch = "wasm32")]
fn format_debug_overlay(fps: f32, stats: &DebugStats) -> String {
    format!(
        "\
<strong>Voxels Engine</strong><br>\
FPS: {:.0}<br>\
Chunks: {} loaded / {} drawable / {} visible<br>\
State: {} gen queued / {} generating / {} loaded / {} mesh queued / {} meshing / {} ready / {} uploaded<br>\
LOD: {} full / {} step-2 / {} step-4<br>\
Jobs: {} generation / {} mesh / {} ready for GPU<br>\
Mesh: {} vertices / {} triangles<br>\
Mode: {}{}{}<br>\
Environment: {} / time {:.2} / rain {:.2} / lightning {:.2}<br>\
Biome: {}<br>\
Block: {}<br>\
Camera: ({:.1}, {:.1}, {:.1}) chunk ({}, {})<br>\
Target: ({:.1}, {:.1}, {:.1}) chunk ({}, {})<br>\
Stream chunk: ({}, {})",
        fps,
        stats.loaded_chunks,
        stats.drawable_chunks,
        stats.visible_chunks,
        stats.runtime_queued_generation_chunks,
        stats.runtime_generating_chunks,
        stats.runtime_loaded_chunks,
        stats.runtime_queued_mesh_chunks,
        stats.runtime_meshing_chunks,
        stats.runtime_ready_cpu_mesh_chunks,
        stats.runtime_uploaded_gpu_mesh_chunks,
        stats.full_lod_chunks,
        stats.surface_step_2_chunks,
        stats.surface_step_4_chunks,
        stats.pending_generation_jobs,
        stats.pending_mesh_jobs,
        stats.ready_mesh_uploads,
        stats.vertices,
        stats.triangles,
        if stats.free_fly { "free-fly" } else { "player" },
        if stats.grounded { " grounded" } else { "" },
        if stats.swimming { " swimming" } else { "" },
        stats.environment_label,
        stats.time_of_day,
        stats.rain_strength,
        stats.lightning,
        stats.biome.label(),
        stats.selected_block.label(),
        stats.camera_eye.x,
        stats.camera_eye.y,
        stats.camera_eye.z,
        stats.camera_chunk.x,
        stats.camera_chunk.z,
        stats.camera_target.x,
        stats.camera_target.y,
        stats.camera_target.z,
        stats.target_chunk.x,
        stats.target_chunk.z,
        stats.stream_chunk.x,
        stats.stream_chunk.z,
    )
}
