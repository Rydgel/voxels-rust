use std::cell::RefCell;
use std::collections::HashSet;
use std::error::Error;
use std::rc::Rc;
use std::sync::Arc;

use web_time::Instant;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ControlFlow, DeviceEvents, EventLoop};
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes};

use crate::renderer::{
    DebugStats, EnvironmentPreset, Movement, PlaceBlock, RenderStatus, Renderer,
};

pub fn run() -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    #[allow(deprecated)]
    event_loop.listen_device_events(DeviceEvents::WhenFocused);

    let state = Rc::new(RefCell::new(AppState::default()));
    let state_for_loop = state.clone();

    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::EventLoopExtWebSys;
        #[allow(deprecated)]
        event_loop.spawn(move |event, event_loop| handle_event(event, event_loop, &state_for_loop));
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        #[allow(deprecated)]
        event_loop
            .run(move |event, event_loop| handle_event(event, event_loop, &state_for_loop))?;
        Ok(())
    }
}

#[derive(Default)]
struct AppState {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    keys: Keys,
    last_frame: Option<Instant>,
    hud: HudState,
    mouse_look: bool,
    raw_mouse_motion: bool,
    saw_raw_mouse_motion: bool,
    last_cursor: Option<(f64, f64)>,
    #[cfg(target_arch = "wasm32")]
    renderer_loading: bool,
}

fn handle_event(
    event: Event<()>,
    event_loop: &winit::event_loop::ActiveEventLoop,
    state: &Rc<RefCell<AppState>>,
) {
    match event {
        Event::Resumed => ensure_window_and_renderer(event_loop, state),
        Event::WindowEvent { event, window_id } => {
            let mut state_ref = state.borrow_mut();
            let Some(window) = state_ref.window.as_ref().cloned() else {
                return;
            };
            if window.id() != window_id {
                return;
            }

            match event {
                WindowEvent::CloseRequested => event_loop.exit(),
                WindowEvent::Resized(size) => {
                    if let Some(renderer) = state_ref.renderer.as_mut() {
                        renderer.resize(size);
                    }
                }
                WindowEvent::RedrawRequested => {
                    let now = Instant::now();
                    let dt = state_ref
                        .last_frame
                        .replace(now)
                        .map(|last| now.duration_since(last).as_secs_f32())
                        .unwrap_or(1.0 / 60.0)
                        .min(0.08);
                    let movement = state_ref.keys.movement();
                    let mut debug_stats = None;

                    if let Some(renderer) = state_ref.renderer.as_mut() {
                        renderer.update(dt, movement);
                        match renderer.render() {
                            RenderStatus::Drawn | RenderStatus::Skipped => {}
                            RenderStatus::NeedsReconfigure => {
                                let size = renderer.window().inner_size();
                                renderer.resize(size);
                            }
                            RenderStatus::OutOfMemory => event_loop.exit(),
                        }
                        debug_stats = Some(renderer.debug_stats());
                    }

                    if let Some(stats) = debug_stats {
                        if state_ref.hud.record_frame(dt) {
                            update_debug_hud(&window, state_ref.hud.fps(), &stats);
                        }
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if event.state == ElementState::Pressed
                        && matches!(event.logical_key, Key::Named(NamedKey::Escape))
                    {
                        release_mouse(&window);
                        state_ref.mouse_look = false;
                        if let Some(renderer) = state_ref.renderer.as_mut() {
                            renderer.set_mining(false);
                        }
                        state_ref.raw_mouse_motion = false;
                        state_ref.saw_raw_mouse_motion = false;
                        state_ref.last_cursor = None;
                    }
                    if event.state == ElementState::Pressed
                        && !event.repeat
                        && is_controller_toggle_key(
                            &event.physical_key,
                            &event.logical_key,
                            event.text.as_deref(),
                        )
                    {
                        if let Some(renderer) = state_ref.renderer.as_mut() {
                            renderer.toggle_controller_mode();
                        }
                    }
                    if event.state == ElementState::Pressed
                        && !event.repeat
                        && let Some(preset) = environment_preset_shortcut(&event.physical_key)
                        && let Some(renderer) = state_ref.renderer.as_mut()
                    {
                        renderer.set_environment_preset(preset);
                    }
                    if event.state == ElementState::Pressed
                        && !event.repeat
                        && let Some(block) = place_block_shortcut(
                            &event.physical_key,
                            &event.logical_key,
                            event.text.as_deref(),
                        )
                        && let Some(renderer) = state_ref.renderer.as_mut()
                    {
                        renderer.select_place_block(block);
                    }
                    state_ref.keys.set(
                        &event.physical_key,
                        &event.logical_key,
                        event.text.as_deref(),
                        event.state == ElementState::Pressed,
                    );
                }
                WindowEvent::MouseInput {
                    button,
                    state: mouse_state,
                    ..
                } => {
                    if mouse_state == ElementState::Pressed {
                        match button {
                            MouseButton::Left if state_ref.mouse_look => {
                                if let Some(renderer) = state_ref.renderer.as_mut() {
                                    renderer.set_mining(true);
                                }
                            }
                            MouseButton::Left => {
                                state_ref.raw_mouse_motion = capture_mouse(&window);
                                state_ref.mouse_look = true;
                                state_ref.saw_raw_mouse_motion = false;
                                state_ref.last_cursor = None;
                            }
                            MouseButton::Right if state_ref.mouse_look => {
                                if let Some(renderer) = state_ref.renderer.as_mut() {
                                    renderer.place_selected_block();
                                }
                            }
                            MouseButton::Right => {
                                state_ref.raw_mouse_motion = capture_mouse(&window);
                                state_ref.mouse_look = true;
                                state_ref.saw_raw_mouse_motion = false;
                                state_ref.last_cursor = None;
                            }
                            _ => {}
                        }
                    } else if button == MouseButton::Left {
                        if let Some(renderer) = state_ref.renderer.as_mut() {
                            renderer.set_mining(false);
                        }
                    }
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let current = (position.x, position.y);
                    if state_ref.mouse_look
                        && (!state_ref.raw_mouse_motion || !state_ref.saw_raw_mouse_motion)
                    {
                        if let Some((last_x, last_y)) = state_ref.last_cursor {
                            let delta_x = (current.0 - last_x) as f32;
                            let delta_y = (current.1 - last_y) as f32;
                            if let Some(renderer) = state_ref.renderer.as_mut() {
                                renderer.orbit_camera(delta_x, delta_y);
                            }
                        }
                        state_ref.last_cursor = Some(current);
                    }
                }
                WindowEvent::Focused(false) => {
                    release_mouse(&window);
                    state_ref.mouse_look = false;
                    if let Some(renderer) = state_ref.renderer.as_mut() {
                        renderer.set_mining(false);
                    }
                    state_ref.raw_mouse_motion = false;
                    state_ref.saw_raw_mouse_motion = false;
                    state_ref.last_cursor = None;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(position) => position.y as f32 / 80.0,
                    };
                    let mouse_look = state_ref.mouse_look;
                    if let Some(renderer) = state_ref.renderer.as_mut() {
                        if mouse_look {
                            renderer.cycle_place_block(scroll.signum() as i32);
                        } else {
                            renderer.zoom_camera(scroll);
                        }
                    }
                }
                _ => {}
            }
        }
        Event::DeviceEvent {
            event: DeviceEvent::MouseMotion { delta },
            ..
        } => {
            let mut state_ref = state.borrow_mut();
            if !state_ref.mouse_look || !state_ref.raw_mouse_motion {
                return;
            }
            state_ref.saw_raw_mouse_motion = true;
            state_ref.last_cursor = None;
            if let Some(renderer) = state_ref.renderer.as_mut() {
                renderer.orbit_camera(delta.0 as f32, delta.1 as f32);
            }
        }
        Event::AboutToWait => {
            if let Some(window) = state.borrow().window.as_ref() {
                window.request_redraw();
            }
        }
        _ => {}
    }
}

fn capture_mouse(window: &Window) -> bool {
    if window.set_cursor_grab(CursorGrabMode::Locked).is_ok() {
        window.set_cursor_visible(false);
        return true;
    }

    let confined = window.set_cursor_grab(CursorGrabMode::Confined).is_ok();
    window.set_cursor_visible(!confined);
    false
}

fn release_mouse(window: &Window) {
    let _ = window.set_cursor_grab(CursorGrabMode::None);
    window.set_cursor_visible(true);
}

#[derive(Default)]
struct HudState {
    frame_count: u32,
    elapsed: f32,
    fps: f32,
}

impl HudState {
    fn record_frame(&mut self, dt: f32) -> bool {
        self.frame_count += 1;
        self.elapsed += dt;

        if self.elapsed < 0.25 {
            return false;
        }

        self.fps = self.frame_count as f32 / self.elapsed;
        self.frame_count = 0;
        self.elapsed = 0.0;
        true
    }

    fn fps(&self) -> f32 {
        self.fps
    }
}

fn ensure_window_and_renderer(
    event_loop: &winit::event_loop::ActiveEventLoop,
    state: &Rc<RefCell<AppState>>,
) {
    {
        let state_ref = state.borrow();
        if state_ref.window.is_some() || state_ref.renderer_loading() {
            return;
        }
    }

    #[allow(unused_mut)]
    let mut attributes = WindowAttributes::default()
        .with_title("Voxels Engine")
        .with_inner_size(LogicalSize::new(1280.0, 720.0));

    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::WindowAttributesExtWebSys;
        attributes = attributes.with_append(true);
    }

    let window = Arc::new(
        event_loop
            .create_window(attributes)
            .expect("window creation failed"),
    );
    {
        let mut state_ref = state.borrow_mut();
        state_ref.window = Some(window.clone());
        state_ref.set_renderer_loading(true);
    }
    start_renderer(state, window);
}

#[cfg(not(target_arch = "wasm32"))]
fn update_debug_hud(window: &Window, fps: f32, stats: &DebugStats) {
    window.set_title(&format_debug_title(fps, stats));
}

#[cfg(target_arch = "wasm32")]
fn update_debug_hud(window: &Window, fps: f32, stats: &DebugStats) {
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

impl AppState {
    #[cfg(target_arch = "wasm32")]
    fn renderer_loading(&self) -> bool {
        self.renderer_loading
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn renderer_loading(&self) -> bool {
        false
    }

    #[cfg(target_arch = "wasm32")]
    fn set_renderer_loading(&mut self, loading: bool) {
        self.renderer_loading = loading;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_renderer_loading(&mut self, _loading: bool) {}
}

#[cfg(not(target_arch = "wasm32"))]
fn start_renderer(state: &Rc<RefCell<AppState>>, window: Arc<Window>) {
    let renderer =
        pollster::block_on(Renderer::new(window)).expect("renderer initialization failed");
    let mut state_ref = state.borrow_mut();
    state_ref.renderer = Some(renderer);
    state_ref.set_renderer_loading(false);
}

#[cfg(target_arch = "wasm32")]
fn start_renderer(state: &Rc<RefCell<AppState>>, window: Arc<Window>) {
    let state = state.clone();
    wasm_bindgen_futures::spawn_local(async move {
        match Renderer::new(window).await {
            Ok(renderer) => {
                let mut state = state.borrow_mut();
                state.renderer = Some(renderer);
                state.set_renderer_loading(false);
            }
            Err(error) => {
                state.borrow_mut().set_renderer_loading(false);
                log::error!("renderer initialization failed: {error}");
            }
        }
    });
}

#[derive(Default)]
struct Keys {
    active: HashSet<ControlBinding>,
}

impl Keys {
    fn set(
        &mut self,
        physical_key: &PhysicalKey,
        logical_key: &Key,
        text: Option<&str>,
        pressed: bool,
    ) {
        let Some(binding) = control_binding(physical_key, logical_key, text) else {
            return;
        };

        if pressed {
            self.active.insert(binding);
        } else {
            self.active.remove(&binding);
        }
    }

    fn movement(&self) -> Movement {
        Movement {
            forward: axis(
                self.active_action(ControlAction::Forward),
                self.active_action(ControlAction::Backward),
            ),
            right: axis(
                self.active_action(ControlAction::Right),
                self.active_action(ControlAction::Left),
            ),
            up: axis(
                self.active_action(ControlAction::Up),
                self.active_action(ControlAction::Down),
            ),
            jump: self.active_action(ControlAction::Jump),
            sprint: self.active_action(ControlAction::Sprint),
        }
    }

    fn active_action(&self, action: ControlAction) -> bool {
        self.active.iter().any(|binding| binding.action() == action)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlAction {
    Forward,
    Left,
    Backward,
    Right,
    Up,
    Down,
    Jump,
    Sprint,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum ControlBinding {
    ForwardZ,
    ForwardW,
    LeftQ,
    LeftA,
    BackwardS,
    RightD,
    UpE,
    JumpSpace,
    UpPage,
    DownC,
    DownControl,
    DownPage,
    SprintShift,
    ArrowForward,
    ArrowLeft,
    ArrowBackward,
    ArrowRight,
}

impl ControlBinding {
    fn action(self) -> ControlAction {
        match self {
            Self::ForwardZ | Self::ForwardW | Self::ArrowForward => ControlAction::Forward,
            Self::LeftQ | Self::LeftA | Self::ArrowLeft => ControlAction::Left,
            Self::BackwardS | Self::ArrowBackward => ControlAction::Backward,
            Self::RightD | Self::ArrowRight => ControlAction::Right,
            Self::UpE | Self::UpPage => ControlAction::Up,
            Self::DownC | Self::DownControl | Self::DownPage => ControlAction::Down,
            Self::JumpSpace => ControlAction::Jump,
            Self::SprintShift => ControlAction::Sprint,
        }
    }
}

fn control_binding(
    physical_key: &PhysicalKey,
    logical_key: &Key,
    text: Option<&str>,
) -> Option<ControlBinding> {
    text.and_then(character_binding)
        .or_else(|| logical_binding(logical_key))
        .or_else(|| physical_binding(physical_key))
}

fn is_controller_toggle_key(
    physical_key: &PhysicalKey,
    logical_key: &Key,
    text: Option<&str>,
) -> bool {
    text.is_some_and(|text| text.eq_ignore_ascii_case("f"))
        || matches!(logical_key, Key::Character(character) if character.eq_ignore_ascii_case("f"))
        || matches!(physical_key, PhysicalKey::Code(KeyCode::KeyF))
}

fn place_block_shortcut(
    physical_key: &PhysicalKey,
    logical_key: &Key,
    text: Option<&str>,
) -> Option<PlaceBlock> {
    physical_place_block_shortcut(physical_key)
        .or_else(|| text.and_then(character_place_block_shortcut))
        .or_else(|| match logical_key {
            Key::Character(character) => character_place_block_shortcut(character.as_str()),
            _ => None,
        })
}

fn physical_place_block_shortcut(key: &PhysicalKey) -> Option<PlaceBlock> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };

    match code {
        KeyCode::Digit1 => Some(PlaceBlock::Stone),
        KeyCode::Digit2 => Some(PlaceBlock::Dirt),
        KeyCode::Digit3 => Some(PlaceBlock::Grass),
        KeyCode::Digit4 => Some(PlaceBlock::Wood),
        KeyCode::Digit5 => Some(PlaceBlock::Leaves),
        KeyCode::Digit6 => Some(PlaceBlock::Light),
        _ => None,
    }
}

fn character_place_block_shortcut(character: &str) -> Option<PlaceBlock> {
    match character {
        "1" | "&" => Some(PlaceBlock::Stone),
        "2" | "é" => Some(PlaceBlock::Dirt),
        "3" | "\"" => Some(PlaceBlock::Grass),
        "4" | "'" => Some(PlaceBlock::Wood),
        "5" | "(" => Some(PlaceBlock::Leaves),
        "6" | "-" => Some(PlaceBlock::Light),
        _ => None,
    }
}

fn environment_preset_shortcut(physical_key: &PhysicalKey) -> Option<EnvironmentPreset> {
    let PhysicalKey::Code(code) = physical_key else {
        return None;
    };

    match code {
        KeyCode::F5 => Some(EnvironmentPreset::ClearDay),
        KeyCode::F6 => Some(EnvironmentPreset::Sunset),
        KeyCode::F7 => Some(EnvironmentPreset::Night),
        KeyCode::F8 => Some(EnvironmentPreset::Storm),
        KeyCode::F9 => Some(EnvironmentPreset::Auto),
        _ => None,
    }
}

fn logical_binding(key: &Key) -> Option<ControlBinding> {
    match key {
        Key::Character(character) => character_binding(character.as_str()),
        Key::Named(NamedKey::ArrowUp) => Some(ControlBinding::ArrowForward),
        Key::Named(NamedKey::ArrowLeft) => Some(ControlBinding::ArrowLeft),
        Key::Named(NamedKey::ArrowDown) => Some(ControlBinding::ArrowBackward),
        Key::Named(NamedKey::ArrowRight) => Some(ControlBinding::ArrowRight),
        Key::Named(NamedKey::Space) => Some(ControlBinding::JumpSpace),
        Key::Named(NamedKey::PageUp) => Some(ControlBinding::UpPage),
        Key::Named(NamedKey::Shift) => Some(ControlBinding::SprintShift),
        Key::Named(NamedKey::Control) => Some(ControlBinding::DownControl),
        Key::Named(NamedKey::PageDown) => Some(ControlBinding::DownPage),
        _ => None,
    }
}

fn character_binding(character: &str) -> Option<ControlBinding> {
    match character.to_lowercase().as_str() {
        "z" => Some(ControlBinding::ForwardZ),
        "w" => Some(ControlBinding::ForwardW),
        "q" => Some(ControlBinding::LeftQ),
        "a" => Some(ControlBinding::LeftA),
        "s" => Some(ControlBinding::BackwardS),
        "d" => Some(ControlBinding::RightD),
        "e" => Some(ControlBinding::UpE),
        " " => Some(ControlBinding::JumpSpace),
        "c" => Some(ControlBinding::DownC),
        _ => None,
    }
}

fn physical_binding(key: &PhysicalKey) -> Option<ControlBinding> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };

    match code {
        KeyCode::KeyZ => Some(ControlBinding::ForwardZ),
        KeyCode::KeyW => Some(ControlBinding::ForwardW),
        KeyCode::KeyQ => Some(ControlBinding::LeftQ),
        KeyCode::KeyA => Some(ControlBinding::LeftA),
        KeyCode::KeyS => Some(ControlBinding::BackwardS),
        KeyCode::KeyD => Some(ControlBinding::RightD),
        KeyCode::KeyE => Some(ControlBinding::UpE),
        KeyCode::Space => Some(ControlBinding::JumpSpace),
        KeyCode::PageUp => Some(ControlBinding::UpPage),
        KeyCode::KeyC => Some(ControlBinding::DownC),
        KeyCode::ShiftLeft | KeyCode::ShiftRight => Some(ControlBinding::SprintShift),
        KeyCode::ControlLeft | KeyCode::ControlRight => Some(ControlBinding::DownControl),
        KeyCode::PageDown => Some(ControlBinding::DownPage),
        KeyCode::ArrowUp => Some(ControlBinding::ArrowForward),
        KeyCode::ArrowLeft => Some(ControlBinding::ArrowLeft),
        KeyCode::ArrowDown => Some(ControlBinding::ArrowBackward),
        KeyCode::ArrowRight => Some(ControlBinding::ArrowRight),
        _ => None,
    }
}

fn axis(positive: bool, negative: bool) -> f32 {
    match (positive, negative) {
        (true, false) => 1.0,
        (false, true) => -1.0,
        _ => 0.0,
    }
}
