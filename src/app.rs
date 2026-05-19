use std::cell::RefCell;
use std::error::Error;
use std::rc::Rc;
use std::sync::Arc;

use web_time::Instant;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ControlFlow, DeviceEvents, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes};

use crate::renderer::{RenderStatus, Renderer};

mod debug_hud;
mod input;

use debug_hud::update_debug_hud;
use input::{Keys, environment_preset_shortcut, is_controller_toggle_key, place_block_shortcut};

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
