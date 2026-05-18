use glam::{Mat4, Vec3};

use crate::renderer::{Movement, Uniforms};

const BASE_FLY_SPEED: f32 = 42.0;
const SPRINT_MULTIPLIER: f32 = 3.0;
const MOUSE_SENSITIVITY: f32 = 0.0032;
const LOOK_FOCUS_DISTANCE: f32 = 96.0;

pub struct Camera {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    fly_speed: f32,
    aspect: f32,
}

impl Camera {
    pub fn new(aspect: f32) -> Self {
        Self {
            position: Vec3::new(16.0, 36.0, 82.0),
            yaw: std::f32::consts::PI,
            pitch: -0.28,
            fly_speed: BASE_FLY_SPEED,
            aspect,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.aspect = width as f32 / height.max(1) as f32;
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw -= delta_x * MOUSE_SENSITIVITY;
        self.pitch = (self.pitch - delta_y * MOUSE_SENSITIVITY).clamp(-1.45, 1.45);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.fly_speed = (self.fly_speed * (1.0 + delta * 0.12)).clamp(8.0, 420.0);
    }

    pub fn pan(&mut self, movement: Movement, dt: f32) {
        let speed = self.fly_speed
            * if movement.sprint {
                SPRINT_MULTIPLIER
            } else {
                1.0
            }
            * dt;
        let forward = self.horizontal_forward();
        let right = Vec3::new(-forward.z, 0.0, forward.x);
        let direction = forward * movement.forward + right * movement.right + Vec3::Y * movement.up;

        if direction.length_squared() > 0.0 {
            self.position += direction.normalize() * speed;
        }
    }

    pub fn uniforms(&self) -> Uniforms {
        let eye = self.eye();
        let view_projection = self.view_projection();

        Uniforms {
            view_projection: view_projection.to_cols_array_2d(),
            inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
            light_view_projection: Mat4::IDENTITY.to_cols_array_2d(),
            camera_position: [eye.x, eye.y, eye.z, 1.0],
            sun_direction: [0.0, -1.0, 0.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 1.0],
            sky_color: [0.58, 0.68, 0.78, 1.0],
            horizon_color: [0.70, 0.76, 0.82, 1.0],
            fog_color: [0.58, 0.68, 0.78, 1.0],
            environment: [0.0, 1.0, 1.0, 0.0],
            weather: [0.0, 0.0, 1.0, 0.0],
        }
    }

    pub fn view_projection(&self) -> Mat4 {
        let view = Mat4::look_at_rh(self.position, self.lod_center(), Vec3::Y);
        let projection = Mat4::perspective_rh(55.0_f32.to_radians(), self.aspect, 0.1, 4000.0);
        projection * view
    }

    pub fn stream_center(&self) -> Vec3 {
        self.position
    }

    pub fn lod_center(&self) -> Vec3 {
        self.position + self.forward() * LOOK_FOCUS_DISTANCE
    }

    pub fn eye(&self) -> Vec3 {
        self.position
    }

    pub fn set_position(&mut self, position: Vec3) {
        self.position = position;
    }

    pub fn look_direction(&self) -> Vec3 {
        self.forward()
    }

    pub fn right_direction(&self) -> Vec3 {
        let forward = self.horizontal_forward();
        Vec3::new(-forward.z, 0.0, forward.x)
    }

    fn forward(&self) -> Vec3 {
        let horizontal = self.pitch.cos();
        Vec3::new(
            self.yaw.sin() * horizontal,
            self.pitch.sin(),
            self.yaw.cos() * horizontal,
        )
        .normalize()
    }

    pub fn horizontal_forward(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos()).normalize()
    }
}
