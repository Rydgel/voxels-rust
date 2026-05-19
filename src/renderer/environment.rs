use glam::Vec3;

use super::EnvironmentPreset;

pub(super) struct Environment {
    pub(super) time_of_day: f32,
    pub(super) sun_direction: Vec3,
    pub(super) sun_color: Vec3,
    pub(super) sky_color: Vec3,
    pub(super) horizon_color: Vec3,
    pub(super) fog_color: Vec3,
    pub(super) sun_intensity: f32,
    pub(super) ambient_strength: f32,
    pub(super) fog_strength: f32,
    pub(super) rain_strength: f32,
    pub(super) lightning: f32,
}

pub(super) fn environment_at(time: f32, preset: EnvironmentPreset) -> Environment {
    let auto_time_of_day = (time * 0.012 + 0.18).fract();
    let time_of_day = match preset {
        EnvironmentPreset::Auto | EnvironmentPreset::Storm => auto_time_of_day,
        EnvironmentPreset::ClearDay => 0.25,
        EnvironmentPreset::Sunset => 0.50,
        EnvironmentPreset::Night => 0.75,
    };
    let angle = time_of_day * std::f32::consts::TAU;
    let sun_height = angle.sin();
    let sun_direction = Vec3::new(angle.cos() * 0.42, -sun_height, -0.68).normalize();
    let daylight = smoothstep(-0.08, 0.28, sun_height);
    let sunset = (1.0 - (sun_height - 0.06).abs() / 0.22).clamp(0.0, 1.0);
    let rain_strength = match preset {
        EnvironmentPreset::ClearDay | EnvironmentPreset::Sunset | EnvironmentPreset::Night => 0.0,
        EnvironmentPreset::Storm => 0.92,
        EnvironmentPreset::Auto => {
            let front_a = (time * 0.0039).sin() * 0.5 + 0.5;
            let front_b = (time * 0.0017 + 2.4).sin() * 0.5 + 0.5;
            let storm_front = smoothstep(0.78, 0.94, front_a * 0.62 + front_b * 0.38);
            let shower_wave = (time * 0.028 + (time * 0.006).sin() * 1.3).sin() * 0.5 + 0.5;
            storm_front * smoothstep(0.34, 0.78, shower_wave)
        }
    };
    let lightning_seed = (time * 0.19 + (time * 0.049).sin() * 2.0).sin() * 0.5 + 0.5;
    let lightning_threshold = if preset == EnvironmentPreset::Storm {
        0.955
    } else {
        0.988
    };
    let lightning_gate = smoothstep(lightning_threshold, 0.998, lightning_seed)
        * smoothstep(0.62, 0.92, rain_strength);
    let lightning_pulse = (1.0 - (time * 6.0).fract()).powf(18.0) * lightning_gate;

    let moonlight = (1.0 - daylight) * (1.0 - sunset * 0.55);
    let sky_color = Vec3::new(0.020, 0.030, 0.070)
        .lerp(Vec3::new(0.58, 0.70, 0.88), daylight)
        .lerp(Vec3::new(0.95, 0.48, 0.28), sunset * 0.35)
        .lerp(Vec3::new(0.16, 0.18, 0.22), rain_strength * 0.45)
        .lerp(Vec3::new(0.72, 0.78, 0.90), lightning_pulse * 0.55);
    let horizon_color = Vec3::new(0.050, 0.055, 0.095)
        .lerp(Vec3::new(0.72, 0.80, 0.88), daylight)
        .lerp(Vec3::new(1.00, 0.58, 0.34), sunset * 0.55)
        .lerp(Vec3::new(0.22, 0.24, 0.28), rain_strength * 0.42)
        .lerp(Vec3::new(0.82, 0.86, 0.96), lightning_pulse * 0.45);
    let sun_color = Vec3::new(1.12, 1.02, 0.82)
        .lerp(Vec3::new(1.00, 0.47, 0.24), sunset * 0.75)
        .lerp(Vec3::new(0.42, 0.52, 0.78), moonlight)
        .lerp(Vec3::new(0.76, 0.82, 0.95), rain_strength * 0.35)
        .lerp(Vec3::new(1.0, 1.0, 1.0), lightning_pulse * 0.75);
    let fog_color = horizon_color
        .lerp(sky_color, 0.45)
        .lerp(Vec3::new(0.035, 0.045, 0.075), moonlight * 0.55)
        .lerp(Vec3::new(0.18, 0.20, 0.23), rain_strength * 0.36);

    Environment {
        time_of_day,
        sun_direction,
        sun_color,
        sky_color,
        horizon_color,
        fog_color,
        sun_intensity: (daylight + moonlight * 0.18) * (1.0 - rain_strength * 0.32)
            + lightning_pulse * 0.75,
        ambient_strength: (0.10 + daylight * 0.88 + moonlight * 0.08)
            * (1.0 - rain_strength * 0.22)
            + lightning_pulse * 0.38,
        fog_strength: 0.18 + daylight * 0.54 + sunset * 0.16 + rain_strength * 0.24,
        rain_strength,
        lightning: lightning_pulse,
    }
}

pub(super) fn clear_color_at(time: f32, preset: EnvironmentPreset) -> wgpu::Color {
    let environment = environment_at(time, preset);
    wgpu::Color {
        r: environment.sky_color.x as f64,
        g: environment.sky_color.y as f64,
        b: environment.sky_color.z as f64,
        a: 1.0,
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
