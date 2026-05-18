struct Uniforms {
    view_projection: mat4x4<f32>,
    inverse_view_projection: mat4x4<f32>,
    light_view_projection: mat4x4<f32>,
    camera_position: vec4<f32>,
    sun_direction: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,
    horizon_color: vec4<f32>,
    fog_color: vec4<f32>,
    environment: vec4<f32>,
    weather: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) lighting: vec3<f32>,
    @location(4) texture: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) wave: f32,
    @location(4) surface: f32,
    @location(5) water_data: vec3<f32>,
};

@vertex
fn vs_water(input: VertexInput) -> VertexOutput {
    let time = uniforms.environment.w;
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    var position = input.position;
    let wave_a = sin(position.x * 0.31 + time * 1.35);
    let wave_b = cos(position.z * 0.27 - time * 1.10);
    let rain_ripple = sin(position.x * 1.75 + position.z * 1.35 + time * 7.5) * 0.5
        + cos(position.x * -1.25 + position.z * 1.65 - time * 6.9) * 0.5;
    let wave = (wave_a + wave_b) * 0.5 + rain_ripple * rain * 0.32;
    if (input.normal.y > 0.5) {
        position.y += wave * (0.055 + rain * 0.035);
    }

    var output: VertexOutput;
    output.world_position = position;
    output.normal = normalize(input.normal + vec3<f32>(wave * 0.10, 0.0, -wave * 0.08));
    output.color = input.color;
    output.wave = wave;
    output.surface = select(0.0, 1.0, input.normal.y > 0.5);
    output.water_data = input.lighting;
    output.clip_position = uniforms.view_projection * vec4<f32>(position, 1.0);
    return output;
}

fn hash2(point: vec2<f32>) -> f32 {
    return fract(sin(dot(point, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn foam_noise(point: vec2<f32>) -> f32 {
    let cell = floor(point);
    let local = fract(point);
    let blend = local * local * (3.0 - 2.0 * local);
    let a = hash2(cell);
    let b = hash2(cell + vec2<f32>(1.0, 0.0));
    let c = hash2(cell + vec2<f32>(0.0, 1.0));
    let d = hash2(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}

fn ring_ripple(point: vec2<f32>, time: f32, rain: f32) -> f32 {
    let cell = floor(point);
    let local = fract(point) - vec2<f32>(0.5);
    let seed = hash2(cell + 31.0);
    let phase = fract(time * (1.05 + seed * 0.65) + seed);
    let radius = phase * 0.64;
    let ring = 1.0 - smoothstep(0.015, 0.060, abs(length(local) - radius));
    let fade = (1.0 - phase) * smoothstep(0.62, 1.0, seed);
    return ring * fade * rain;
}

fn caustic_pattern(position: vec3<f32>, time: f32) -> f32 {
    let flow_a = sin(position.x * 1.22 + position.z * 0.84 + time * 1.8);
    let flow_b = cos(position.x * -0.72 + position.z * 1.36 - time * 1.35);
    let lace = sin((position.x + position.z) * 2.10 + flow_a * 0.65 + time * 2.2);
    return smoothstep(1.05, 2.20, flow_a + flow_b + lace * 0.42);
}

@fragment
fn fs_water(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.normal);
    let view_vector = uniforms.camera_position.xyz - input.world_position;
    let view_distance = length(view_vector);
    let view_direction = normalize(view_vector);
    let sun_direction = normalize(uniforms.sun_direction.xyz);
    let sun_intensity = uniforms.sun_direction.w;
    let ambient_strength = uniforms.environment.y;
    let camera_sky_exposure = clamp(uniforms.camera_position.w, 0.0, 1.0);
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let lightning = clamp(uniforms.weather.y, 0.0, 1.0);
    let water_depth = clamp(input.water_data.x, 0.0, 1.0);
    let shoreline = clamp(input.water_data.y, 0.0, 1.0) * input.surface;

    let fresnel = pow(1.0 - clamp(dot(normal, view_direction), 0.0, 1.0), 3.0);
    let sun_amount = max(dot(normal, -sun_direction), 0.0);
    let sparkle = pow(max(dot(normal, normalize(view_direction - sun_direction)), 0.0), 96.0)
        * sun_amount
        * sun_intensity
        * camera_sky_exposure;
    let sky_reflection = mix(uniforms.horizon_color.rgb, uniforms.sky_color.rgb, clamp(normal.y * 0.5 + 0.5, 0.0, 1.0)) * camera_sky_exposure;
    let shallow_color = vec3<f32>(0.055, 0.38, 0.34);
    let deep_color = vec3<f32>(0.012, 0.095, 0.18);
    let depth_color = mix(shallow_color, deep_color, smoothstep(0.15, 0.95, water_depth));
    let depth_tint = mix(depth_color, input.color, 0.36 + input.wave * 0.05);
    var color = mix(depth_tint, sky_reflection, 0.24 + fresnel * 0.42);
    color += uniforms.sun_color.rgb * sparkle * (0.38 + rain * 0.18);
    let time = uniforms.environment.w;
    let foam_lines = sin(input.world_position.x * 2.2 + time * 1.7) + cos(input.world_position.z * 2.0 - time * 1.4);
    let foam_patch = foam_noise(input.world_position.xz * 0.85 + vec2<f32>(time * 0.05, -time * 0.035));
    let shore_wave = sin(input.world_position.x * 4.2 + input.world_position.z * 1.7 + time * 2.8) * 0.5 + 0.5;
    let shore_foam = shoreline * smoothstep(0.18, 0.86, shore_wave * 0.48 + foam_patch * 0.52);
    let crest = smoothstep(1.30, 1.82, foam_lines + foam_patch * 0.55 + input.wave * 0.75) * input.surface;
    let shore_sparkle = smoothstep(0.72, 1.0, fract((input.world_position.x + input.world_position.z) * 0.5 + foam_patch)) * input.surface * 0.18;
    let rain_dots = smoothstep(0.82, 1.0, foam_noise(input.world_position.xz * 5.5 + time * vec2<f32>(0.9, -0.7))) * rain * input.surface;
    let rain_rings = (
        ring_ripple(input.world_position.xz * 1.65 + vec2<f32>(0.1, 0.7), time, rain)
        + ring_ripple(input.world_position.xz * 2.25 + vec2<f32>(5.3, -1.7), time * 1.17, rain) * 0.7
    ) * input.surface;
    let foam = clamp(crest * (0.22 + rain * 0.12) + shore_foam * 0.44 + shore_sparkle + rain_dots * 0.18 + rain_rings * 0.20, 0.0, 0.68) * camera_sky_exposure;
    color = mix(color, vec3<f32>(0.82, 0.95, 1.0), foam);
    let caustic = caustic_pattern(input.world_position, time) * input.surface * (1.0 - water_depth) * camera_sky_exposure * (1.0 - rain * 0.45);
    color += vec3<f32>(0.26, 0.52, 0.58) * caustic * 0.11;
    color += vec3<f32>(0.55, 0.68, 1.0) * lightning * 0.22;
    color *= 0.72 + ambient_strength * 0.36 * camera_sky_exposure;

    let fog = smoothstep(420.0, 1500.0, view_distance) * uniforms.environment.z;
    color = mix(color, uniforms.fog_color.rgb, fog * 0.55);
    color = mix(color, vec3<f32>(0.03, 0.24, 0.30), underwater * 0.36);

    let alpha = clamp(0.48 + water_depth * 0.13 + shoreline * 0.06 + fresnel * 0.18 + underwater * 0.12, 0.46, 0.86);
    return vec4<f32>(pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.92)), alpha);
}
