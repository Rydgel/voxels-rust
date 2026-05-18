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
@group(0) @binding(1)
var scene_color: texture_2d<f32>;
@group(0) @binding(2)
var scene_sampler: sampler;

struct PostVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vertex_index: u32) -> PostVertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let position = positions[vertex_index];
    var output: PostVertexOutput;
    output.clip_position = vec4<f32>(position, 0.0, 1.0);
    output.uv = position * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    return output;
}

fn sun_screen_position() -> vec3<f32> {
    let sun_to_world = -normalize(uniforms.sun_direction.xyz);
    let sun_world = uniforms.camera_position.xyz + sun_to_world * 900.0;
    let clip = uniforms.view_projection * vec4<f32>(sun_world, 1.0);
    let ndc = clip.xyz / max(clip.w, 0.0001);
    return vec3<f32>(ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5), clip.w);
}

fn sun_shafts(uv: vec2<f32>) -> vec3<f32> {
    let sun = sun_screen_position();
    let sun_uv = sun.xy;
    if (sun.z <= 0.0 || sun_uv.x < -0.25 || sun_uv.x > 1.25 || sun_uv.y < -0.25 || sun_uv.y > 1.25) {
        return vec3<f32>(0.0);
    }

    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let dusk = 1.0 - smoothstep(0.42, 0.95, ambient);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let ray_vector = sun_uv - uv;
    let radial = 1.0 - smoothstep(0.0, 0.95, length(ray_vector));
    var illumination = 0.0;
    for (var sample_index = 1; sample_index <= 12; sample_index = sample_index + 1) {
        let t = f32(sample_index) / 12.0;
        let sample_uv = clamp(uv + ray_vector * t, vec2<f32>(0.0), vec2<f32>(1.0));
        let scene = textureSample(scene_color, scene_sampler, sample_uv).rgb;
        let brightness = clamp(dot(scene, vec3<f32>(0.299, 0.587, 0.114)) * 1.35, 0.0, 1.0);
        illumination += brightness * pow(1.0 - t, 1.2);
    }

    let sun_disk = 1.0 - smoothstep(0.0, 0.035, length(uv - sun_uv));
    let cave_boost = mix(1.0, 1.40, cave * (1.0 - rain * 0.55));
    let strength = (0.05 + dusk * 0.13) * uniforms.sun_direction.w * radial * (1.0 - clamp(uniforms.fog_color.a, 0.0, 1.0)) * cave_boost;
    return uniforms.sun_color.rgb * (illumination / 12.0 + sun_disk * 0.65) * strength;
}

fn bloom_glow(uv: vec2<f32>) -> vec3<f32> {
    let dimensions = textureDimensions(scene_color);
    let texel = 1.0 / vec2<f32>(f32(dimensions.x), f32(dimensions.y));
    let offsets = array<vec2<f32>, 6>(
        vec2<f32>(1.5, 0.0),
        vec2<f32>(-1.5, 0.0),
        vec2<f32>(0.0, 1.5),
        vec2<f32>(0.0, -1.5),
        vec2<f32>(2.5, 2.0),
        vec2<f32>(-2.5, -2.0),
    );
    var glow = vec3<f32>(0.0);
    for (var index = 0; index < 6; index = index + 1) {
        let sample = textureSample(scene_color, scene_sampler, clamp(uv + offsets[index] * texel, vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
        let luma = dot(sample, vec3<f32>(0.299, 0.587, 0.114));
        glow += sample * smoothstep(0.64, 1.0, luma);
    }
    return glow / 6.0;
}

fn grade_color(input_color: vec3<f32>) -> vec3<f32> {
    var color = input_color;
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let night = 1.0 - ambient;
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let lightning = clamp(uniforms.weather.y, 0.0, 1.0);
    color = mix(color, color * uniforms.horizon_color.rgb, (1.0 - smoothstep(0.48, 0.95, ambient)) * 0.10);
    color = mix(color, color * vec3<f32>(0.68, 0.76, 1.0), night * 0.16 + rain * 0.10);
    color += vec3<f32>(0.55, 0.64, 0.90) * lightning * 0.20;
    color = color / (color + vec3<f32>(1.0));
    color = pow(clamp(color * 1.22, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.88));
    let luma = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    return mix(vec3<f32>(luma), color, 1.08 + ambient * 0.08);
}

fn hash21(point: vec2<f32>) -> f32 {
    return fract(sin(dot(point, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn particle_layer(uv: vec2<f32>, scale: f32, seed: f32, speed: vec2<f32>, radius: f32) -> f32 {
    let time = uniforms.environment.w;
    let layer_uv = uv * scale + speed * time;
    let cell = floor(layer_uv);
    let local = fract(layer_uv);
    let center = vec2<f32>(hash21(cell + seed), hash21(cell + seed * 1.73 + 9.2));
    let gate = smoothstep(0.76, 1.0, hash21(cell + seed * 3.11));
    let drift = sin(time * (0.65 + seed * 0.03) + hash21(cell + seed * 7.0) * 6.28318) * 0.5 + 0.5;
    let particle = 1.0 - smoothstep(0.0, radius, distance(local, center));
    return particle * gate * (0.62 + drift * 0.38);
}

fn atmospheric_particles(uv: vec2<f32>) -> vec3<f32> {
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    if (underwater > 0.01) {
        return vec3<f32>(0.0);
    }

    let dimensions = textureDimensions(scene_color);
    let aspect = f32(dimensions.x) / max(f32(dimensions.y), 1.0);
    let corrected_uv = vec2<f32>(uv.x * aspect, uv.y);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let night = 1.0 - ambient;
    let camera_sky_exposure = clamp(uniforms.camera_position.w, 0.0, 1.0);

    let dust_a = particle_layer(corrected_uv + vec2<f32>(0.0, uniforms.environment.w * 0.012), 12.0, 4.0, vec2<f32>(0.010, -0.018), 0.060);
    let dust_b = particle_layer(corrected_uv + vec2<f32>(0.14, 0.0), 19.0, 19.0, vec2<f32>(-0.008, -0.026), 0.044);
    let dust = (dust_a * 0.68 + dust_b * 0.42) * cave * (1.0 - rain * 0.48);

    let firefly_a = particle_layer(corrected_uv, 8.0, 37.0, vec2<f32>(0.018, -0.010), 0.052);
    let firefly_b = particle_layer(corrected_uv + vec2<f32>(0.33, 0.21), 13.0, 71.0, vec2<f32>(-0.012, 0.006), 0.036);
    let firefly_mask = night * camera_sky_exposure * (1.0 - cave * 0.68) * (1.0 - rain * 0.70);
    let horizon_fade = 1.0 - smoothstep(0.04, 0.42, uv.y);
    let fireflies = (firefly_a * 0.48 + firefly_b * 0.30) * firefly_mask * horizon_fade;

    return vec3<f32>(0.62, 0.56, 0.45) * dust * 0.065
        + vec3<f32>(0.95, 0.86, 0.38) * fireflies * 0.15;
}

fn rain_overlay(uv: vec2<f32>) -> vec3<f32> {
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    if (rain <= 0.001 || uniforms.fog_color.a > 0.01) {
        return vec3<f32>(0.0);
    }

    let time = uniforms.environment.w;
    let slant = vec2<f32>(uv.x + uv.y * 0.28, uv.y);
    let layer = slant * vec2<f32>(58.0, 28.0) + vec2<f32>(time * -4.0, time * -11.0);
    let cell = floor(layer);
    let local = fract(layer);
    let drop = smoothstep(0.975, 1.0, hash21(cell)) * smoothstep(0.14, 0.0, abs(local.x - 0.50)) * smoothstep(0.92, 0.38, local.y);
    let mist = smoothstep(0.20, 1.0, rain) * (0.015 + uv.y * 0.025);
    return vec3<f32>(0.58, 0.68, 0.82) * drop * rain * 0.30 + uniforms.fog_color.rgb * mist;
}

fn atmospheric_fog(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    if (underwater > 0.01) {
        return color;
    }

    let horizon = smoothstep(0.16, 0.92, uv.y);
    let radial_depth = smoothstep(0.08, 0.86, distance(uv, vec2<f32>(0.5, 0.58)));
    let storm_fog = mix(uniforms.fog_color.rgb, vec3<f32>(0.060, 0.072, 0.090), rain * 0.34);
    let fog_color = mix(storm_fog, vec3<f32>(0.014, 0.018, 0.025), cave * (0.70 + (1.0 - ambient) * 0.22));
    let amount = horizon * (0.035 + rain * 0.080)
        + radial_depth * uniforms.environment.z * 0.070
        + cave * (0.075 + horizon * 0.070);
    return mix(color, fog_color, clamp(amount, 0.0, 0.48));
}

@fragment
fn fs_post(input: PostVertexOutput) -> @location(0) vec4<f32> {
    var color = textureSample(scene_color, scene_sampler, input.uv).rgb;
    color += bloom_glow(input.uv) * 0.14;
    color += sun_shafts(input.uv);
    color = atmospheric_fog(color, input.uv);
    color = mix(color, uniforms.fog_color.rgb, uniforms.weather.x * 0.032 * smoothstep(0.20, 1.0, input.uv.y));
    color += rain_overlay(input.uv);
    color += atmospheric_particles(input.uv);
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    if (underwater > 0.0) {
        let water_tint = vec3<f32>(0.035, 0.32, 0.42);
        color = mix(color, water_tint, underwater * 0.56);
        color = mix(vec3<f32>(dot(color, vec3<f32>(0.299, 0.587, 0.114))), color, 0.66);
        color *= 0.84;
    }
    return vec4<f32>(grade_color(color), 1.0);
}
