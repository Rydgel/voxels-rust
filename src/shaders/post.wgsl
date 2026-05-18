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
@group(0) @binding(3)
var scene_depth: texture_depth_2d;
@group(0) @binding(4)
var depth_sampler: sampler;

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

fn depth_at(uv: vec2<f32>) -> f32 {
    return textureSample(scene_depth, depth_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)));
}

fn world_position_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let clip = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), depth, 1.0);
    let world = uniforms.inverse_view_projection * clip;
    return world.xyz / world.w;
}

fn screen_ao(pixel: vec2<i32>, uv: vec2<f32>, depth: f32, dimensions: vec2<u32>) -> f32 {
    if (depth >= 0.9998) {
        return 1.0;
    }

    let offsets = array<vec2<i32>, 16>(
        vec2<i32>(2, 0),
        vec2<i32>(-2, 0),
        vec2<i32>(0, 2),
        vec2<i32>(0, -2),
        vec2<i32>(2, 2),
        vec2<i32>(-2, 2),
        vec2<i32>(2, -2),
        vec2<i32>(-2, -2),
        vec2<i32>(3, 2),
        vec2<i32>(-3, 2),
        vec2<i32>(3, -2),
        vec2<i32>(-3, -2),
        vec2<i32>(6, 0),
        vec2<i32>(-6, 0),
        vec2<i32>(0, 6),
        vec2<i32>(0, -6),
    );

    let ambient_strength = clamp(uniforms.environment.y, 0.0, 1.0);
    let dimensions_f = vec2<f32>(f32(dimensions.x), f32(dimensions.y));
    let world_position = world_position_from_depth(uv, depth);
    let bias = 0.00055;
    var occlusion = 0.0;
    for (var index = 0; index < 16; index = index + 1) {
        let offset = offsets[index];
        let sample_uv = clamp(
            (vec2<f32>(pixel + offset) + vec2<f32>(0.5)) / dimensions_f,
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        let sample_depth = depth_at(sample_uv);
        let sample_position = world_position_from_depth(sample_uv, sample_depth);
        let depth_delta = depth - sample_depth;
        let world_distance = length(sample_position - world_position);
        let contact = smoothstep(bias, 0.0065, depth_delta);
        let range_fade = 1.0 - smoothstep(0.75, 9.0, world_distance);
        occlusion += contact * range_fade;
    }

    let normalized = occlusion / 16.0;
    return 1.0 - normalized * mix(0.20, 0.34, ambient_strength);
}

fn contact_shadow(pixel: vec2<i32>, uv: vec2<f32>, depth: f32, dimensions: vec2<u32>) -> f32 {
    if (depth >= 0.9998) {
        return 1.0;
    }

    let offsets = array<vec2<i32>, 12>(
        vec2<i32>(1, 0),
        vec2<i32>(-1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(0, -1),
        vec2<i32>(1, 1),
        vec2<i32>(-1, 1),
        vec2<i32>(1, -1),
        vec2<i32>(-1, -1),
        vec2<i32>(2, 1),
        vec2<i32>(-2, 1),
        vec2<i32>(1, 2),
        vec2<i32>(1, -2),
    );

    let dimensions_f = vec2<f32>(f32(dimensions.x), f32(dimensions.y));
    let world_position = world_position_from_depth(uv, depth);
    let view_distance = length(world_position - uniforms.camera_position.xyz);
    let near_strength = 1.0 - smoothstep(36.0, 310.0, view_distance);
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    var occlusion = 0.0;

    for (var index = 0; index < 12; index = index + 1) {
        let offset = offsets[index];
        let sample_uv = clamp(
            (vec2<f32>(pixel + offset) + vec2<f32>(0.5)) / dimensions_f,
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        let sample_depth = depth_at(sample_uv);
        let sample_position = world_position_from_depth(sample_uv, sample_depth);
        let valid = select(1.0, 0.0, sample_depth >= 0.9998);
        let depth_delta = depth - sample_depth;
        let world_distance = length(sample_position - world_position);
        let tight_contact = smoothstep(0.00035, 0.0048, depth_delta);
        let range_fade = 1.0 - smoothstep(0.08, 3.2, world_distance);
        occlusion += tight_contact * range_fade * valid;
    }

    let normalized = occlusion / 12.0;
    let strength = (0.16 + cave * 0.13 + (1.0 - ambient) * 0.06) * near_strength;
    return 1.0 - normalized * strength;
}

fn sun_screen_position() -> vec3<f32> {
    let sun_to_world = -normalize(uniforms.sun_direction.xyz);
    let sun_world = uniforms.camera_position.xyz + sun_to_world * 900.0;
    let clip = uniforms.view_projection * vec4<f32>(sun_world, 1.0);
    let ndc = clip.xyz / max(clip.w, 0.0001);
    return vec3<f32>(ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5), clip.w);
}

fn sun_shafts(uv: vec2<f32>, dimensions: vec2<u32>) -> vec3<f32> {
    let sun = sun_screen_position();
    let sun_uv = sun.xy;
    if (sun.z <= 0.0 || sun_uv.x < -0.25 || sun_uv.x > 1.25 || sun_uv.y < -0.25 || sun_uv.y > 1.25) {
        return vec3<f32>(0.0);
    }

    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let sun_intensity = uniforms.sun_direction.w;
    let dusk = 1.0 - smoothstep(0.42, 0.95, ambient);
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let ray_vector = sun_uv - uv;
    let radial = 1.0 - smoothstep(0.0, 0.95, length(ray_vector));
    var visibility = 0.0;
    var illumination = 0.0;

    for (var sample_index = 1; sample_index <= 18; sample_index = sample_index + 1) {
        let t = f32(sample_index) / 18.0;
        let sample_uv = clamp(uv + ray_vector * t, vec2<f32>(0.0), vec2<f32>(1.0));
        let sky_open = select(0.0, 1.0, depth_at(sample_uv) >= 0.9997);
        let scene = textureSample(scene_color, scene_sampler, sample_uv).rgb;
        let brightness = clamp(dot(scene, vec3<f32>(0.299, 0.587, 0.114)) * 1.55, 0.0, 1.0);
        let falloff = pow(1.0 - t, 1.35);
        visibility += sky_open * falloff;
        illumination += brightness * falloff;
    }

    let ray = (visibility / 18.0) * 0.75 + (illumination / 18.0) * 0.25;
    let sun_disk = 1.0 - smoothstep(0.0, 0.035, length(uv - sun_uv));
    let cave_boost = mix(1.0, 1.58, cave * (1.0 - rain * 0.55));
    let strength = (0.10 + dusk * 0.20) * sun_intensity * radial * (1.0 - underwater) * cave_boost;
    let subtle_noise = sin((uv.x + uv.y) * 130.0 + uniforms.environment.w * 0.7) * 0.006;
    return uniforms.sun_color.rgb * max(ray + sun_disk * 0.85 + subtle_noise, 0.0) * strength;
}

fn bloom_glow(uv: vec2<f32>, dimensions: vec2<u32>) -> vec3<f32> {
    let texel = 1.0 / vec2<f32>(f32(dimensions.x), f32(dimensions.y));
    let offsets = array<vec2<f32>, 8>(
        vec2<f32>(1.5, 0.0),
        vec2<f32>(-1.5, 0.0),
        vec2<f32>(0.0, 1.5),
        vec2<f32>(0.0, -1.5),
        vec2<f32>(3.0, 2.0),
        vec2<f32>(-3.0, 2.0),
        vec2<f32>(3.0, -2.0),
        vec2<f32>(-3.0, -2.0),
    );
    var glow = vec3<f32>(0.0);
    for (var index = 0; index < 8; index = index + 1) {
        let sample = textureSample(scene_color, scene_sampler, clamp(uv + offsets[index] * texel, vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
        let luma = dot(sample, vec3<f32>(0.299, 0.587, 0.114));
        glow += sample * smoothstep(0.62, 1.0, luma);
    }
    return glow / 8.0;
}

fn grade_color(input_color: vec3<f32>) -> vec3<f32> {
    var color = input_color;
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let night = 1.0 - ambient;
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let lightning = clamp(uniforms.weather.y, 0.0, 1.0);
    let warm = uniforms.horizon_color.rgb;
    let cool = vec3<f32>(0.68, 0.76, 1.0);
    color = mix(color, color * warm, (1.0 - smoothstep(0.48, 0.95, ambient)) * 0.10);
    color = mix(color, color * cool, night * 0.16 + rain * 0.10);
    color += vec3<f32>(0.55, 0.64, 0.90) * lightning * 0.20;
    color = color / (color + vec3<f32>(1.0));
    color = pow(clamp(color * 1.22, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.88));
    let luma = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    color = mix(vec3<f32>(luma), color, 1.08 + ambient * 0.08);
    return color;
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
    let gate = smoothstep(0.74, 1.0, hash21(cell + seed * 3.11));
    let drift = sin(time * (0.65 + seed * 0.03) + hash21(cell + seed * 7.0) * 6.28318) * 0.5 + 0.5;
    let particle = 1.0 - smoothstep(0.0, radius, distance(local, center));
    return particle * gate * (0.62 + drift * 0.38);
}

fn atmospheric_particles(uv: vec2<f32>, depth: f32, dimensions: vec2<u32>) -> vec3<f32> {
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    if (underwater > 0.01) {
        return vec3<f32>(0.0);
    }

    let aspect = f32(dimensions.x) / max(f32(dimensions.y), 1.0);
    let corrected_uv = vec2<f32>(uv.x * aspect, uv.y);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let night = 1.0 - ambient;
    let camera_sky_exposure = clamp(uniforms.camera_position.w, 0.0, 1.0);
    let scene_weight = select(0.28, 1.0, depth < 0.9998);

    let dust_a = particle_layer(corrected_uv + vec2<f32>(0.0, uniforms.environment.w * 0.012), 13.0, 4.0, vec2<f32>(0.010, -0.018), 0.060);
    let dust_b = particle_layer(corrected_uv + vec2<f32>(0.14, 0.0), 21.0, 19.0, vec2<f32>(-0.008, -0.026), 0.044);
    let dust = (dust_a * 0.70 + dust_b * 0.46) * cave * scene_weight * (1.0 - rain * 0.48);

    let firefly_a = particle_layer(corrected_uv, 9.0, 37.0, vec2<f32>(0.018, -0.010), 0.052);
    let firefly_b = particle_layer(corrected_uv + vec2<f32>(0.33, 0.21), 15.0, 71.0, vec2<f32>(-0.012, 0.006), 0.036);
    let firefly_mask = night * camera_sky_exposure * (1.0 - cave * 0.68) * (1.0 - rain * 0.70);
    let horizon_fade = 1.0 - smoothstep(0.04, 0.42, uv.y);
    let fireflies = (firefly_a * 0.52 + firefly_b * 0.34) * firefly_mask * horizon_fade;

    return vec3<f32>(0.62, 0.56, 0.45) * dust * 0.075
        + vec3<f32>(0.95, 0.86, 0.38) * fireflies * 0.18;
}

fn rain_overlay(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    if (rain <= 0.001 || uniforms.fog_color.a > 0.01) {
        return vec3<f32>(0.0);
    }

    let time = uniforms.environment.w;
    let near_weight = select(1.0, 0.42, depth < 0.9998);
    let slant = vec2<f32>(uv.x + uv.y * 0.28, uv.y);
    let layer_a = slant * vec2<f32>(70.0, 32.0) + vec2<f32>(time * -4.8, time * -13.0);
    let cell_a = floor(layer_a);
    let local_a = fract(layer_a);
    let drop_a = smoothstep(0.985, 1.0, hash21(cell_a)) * smoothstep(0.12, 0.0, abs(local_a.x - 0.50)) * smoothstep(0.92, 0.42, local_a.y);
    let layer_b = slant * vec2<f32>(42.0, 22.0) + vec2<f32>(time * -3.2, time * -9.0);
    let cell_b = floor(layer_b);
    let local_b = fract(layer_b);
    let drop_b = smoothstep(0.970, 1.0, hash21(cell_b + 17.0)) * smoothstep(0.15, 0.0, abs(local_b.x - 0.45)) * smoothstep(0.95, 0.35, local_b.y);
    let streak = (drop_a + drop_b * 0.7) * rain * near_weight;
    let mist = smoothstep(0.20, 1.0, rain) * (0.015 + uv.y * 0.025);
    return vec3<f32>(0.58, 0.68, 0.82) * streak * 0.34 + uniforms.fog_color.rgb * mist;
}

fn atmospheric_fog(color: vec3<f32>, uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let ambient = clamp(uniforms.environment.y, 0.0, 1.0);
    let camera_sky_exposure = clamp(uniforms.camera_position.w, 0.0, 1.0);
    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    if (underwater > 0.01) {
        return color;
    }

    if (depth >= 0.9998) {
        let horizon = smoothstep(0.12, 0.88, uv.y);
        let sky_mist = (0.035 + rain * 0.090 + (1.0 - ambient) * 0.035) * horizon;
        return mix(color, uniforms.fog_color.rgb, sky_mist);
    }

    let world_position = world_position_from_depth(uv, depth);
    let view_distance = length(world_position - uniforms.camera_position.xyz);
    let distance_fog = smoothstep(95.0, 1680.0, view_distance);
    let near_cave = smoothstep(18.0, 260.0, view_distance) * cave;
    let vertical_haze = smoothstep(36.0, 0.0, world_position.y) * cave;
    let storm_mist = rain * smoothstep(130.0, 1180.0, view_distance) * (0.20 + camera_sky_exposure * 0.80);
    let night = 1.0 - ambient;
    let storm_fog = mix(uniforms.fog_color.rgb, vec3<f32>(0.060, 0.072, 0.090), rain * 0.34);
    let fog_color = mix(storm_fog, vec3<f32>(0.014, 0.018, 0.025), cave * (0.70 + night * 0.25));
    let fog_amount = distance_fog * uniforms.environment.z * (0.22 + rain * 0.38)
        + near_cave * (0.18 + vertical_haze * 0.16)
        + storm_mist * 0.16;
    let softened = mix(color, fog_color, clamp(fog_amount, 0.0, 0.82));
    let low_contrast = mix(vec3<f32>(dot(softened, vec3<f32>(0.299, 0.587, 0.114))), softened, 1.0 - cave * 0.16);
    return low_contrast;
}

@fragment
fn fs_post(input: PostVertexOutput) -> @location(0) vec4<f32> {
    var color = textureSample(scene_color, scene_sampler, input.uv).rgb;
    let dimensions = textureDimensions(scene_depth);
    let size = vec2<f32>(f32(dimensions.x), f32(dimensions.y));
    let pixel = vec2<i32>(input.uv * size);
    let depth = depth_at(input.uv);
    let ao = screen_ao(pixel, input.uv, depth, dimensions);
    let contact = contact_shadow(pixel, input.uv, depth, dimensions);
    color *= ao * contact;
    color += bloom_glow(input.uv, dimensions) * 0.18;
    color += sun_shafts(input.uv, dimensions);
    color = atmospheric_fog(color, input.uv, depth);
    color = mix(color, uniforms.fog_color.rgb, uniforms.weather.x * 0.032 * smoothstep(0.20, 1.0, input.uv.y));
    color += rain_overlay(input.uv, depth);
    color += atmospheric_particles(input.uv, depth, dimensions);

    let underwater = clamp(uniforms.fog_color.a, 0.0, 1.0);
    if (underwater > 0.0) {
        let water_tint = vec3<f32>(0.035, 0.32, 0.42);
        let depth_fog = select(0.92, smoothstep(0.0, 0.985, depth), depth < 0.9998);
        let distance_fog = 0.38 + depth_fog * 0.42;
        color = mix(color, water_tint, underwater * distance_fog);
        color = mix(vec3<f32>(dot(color, vec3<f32>(0.299, 0.587, 0.114))), color, 0.64);
        color *= 0.82;
    }

    return vec4<f32>(grade_color(color), 1.0);
}
