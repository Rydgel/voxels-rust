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

fn hash2(cell: vec2<f32>) -> f32 {
    return fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn value_noise(point: vec2<f32>) -> f32 {
    let cell = floor(point);
    let local = fract(point);
    let blend = local * local * (3.0 - 2.0 * local);
    let a = hash2(cell);
    let b = hash2(cell + vec2<f32>(1.0, 0.0));
    let c = hash2(cell + vec2<f32>(0.0, 1.0));
    let d = hash2(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}

fn cloud_noise(point: vec2<f32>) -> f32 {
    var value = 0.0;
    var amplitude = 0.55;
    var frequency = 1.0;
    for (var octave = 0; octave < 4; octave = octave + 1) {
        value += value_noise(point * frequency) * amplitude;
        frequency *= 2.07;
        amplitude *= 0.52;
    }
    return value;
}

struct SkyVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vertex_index: u32) -> SkyVertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let position = positions[vertex_index];
    var output: SkyVertexOutput;
    output.clip_position = vec4<f32>(position, 0.0, 1.0);
    output.ndc = position;
    return output;
}

@fragment
fn fs_sky(input: SkyVertexOutput) -> @location(0) vec4<f32> {
    let far_clip = vec4<f32>(input.ndc, 1.0, 1.0);
    let far_world_h = uniforms.inverse_view_projection * far_clip;
    let far_world = far_world_h.xyz / far_world_h.w;
    let view_direction = normalize(far_world - uniforms.camera_position.xyz);

    let sun_direction = normalize(uniforms.sun_direction.xyz);
    let sun_to_world = -sun_direction;
    let sun_intensity = uniforms.sun_direction.w;
    let ambient_strength = uniforms.environment.y;
    let sky_time = uniforms.environment.w;
    let night = 1.0 - clamp(ambient_strength, 0.0, 1.0);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let lightning = clamp(uniforms.weather.y, 0.0, 1.0);

    let height = clamp(view_direction.y * 0.5 + 0.5, 0.0, 1.0);
    let gradient = smoothstep(0.08, 0.88, height);
    var color = mix(uniforms.horizon_color.rgb, uniforms.sky_color.rgb, gradient);
    color = mix(color, vec3<f32>(0.070, 0.080, 0.095), rain * (0.36 + 0.22 * (1.0 - gradient)));

    let sun_dot = max(dot(view_direction, sun_to_world), 0.0);
    let sun_disk = smoothstep(0.99955, 0.99992, sun_dot) * sun_intensity;
    let sun_glow = pow(sun_dot, 280.0) * sun_intensity * 0.55;
    let horizon_glow = pow(max(dot(normalize(vec3<f32>(view_direction.x, 0.0, view_direction.z)), normalize(vec3<f32>(sun_to_world.x, 0.0, sun_to_world.z))), 0.0), 6.0)
        * (1.0 - gradient)
        * sun_intensity
        * 0.16;
    color += uniforms.sun_color.rgb * (sun_disk + sun_glow + horizon_glow);

    let moon_direction = -sun_to_world;
    let moon_dot = max(dot(view_direction, moon_direction), 0.0);
    let moon_disk = smoothstep(0.99970, 0.99992, moon_dot) * night;
    let moon_inner_shadow = smoothstep(0.99978, 0.99993, dot(view_direction, normalize(moon_direction + vec3<f32>(0.055, 0.025, 0.0)))) * night;
    let moon_glow = pow(moon_dot, 180.0) * night * 0.20;
    color += vec3<f32>(0.62, 0.72, 1.0) * moon_glow;
    color += vec3<f32>(0.78, 0.84, 0.96) * max(moon_disk - moon_inner_shadow * 0.56, 0.0);

    let cloud_height = smoothstep(0.06, 0.42, view_direction.y) * (1.0 - smoothstep(0.82, 0.98, view_direction.y));
    let cloud_plane = view_direction.xz / max(view_direction.y + 0.22, 0.08);
    let wind = vec2<f32>(sky_time * 0.010, sky_time * 0.004);
    let cloud_base = cloud_noise(cloud_plane * 0.82 + wind);
    let cloud_detail = cloud_noise(cloud_plane * 2.15 - wind * 1.6);
    let cloud_mask = smoothstep(0.50 - rain * 0.18, 0.74 - rain * 0.10, cloud_base + cloud_detail * 0.22);
    let storm_ceiling = smoothstep(-0.08, 0.32, view_direction.y) * (1.0 - smoothstep(0.72, 0.96, view_direction.y));
    let cloud_alpha = clamp(cloud_mask * cloud_height * (1.0 - night * 0.72) + rain * storm_ceiling * 0.58, 0.0, 1.0);
    let cloud_shadow = mix(0.72, 1.0, sun_intensity) * (1.0 - rain * 0.44);
    let cloud_lit = mix(uniforms.horizon_color.rgb * cloud_shadow, vec3<f32>(1.0, 0.96, 0.88), sun_intensity * (1.0 - rain * 0.55));
    let cloud_silver = pow(max(dot(view_direction, sun_to_world), 0.0), 18.0) * sun_intensity * cloud_alpha;
    color = mix(color, cloud_lit + uniforms.sun_color.rgb * cloud_silver * 0.45, cloud_alpha * (0.68 + rain * 0.18));
    color += vec3<f32>(0.70, 0.78, 1.0) * lightning * (0.22 + storm_ceiling * 0.55);

    let star_cell = floor(view_direction.xz * 720.0 + view_direction.y * 180.0);
    let star_seed = fract(sin(dot(star_cell, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let twinkle = 0.72 + sin(sky_time * 2.8 + star_seed * 31.0) * 0.28;
    let star_visibility = 1.0 - rain * 0.92;
    let star = smoothstep(0.9978, 1.0, star_seed) * night * smoothstep(0.18, 0.70, view_direction.y) * twinkle * star_visibility;
    let rare_star = smoothstep(0.99955, 1.0, star_seed) * night * smoothstep(0.24, 0.80, view_direction.y) * star_visibility;
    color += vec3<f32>(0.74, 0.82, 1.0) * star + vec3<f32>(1.0, 0.92, 0.72) * rare_star * 1.4;

    return vec4<f32>(pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.92)), 1.0);
}
