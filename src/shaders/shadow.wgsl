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
var voxel_atlas: texture_2d<f32>;
@group(0) @binding(2)
var voxel_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) lighting: vec3<f32>,
    @location(4) texture: vec3<f32>,
};

struct ShadowOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) texture: vec3<f32>,
};

@vertex
fn vs_shadow(input: VertexInput) -> ShadowOutput {
    let world_position = input.position + wind_offset(input.position, input.texture);
    var output: ShadowOutput;
    output.clip_position = uniforms.light_view_projection * vec4<f32>(world_position, 1.0);
    output.texture = input.texture;
    return output;
}

@fragment
fn fs_shadow(input: ShadowOutput) {
    let atlas = atlas_sample(input.texture);
    if (cutout_material(input.texture) && atlas.a < 0.5) {
        discard;
    }
}

fn wind_offset(position: vec3<f32>, texture_coord: vec3<f32>) -> vec3<f32> {
    let tile = floor(texture_coord.z + 0.5);
    let wind_material = tile == 16.0 || tile == 17.0;
    if (!wind_material) {
        return vec3<f32>(0.0);
    }

    let blade_height = clamp(texture_coord.y, 0.0, 1.0);
    let anchor = smoothstep(0.10, 1.0, blade_height);
    let time = uniforms.environment.w;
    let gust = sin(time * 0.85 + position.x * 0.070 - position.z * 0.055) * 0.5 + 0.5;
    let phase_a = time * 2.55 + position.x * 0.27 + position.z * 0.19;
    let phase_b = time * 4.10 + position.x * -0.13 + position.z * 0.31;
    let sway = (sin(phase_a) * 0.62 + sin(phase_b) * 0.24) * (0.045 + gust * 0.055) * uniforms.weather.z * anchor;
    let direction = normalize(vec2<f32>(0.72 + sin(position.z * 0.11) * 0.22, 0.46 + cos(position.x * 0.09) * 0.18));

    return vec3<f32>(direction.x * sway, 0.0, direction.y * sway);
}

fn atlas_sample(texture_coord: vec3<f32>) -> vec4<f32> {
    let tiles_per_row = 5.0;
    let tile = floor(texture_coord.z + 0.5);
    let tile_y = floor(tile / tiles_per_row);
    let tile_xy = vec2<f32>(tile - tile_y * tiles_per_row, tile_y);
    let local = fract(texture_coord.xy);
    let texel_padding = 0.5 / vec2<f32>(textureDimensions(voxel_atlas));
    let tile_size = vec2<f32>(1.0 / tiles_per_row);
    let uv = tile_xy * tile_size + local * (tile_size - texel_padding * 2.0) + texel_padding;
    return textureSample(voxel_atlas, voxel_sampler, uv);
}

fn cutout_material(texture_coord: vec3<f32>) -> bool {
    let tile = floor(texture_coord.z + 0.5);
    return tile == 16.0 || tile == 17.0;
}
