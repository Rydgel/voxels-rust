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
var shadow_map: texture_depth_2d;
@group(0) @binding(2)
var shadow_sampler: sampler_comparison;
@group(0) @binding(3)
var voxel_atlas: texture_2d<f32>;
@group(0) @binding(4)
var voxel_sampler: sampler;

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
    @location(3) lighting: vec3<f32>,
    @location(4) shadow_position: vec4<f32>,
    @location(5) texture: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let world_position = input.position + wind_offset(input.position, input.texture);
    output.world_position = world_position;
    output.normal = input.normal;
    output.color = input.color;
    output.lighting = input.lighting;
    output.texture = input.texture;
    output.shadow_position = uniforms.light_view_projection * vec4<f32>(world_position, 1.0);
    output.clip_position = uniforms.view_projection * vec4<f32>(world_position, 1.0);
    return output;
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
    let wind_boost = uniforms.weather.z;
    let sway = (sin(phase_a) * 0.62 + sin(phase_b) * 0.24) * (0.045 + gust * 0.055) * wind_boost * anchor;
    let direction = normalize(vec2<f32>(0.72 + sin(position.z * 0.11) * 0.22, 0.46 + cos(position.x * 0.09) * 0.18));

    return vec3<f32>(direction.x * sway, 0.0, direction.y * sway);
}

fn shadow_visibility(shadow_position: vec4<f32>, normal: vec3<f32>, sun_direction: vec3<f32>, view_distance: f32) -> f32 {
    let projected = shadow_position.xyz / shadow_position.w;
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || projected.z <= 0.0 || projected.z >= 1.0) {
        return 1.0;
    }

    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    let surface_angle = 1.0 - clamp(dot(normal, -sun_direction), 0.0, 1.0);
    let distance_softness = smoothstep(70.0, 520.0, view_distance);
    let sample_radius = mix(1.05, 2.55, distance_softness);
    let bias = max(0.0016, surface_angle * 0.0048 + distance_softness * 0.0014);
    var visibility = 0.0;
    var total_weight = 0.0;
    for (var y = -2; y <= 2; y = y + 1) {
        for (var x = -2; x <= 2; x = x + 1) {
            let sample_offset = vec2<f32>(f32(x), f32(y));
            let weight = 1.0 - smoothstep(1.35, 3.15, length(sample_offset));
            let offset = sample_offset * texel * sample_radius;
            visibility += textureSampleCompare(shadow_map, shadow_sampler, uv + offset, projected.z - bias) * weight;
            total_weight += weight;
        }
    }

    let filtered = visibility / max(total_weight, 0.0001);
    let far_fade = smoothstep(340.0, 1120.0, view_distance);
    return mix(filtered, 1.0, far_fade * 0.62);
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

fn wettable_material(texture_coord: vec3<f32>) -> bool {
    let tile = floor(texture_coord.z + 0.5);
    return tile != 14.0 && tile != 15.0 && tile != 16.0 && tile != 17.0 && tile != 18.0;
}

fn relief_material(texture_coord: vec3<f32>) -> bool {
    let tile = floor(texture_coord.z + 0.5);
    return tile != 14.0 && tile != 15.0 && tile != 16.0 && tile != 17.0 && tile != 19.0;
}

fn hash21(point: vec2<f32>) -> f32 {
    return fract(sin(dot(point, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn material_relief(position: vec3<f32>, normal: vec3<f32>, texture_coord: vec3<f32>) -> vec4<f32> {
    if (!relief_material(texture_coord)) {
        return vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }

    let tile = floor(texture_coord.z + 0.5);
    let local = fract(texture_coord.xy);
    let edge_distance = min(min(local.x, 1.0 - local.x), min(local.y, 1.0 - local.y));
    let edge = 1.0 - smoothstep(0.018, 0.088, edge_distance);
    let corner_distance = max(min(local.x, 1.0 - local.x), min(local.y, 1.0 - local.y));
    let corner = 1.0 - smoothstep(0.045, 0.165, corner_distance);
    let cell = floor(local * 18.0 + position.xz * 0.11 + vec2<f32>(tile * 3.7, tile * 1.9));
    let grain_seed = hash21(cell);
    let broad = sin(position.x * 0.21 + position.y * 0.13 + position.z * 0.17 + tile * 1.31) * 0.5 + 0.5;
    let grain = (grain_seed - 0.5) * 0.070 + (broad - 0.5) * 0.035;
    let sediment = sin((local.y + position.y * 0.021 + tile * 0.073) * 58.0) * 0.5 + 0.5;
    let horizontal_face = smoothstep(0.62, 0.96, abs(normal.y));
    let layers = smoothstep(0.48, 0.90, sediment) * (1.0 - horizontal_face) * 0.040;
    let crack_line = min(abs(fract(local.x * 5.0 + grain_seed * 0.35) - 0.5), abs(fract(local.y * 5.0 + broad * 0.25) - 0.5));
    let crack = (1.0 - smoothstep(0.010, 0.036, crack_line)) * smoothstep(0.78, 0.98, grain_seed) * 0.22;
    let edge_wear = (edge * 0.62 + corner * 0.38) * (0.72 + hash21(floor(position.xz) + tile) * 0.28);
    let shade = clamp(1.0 + grain + layers - crack - edge * 0.045, 0.72, 1.18);

    return vec4<f32>(shade, edge_wear, corner, crack);
}

fn material_ao_strength(texture_coord: vec3<f32>, camera_cave: f32) -> f32 {
    let tile = floor(texture_coord.z + 0.5);
    var strength = 0.92;
    if (tile == 14.0 || tile == 15.0) {
        strength = 0.24;
    } else if (tile == 16.0 || tile == 17.0 || tile == 9.0) {
        strength = 0.54;
    } else if (tile == 5.0 || tile == 6.0) {
        strength = 0.76;
    } else if (tile == 3.0 || tile == 4.0 || tile == 10.0 || tile == 11.0 || tile == 12.0 || tile == 18.0) {
        strength = 1.08;
    }

    return clamp(strength + camera_cave * 0.16, 0.16, 1.20);
}

fn cloud_shadow(position: vec3<f32>, rain: f32, daylight_reach: f32) -> f32 {
    let time = uniforms.environment.w;
    let wind_a = vec2<f32>(time * 0.55, time * 0.19);
    let wind_b = vec2<f32>(time * -0.23, time * 0.37);
    let broad = sin(position.x * 0.012 + position.z * 0.017 + wind_a.x) * 0.5 + 0.5;
    let ribbons = sin(position.x * -0.027 + position.z * 0.020 + wind_a.y) * 0.5 + 0.5;
    let detail = sin(position.x * 0.058 + position.z * -0.045 + wind_b.x) * 0.5 + 0.5;
    let cloud = smoothstep(0.50, 0.86, broad * 0.50 + ribbons * 0.34 + detail * 0.16);
    let broken_edge = 0.78 + hash21(floor(position.xz * 0.045 + wind_b)) * 0.22;
    let strength = (0.18 + rain * 0.08) * daylight_reach * (1.0 - rain * 0.38);
    return mix(1.0, broken_edge, cloud * strength);
}

fn foliage_transmission(texture_coord: vec3<f32>, normal: vec3<f32>, view_direction: vec3<f32>, sun_direction: vec3<f32>, daylight_reach: f32, rain: f32) -> vec3<f32> {
    let tile = floor(texture_coord.z + 0.5);
    if (!(tile == 9.0 || tile == 16.0 || tile == 17.0)) {
        return vec3<f32>(0.0);
    }

    let backlit = pow(max(dot(view_direction, sun_direction), 0.0), 2.2);
    let grazing = pow(1.0 - max(dot(normal, view_direction), 0.0), 1.6);
    let leaf_kind = select(0.70, 1.0, tile == 9.0);
    let amount = (backlit * 0.12 + grazing * 0.055) * daylight_reach * (1.0 - rain * 0.50) * leaf_kind;
    return vec3<f32>(0.36, 0.62, 0.18) * amount;
}

fn water_caustics(position: vec3<f32>, normal: vec3<f32>, daylight_reach: f32, local_light: f32, rain: f32) -> vec3<f32> {
    let upward = smoothstep(0.48, 0.96, normal.y);
    let waterline_band = 1.0 - smoothstep(10.0, 15.0, abs(position.y - 9.5));
    let time = uniforms.environment.w;
    let wave_a = sin(position.x * 1.35 + position.z * 0.80 + time * 2.2);
    let wave_b = cos(position.x * -0.75 + position.z * 1.55 - time * 1.7);
    let lace = sin((position.x + position.z) * 2.45 + wave_a * 0.7 + time * 2.9);
    let pattern = smoothstep(1.10, 2.25, wave_a + wave_b + lace * 0.42);
    let visibility = max(daylight_reach, local_light * 0.42) * (1.0 - rain * 0.55);
    return vec3<f32>(0.08, 0.25, 0.28) * pattern * upward * waterline_band * visibility * 0.20;
}

fn wet_surface_amount(position: vec3<f32>, normal: vec3<f32>, texture_coord: vec3<f32>, rain: f32, sky_exposure: f32) -> vec2<f32> {
    if (!wettable_material(texture_coord)) {
        return vec2<f32>(0.0);
    }

    let upward = smoothstep(0.14, 0.86, normal.y);
    let side = smoothstep(0.02, 0.34, abs(normal.y)) * (1.0 - upward) * 0.28;
    let exposed = rain * sky_exposure * (upward + side);
    let broad = sin(position.x * 0.17 + position.z * 0.11) * 0.5 + 0.5;
    let speckle = hash21(floor(position.xz * 0.55));
    let puddle = smoothstep(0.62, 0.88, broad * 0.55 + speckle * 0.45) * exposed * smoothstep(0.72, 0.98, normal.y);

    return vec2<f32>(clamp(exposed, 0.0, 1.0), clamp(puddle, 0.0, 1.0));
}

fn cave_haze(position: vec3<f32>, normal: vec3<f32>, view_distance: f32, local_light: f32, camera_cave: f32) -> vec3<f32> {
    let low_ceiling = 1.0 - smoothstep(12.0, 30.0, position.y);
    let shelf_noise = sin(position.x * 0.045 + position.z * 0.060 + uniforms.environment.w * 0.08) * 0.5 + 0.5;
    let distance_layer = smoothstep(18.0, 210.0, view_distance);
    let face_layer = 0.55 + 0.45 * (1.0 - abs(normal.y));
    let dust = camera_cave * distance_layer * face_layer * (0.65 + shelf_noise * 0.35);
    let torch_bleed = local_light * smoothstep(4.0, 70.0, view_distance) * 0.16;
    return mix(vec3<f32>(0.020, 0.024, 0.030), vec3<f32>(0.060, 0.052, 0.044), torch_bleed)
        * (dust * (0.22 + low_ceiling * 0.18));
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.normal);
    let view_vector = uniforms.camera_position.xyz - input.world_position;
    let view_distance = length(view_vector);
    let view_direction = normalize(view_vector);

    let sun_direction = normalize(uniforms.sun_direction.xyz);
    let sun_intensity = uniforms.sun_direction.w;
    let ambient_strength = uniforms.environment.y;
    let fog_strength = uniforms.environment.z;
    let night = 1.0 - clamp(ambient_strength, 0.0, 1.0);
    let ao = clamp(input.lighting.x, 0.0, 1.0);
    let sky_exposure = clamp(input.lighting.y, 0.0, 1.0);
    let local_light = clamp(input.lighting.z, 0.0, 1.0);
    let camera_sky_exposure = clamp(uniforms.camera_position.w, 0.0, 1.0);
    let daylight_reach = sky_exposure * camera_sky_exposure;
    let sun_amount = max(dot(normal, -sun_direction), 0.0);
    let shadow = mix(0.42, 1.0, shadow_visibility(input.shadow_position, normal, sun_direction, view_distance));

    let sky_factor = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let rain = clamp(uniforms.weather.x, 0.0, 1.0);
    let lightning = clamp(uniforms.weather.y, 0.0, 1.0);
    let camera_cave = clamp(uniforms.weather.w, 0.0, 1.0);
    let cloud = cloud_shadow(input.world_position, rain, daylight_reach);
    let sun = pow(sun_amount, 1.35) * uniforms.sun_color.rgb * sun_intensity * shadow * cloud * daylight_reach;
    let sky_ambient = mix(
        uniforms.horizon_color.rgb * 0.24,
        uniforms.sky_color.rgb * 0.50,
        sky_factor,
    ) * ambient_strength * (1.0 - rain * 0.16);
    let bounce = uniforms.horizon_color.rgb * 0.18 * (1.0 - sky_factor) * ambient_strength;
    let side_shadow = 0.78 + 0.22 * sky_factor;

    let atlas = atlas_sample(input.texture);
    if (cutout_material(input.texture) && atlas.a < 0.5) {
        discard;
    }

    var albedo = mix(atlas.rgb, input.color, 0.18);
    let relief = material_relief(input.world_position, normal, input.texture);
    albedo *= relief.x;
    albedo = mix(albedo, albedo + vec3<f32>(0.070, 0.065, 0.052), relief.y * 0.22);
    albedo = mix(albedo, albedo * vec3<f32>(0.70, 0.73, 0.78), relief.w * 0.40);
    let wet = wet_surface_amount(input.world_position, normal, input.texture, rain, daylight_reach);
    let wetness = wet.x;
    let puddle = wet.y;
    let wet_tint = albedo * vec3<f32>(0.58, 0.65, 0.72);
    albedo = mix(albedo, wet_tint, wetness * 0.40);
    albedo = mix(albedo, vec3<f32>(0.045, 0.060, 0.075), puddle * 0.18);
    let ao_strength = material_ao_strength(input.texture, camera_cave);
    let material_ao = clamp(mix(1.0, ao, ao_strength) - relief.w * 0.06 * ao_strength, 0.36, 1.0);

    let material_visibility = clamp(dot(albedo, vec3<f32>(0.299, 0.587, 0.114)) * max(daylight_reach, local_light) * 2.2, 0.0, 1.0);
    let half_vector = normalize(view_direction - sun_direction);
    let relief_edge = relief.y * material_visibility;
    let edge_light = relief_edge * (0.045 + 0.055 * sun_amount) * max(daylight_reach, local_light * 0.55);
    let base_specular = pow(max(dot(normal, half_vector), 0.0), 28.0) * (0.055 + relief_edge * 0.045) * sun_amount * material_visibility;
    let wet_specular = pow(max(dot(normal, half_vector), 0.0), 80.0)
        * (0.16 * wetness + 0.34 * puddle)
        * max(sun_amount, lightning * 0.75)
        * material_visibility
        * daylight_reach;
    let specular = base_specular + wet_specular;
    let rim = pow(1.0 - max(dot(normal, view_direction), 0.0), 2.4) * 0.055 * material_visibility;

    let cave_darkening = smoothstep(1.0, 19.0, input.world_position.y);
    let height_light = mix(0.58, 1.0, cave_darkening);
    let cave_ambient = vec3<f32>(0.014, 0.016, 0.018);
    let exposed_ambient = (sky_ambient + bounce) * daylight_reach;
    let local_ambient = vec3<f32>(1.0, 0.58, 0.24) * (local_light * 1.35 + local_light * local_light * 0.85);
    let material_color = mix(albedo, albedo * vec3<f32>(0.72, 0.82, 1.08), night * 0.42 * daylight_reach);
    let leaf_glow = foliage_transmission(input.texture, normal, view_direction, sun_direction, daylight_reach, rain);
    let lit = material_color * (cave_ambient + exposed_ambient + local_ambient + sun * side_shadow) * material_ao * height_light
        + vec3<f32>(specular + rim)
        + uniforms.sun_color.rgb * edge_light
        + leaf_glow;

    let fog = smoothstep(360.0, 1450.0, view_distance);
    let lit_fog = max(daylight_reach, local_light * 0.42);
    let local_fog_color = mix(vec3<f32>(0.010, 0.012, 0.016), uniforms.fog_color.rgb, lit_fog);
    var color = mix(lit, local_fog_color, fog * fog_strength * (0.02 + lit_fog * 0.98) * (1.0 - night * 0.35));
    let cave_mist = cave_haze(input.world_position, normal, view_distance, local_light, camera_cave);
    color = mix(color, color + cave_mist, camera_cave * (1.0 - daylight_reach) * (1.0 - rain * 0.25));
    color += vec3<f32>(0.55, 0.62, 0.78) * lightning * 0.16 * max(daylight_reach, local_light);
    color += uniforms.sky_color.rgb * puddle * rain * 0.045 * daylight_reach;
    color += water_caustics(input.world_position, normal, daylight_reach, local_light, rain);

    return vec4<f32>(pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.92)), 1.0);
}
