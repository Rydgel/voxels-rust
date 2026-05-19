use super::Biome;
use super::noise::random_unit;

pub(super) fn biome_tinted_grass(
    base: [f32; 3],
    biome: Biome,
    broad: f32,
    fine: f32,
    slope: f32,
) -> [f32; 3] {
    let biome_color = match biome {
        Biome::Forest => [0.20, 0.58, 0.22],
        Biome::Plains => [0.34, 0.70, 0.28],
        Biome::Coast => [0.38, 0.62, 0.30],
        Biome::Snow => [0.60, 0.70, 0.62],
        Biome::Desert => [0.55, 0.52, 0.28],
        Biome::Rocky => [0.38, 0.52, 0.34],
    };
    let color = mix_color(base, biome_color, 0.42);
    let patch = 0.96 + broad * 0.075 + fine * 0.035 - slope * 0.045;

    multiply_color(color, patch)
}

pub(super) fn leaf_tint(base: [f32; 3], biome: Biome, broad: f32, fine: f32) -> [f32; 3] {
    let biome_color = match biome {
        Biome::Forest => [0.12, 0.42, 0.14],
        Biome::Plains => [0.18, 0.50, 0.16],
        Biome::Coast => [0.22, 0.46, 0.18],
        Biome::Snow => [0.34, 0.46, 0.34],
        Biome::Desert => [0.32, 0.40, 0.16],
        Biome::Rocky => [0.20, 0.36, 0.18],
    };
    let color = mix_color(base, biome_color, 0.38);

    multiply_color(color, 0.94 + broad * 0.060 + fine * 0.055)
}

pub(super) fn sand_tint(base: [f32; 3], biome: Biome, broad: f32, fine: f32) -> [f32; 3] {
    let target = match biome {
        Biome::Coast => [0.78, 0.72, 0.52],
        Biome::Desert => [0.92, 0.72, 0.40],
        _ => [0.84, 0.76, 0.52],
    };
    let color = mix_color(base, target, 0.34);

    multiply_color(color, 0.98 + broad * 0.055 + fine * 0.025)
}

pub(super) fn stone_tint(
    base: [f32; 3],
    broad: f32,
    fine: f32,
    slope: f32,
    depth: f32,
) -> [f32; 3] {
    let cool = [0.48, 0.52, 0.56];
    let color = mix_color(base, cool, 0.18 + slope * 0.12);
    let shade = 0.90 + depth * 0.10 + broad * 0.055 + fine * 0.030 - slope * 0.035;

    multiply_color(color, shade)
}

pub(super) fn granite_tint(base: [f32; 3], broad: f32, fine: f32, slope: f32) -> [f32; 3] {
    let warm = [0.70, 0.67, 0.62];
    let color = mix_color(base, warm, 0.22 + broad.max(0.0) * 0.08);

    multiply_color(color, 0.96 + fine * 0.035 - slope * 0.025)
}

pub(super) fn snow_tint(base: [f32; 3], broad: f32, slope: f32) -> [f32; 3] {
    let blue_shadow = [0.72, 0.82, 0.92];
    let color = mix_color(base, blue_shadow, 0.22 + slope * 0.16);

    multiply_color(color, 0.98 + broad * 0.035)
}

pub(super) fn wood_tint(base: [f32; 3], world_x: i32, world_z: i32, seed: u32) -> [f32; 3] {
    let tree_tone = random_unit(
        world_x.div_euclid(4),
        world_z.div_euclid(4),
        seed ^ 0x700D_71A7,
    );

    multiply_color(base, 0.88 + tree_tone * 0.18)
}

pub(super) fn dry_shrub_tint(base: [f32; 3], broad: f32, fine: f32) -> [f32; 3] {
    let target = [0.54, 0.42, 0.22];
    let color = mix_color(base, target, 0.40);

    multiply_color(color, 0.95 + broad * 0.060 + fine * 0.050)
}

fn mix_color(left: [f32; 3], right: [f32; 3], amount: f32) -> [f32; 3] {
    let amount = amount.clamp(0.0, 1.0);
    [
        left[0] + (right[0] - left[0]) * amount,
        left[1] + (right[1] - left[1]) * amount,
        left[2] + (right[2] - left[2]) * amount,
    ]
}

pub(super) fn multiply_color(color: [f32; 3], amount: f32) -> [f32; 3] {
    [
        (color[0] * amount).clamp(0.0, 1.0),
        (color[1] * amount).clamp(0.0, 1.0),
        (color[2] * amount).clamp(0.0, 1.0),
    ]
}
