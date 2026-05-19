use super::noise::{ore_noise, ridge_noise, value_noise, value_noise_3d};
use super::{CHUNK_SIZE, WATERLINE};

#[derive(Clone, Copy)]
pub(super) struct TerrainColumn {
    pub(super) height: usize,
    pub(super) surface: u8,
    pub(super) subsurface: u8,
    pub(super) biome: Biome,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biome {
    Plains,
    Forest,
    Desert,
    Snow,
    Rocky,
    Coast,
}

impl Biome {
    pub fn label(self) -> &'static str {
        match self {
            Self::Plains => "plains",
            Self::Forest => "forest",
            Self::Desert => "desert",
            Self::Snow => "snow",
            Self::Rocky => "rocky",
            Self::Coast => "coast",
        }
    }

    pub(super) fn base_tree_chance(self) -> f32 {
        match self {
            Self::Forest => 0.030,
            Self::Plains => 0.006,
            Self::Coast => 0.0015,
            Self::Desert | Self::Snow | Self::Rocky => 0.0,
        }
    }
}

pub(super) fn terrain_column(world_x: i32, world_z: i32, seed: u32) -> TerrainColumn {
    let continent = value_noise(world_x as f32 * 0.014, world_z as f32 * 0.014, seed);
    let ridge = ridge_noise(
        world_x as f32 * 0.035 - 12.0,
        world_z as f32 * 0.035 + 73.0,
        seed ^ 0xC11F_5EED,
    );
    let hills = value_noise(
        world_x as f32 * 0.070 + 91.7,
        world_z as f32 * 0.070 - 37.1,
        seed ^ 0xA53A_9E37,
    );
    let detail = value_noise(
        world_x as f32 * 0.18 - 13.0,
        world_z as f32 * 0.18 + 42.0,
        seed ^ 0x7F4A_7C15,
    );
    let terrace = ((world_x as f32 * 0.08).sin() + (world_z as f32 * 0.06).cos()) * 1.1;
    let height = 11.0 + continent * 9.0 + ridge * 7.0 + hills * 4.0 + detail * 1.8 + terrace;
    let height = height.clamp(3.0, (CHUNK_SIZE - 4) as f32) as usize;

    let climate = climate_at(world_x, height, world_z, seed);
    let biome = biome_from_climate(height, ridge, climate);
    let (surface, subsurface) = biome_materials(biome);

    TerrainColumn {
        height,
        surface,
        subsurface,
        biome,
    }
}

pub(super) fn is_cave(
    world_x: i32,
    y: usize,
    world_z: i32,
    surface_height: usize,
    seed: u32,
) -> bool {
    if y <= 2 || y + 3 >= surface_height {
        return false;
    }

    let y = y as f32;
    let tunnel = value_noise_3d(
        world_x as f32 * 0.055,
        y * 0.080,
        world_z as f32 * 0.055,
        seed ^ 0xCA7E_5EED,
    );
    let chamber = value_noise_3d(
        world_x as f32 * 0.025 + 80.0,
        y * 0.035 - 30.0,
        world_z as f32 * 0.025 - 50.0,
        seed ^ 0xC0BB_1ED,
    );
    let depth = (surface_height as f32 - y) / surface_height.max(1) as f32;
    let threshold = 0.54 + depth * 0.16;

    tunnel.abs() < 0.105 || chamber > threshold
}

pub(super) fn stone_material(
    world_x: i32,
    y: usize,
    world_z: i32,
    surface_height: usize,
    seed: u32,
) -> u8 {
    let depth = surface_height.saturating_sub(y);
    let y_f = y as f32;

    let coal = ore_noise(world_x, y_f, world_z, 0.115, seed ^ 0xC0A1_5EED);
    if depth >= 4 && coal > 0.76 {
        return 9;
    }

    let copper = ore_noise(world_x, y_f, world_z, 0.095, seed ^ 0xC0C0_AA55);
    if (5..=18).contains(&y) && copper > 0.79 {
        return 10;
    }

    let iron = ore_noise(world_x, y_f, world_z, 0.082, seed ^ 0x1A0B_1A0B);
    if y <= 18 && iron > 0.81 {
        return 11;
    }

    let gold = ore_noise(world_x, y_f, world_z, 0.070, seed ^ 0xA11A_600D);
    if y <= 12 && gold > 0.86 {
        return 12;
    }

    let granite = value_noise_3d(
        world_x as f32 * 0.045 + 110.0,
        y_f * 0.055 - 31.0,
        world_z as f32 * 0.045 + 70.0,
        seed ^ 0x570A_EEEE,
    );
    if granite > 0.58 {
        return 4;
    }

    3
}

#[derive(Clone, Copy)]
struct Climate {
    moisture: f32,
    temperature: f32,
}

fn climate_at(world_x: i32, height: usize, world_z: i32, seed: u32) -> Climate {
    let moisture = value_noise(
        world_x as f32 * 0.011 + 301.0,
        world_z as f32 * 0.011 - 211.0,
        seed ^ 0xC0DE_F00D,
    ) * 0.70
        + value_noise(
            world_x as f32 * 0.035 - 91.0,
            world_z as f32 * 0.035 + 47.0,
            seed ^ 0xAA55_7711,
        ) * 0.30;
    let temperature = value_noise(
        world_x as f32 * 0.010 - 619.0,
        world_z as f32 * 0.010 + 17.0,
        seed ^ 0xB10C_0DE5,
    ) - height as f32 * 0.025;

    Climate {
        moisture,
        temperature,
    }
}

fn biome_from_climate(height: usize, ridge: f32, climate: Climate) -> Biome {
    if height <= WATERLINE + 1 {
        Biome::Coast
    } else if height >= 25 || climate.temperature < -0.48 {
        Biome::Snow
    } else if ridge > 0.82 && height >= 18 {
        Biome::Rocky
    } else if climate.moisture < -0.58 && climate.temperature > -0.20 {
        Biome::Desert
    } else if climate.moisture > 0.18 {
        Biome::Forest
    } else {
        Biome::Plains
    }
}

fn biome_materials(biome: Biome) -> (u8, u8) {
    match biome {
        Biome::Plains | Biome::Forest => (1, 2),
        Biome::Desert | Biome::Coast => (5, 5),
        Biome::Snow => (6, 4),
        Biome::Rocky => (4, 3),
    }
}
