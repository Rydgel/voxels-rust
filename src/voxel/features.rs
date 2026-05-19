use super::noise::{random_unit, value_noise};
use super::terrain::{Biome, terrain_column};
use super::{
    CHUNK_SIZE, DRY_SHRUB_MATERIAL, GRASS_TUFT_MATERIAL, PEBBLE_MATERIAL, TREE_MAX_HEIGHT,
    WATERLINE,
};

#[derive(Clone, Copy)]
pub(super) struct TreeFeature {
    pub(super) x: i32,
    pub(super) z: i32,
    pub(super) base_y: usize,
    pub(super) trunk_height: usize,
}

impl TreeFeature {
    pub(super) fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
        let column = terrain_column(world_x, world_z, seed);
        let base_tree_chance = column.biome.base_tree_chance();
        if base_tree_chance <= 0.0 || column.height + TREE_MAX_HEIGHT >= CHUNK_SIZE {
            return None;
        }

        let density = tree_density_at(world_x, world_z, column.biome, seed);
        if density <= 0.04 {
            return None;
        }

        let tree_chance = (base_tree_chance * density).clamp(0.0, 0.060);
        let roll = random_unit(world_x, world_z, seed ^ 0x71EE_501D);
        if roll > tree_chance {
            return None;
        }

        let spacing = random_unit(
            world_x.div_euclid(5),
            world_z.div_euclid(5),
            seed ^ 0x570D_5EED,
        );
        let min_spacing = tree_spacing_threshold(column.biome, density);
        if spacing < min_spacing {
            return None;
        }

        let extra_height = if column.biome == Biome::Forest {
            4.0
        } else {
            2.0
        };
        let trunk_height =
            4 + (random_unit(world_x + 19, world_z - 23, seed ^ 0x1EAF) * extra_height) as usize;

        Some(Self {
            x: world_x,
            z: world_z,
            base_y: column.height + 1,
            trunk_height,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct CactusFeature {
    pub(super) x: i32,
    pub(super) z: i32,
    pub(super) base_y: usize,
    pub(super) height: usize,
}

impl CactusFeature {
    pub(super) fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
        let column = terrain_column(world_x, world_z, seed);
        let cactus_chance = match column.biome {
            Biome::Desert => 0.016,
            Biome::Coast => 0.002,
            Biome::Plains | Biome::Forest | Biome::Snow | Biome::Rocky => 0.0,
        };
        if cactus_chance <= 0.0 || column.height <= WATERLINE + 1 || column.height + 5 >= CHUNK_SIZE
        {
            return None;
        }

        let patchiness = value_noise(
            world_x as f32 * 0.070 + 37.0,
            world_z as f32 * 0.070 - 81.0,
            seed ^ 0xCA7C_5EED,
        );
        if patchiness < -0.20 {
            return None;
        }

        let roll = random_unit(world_x, world_z, seed ^ 0xCA7C_7001);
        if roll > cactus_chance {
            return None;
        }

        let spacing = random_unit(
            world_x.div_euclid(4),
            world_z.div_euclid(4),
            seed ^ 0xCA7C_5A11,
        );
        if spacing < 0.30 {
            return None;
        }

        let height =
            2 + (random_unit(world_x - 17, world_z + 31, seed ^ 0xCA7C_4E16) * 3.0) as usize;

        Some(Self {
            x: world_x,
            z: world_z,
            base_y: column.height + 1,
            height,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct BoulderFeature {
    pub(super) x: i32,
    pub(super) z: i32,
    pub(super) base_y: usize,
    pub(super) radius: i32,
    pub(super) material: u8,
}

impl BoulderFeature {
    pub(super) fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
        let column = terrain_column(world_x, world_z, seed);
        let boulder_chance = match column.biome {
            Biome::Rocky => 0.020,
            Biome::Snow => 0.004,
            Biome::Plains | Biome::Forest | Biome::Desert | Biome::Coast => 0.0,
        };
        if boulder_chance <= 0.0
            || column.height <= WATERLINE + 1
            || column.height + 4 >= CHUNK_SIZE
        {
            return None;
        }

        let roll = random_unit(world_x, world_z, seed ^ 0xB011_D011);
        if roll > boulder_chance {
            return None;
        }

        let spacing = random_unit(
            world_x.div_euclid(5),
            world_z.div_euclid(5),
            seed ^ 0xB011_5EED,
        );
        if spacing < 0.38 {
            return None;
        }

        let radius = if random_unit(world_x + 7, world_z - 11, seed ^ 0xB011_2222) > 0.70 {
            2
        } else {
            1
        };
        let material = if random_unit(world_x - 41, world_z + 5, seed ^ 0x670A_17E5) > 0.55 {
            4
        } else {
            3
        };

        Some(Self {
            x: world_x,
            z: world_z,
            base_y: column.height + 1,
            radius,
            material,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct SurfaceClutterFeature {
    pub(super) x: i32,
    pub(super) z: i32,
    pub(super) base_y: usize,
    pub(super) height: usize,
    pub(super) material: u8,
}

impl SurfaceClutterFeature {
    pub(super) fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
        let column = terrain_column(world_x, world_z, seed);
        if column.height <= WATERLINE || column.height + 2 >= CHUNK_SIZE {
            return None;
        }

        let density = clutter_density_at(world_x, world_z, column.biome, seed);
        if density <= 0.0 {
            return None;
        }

        let chance = base_clutter_chance(column.biome) * density;
        if random_unit(world_x, world_z, seed ^ 0xC107_7E12) > chance {
            return None;
        }

        let spacing = random_unit(
            world_x.div_euclid(3),
            world_z.div_euclid(3),
            seed ^ 0xC107_5EED,
        );
        if spacing < clutter_spacing_threshold(column.biome, density) {
            return None;
        }

        let (material, height) = match column.biome {
            Biome::Forest | Biome::Plains => (GRASS_TUFT_MATERIAL, 1),
            Biome::Desert | Biome::Coast => {
                let height = if random_unit(world_x + 17, world_z - 7, seed ^ 0x5A6E_BA11) > 0.72 {
                    2
                } else {
                    1
                };
                (DRY_SHRUB_MATERIAL, height)
            }
            Biome::Rocky | Biome::Snow => (PEBBLE_MATERIAL, 1),
        };

        Some(Self {
            x: world_x,
            z: world_z,
            base_y: column.height + 1,
            height,
            material,
        })
    }
}

fn tree_density_at(world_x: i32, world_z: i32, biome: Biome, seed: u32) -> f32 {
    let grove = value_noise(
        world_x as f32 * 0.018 + 171.0,
        world_z as f32 * 0.018 - 49.0,
        seed ^ 0x7EEE_600D,
    );
    let patch = value_noise(
        world_x as f32 * 0.055 - 91.0,
        world_z as f32 * 0.055 + 31.0,
        seed ^ 0x70AE_5EED,
    );
    let fertility = value_noise(
        world_x as f32 * 0.035 + 271.0,
        world_z as f32 * 0.035 - 149.0,
        seed ^ 0xBAD5_EED5,
    );

    match biome {
        Biome::Forest => (0.75 + grove * 0.60 + patch * 0.30 + fertility * 0.20).clamp(0.0, 1.9),
        Biome::Plains => (-0.20 + grove * 0.35 + patch * 0.20 + fertility * 0.65).clamp(0.0, 1.35),
        Biome::Coast => (-0.35 + patch * 0.30 + fertility * 0.55).clamp(0.0, 0.85),
        Biome::Desert | Biome::Snow | Biome::Rocky => 0.0,
    }
}

fn tree_spacing_threshold(biome: Biome, density: f32) -> f32 {
    match biome {
        Biome::Forest => (0.34 - density * 0.12).clamp(0.10, 0.30),
        Biome::Plains => (0.58 - density * 0.14).clamp(0.36, 0.58),
        Biome::Coast => 0.62,
        Biome::Desert | Biome::Snow | Biome::Rocky => 1.0,
    }
}

fn base_clutter_chance(biome: Biome) -> f32 {
    match biome {
        Biome::Forest => 0.105,
        Biome::Plains => 0.075,
        Biome::Coast => 0.028,
        Biome::Desert => 0.030,
        Biome::Rocky => 0.045,
        Biome::Snow => 0.012,
    }
}

fn clutter_density_at(world_x: i32, world_z: i32, biome: Biome, seed: u32) -> f32 {
    let patch = value_noise(
        world_x as f32 * 0.075 + 241.0,
        world_z as f32 * 0.075 - 113.0,
        seed ^ 0xC107_7101,
    );
    let local = value_noise(
        world_x as f32 * 0.170 - 57.0,
        world_z as f32 * 0.170 + 93.0,
        seed ^ 0xDA7A_C107,
    );

    match biome {
        Biome::Forest => (0.85 + patch * 0.45 + local * 0.20).clamp(0.0, 1.55),
        Biome::Plains => (0.65 + patch * 0.55 + local * 0.25).clamp(0.0, 1.45),
        Biome::Coast => (0.25 + patch * 0.30 + local * 0.15).clamp(0.0, 0.80),
        Biome::Desert => (0.30 + patch * 0.45 + local * 0.20).clamp(0.0, 0.95),
        Biome::Rocky => (0.60 + patch * 0.40 + local * 0.25).clamp(0.0, 1.15),
        Biome::Snow => (0.18 + patch * 0.20).clamp(0.0, 0.55),
    }
}

fn clutter_spacing_threshold(biome: Biome, density: f32) -> f32 {
    match biome {
        Biome::Forest | Biome::Plains => (0.48 - density * 0.12).clamp(0.25, 0.48),
        Biome::Desert | Biome::Coast => (0.62 - density * 0.10).clamp(0.45, 0.62),
        Biome::Rocky => (0.55 - density * 0.10).clamp(0.38, 0.55),
        Biome::Snow => 0.68,
    }
}
