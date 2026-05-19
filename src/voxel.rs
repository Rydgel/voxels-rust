use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::renderer::Vertex;

mod coord;
mod features;
mod lighting;
mod materials;
mod noise;
mod persistence;
mod terrain;

pub use coord::ChunkCoord;
use features::{BoulderFeature, CactusFeature, SurfaceClutterFeature, TreeFeature};
use lighting::LightMap;
use materials::*;
use noise::*;
use persistence::{load_persisted_edits, save_persisted_edits};
pub use terrain::Biome;
use terrain::{is_cave, stone_material, terrain_column};

pub const CHUNK_SIZE: usize = 32;
pub const WORLD_RADIUS_CHUNKS: i32 = 6;
pub const WORLD_SEED: u32 = 0x51EED5;
pub const WATER_MATERIAL: u8 = 13;
pub const LIGHT_MATERIAL: u8 = 14;
const GRASS_TUFT_MATERIAL: u8 = 15;
const DRY_SHRUB_MATERIAL: u8 = 16;
const PEBBLE_MATERIAL: u8 = 17;

const WATERLINE: usize = 10;
const CAVE_MIN_SKYLIGHT: f32 = 0.02;
const CAVE_MAX_COVERED_SKYLIGHT: f32 = 0.30;
const LIGHT_MAX_LEVEL: u8 = 15;
const TREE_CANOPY_RADIUS: i32 = 3;
const TREE_MAX_HEIGHT: usize = 8;
const TREE_FEATURE_MARGIN: i32 = TREE_CANOPY_RADIUS + 1;

const FACE_DEFS: [FaceDef; 6] = [
    FaceDef {
        normal: [1.0, 0.0, 0.0],
        offset: [1, 0, 0],
        axis: 0,
        sign: 1.0,
        u_axis: 2,
        u_sign: 1.0,
        v_axis: 1,
        v_sign: 1.0,
    },
    FaceDef {
        normal: [-1.0, 0.0, 0.0],
        offset: [-1, 0, 0],
        axis: 0,
        sign: -1.0,
        u_axis: 2,
        u_sign: -1.0,
        v_axis: 1,
        v_sign: 1.0,
    },
    FaceDef {
        normal: [0.0, 1.0, 0.0],
        offset: [0, 1, 0],
        axis: 1,
        sign: 1.0,
        u_axis: 0,
        u_sign: 1.0,
        v_axis: 2,
        v_sign: -1.0,
    },
    FaceDef {
        normal: [0.0, -1.0, 0.0],
        offset: [0, -1, 0],
        axis: 1,
        sign: -1.0,
        u_axis: 0,
        u_sign: 1.0,
        v_axis: 2,
        v_sign: 1.0,
    },
    FaceDef {
        normal: [0.0, 0.0, 1.0],
        offset: [0, 0, 1],
        axis: 2,
        sign: 1.0,
        u_axis: 0,
        u_sign: -1.0,
        v_axis: 1,
        v_sign: 1.0,
    },
    FaceDef {
        normal: [0.0, 0.0, -1.0],
        offset: [0, 0, -1],
        axis: 2,
        sign: -1.0,
        u_axis: 0,
        u_sign: 1.0,
        v_axis: 1,
        v_sign: 1.0,
    },
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Voxel(u8);

impl Voxel {
    pub fn air() -> Self {
        Self(0)
    }

    pub fn solid(material: u8) -> Self {
        Self(material.max(1))
    }

    pub fn water() -> Self {
        Self(WATER_MATERIAL)
    }

    pub fn light() -> Self {
        Self(LIGHT_MATERIAL)
    }

    fn decoration(material: u8) -> Self {
        Self(material)
    }

    fn is_air(self) -> bool {
        self.0 == 0
    }

    pub fn is_water(self) -> bool {
        self.0 == WATER_MATERIAL
    }

    pub fn material_id(self) -> u8 {
        self.0
    }

    fn is_light(self) -> bool {
        self.0 == LIGHT_MATERIAL
    }

    fn is_decoration(self) -> bool {
        matches!(
            self.0,
            GRASS_TUFT_MATERIAL | DRY_SHRUB_MATERIAL | PEBBLE_MATERIAL
        )
    }

    fn is_meshed(self) -> bool {
        !self.is_air() && !self.is_water()
    }

    pub fn is_solid(self) -> bool {
        self.is_meshed() && !self.is_decoration()
    }

    fn is_opaque(self) -> bool {
        self.is_solid() && !self.is_light()
    }

    fn light_level(self) -> u8 {
        if self.is_light() { LIGHT_MAX_LEVEL } else { 0 }
    }

    fn color(self) -> [f32; 3] {
        match self.0 {
            1 => [0.28, 0.68, 0.30],
            2 => [0.48, 0.38, 0.29],
            3 => [0.56, 0.58, 0.62],
            4 => [0.64, 0.66, 0.70],
            5 => [0.86, 0.78, 0.50],
            6 => [0.88, 0.92, 0.94],
            7 => [0.42, 0.25, 0.12],
            8 => [0.18, 0.48, 0.18],
            9 => [0.08, 0.08, 0.09],
            10 => [0.86, 0.43, 0.22],
            11 => [0.74, 0.63, 0.48],
            12 => [0.98, 0.74, 0.20],
            WATER_MATERIAL => [0.08, 0.34, 0.54],
            LIGHT_MATERIAL => [1.0, 0.72, 0.28],
            GRASS_TUFT_MATERIAL => [0.32, 0.62, 0.22],
            DRY_SHRUB_MATERIAL => [0.48, 0.36, 0.20],
            PEBBLE_MATERIAL => [0.50, 0.50, 0.48],
            _ => [0.74, 0.58, 0.36],
        }
    }

    fn color_at(self, position: [f32; 3], normal: [f32; 3], seed: u32) -> [f32; 3] {
        let base = self.color();
        if self.is_water() || self.is_light() {
            return base;
        }

        let world_x = position[0].floor() as i32;
        let world_y = position[1].floor() as i32;
        let world_z = position[2].floor() as i32;
        let biome = terrain_column(world_x, world_z, seed).biome;
        let broad = value_noise(
            world_x as f32 * 0.030 + 19.0,
            world_z as f32 * 0.030 - 73.0,
            seed ^ 0xC010_2A11,
        );
        let fine = random_unit(world_x, world_z, seed ^ 0x71A7_C010) * 2.0 - 1.0;
        let slope = (1.0 - normal[1].max(0.0)).clamp(0.0, 1.0);
        let depth = (world_y as f32 / (CHUNK_SIZE - 1) as f32).clamp(0.0, 1.0);

        match self.0 {
            1 => biome_tinted_grass(base, biome, broad, fine, slope),
            3 => stone_tint(base, broad, fine, slope, depth),
            4 => granite_tint(base, broad, fine, slope),
            5 => sand_tint(base, biome, broad, fine),
            6 => snow_tint(base, broad, slope),
            7 => wood_tint(base, world_x, world_z, seed),
            8 | GRASS_TUFT_MATERIAL => leaf_tint(base, biome, broad, fine),
            DRY_SHRUB_MATERIAL => dry_shrub_tint(base, broad, fine),
            PEBBLE_MATERIAL => stone_tint(base, broad, fine, slope, depth),
            _ => multiply_color(base, 0.96 + broad * 0.035 + fine * 0.025),
        }
    }

    fn texture_tile(self, normal: [f32; 3]) -> f32 {
        match self.0 {
            1 if normal[1] > 0.5 => 0.0,
            1 if normal[1] < -0.5 => 2.0,
            1 => 1.0,
            2 => 2.0,
            3 => 3.0,
            4 => 4.0,
            5 => 5.0,
            6 => 6.0,
            7 if normal[1].abs() > 0.5 => 8.0,
            7 => 7.0,
            8 => 9.0,
            9 => 10.0,
            10 => 11.0,
            11 => 12.0,
            12 => 13.0,
            WATER_MATERIAL => 14.0,
            LIGHT_MATERIAL => 15.0,
            GRASS_TUFT_MATERIAL => 16.0,
            DRY_SHRUB_MATERIAL => 17.0,
            PEBBLE_MATERIAL => 18.0,
            _ => 3.0,
        }
    }
}

#[derive(Clone)]
pub struct Chunk {
    coord: ChunkCoord,
    voxels: Vec<Voxel>,
}

impl Chunk {
    pub fn generate(coord: ChunkCoord, seed: u32) -> Self {
        let mut chunk = Self {
            coord,
            voxels: vec![Voxel::air(); CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE],
        };

        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let world_x = coord.origin_x() + x as i32;
                let world_z = coord.origin_z() + z as i32;
                let column = terrain_column(world_x, world_z, seed);

                for y in 0..=column.height {
                    if is_cave(world_x, y, world_z, column.height, seed) {
                        continue;
                    }

                    let material = if y == column.height {
                        column.surface
                    } else if y + 4 > column.height {
                        column.subsurface
                    } else {
                        stone_material(world_x, y, world_z, column.height, seed)
                    };
                    chunk.set(x, y, z, Voxel::solid(material));
                }

                if column.height < WATERLINE {
                    for y in column.height + 1..=WATERLINE.min(CHUNK_SIZE - 1) {
                        chunk.set(x, y, z, Voxel::water());
                    }
                }
            }
        }

        chunk.place_surface_features(seed);
        chunk
    }

    fn voxel_at(&self, x: usize, y: usize, z: usize) -> Voxel {
        self.voxels[index(x, y, z)]
    }

    fn set(&mut self, x: usize, y: usize, z: usize, voxel: Voxel) {
        self.voxels[index(x, y, z)] = voxel;
    }

    fn set_if_changed(&mut self, x: usize, y: usize, z: usize, voxel: Voxel) -> bool {
        let index = index(x, y, z);
        if self.voxels[index] == voxel {
            return false;
        }

        self.voxels[index] = voxel;
        true
    }

    fn apply_edits(&mut self, edits: &HashMap<usize, Voxel>) {
        for (&index, &voxel) in edits {
            if let Some(target) = self.voxels.get_mut(index) {
                *target = voxel;
            }
        }
    }

    fn place_surface_features(&mut self, seed: u32) {
        let origin_x = self.coord.origin_x();
        let origin_z = self.coord.origin_z();
        let max_x = origin_x + CHUNK_SIZE as i32 - 1;
        let max_z = origin_z + CHUNK_SIZE as i32 - 1;

        for feature_z in origin_z - TREE_FEATURE_MARGIN..=max_z + TREE_FEATURE_MARGIN {
            for feature_x in origin_x - TREE_FEATURE_MARGIN..=max_x + TREE_FEATURE_MARGIN {
                if let Some(tree) = TreeFeature::at(feature_x, feature_z, seed) {
                    self.stamp_tree(tree);
                }
                if let Some(cactus) = CactusFeature::at(feature_x, feature_z, seed) {
                    self.stamp_cactus(cactus);
                }
                if let Some(boulder) = BoulderFeature::at(feature_x, feature_z, seed) {
                    self.stamp_boulder(boulder);
                }
                if let Some(clutter) = SurfaceClutterFeature::at(feature_x, feature_z, seed) {
                    self.stamp_surface_clutter(clutter);
                }
            }
        }
    }

    fn stamp_tree(&mut self, tree: TreeFeature) {
        let base_y = tree.base_y;
        for y in base_y..(base_y + tree.trunk_height).min(CHUNK_SIZE) {
            self.set_world(tree.x, y, tree.z, Voxel::solid(7));
        }

        let canopy_center = base_y + tree.trunk_height;
        let canopy_bottom = canopy_center.saturating_sub(2);
        let canopy_top = (canopy_center + 2).min(CHUNK_SIZE - 1);

        for world_z in tree.z - TREE_CANOPY_RADIUS..=tree.z + TREE_CANOPY_RADIUS {
            for world_x in tree.x - TREE_CANOPY_RADIUS..=tree.x + TREE_CANOPY_RADIUS {
                for y in canopy_bottom..=canopy_top {
                    let horizontal = (world_x.abs_diff(tree.x) + world_z.abs_diff(tree.z)) as i32;
                    let vertical = y.abs_diff(canopy_center) as i32;
                    let distance = horizontal + vertical;
                    if distance > 5 || (distance == 5 && hash_bool(world_x, y as i32, world_z)) {
                        continue;
                    }

                    self.set_world_if_air(world_x, y, world_z, Voxel::solid(8));
                }
            }
        }
    }

    fn stamp_cactus(&mut self, cactus: CactusFeature) {
        for y in cactus.base_y..(cactus.base_y + cactus.height).min(CHUNK_SIZE) {
            self.set_world_if_air(cactus.x, y, cactus.z, Voxel::solid(8));
        }

        if cactus.height < 4 {
            return;
        }

        let arm_y = cactus.base_y + 2;
        if arm_y + 1 >= CHUNK_SIZE {
            return;
        }

        let horizontal = if random_unit(cactus.x, cactus.z, 0xCA7C_A115) > 0.5 {
            (1, 0)
        } else {
            (0, 1)
        };
        let direction = if random_unit(cactus.x, cactus.z, 0xCA7C_D1A1) > 0.5 {
            horizontal
        } else {
            (-horizontal.0, -horizontal.1)
        };

        self.set_world_if_air(
            cactus.x + direction.0,
            arm_y,
            cactus.z + direction.1,
            Voxel::solid(8),
        );
        self.set_world_if_air(
            cactus.x + direction.0,
            arm_y + 1,
            cactus.z + direction.1,
            Voxel::solid(8),
        );
    }

    fn stamp_boulder(&mut self, boulder: BoulderFeature) {
        for dz in -boulder.radius..=boulder.radius {
            for dx in -boulder.radius..=boulder.radius {
                for dy in 0..=boulder.radius {
                    let distance = dx.abs() + dz.abs() + dy * 2;
                    let edge_noise = random_unit_3d(
                        boulder.x + dx,
                        boulder.base_y as i32 + dy,
                        boulder.z + dz,
                        0xB011_DA7A,
                    );
                    if distance > boulder.radius * 2 + 1
                        || (distance >= boulder.radius * 2 && edge_noise < 0.35)
                    {
                        continue;
                    }

                    self.set_world_if_air(
                        boulder.x + dx,
                        boulder.base_y + dy as usize,
                        boulder.z + dz,
                        Voxel::solid(boulder.material),
                    );
                }
            }
        }
    }

    fn stamp_surface_clutter(&mut self, clutter: SurfaceClutterFeature) {
        self.set_world_if_air(
            clutter.x,
            clutter.base_y,
            clutter.z,
            Voxel::decoration(clutter.material),
        );

        if clutter.height <= 1 || clutter.base_y + 1 >= CHUNK_SIZE {
            return;
        }

        self.set_world_if_air(
            clutter.x,
            clutter.base_y + 1,
            clutter.z,
            Voxel::decoration(clutter.material),
        );
    }

    fn set_world(&mut self, world_x: i32, y: usize, world_z: i32, voxel: Voxel) {
        if let Some((x, z)) = self.local_xz(world_x, world_z) {
            self.set(x, y, z, voxel);
        }
    }

    fn set_world_if_air(&mut self, world_x: i32, y: usize, world_z: i32, voxel: Voxel) {
        let Some((x, z)) = self.local_xz(world_x, world_z) else {
            return;
        };

        if self.voxel_at(x, y, z).is_air() {
            self.set(x, y, z, voxel);
        }
    }

    fn local_xz(&self, world_x: i32, world_z: i32) -> Option<(usize, usize)> {
        if ChunkCoord::from_world(world_x, world_z) != self.coord {
            return None;
        }

        Some((
            world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
            world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
        ))
    }
}

pub struct World {
    seed: u32,
    radius_chunks: i32,
    center: ChunkCoord,
    chunks: HashMap<ChunkCoord, Arc<Chunk>>,
    edits: HashMap<ChunkCoord, HashMap<usize, Voxel>>,
}

pub struct MeshSnapshot {
    seed: u32,
    chunks: HashMap<ChunkCoord, Arc<Chunk>>,
    light_map: LightMap,
}

impl World {
    pub fn generate(seed: u32, radius_chunks: i32) -> Self {
        Self {
            seed,
            radius_chunks,
            center: ChunkCoord::new(i32::MIN, i32::MIN),
            chunks: HashMap::new(),
            edits: load_persisted_edits(),
        }
    }

    pub fn recenter(&mut self, center: ChunkCoord) -> StreamUpdate {
        let previous = self.chunks.keys().copied().collect::<HashSet<_>>();
        self.center = center;
        self.chunks.retain(|coord, _| {
            (coord.x - center.x).abs() <= self.radius_chunks
                && (coord.z - center.z).abs() <= self.radius_chunks
        });

        let mut missing = Vec::new();
        for z in center.z - self.radius_chunks..=center.z + self.radius_chunks {
            for x in center.x - self.radius_chunks..=center.x + self.radius_chunks {
                let coord = ChunkCoord::new(x, z);
                if !self.chunks.contains_key(&coord) {
                    missing.push(coord);
                }
            }
        }

        let current = self.chunks.keys().copied().collect::<HashSet<_>>();
        let removed = previous.difference(&current).copied().collect::<Vec<_>>();
        let mut dirty = HashSet::new();

        for coord in &removed {
            for neighbor in coord.neighbors() {
                if self.chunks.contains_key(&neighbor) {
                    dirty.insert(neighbor);
                }
            }
        }

        StreamUpdate {
            missing,
            removed,
            dirty: dirty.into_iter().collect(),
        }
    }

    pub fn insert_generated_chunk(&mut self, mut chunk: Chunk) -> Option<GeneratedChunkUpdate> {
        let coord = chunk.coord;
        if !self.wants_chunk(coord) {
            return None;
        }

        if let Some(edits) = self.edits.get(&coord) {
            chunk.apply_edits(edits);
        }
        self.chunks.insert(coord, Arc::new(chunk));

        let mut dirty = vec![coord];
        for neighbor in coord.neighbors() {
            if self.chunks.contains_key(&neighbor) {
                dirty.push(neighbor);
            }
        }

        Some(GeneratedChunkUpdate { coord, dirty })
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }

    pub fn wants_chunk(&self, coord: ChunkCoord) -> bool {
        (coord.x - self.center.x).abs() <= self.radius_chunks
            && (coord.z - self.center.z).abs() <= self.radius_chunks
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn has_chunk_at_world(&self, world_x: i32, world_z: i32) -> bool {
        let coord = ChunkCoord::from_world(world_x, world_z);
        self.chunks.contains_key(&coord)
    }

    pub fn chunk_coords(&self) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.chunks.keys().copied()
    }

    pub fn is_solid_at(&self, world_x: i32, world_y: i32, world_z: i32) -> bool {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return false;
        }

        self.chunk_at_world(world_x, world_z)
            .map(|chunk| {
                chunk
                    .voxel_at(
                        world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
                        world_y as usize,
                        world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
                    )
                    .is_solid()
            })
            .unwrap_or(false)
    }

    pub fn is_water_at(&self, world_x: i32, world_y: i32, world_z: i32) -> bool {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return false;
        }

        self.chunk_at_world(world_x, world_z)
            .map(|chunk| {
                chunk
                    .voxel_at(
                        world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
                        world_y as usize,
                        world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
                    )
                    .is_water()
            })
            .unwrap_or(false)
    }

    pub fn voxel_at(&self, world_x: i32, world_y: i32, world_z: i32) -> Option<Voxel> {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return None;
        }

        self.chunk_at_world(world_x, world_z).map(|chunk| {
            chunk.voxel_at(
                world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
                world_y as usize,
                world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
            )
        })
    }

    pub fn biome_at(&self, world_x: i32, world_z: i32) -> Biome {
        terrain_column(world_x, world_z, self.seed).biome
    }

    pub fn set_voxel_at(
        &mut self,
        world_x: i32,
        world_y: i32,
        world_z: i32,
        voxel: Voxel,
    ) -> Vec<ChunkCoord> {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return Vec::new();
        }

        let coord = ChunkCoord::from_world(world_x, world_z);
        let Some(chunk) = self.chunks.get_mut(&coord) else {
            return Vec::new();
        };

        let local_x = world_x.rem_euclid(CHUNK_SIZE as i32) as usize;
        let local_y = world_y as usize;
        let local_z = world_z.rem_euclid(CHUNK_SIZE as i32) as usize;
        let previous = chunk.voxel_at(local_x, local_y, local_z);
        if !Arc::make_mut(chunk).set_if_changed(local_x, local_y, local_z, voxel) {
            return Vec::new();
        }
        self.record_edit(coord, local_x, local_y, local_z, voxel);

        let mut dirty = HashSet::from([coord]);
        if local_x == 0 {
            dirty.insert(ChunkCoord::new(coord.x - 1, coord.z));
        } else if local_x == CHUNK_SIZE - 1 {
            dirty.insert(ChunkCoord::new(coord.x + 1, coord.z));
        }

        if local_z == 0 {
            dirty.insert(ChunkCoord::new(coord.x, coord.z - 1));
        } else if local_z == CHUNK_SIZE - 1 {
            dirty.insert(ChunkCoord::new(coord.x, coord.z + 1));
        }

        if previous.light_level() > 0 || voxel.light_level() > 0 {
            for z in coord.z - 1..=coord.z + 1 {
                for x in coord.x - 1..=coord.x + 1 {
                    dirty.insert(ChunkCoord::new(x, z));
                }
            }
        }

        dirty
            .into_iter()
            .filter(|coord| self.chunks.contains_key(coord))
            .collect()
    }

    fn record_edit(
        &mut self,
        coord: ChunkCoord,
        local_x: usize,
        local_y: usize,
        local_z: usize,
        voxel: Voxel,
    ) {
        self.edits
            .entry(coord)
            .or_default()
            .insert(index(local_x, local_y, local_z), voxel);
        save_persisted_edits(&self.edits);
    }

    pub fn mesh_snapshot(&self, coord: ChunkCoord) -> Option<MeshSnapshot> {
        self.chunks.get(&coord)?;

        let mut chunks = HashMap::with_capacity(9);
        for z in coord.z - 1..=coord.z + 1 {
            for x in coord.x - 1..=coord.x + 1 {
                let neighbor = ChunkCoord::new(x, z);
                if let Some(chunk) = self.chunks.get(&neighbor) {
                    chunks.insert(neighbor, chunk.clone());
                }
            }
        }

        let light_map = LightMap::build(&chunks);
        Some(MeshSnapshot {
            seed: self.seed,
            chunks,
            light_map,
        })
    }

    fn chunk_at_world(&self, world_x: i32, world_z: i32) -> Option<&Chunk> {
        let coord = ChunkCoord::from_world(world_x, world_z);
        self.chunks.get(&coord).map(Arc::as_ref)
    }
}

impl MeshSnapshot {
    pub fn chunk_mesh(&self, coord: ChunkCoord, lod: MeshLod) -> Option<ChunkMesh> {
        let chunk = self.chunks.get(&coord)?;
        Some(ChunkMesh {
            mesh: match lod {
                MeshLod::Full => self.mesh_chunk(chunk),
                MeshLod::Surface { step } => self.mesh_chunk_surface(chunk, step),
            },
            water_mesh: self.mesh_water_chunk(chunk),
        })
    }

    fn mesh_chunk(&self, chunk: &Chunk) -> Mesh {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let origin_x = chunk.coord.origin_x();
        let origin_z = chunk.coord.origin_z();
        let mut mask = vec![None; CHUNK_SIZE * CHUNK_SIZE];

        for face in FACE_DEFS {
            for slice in 0..CHUNK_SIZE {
                mask.fill(None);

                for v in 0..CHUNK_SIZE {
                    for u in 0..CHUNK_SIZE {
                        let mut local = [0; 3];
                        local[face.axis] = slice;
                        local[face.u_axis] = u;
                        local[face.v_axis] = v;

                        let voxel = chunk.voxel_at(local[0], local[1], local[2]);
                        if !voxel.is_meshed() || voxel.is_decoration() {
                            continue;
                        }

                        let world_x = origin_x + local[0] as i32;
                        let world_y = local[1] as i32;
                        let world_z = origin_z + local[2] as i32;

                        if self.is_opaque_at(
                            world_x + face.offset[0],
                            world_y + face.offset[1],
                            world_z + face.offset[2],
                        ) {
                            continue;
                        }

                        mask[mask_index(u, v)] = Some(voxel);
                    }
                }

                greedy_emit_slice(
                    self,
                    face,
                    slice,
                    origin_x,
                    origin_z,
                    &mut mask,
                    &mut vertices,
                    &mut indices,
                );
            }
        }

        self.emit_decoration_mesh(chunk, origin_x, origin_z, &mut vertices, &mut indices);

        Mesh { vertices, indices }
    }

    fn emit_decoration_mesh(
        &self,
        chunk: &Chunk,
        origin_x: i32,
        origin_z: i32,
        vertices: &mut Vec<Vertex>,
        indices: &mut Vec<u32>,
    ) {
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let voxel = chunk.voxel_at(x, y, z);
                    if !voxel.is_decoration() {
                        continue;
                    }

                    let world_x = origin_x + x as i32;
                    let world_z = origin_z + z as i32;
                    if voxel.0 == PEBBLE_MATERIAL {
                        emit_pebble_mesh(self, world_x, y, world_z, voxel, vertices, indices);
                    } else {
                        emit_crossed_decoration_mesh(
                            self, world_x, y, world_z, voxel, vertices, indices,
                        );
                    }
                }
            }
        }
    }

    fn mesh_water_chunk(&self, chunk: &Chunk) -> Mesh {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let origin_x = chunk.coord.origin_x();
        let origin_z = chunk.coord.origin_z();

        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let voxel = chunk.voxel_at(x, y, z);
                    if !voxel.is_water() {
                        continue;
                    }

                    let world_x = origin_x + x as i32;
                    let world_y = y as i32;
                    let world_z = origin_z + z as i32;

                    for face in FACE_DEFS {
                        let neighbor_x = world_x + face.offset[0];
                        let neighbor_y = world_y + face.offset[1];
                        let neighbor_z = world_z + face.offset[2];

                        if self.is_water_at(neighbor_x, neighbor_y, neighbor_z)
                            || self.is_opaque_at(neighbor_x, neighbor_y, neighbor_z)
                        {
                            continue;
                        }

                        emit_water_face(
                            self,
                            world_x,
                            world_y,
                            world_z,
                            face,
                            voxel,
                            &mut vertices,
                            &mut indices,
                        );
                    }
                }
            }
        }

        Mesh { vertices, indices }
    }

    fn mesh_chunk_surface(&self, chunk: &Chunk, step: usize) -> Mesh {
        let step = step.clamp(1, CHUNK_SIZE);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let origin_x = chunk.coord.origin_x();
        let origin_z = chunk.coord.origin_z();

        for z in (0..CHUNK_SIZE).step_by(step) {
            for x in (0..CHUNK_SIZE).step_by(step) {
                let x1 = (x + step).min(CHUNK_SIZE);
                let z1 = (z + step).min(CHUNK_SIZE);
                let samples = [
                    self.top_surface_vertex(origin_x, origin_z, x, z),
                    self.top_surface_vertex(origin_x, origin_z, x1, z),
                    self.top_surface_vertex(origin_x, origin_z, x1, z1),
                    self.top_surface_vertex(origin_x, origin_z, x, z1),
                ];

                let [Some(a), Some(b), Some(c), Some(d)] = samples else {
                    continue;
                };

                let base = vertices.len() as u32;
                let positions = [
                    [
                        origin_x as f32 + x as f32,
                        a.height,
                        origin_z as f32 + z as f32,
                    ],
                    [
                        origin_x as f32 + x1 as f32,
                        b.height,
                        origin_z as f32 + z as f32,
                    ],
                    [
                        origin_x as f32 + x1 as f32,
                        c.height,
                        origin_z as f32 + z1 as f32,
                    ],
                    [
                        origin_x as f32 + x as f32,
                        d.height,
                        origin_z as f32 + z1 as f32,
                    ],
                ];
                let lighting = [
                    vertex_lighting(self, positions[0]),
                    vertex_lighting(self, positions[1]),
                    vertex_lighting(self, positions[2]),
                    vertex_lighting(self, positions[3]),
                ];
                let normal = surface_normal(positions);

                let voxels = [a.voxel, b.voxel, c.voxel, d.voxel];
                for ((position, lighting), voxel) in positions.into_iter().zip(lighting).zip(voxels)
                {
                    vertices.push(Vertex {
                        position,
                        normal,
                        color: voxel.color_at(position, normal, self.seed),
                        lighting,
                        texture: [
                            position[0],
                            position[2],
                            voxel.texture_tile([0.0, 1.0, 0.0]),
                        ],
                    });
                }

                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        Mesh { vertices, indices }
    }

    fn is_opaque_at(&self, world_x: i32, world_y: i32, world_z: i32) -> bool {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return false;
        }

        let coord = ChunkCoord::from_world(world_x, world_z);
        let Some(chunk) = self.chunks.get(&coord) else {
            return false;
        };

        chunk
            .voxel_at(
                world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
                world_y as usize,
                world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
            )
            .is_opaque()
    }

    fn is_water_at(&self, world_x: i32, world_y: i32, world_z: i32) -> bool {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return false;
        }

        let coord = ChunkCoord::from_world(world_x, world_z);
        let Some(chunk) = self.chunks.get(&coord) else {
            return false;
        };

        chunk
            .voxel_at(
                world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
                world_y as usize,
                world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
            )
            .is_water()
    }

    fn voxel_at_world(&self, world_x: i32, world_y: i32, world_z: i32) -> Voxel {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return Voxel::air();
        }

        let coord = ChunkCoord::from_world(world_x, world_z);
        let Some(chunk) = self.chunks.get(&coord) else {
            return Voxel::air();
        };

        chunk.voxel_at(
            world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
            world_y as usize,
            world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
        )
    }

    fn local_light_at(&self, world_x: i32, world_y: i32, world_z: i32) -> u8 {
        self.light_map.get(world_x, world_y, world_z)
    }

    fn top_surface_sample(&self, world_x: i32, world_z: i32) -> Option<SurfaceSample> {
        let coord = ChunkCoord::from_world(world_x, world_z);
        let chunk = self.chunks.get(&coord)?;
        let local_x = world_x.rem_euclid(CHUNK_SIZE as i32) as usize;
        let local_z = world_z.rem_euclid(CHUNK_SIZE as i32) as usize;

        for y in (0..CHUNK_SIZE).rev() {
            let voxel = chunk.voxel_at(local_x, y, local_z);
            if voxel.is_opaque() {
                return Some(SurfaceSample {
                    height: y as f32 + 1.0,
                    voxel,
                });
            }
        }

        None
    }

    fn top_surface_vertex(
        &self,
        origin_x: i32,
        origin_z: i32,
        local_x: usize,
        local_z: usize,
    ) -> Option<SurfaceSample> {
        let world_x = origin_x + local_x as i32;
        let world_z = origin_z + local_z as i32;

        self.top_surface_sample(world_x, world_z).or_else(|| {
            self.top_surface_sample(
                origin_x + local_x.min(CHUNK_SIZE - 1) as i32,
                origin_z + local_z.min(CHUNK_SIZE - 1) as i32,
            )
        })
    }
}

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

pub struct ChunkMesh {
    pub mesh: Mesh,
    pub water_mesh: Mesh,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MeshLod {
    Full,
    Surface { step: usize },
}

#[derive(Default)]
pub struct StreamUpdate {
    pub missing: Vec<ChunkCoord>,
    pub removed: Vec<ChunkCoord>,
    pub dirty: Vec<ChunkCoord>,
}

pub struct GeneratedChunkUpdate {
    pub coord: ChunkCoord,
    pub dirty: Vec<ChunkCoord>,
}

#[derive(Clone, Copy)]
struct FaceDef {
    normal: [f32; 3],
    offset: [i32; 3],
    axis: usize,
    sign: f32,
    u_axis: usize,
    u_sign: f32,
    v_axis: usize,
    v_sign: f32,
}

#[derive(Clone, Copy)]
struct SurfaceSample {
    height: f32,
    voxel: Voxel,
}

fn surface_normal(positions: [[f32; 3]; 4]) -> [f32; 3] {
    let a = [
        positions[1][0] - positions[0][0],
        positions[1][1] - positions[0][1],
        positions[1][2] - positions[0][2],
    ];
    let b = [
        positions[3][0] - positions[0][0],
        positions[3][1] - positions[0][1],
        positions[3][2] - positions[0][2],
    ];
    let normal = [
        b[1] * a[2] - b[2] * a[1],
        b[2] * a[0] - b[0] * a[2],
        b[0] * a[1] - b[1] * a[0],
    ];
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();

    if length <= f32::EPSILON {
        return [0.0, 1.0, 0.0];
    }

    [normal[0] / length, normal[1] / length, normal[2] / length]
}

fn greedy_emit_slice(
    snapshot: &MeshSnapshot,
    face: FaceDef,
    slice: usize,
    origin_x: i32,
    origin_z: i32,
    mask: &mut [Option<Voxel>],
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let mut v = 0;
    while v < CHUNK_SIZE {
        let mut u = 0;
        while u < CHUNK_SIZE {
            let Some(voxel) = mask[mask_index(u, v)] else {
                u += 1;
                continue;
            };

            let width = greedy_width(mask, u, v, voxel);
            let height = greedy_height(mask, u, v, width, voxel);
            emit_quad(
                snapshot, face, slice, u, v, width, height, voxel, origin_x, origin_z, vertices,
                indices,
            );

            for clear_v in v..v + height {
                for clear_u in u..u + width {
                    mask[mask_index(clear_u, clear_v)] = None;
                }
            }

            u += width;
        }
        v += 1;
    }
}

fn greedy_width(mask: &[Option<Voxel>], u: usize, v: usize, voxel: Voxel) -> usize {
    let mut width = 1;
    while u + width < CHUNK_SIZE && mask[mask_index(u + width, v)] == Some(voxel) {
        width += 1;
    }
    width
}

fn greedy_height(mask: &[Option<Voxel>], u: usize, v: usize, width: usize, voxel: Voxel) -> usize {
    let mut height = 1;
    'outer: while v + height < CHUNK_SIZE {
        for scan_u in u..u + width {
            if mask[mask_index(scan_u, v + height)] != Some(voxel) {
                break 'outer;
            }
        }
        height += 1;
    }
    height
}

#[allow(clippy::too_many_arguments)]
fn emit_quad(
    snapshot: &MeshSnapshot,
    face: FaceDef,
    slice: usize,
    u: usize,
    v: usize,
    width: usize,
    height: usize,
    voxel: Voxel,
    origin_x: i32,
    origin_z: i32,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let mut base = [0.0; 3];
    base[face.axis] = slice as f32 + if face.sign > 0.0 { 1.0 } else { 0.0 };
    base[face.u_axis] = if face.u_sign > 0.0 {
        u as f32
    } else {
        (u + width) as f32
    };
    base[face.v_axis] = if face.v_sign > 0.0 {
        v as f32
    } else {
        (v + height) as f32
    };

    let mut du = [0.0; 3];
    du[face.u_axis] = face.u_sign * width as f32;
    let mut dv = [0.0; 3];
    dv[face.v_axis] = face.v_sign * height as f32;

    let corners = [
        base,
        add3(base, du),
        add3(add3(base, du), dv),
        add3(base, dv),
    ];
    let base_index = vertices.len() as u32;

    for corner in corners {
        let position = [
            origin_x as f32 + corner[0],
            corner[1],
            origin_z as f32 + corner[2],
        ];
        vertices.push(Vertex {
            position,
            normal: face.normal,
            color: voxel.color_at(position, face.normal, snapshot.seed),
            lighting: vertex_lighting(snapshot, position),
            texture: face_texture_coord(face, position, voxel),
        });
    }

    indices.extend_from_slice(&[
        base_index,
        base_index + 1,
        base_index + 2,
        base_index,
        base_index + 2,
        base_index + 3,
    ]);
}

fn emit_water_face(
    snapshot: &MeshSnapshot,
    world_x: i32,
    world_y: i32,
    world_z: i32,
    face: FaceDef,
    voxel: Voxel,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let min = [world_x as f32, world_y as f32, world_z as f32];
    let max = [
        world_x as f32 + 1.0,
        world_y as f32 + 1.0,
        world_z as f32 + 1.0,
    ];
    let corners = match face.offset {
        [1, 0, 0] => [
            [max[0], min[1], min[2]],
            [max[0], min[1], max[2]],
            max,
            [max[0], max[1], min[2]],
        ],
        [-1, 0, 0] => [
            [min[0], min[1], max[2]],
            [min[0], min[1], min[2]],
            [min[0], max[1], min[2]],
            [min[0], max[1], max[2]],
        ],
        [0, 1, 0] => [
            [min[0], max[1], min[2]],
            [max[0], max[1], min[2]],
            max,
            [min[0], max[1], max[2]],
        ],
        [0, -1, 0] => [
            [min[0], min[1], max[2]],
            [max[0], min[1], max[2]],
            [max[0], min[1], min[2]],
            [min[0], min[1], min[2]],
        ],
        [0, 0, 1] => [
            [min[0], min[1], max[2]],
            [min[0], max[1], max[2]],
            max,
            [max[0], min[1], max[2]],
        ],
        _ => [
            [min[0], min[1], min[2]],
            [max[0], min[1], min[2]],
            [max[0], max[1], min[2]],
            [min[0], max[1], min[2]],
        ],
    };

    let depth = water_depth(snapshot, world_x, world_y, world_z);
    let shore = water_shoreline(snapshot, world_x, world_y, world_z);
    let base_index = vertices.len() as u32;

    for position in corners {
        vertices.push(Vertex {
            position,
            normal: face.normal,
            color: voxel.color_at(position, face.normal, snapshot.seed),
            lighting: [depth, shore, 0.0],
            texture: face_texture_coord(face, position, voxel),
        });
    }

    indices.extend_from_slice(&[
        base_index,
        base_index + 1,
        base_index + 2,
        base_index,
        base_index + 2,
        base_index + 3,
    ]);
}

fn water_depth(snapshot: &MeshSnapshot, world_x: i32, world_y: i32, world_z: i32) -> f32 {
    let mut depth = 0;
    for offset in 0..8 {
        if snapshot.is_water_at(world_x, world_y - offset, world_z) {
            depth += 1;
        } else {
            break;
        }
    }

    (depth as f32 / 8.0).clamp(0.0, 1.0)
}

fn water_shoreline(snapshot: &MeshSnapshot, world_x: i32, world_y: i32, world_z: i32) -> f32 {
    let samples = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    let mut shore = 0.0;

    for (offset_x, offset_z) in samples {
        let x = world_x + offset_x;
        let z = world_z + offset_z;
        if snapshot.is_opaque_at(x, world_y, z)
            || snapshot.is_opaque_at(x, world_y - 1, z)
            || snapshot.is_opaque_at(x, world_y + 1, z)
        {
            shore += 1.0;
        }
    }

    (shore / samples.len() as f32).clamp(0.0, 1.0)
}

fn add3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
}

fn emit_crossed_decoration_mesh(
    snapshot: &MeshSnapshot,
    world_x: i32,
    y: usize,
    world_z: i32,
    voxel: Voxel,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let height = if voxel.0 == DRY_SHRUB_MATERIAL {
        0.92
    } else {
        0.62
    };
    let half_width = if voxel.0 == DRY_SHRUB_MATERIAL {
        0.42
    } else {
        0.34
    };
    let center = [world_x as f32 + 0.5, y as f32, world_z as f32 + 0.5];
    let axes = [
        [half_width, 0.0, half_width],
        [half_width, 0.0, -half_width],
    ];

    for axis in axes {
        let bottom_a = [center[0] - axis[0], center[1], center[2] - axis[2]];
        let bottom_b = [center[0] + axis[0], center[1], center[2] + axis[2]];
        let top_b = [bottom_b[0], bottom_b[1] + height, bottom_b[2]];
        let top_a = [bottom_a[0], bottom_a[1] + height, bottom_a[2]];
        let normal = decoration_card_normal(axis);

        emit_decoration_quad(
            snapshot,
            [bottom_a, bottom_b, top_b, top_a],
            normal,
            voxel,
            vertices,
            indices,
        );
    }
}

fn emit_pebble_mesh(
    snapshot: &MeshSnapshot,
    world_x: i32,
    y: usize,
    world_z: i32,
    voxel: Voxel,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let jitter_x = random_unit(world_x, world_z, 0x5A1B_51AB) * 0.18 - 0.09;
    let jitter_z = random_unit(world_x, world_z, 0x5A1B_2E11) * 0.18 - 0.09;
    let size_x = 0.28 + random_unit(world_x, world_z, 0x5A1B_1111) * 0.18;
    let size_z = 0.26 + random_unit(world_x, world_z, 0x5A1B_2222) * 0.16;
    let height = 0.12 + random_unit(world_x, world_z, 0x5A1B_3333) * 0.10;
    let min = [
        world_x as f32 + 0.5 + jitter_x - size_x,
        y as f32,
        world_z as f32 + 0.5 + jitter_z - size_z,
    ];
    let max = [
        world_x as f32 + 0.5 + jitter_x + size_x,
        y as f32 + height,
        world_z as f32 + 0.5 + jitter_z + size_z,
    ];

    let faces = [
        (
            [
                [max[0], min[1], min[2]],
                [max[0], min[1], max[2]],
                max,
                [max[0], max[1], min[2]],
            ],
            [1.0, 0.0, 0.0],
        ),
        (
            [
                [min[0], min[1], max[2]],
                [min[0], min[1], min[2]],
                [min[0], max[1], min[2]],
                [min[0], max[1], max[2]],
            ],
            [-1.0, 0.0, 0.0],
        ),
        (
            [
                [min[0], max[1], min[2]],
                [max[0], max[1], min[2]],
                max,
                [min[0], max[1], max[2]],
            ],
            [0.0, 1.0, 0.0],
        ),
        (
            [
                [min[0], min[1], max[2]],
                [min[0], max[1], max[2]],
                max,
                [max[0], min[1], max[2]],
            ],
            [0.0, 0.0, 1.0],
        ),
        (
            [
                [min[0], min[1], min[2]],
                [max[0], min[1], min[2]],
                [max[0], max[1], min[2]],
                [min[0], max[1], min[2]],
            ],
            [0.0, 0.0, -1.0],
        ),
    ];

    for (corners, normal) in faces {
        emit_decoration_quad(snapshot, corners, normal, voxel, vertices, indices);
    }
}

fn emit_decoration_quad(
    snapshot: &MeshSnapshot,
    corners: [[f32; 3]; 4],
    normal: [f32; 3],
    voxel: Voxel,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let base_index = vertices.len() as u32;
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    for (position, uv) in corners.into_iter().zip(uvs) {
        vertices.push(Vertex {
            position,
            normal,
            color: voxel.color_at(position, normal, snapshot.seed),
            lighting: vertex_lighting(snapshot, position),
            texture: [uv[0], uv[1], voxel.texture_tile(normal)],
        });
    }

    indices.extend_from_slice(&[
        base_index,
        base_index + 1,
        base_index + 2,
        base_index,
        base_index + 2,
        base_index + 3,
    ]);
}

fn decoration_card_normal(axis: [f32; 3]) -> [f32; 3] {
    let normal = [-axis[2], 0.0, axis[0]];
    let length = (normal[0] * normal[0] + normal[2] * normal[2]).sqrt();
    if length <= f32::EPSILON {
        return [0.0, 0.0, 1.0];
    }

    [normal[0] / length, 0.0, normal[2] / length]
}

fn face_texture_coord(face: FaceDef, position: [f32; 3], voxel: Voxel) -> [f32; 3] {
    let uv = match face.axis {
        0 => [position[2], position[1]],
        1 => [position[0], position[2]],
        _ => [position[0], position[1]],
    };

    [uv[0], uv[1], voxel.texture_tile(face.normal)]
}

fn vertex_ambient_occlusion(snapshot: &MeshSnapshot, position: [f32; 3]) -> f32 {
    let corner_x = position[0].round() as i32;
    let corner_y = position[1].round() as i32;
    let corner_z = position[2].round() as i32;
    let mut solids: u32 = 0;

    for z in corner_z - 1..=corner_z {
        for y in corner_y - 1..=corner_y {
            for x in corner_x - 1..=corner_x {
                if snapshot.is_opaque_at(x, y, z) {
                    solids += 1;
                }
            }
        }
    }

    (1.0_f32 - (solids.saturating_sub(1) as f32 * 0.055)).clamp(0.62, 1.0)
}

fn vertex_lighting(snapshot: &MeshSnapshot, position: [f32; 3]) -> [f32; 3] {
    let local_light = vertex_local_light(snapshot, position) as f32 / LIGHT_MAX_LEVEL as f32;
    [
        vertex_ambient_occlusion(snapshot, position),
        vertex_sky_exposure(snapshot, position),
        local_light,
    ]
}

fn vertex_sky_exposure(snapshot: &MeshSnapshot, position: [f32; 3]) -> f32 {
    let corner_x = position[0].round() as i32;
    let corner_y = position[1].round() as i32;
    let corner_z = position[2].round() as i32;
    let mut exposure = 0.0;
    let mut samples = 0.0;

    for z in corner_z - 1..=corner_z {
        for x in corner_x - 1..=corner_x {
            exposure += column_sky_exposure(snapshot, x, corner_y, z);
            samples += 1.0;
        }
    }

    if samples <= f32::EPSILON {
        return 1.0;
    }

    exposure / samples
}

fn column_sky_exposure(snapshot: &MeshSnapshot, world_x: i32, world_y: i32, world_z: i32) -> f32 {
    let start_y = (world_y + 1).clamp(0, CHUNK_SIZE as i32);
    for y in start_y..CHUNK_SIZE as i32 {
        if snapshot.is_opaque_at(world_x, y, world_z) {
            let ceiling_gap = (y - world_y).max(0) as f32;
            return (CAVE_MIN_SKYLIGHT + ceiling_gap * 0.020)
                .clamp(CAVE_MIN_SKYLIGHT, CAVE_MAX_COVERED_SKYLIGHT);
        }
    }

    1.0
}

fn vertex_local_light(snapshot: &MeshSnapshot, position: [f32; 3]) -> u8 {
    let corner_x = position[0].round() as i32;
    let corner_y = position[1].round() as i32;
    let corner_z = position[2].round() as i32;
    let mut light = 0;

    for z in corner_z - 1..=corner_z {
        for y in corner_y - 1..=corner_y {
            for x in corner_x - 1..=corner_x {
                let voxel = snapshot.voxel_at_world(x, y, z);
                if voxel.is_opaque() {
                    continue;
                }

                light = light.max(snapshot.local_light_at(x, y, z));
            }
        }
    }

    light
}

fn mask_index(u: usize, v: usize) -> usize {
    u + v * CHUNK_SIZE
}

fn index(x: usize, y: usize, z: usize) -> usize {
    x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE
}
