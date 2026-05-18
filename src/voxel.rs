use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::sync::Arc;

use crate::renderer::Vertex;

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
#[cfg(not(target_arch = "wasm32"))]
const EDITS_FILE: &str = "world_edits.bin";
#[cfg(not(target_arch = "wasm32"))]
const EDITS_MAGIC: &[u8; 8] = b"VXEDITS1";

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

struct LightMap {
    origin_x: i32,
    origin_z: i32,
    size_x: usize,
    size_z: usize,
    values: Vec<u8>,
}

impl LightMap {
    fn build(chunks: &HashMap<ChunkCoord, Arc<Chunk>>) -> Self {
        let Some(min_x) = chunks.keys().map(|coord| coord.x).min() else {
            return Self::empty();
        };
        let max_x = chunks.keys().map(|coord| coord.x).max().unwrap_or(min_x);
        let min_z = chunks.keys().map(|coord| coord.z).min().unwrap_or(0);
        let max_z = chunks.keys().map(|coord| coord.z).max().unwrap_or(min_z);
        let size_x = (max_x - min_x + 1) as usize * CHUNK_SIZE;
        let size_z = (max_z - min_z + 1) as usize * CHUNK_SIZE;
        let origin_x = min_x * CHUNK_SIZE as i32;
        let origin_z = min_z * CHUNK_SIZE as i32;
        let mut light_map = Self {
            origin_x,
            origin_z,
            size_x,
            size_z,
            values: vec![0; size_x * CHUNK_SIZE * size_z],
        };
        let mut queue = VecDeque::new();

        for chunk in chunks.values() {
            let chunk_origin_x = chunk.coord.origin_x();
            let chunk_origin_z = chunk.coord.origin_z();
            for z in 0..CHUNK_SIZE {
                for y in 0..CHUNK_SIZE {
                    for x in 0..CHUNK_SIZE {
                        let voxel = chunk.voxel_at(x, y, z);
                        let level = voxel.light_level();
                        if level == 0 {
                            continue;
                        }

                        let world_x = chunk_origin_x + x as i32;
                        let world_z = chunk_origin_z + z as i32;
                        light_map.set_if_brighter(world_x, y as i32, world_z, level);
                        queue.push_back((world_x, y as i32, world_z, level));
                    }
                }
            }
        }

        while let Some((world_x, world_y, world_z, level)) = queue.pop_front() {
            if level <= 1 {
                continue;
            }

            for [offset_x, offset_y, offset_z] in LIGHT_NEIGHBORS {
                let next_x = world_x + offset_x;
                let next_y = world_y + offset_y;
                let next_z = world_z + offset_z;
                let next_level = level - 1;
                if !light_map.contains(next_x, next_y, next_z) {
                    continue;
                }

                let voxel = voxel_from_chunks(chunks, next_x, next_y, next_z);
                if voxel.is_opaque() {
                    continue;
                }
                if !light_map.set_if_brighter(next_x, next_y, next_z, next_level) {
                    continue;
                }

                queue.push_back((next_x, next_y, next_z, next_level));
            }
        }

        light_map
    }

    fn empty() -> Self {
        Self {
            origin_x: 0,
            origin_z: 0,
            size_x: 0,
            size_z: 0,
            values: Vec::new(),
        }
    }

    fn get(&self, world_x: i32, world_y: i32, world_z: i32) -> u8 {
        let Some(index) = self.index(world_x, world_y, world_z) else {
            return 0;
        };
        self.values[index]
    }

    fn set_if_brighter(&mut self, world_x: i32, world_y: i32, world_z: i32, level: u8) -> bool {
        let Some(index) = self.index(world_x, world_y, world_z) else {
            return false;
        };
        if self.values[index] >= level {
            return false;
        }

        self.values[index] = level;
        true
    }

    fn contains(&self, world_x: i32, world_y: i32, world_z: i32) -> bool {
        self.index(world_x, world_y, world_z).is_some()
    }

    fn index(&self, world_x: i32, world_y: i32, world_z: i32) -> Option<usize> {
        if !(0..CHUNK_SIZE as i32).contains(&world_y) {
            return None;
        }

        let local_x = world_x - self.origin_x;
        let local_z = world_z - self.origin_z;
        if !(0..self.size_x as i32).contains(&local_x)
            || !(0..self.size_z as i32).contains(&local_z)
        {
            return None;
        }

        Some(local_x as usize + self.size_x * (world_y as usize + CHUNK_SIZE * local_z as usize))
    }
}

const LIGHT_NEIGHBORS: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

fn voxel_from_chunks(
    chunks: &HashMap<ChunkCoord, Arc<Chunk>>,
    world_x: i32,
    world_y: i32,
    world_z: i32,
) -> Voxel {
    if !(0..CHUNK_SIZE as i32).contains(&world_y) {
        return Voxel::air();
    }

    let coord = ChunkCoord::from_world(world_x, world_z);
    let Some(chunk) = chunks.get(&coord) else {
        return Voxel::air();
    };

    chunk.voxel_at(
        world_x.rem_euclid(CHUNK_SIZE as i32) as usize,
        world_y as usize,
        world_z.rem_euclid(CHUNK_SIZE as i32) as usize,
    )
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

#[cfg(not(target_arch = "wasm32"))]
fn load_persisted_edits() -> HashMap<ChunkCoord, HashMap<usize, Voxel>> {
    let Ok(bytes) = fs::read(EDITS_FILE) else {
        return HashMap::new();
    };
    match parse_persisted_edits(&bytes) {
        Ok(edits) => {
            let count = edits.values().map(HashMap::len).sum::<usize>();
            log::info!("loaded {count} voxel edits from {EDITS_FILE}");
            edits
        }
        Err(error) => {
            log::warn!("failed to load {EDITS_FILE}: {error}");
            HashMap::new()
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn load_persisted_edits() -> HashMap<ChunkCoord, HashMap<usize, Voxel>> {
    HashMap::new()
}

#[cfg(not(target_arch = "wasm32"))]
fn save_persisted_edits(edits: &HashMap<ChunkCoord, HashMap<usize, Voxel>>) {
    let bytes = serialize_persisted_edits(edits);
    if let Err(error) = fs::write(EDITS_FILE, bytes) {
        log::warn!("failed to save {EDITS_FILE}: {error}");
    }
}

#[cfg(target_arch = "wasm32")]
fn save_persisted_edits(_edits: &HashMap<ChunkCoord, HashMap<usize, Voxel>>) {}

#[cfg(not(target_arch = "wasm32"))]
fn serialize_persisted_edits(edits: &HashMap<ChunkCoord, HashMap<usize, Voxel>>) -> Vec<u8> {
    let mut entries = edits
        .iter()
        .flat_map(|(&coord, chunk_edits)| {
            chunk_edits
                .iter()
                .map(move |(&voxel_index, &voxel)| (coord, voxel_index, voxel))
        })
        .collect::<Vec<_>>();
    entries.sort_by_key(|(coord, voxel_index, _)| (coord.x, coord.z, *voxel_index));

    let mut bytes = Vec::with_capacity(EDITS_MAGIC.len() + 4 + entries.len() * 11);
    bytes.extend_from_slice(EDITS_MAGIC);
    bytes.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (coord, voxel_index, voxel) in entries {
        bytes.extend_from_slice(&coord.x.to_le_bytes());
        bytes.extend_from_slice(&coord.z.to_le_bytes());
        bytes.extend_from_slice(&(voxel_index as u16).to_le_bytes());
        bytes.push(voxel.0);
    }

    bytes
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_persisted_edits(
    bytes: &[u8],
) -> Result<HashMap<ChunkCoord, HashMap<usize, Voxel>>, &'static str> {
    if bytes.len() < EDITS_MAGIC.len() + 4 {
        return Err("file is too short");
    }
    if &bytes[..EDITS_MAGIC.len()] != EDITS_MAGIC {
        return Err("bad magic");
    }

    let mut cursor = EDITS_MAGIC.len();
    let entry_count = read_u32(bytes, &mut cursor).ok_or("missing edit count")? as usize;
    let expected_len = EDITS_MAGIC.len() + 4 + entry_count * 11;
    if bytes.len() != expected_len {
        return Err("file length does not match edit count");
    }

    let mut edits: HashMap<ChunkCoord, HashMap<usize, Voxel>> = HashMap::new();
    for _ in 0..entry_count {
        let chunk_x = read_i32(bytes, &mut cursor).ok_or("missing chunk x")?;
        let chunk_z = read_i32(bytes, &mut cursor).ok_or("missing chunk z")?;
        let voxel_index = read_u16(bytes, &mut cursor).ok_or("missing voxel index")? as usize;
        let material = read_u8(bytes, &mut cursor).ok_or("missing material")?;
        if voxel_index >= CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE {
            return Err("voxel index is out of range");
        }

        edits
            .entry(ChunkCoord::new(chunk_x, chunk_z))
            .or_default()
            .insert(voxel_index, Voxel(material));
    }

    Ok(edits)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_i32(bytes: &[u8], cursor: &mut usize) -> Option<i32> {
    let data = bytes.get(*cursor..*cursor + 4)?;
    *cursor += 4;
    Some(i32::from_le_bytes(data.try_into().ok()?))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_u32(bytes: &[u8], cursor: &mut usize) -> Option<u32> {
    let data = bytes.get(*cursor..*cursor + 4)?;
    *cursor += 4;
    Some(u32::from_le_bytes(data.try_into().ok()?))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_u16(bytes: &[u8], cursor: &mut usize) -> Option<u16> {
    let data = bytes.get(*cursor..*cursor + 2)?;
    *cursor += 2;
    Some(u16::from_le_bytes(data.try_into().ok()?))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_u8(bytes: &[u8], cursor: &mut usize) -> Option<u8> {
    let value = *bytes.get(*cursor)?;
    *cursor += 1;
    Some(value)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn persisted_edits_round_trip() {
        let mut edits = HashMap::new();
        let coord = ChunkCoord::new(-2, 3);
        edits.insert(
            coord,
            HashMap::from([
                (index(1, 2, 3), Voxel::light()),
                (
                    index(CHUNK_SIZE - 1, CHUNK_SIZE - 1, CHUNK_SIZE - 1),
                    Voxel::air(),
                ),
            ]),
        );

        let bytes = serialize_persisted_edits(&edits);
        let parsed = parse_persisted_edits(&bytes).expect("edit file should parse");

        assert_eq!(
            parsed
                .get(&coord)
                .and_then(|chunk| chunk.get(&index(1, 2, 3))),
            Some(&Voxel::light())
        );
        assert_eq!(
            parsed.get(&coord).and_then(|chunk| chunk.get(&index(
                CHUNK_SIZE - 1,
                CHUNK_SIZE - 1,
                CHUNK_SIZE - 1
            ))),
            Some(&Voxel::air())
        );
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    pub fn from_world(world_x: i32, world_z: i32) -> Self {
        Self::new(
            world_x.div_euclid(CHUNK_SIZE as i32),
            world_z.div_euclid(CHUNK_SIZE as i32),
        )
    }

    pub fn origin_x(self) -> i32 {
        self.x * CHUNK_SIZE as i32
    }

    pub fn origin_z(self) -> i32 {
        self.z * CHUNK_SIZE as i32
    }

    fn neighbors(self) -> [Self; 4] {
        [
            Self::new(self.x + 1, self.z),
            Self::new(self.x - 1, self.z),
            Self::new(self.x, self.z + 1),
            Self::new(self.x, self.z - 1),
        ]
    }
}

fn index(x: usize, y: usize, z: usize) -> usize {
    x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE
}

#[derive(Clone, Copy)]
struct TerrainColumn {
    height: usize,
    surface: u8,
    subsurface: u8,
    biome: Biome,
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

    fn base_tree_chance(self) -> f32 {
        match self {
            Self::Forest => 0.030,
            Self::Plains => 0.006,
            Self::Coast => 0.0015,
            Self::Desert | Self::Snow | Self::Rocky => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct TreeFeature {
    x: i32,
    z: i32,
    base_y: usize,
    trunk_height: usize,
}

impl TreeFeature {
    fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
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

fn biome_tinted_grass(base: [f32; 3], biome: Biome, broad: f32, fine: f32, slope: f32) -> [f32; 3] {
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

fn leaf_tint(base: [f32; 3], biome: Biome, broad: f32, fine: f32) -> [f32; 3] {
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

fn sand_tint(base: [f32; 3], biome: Biome, broad: f32, fine: f32) -> [f32; 3] {
    let target = match biome {
        Biome::Coast => [0.78, 0.72, 0.52],
        Biome::Desert => [0.92, 0.72, 0.40],
        _ => [0.84, 0.76, 0.52],
    };
    let color = mix_color(base, target, 0.34);

    multiply_color(color, 0.98 + broad * 0.055 + fine * 0.025)
}

fn stone_tint(base: [f32; 3], broad: f32, fine: f32, slope: f32, depth: f32) -> [f32; 3] {
    let cool = [0.48, 0.52, 0.56];
    let color = mix_color(base, cool, 0.18 + slope * 0.12);
    let shade = 0.90 + depth * 0.10 + broad * 0.055 + fine * 0.030 - slope * 0.035;

    multiply_color(color, shade)
}

fn granite_tint(base: [f32; 3], broad: f32, fine: f32, slope: f32) -> [f32; 3] {
    let warm = [0.70, 0.67, 0.62];
    let color = mix_color(base, warm, 0.22 + broad.max(0.0) * 0.08);

    multiply_color(color, 0.96 + fine * 0.035 - slope * 0.025)
}

fn snow_tint(base: [f32; 3], broad: f32, slope: f32) -> [f32; 3] {
    let blue_shadow = [0.72, 0.82, 0.92];
    let color = mix_color(base, blue_shadow, 0.22 + slope * 0.16);

    multiply_color(color, 0.98 + broad * 0.035)
}

fn wood_tint(base: [f32; 3], world_x: i32, world_z: i32, seed: u32) -> [f32; 3] {
    let tree_tone = random_unit(
        world_x.div_euclid(4),
        world_z.div_euclid(4),
        seed ^ 0x700D_71A7,
    );

    multiply_color(base, 0.88 + tree_tone * 0.18)
}

fn dry_shrub_tint(base: [f32; 3], broad: f32, fine: f32) -> [f32; 3] {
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

fn multiply_color(color: [f32; 3], amount: f32) -> [f32; 3] {
    [
        (color[0] * amount).clamp(0.0, 1.0),
        (color[1] * amount).clamp(0.0, 1.0),
        (color[2] * amount).clamp(0.0, 1.0),
    ]
}

#[derive(Clone, Copy)]
struct CactusFeature {
    x: i32,
    z: i32,
    base_y: usize,
    height: usize,
}

impl CactusFeature {
    fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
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
struct BoulderFeature {
    x: i32,
    z: i32,
    base_y: usize,
    radius: i32,
    material: u8,
}

impl BoulderFeature {
    fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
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
struct SurfaceClutterFeature {
    x: i32,
    z: i32,
    base_y: usize,
    height: usize,
    material: u8,
}

impl SurfaceClutterFeature {
    fn at(world_x: i32, world_z: i32, seed: u32) -> Option<Self> {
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

fn terrain_column(world_x: i32, world_z: i32, seed: u32) -> TerrainColumn {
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

fn is_cave(world_x: i32, y: usize, world_z: i32, surface_height: usize, seed: u32) -> bool {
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

fn stone_material(world_x: i32, y: usize, world_z: i32, surface_height: usize, seed: u32) -> u8 {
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

fn ore_noise(world_x: i32, y: f32, world_z: i32, scale: f32, seed: u32) -> f32 {
    let primary = value_noise_3d(
        world_x as f32 * scale,
        y * scale * 1.35,
        world_z as f32 * scale,
        seed,
    );
    let shape = value_noise_3d(
        world_x as f32 * scale * 2.7 + 41.0,
        y * scale * 2.0 - 17.0,
        world_z as f32 * scale * 2.7 - 29.0,
        seed ^ 0x5EED_BEEF,
    );

    primary * 0.7 + shape * 0.3
}

fn ridge_noise(x: f32, z: f32, seed: u32) -> f32 {
    1.0 - value_noise(x, z, seed).abs()
}

fn value_noise_3d(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let z0 = z.floor() as i32;
    let tx = smoothstep(x - x0 as f32);
    let ty = smoothstep(y - y0 as f32);
    let tz = smoothstep(z - z0 as f32);

    let x00 = lerp(
        random_unit_3d(x0, y0, z0, seed),
        random_unit_3d(x0 + 1, y0, z0, seed),
        tx,
    );
    let x10 = lerp(
        random_unit_3d(x0, y0 + 1, z0, seed),
        random_unit_3d(x0 + 1, y0 + 1, z0, seed),
        tx,
    );
    let x01 = lerp(
        random_unit_3d(x0, y0, z0 + 1, seed),
        random_unit_3d(x0 + 1, y0, z0 + 1, seed),
        tx,
    );
    let x11 = lerp(
        random_unit_3d(x0, y0 + 1, z0 + 1, seed),
        random_unit_3d(x0 + 1, y0 + 1, z0 + 1, seed),
        tx,
    );
    let y0 = lerp(x00, x10, ty);
    let y1 = lerp(x01, x11, ty);

    lerp(y0, y1, tz) * 2.0 - 1.0
}

fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let tx = smoothstep(x - x0 as f32);
    let tz = smoothstep(z - z0 as f32);

    let a = random_unit(x0, z0, seed);
    let b = random_unit(x0 + 1, z0, seed);
    let c = random_unit(x0, z0 + 1, seed);
    let d = random_unit(x0 + 1, z0 + 1, seed);
    let x1 = lerp(a, b, tx);
    let x2 = lerp(c, d, tx);

    lerp(x1, x2, tz) * 2.0 - 1.0
}

fn random_unit(x: i32, z: i32, seed: u32) -> f32 {
    let n = seed ^ (x as u32).wrapping_mul(0x9E37_79B9) ^ (z as u32).wrapping_mul(0x85EB_CA6B);
    hash_unit(n)
}

fn random_unit_3d(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let n = seed
        ^ (x as u32).wrapping_mul(0x9E37_79B9)
        ^ (y as u32).wrapping_mul(0xC2B2_AE35)
        ^ (z as u32).wrapping_mul(0x85EB_CA6B);
    hash_unit(n)
}

fn hash_bool(x: i32, y: i32, z: i32) -> bool {
    random_unit_3d(x, y, z, 0xB10B_5EED) > 0.5
}

fn hash_unit(mut n: u32) -> f32 {
    n ^= n >> 16;
    n = n.wrapping_mul(0x7FEB_352D);
    n ^= n >> 15;
    n = n.wrapping_mul(0x846C_A68B);
    n ^= n >> 16;
    n as f32 / u32::MAX as f32
}

fn smoothstep(value: f32) -> f32 {
    value * value * (3.0 - 2.0 * value)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
