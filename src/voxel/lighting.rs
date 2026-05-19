use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use super::{CHUNK_SIZE, Chunk, ChunkCoord, Voxel};

pub(super) struct LightMap {
    origin_x: i32,
    origin_z: i32,
    size_x: usize,
    size_z: usize,
    values: Vec<u8>,
}

impl LightMap {
    pub(super) fn build(chunks: &HashMap<ChunkCoord, Arc<Chunk>>) -> Self {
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

    pub(super) fn get(&self, world_x: i32, world_y: i32, world_z: i32) -> u8 {
        let Some(index) = self.index(world_x, world_y, world_z) else {
            return 0;
        };
        self.values[index]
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
