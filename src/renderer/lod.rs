use glam::Vec3;

use crate::camera::Camera;
use crate::voxel::{ChunkCoord, MeshLod};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LodFocus {
    pub(super) eye: ChunkCoord,
    pub(super) target: ChunkCoord,
}

pub(super) fn mesh_lod_for_chunk(coord: ChunkCoord, focus: LodFocus) -> MeshLod {
    let distance = distance_to_lod_path(coord, focus);

    if distance <= 2.75 {
        MeshLod::Full
    } else if distance <= 4.5 {
        MeshLod::Surface { step: 2 }
    } else {
        MeshLod::Surface { step: 4 }
    }
}

pub(super) fn mesh_job_priority(coord: ChunkCoord, focus: LodFocus) -> (u8, u32, u32) {
    let lod = mesh_lod_for_chunk(coord, focus);
    let lod_priority = match lod {
        MeshLod::Full => 0,
        MeshLod::Surface { step: 2 } => 1,
        MeshLod::Surface { .. } => 2,
    };
    let path_distance = (distance_to_lod_path(coord, focus) * 100.0).round() as u32;
    let target_distance = chunk_manhattan_distance(coord, focus.target);

    (lod_priority, path_distance, target_distance)
}

pub(super) fn generation_job_priority(coord: ChunkCoord, focus: LodFocus) -> (u32, u32, u8, u32) {
    let target_distance = chunk_manhattan_distance(coord, focus.target);
    let path_distance = (distance_to_lod_path(coord, focus) * 100.0).round() as u32;
    let lod_priority = match mesh_lod_for_chunk(coord, focus) {
        MeshLod::Full => 0,
        MeshLod::Surface { step: 2 } => 1,
        MeshLod::Surface { .. } => 2,
    };
    let stable_tie_breaker = chunk_spiral_tie_breaker(coord, focus.target);

    (
        target_distance,
        path_distance,
        lod_priority,
        stable_tie_breaker,
    )
}

pub(super) fn chunk_coord_at(position: Vec3) -> ChunkCoord {
    ChunkCoord::from_world(position.x.floor() as i32, position.z.floor() as i32)
}

pub(super) fn camera_lod_focus(camera: &Camera) -> LodFocus {
    LodFocus {
        eye: chunk_coord_at(camera.eye()),
        target: chunk_coord_at(camera.lod_center()),
    }
}

fn chunk_manhattan_distance(left: ChunkCoord, right: ChunkCoord) -> u32 {
    left.x.abs_diff(right.x) + left.z.abs_diff(right.z)
}

fn chunk_spiral_tie_breaker(coord: ChunkCoord, center: ChunkCoord) -> u32 {
    let dx = coord.x - center.x;
    let dz = coord.z - center.z;
    let ring = dx.unsigned_abs().max(dz.unsigned_abs());
    let side_offset = if dz == -(ring as i32) {
        dx + ring as i32
    } else if dx == ring as i32 {
        2 * ring as i32 + dz + ring as i32
    } else if dz == ring as i32 {
        4 * ring as i32 + ring as i32 - dx
    } else {
        6 * ring as i32 + ring as i32 - dz
    };

    ring * ring * 8 + side_offset.max(0) as u32
}

fn distance_to_lod_path(coord: ChunkCoord, focus: LodFocus) -> f32 {
    let [px, pz] = chunk_center(coord);
    let [ax, az] = chunk_center(focus.eye);
    let [bx, bz] = chunk_center(focus.target);
    let abx = bx - ax;
    let abz = bz - az;
    let apx = px - ax;
    let apz = pz - az;
    let length_squared = abx * abx + abz * abz;

    if length_squared <= f32::EPSILON {
        return (apx * apx + apz * apz).sqrt();
    }

    let t = ((apx * abx + apz * abz) / length_squared).clamp(0.0, 1.0);
    let closest_x = ax + abx * t;
    let closest_z = az + abz * t;
    let dx = px - closest_x;
    let dz = pz - closest_z;

    (dx * dx + dz * dz).sqrt()
}

fn chunk_center(coord: ChunkCoord) -> [f32; 2] {
    [coord.x as f32 + 0.5, coord.z as f32 + 0.5]
}
