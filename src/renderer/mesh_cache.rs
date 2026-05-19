use std::collections::HashMap;

use wgpu::util::DeviceExt;

use crate::voxel::{ChunkCoord, ChunkMesh, MeshLod, MeshSnapshot, World};

use super::{Aabb, LodFocus, chunk_bounds, mesh_lod_for_chunk};

pub(super) struct GpuChunkMesh {
    pub(super) coord: ChunkCoord,
    pub(super) lod: MeshLod,
    pub(super) bounds: Aabb,
    pub(super) solid: Option<GpuMeshBuffers>,
    pub(super) water: Option<GpuMeshBuffers>,
}

pub(super) struct GpuMeshBuffers {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
    pub(super) vertex_count: usize,
}

pub(super) struct CpuChunkMesh {
    pub(super) coord: ChunkCoord,
    pub(super) lod: MeshLod,
    mesh: ChunkMesh,
}

pub(super) struct MeshUploadStats {
    pub(super) loaded_chunks: usize,
    pub(super) drawable_chunks: usize,
    pub(super) total_vertices: usize,
    pub(super) total_triangles: usize,
}

#[derive(Default)]
pub(super) struct LodCacheStats {
    pub(super) full: usize,
    pub(super) surface_step_2: usize,
    pub(super) surface_step_4: usize,
}

pub(super) fn upload_world_meshes(
    device: &wgpu::Device,
    world: &World,
    lod_focus: LodFocus,
) -> (HashMap<ChunkCoord, GpuChunkMesh>, MeshUploadStats) {
    let chunk_meshes = world
        .chunk_coords()
        .filter_map(|coord| {
            upload_chunk_mesh(device, world, coord, lod_focus).map(|chunk_mesh| (coord, chunk_mesh))
        })
        .collect::<HashMap<_, _>>();
    let stats = mesh_cache_stats(&chunk_meshes, world.chunk_count());

    (chunk_meshes, stats)
}

pub(super) fn upload_chunk_mesh(
    device: &wgpu::Device,
    world: &World,
    coord: ChunkCoord,
    lod_focus: LodFocus,
) -> Option<GpuChunkMesh> {
    let lod = mesh_lod_for_chunk(coord, lod_focus);
    let snapshot = world.mesh_snapshot(coord)?;
    let chunk_mesh = build_cpu_chunk_mesh(&snapshot, coord, lod)?;
    upload_cpu_chunk_mesh(device, chunk_mesh)
}

pub(super) fn build_cpu_chunk_mesh(
    snapshot: &MeshSnapshot,
    coord: ChunkCoord,
    lod: MeshLod,
) -> Option<CpuChunkMesh> {
    let mesh = snapshot.chunk_mesh(coord, lod)?;
    Some(CpuChunkMesh { coord, lod, mesh })
}

pub(super) fn upload_cpu_chunk_mesh(
    device: &wgpu::Device,
    chunk_mesh: CpuChunkMesh,
) -> Option<GpuChunkMesh> {
    let coord = chunk_mesh.coord;
    let solid = upload_mesh_buffers(device, coord, "solid", &chunk_mesh.mesh.mesh);
    let water = upload_mesh_buffers(device, coord, "water", &chunk_mesh.mesh.water_mesh);

    if solid.is_none() && water.is_none() {
        return None;
    }

    Some(GpuChunkMesh {
        coord,
        lod: chunk_mesh.lod,
        bounds: chunk_bounds(coord),
        solid,
        water,
    })
}

pub(super) fn upload_mesh_buffers(
    device: &wgpu::Device,
    coord: ChunkCoord,
    layer: &str,
    mesh: &crate::voxel::Mesh,
) -> Option<GpuMeshBuffers> {
    if mesh.indices.is_empty() {
        return None;
    }

    let vertex_label = format!("chunk ({}, {}) {layer} vertex buffer", coord.x, coord.z);
    let index_label = format!("chunk ({}, {}) {layer} index buffer", coord.x, coord.z);

    Some(GpuMeshBuffers {
        vertex_count: mesh.vertices.len(),
        index_count: mesh.indices.len() as u32,
        vertex_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&vertex_label),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }),
        index_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&index_label),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        }),
    })
}

pub(super) fn upload_dynamic_mesh_buffers(
    device: &wgpu::Device,
    label: &str,
    mesh: &crate::voxel::Mesh,
) -> Option<GpuMeshBuffers> {
    if mesh.indices.is_empty() {
        return None;
    }

    Some(GpuMeshBuffers {
        vertex_count: mesh.vertices.len(),
        index_count: mesh.indices.len() as u32,
        vertex_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} vertex buffer")),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }),
        index_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} index buffer")),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        }),
    })
}

pub(super) fn mesh_cache_stats(
    chunk_meshes: &HashMap<ChunkCoord, GpuChunkMesh>,
    loaded_chunks: usize,
) -> MeshUploadStats {
    MeshUploadStats {
        loaded_chunks,
        drawable_chunks: chunk_meshes.len(),
        total_vertices: chunk_meshes
            .values()
            .map(|chunk_mesh| {
                chunk_mesh
                    .solid
                    .as_ref()
                    .map_or(0, |mesh| mesh.vertex_count)
                    + chunk_mesh
                        .water
                        .as_ref()
                        .map_or(0, |mesh| mesh.vertex_count)
            })
            .sum(),
        total_triangles: chunk_meshes
            .values()
            .map(|chunk_mesh| {
                chunk_mesh
                    .solid
                    .as_ref()
                    .map_or(0, |mesh| mesh.index_count as usize / 3)
                    + chunk_mesh
                        .water
                        .as_ref()
                        .map_or(0, |mesh| mesh.index_count as usize / 3)
            })
            .sum(),
    }
}

pub(super) fn lod_cache_stats(chunk_meshes: &HashMap<ChunkCoord, GpuChunkMesh>) -> LodCacheStats {
    let mut stats = LodCacheStats::default();
    for chunk_mesh in chunk_meshes.values() {
        match chunk_mesh.lod {
            MeshLod::Full => stats.full += 1,
            MeshLod::Surface { step: 2 } => stats.surface_step_2 += 1,
            MeshLod::Surface { step: 4 } => stats.surface_step_4 += 1,
            MeshLod::Surface { .. } => {}
        }
    }
    stats
}
