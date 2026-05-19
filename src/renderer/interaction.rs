use glam::Vec3;

use crate::voxel::World;

use super::math::hash_unit;
use super::{PARTICLE_GRAVITY, PARTICLE_LIFETIME, PlaceBlock, Vertex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockSelection {
    pub(super) block: [i32; 3],
    pub(super) place: [i32; 3],
    pub(super) face: [i32; 3],
}

pub(super) struct InteractionParticle {
    position: Vec3,
    velocity: Vec3,
    age: f32,
    lifetime: f32,
    color: [f32; 3],
    size: f32,
}

pub(super) fn update_particles(particles: &mut Vec<InteractionParticle>, dt: f32) {
    for particle in particles.iter_mut() {
        particle.age += dt;
        particle.velocity.y -= PARTICLE_GRAVITY * dt;
        particle.position += particle.velocity * dt;
    }

    particles.retain(|particle| particle.age < particle.lifetime);
}

pub(super) fn spawn_block_particles(
    particles: &mut Vec<InteractionParticle>,
    block: [i32; 3],
    color: [f32; 3],
    count: usize,
) {
    let base = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
    for index in 0..count {
        let seed = block_particle_seed(block, index as i32);
        let local = Vec3::new(
            hash_unit(seed ^ 0xA1B2_C3D4),
            hash_unit(seed ^ 0xB2C3_D4E5),
            hash_unit(seed ^ 0xC3D4_E5F6),
        );
        let direction = (local - Vec3::splat(0.5)).normalize_or_zero();
        let speed = 1.8 + hash_unit(seed ^ 0xD4E5_F607) * 3.2;
        let velocity = direction * speed + Vec3::Y * (1.6 + hash_unit(seed ^ 0xE5F6_0718));
        particles.push(InteractionParticle {
            position: base + local,
            velocity,
            age: 0.0,
            lifetime: PARTICLE_LIFETIME * (0.70 + hash_unit(seed ^ 0xF607_1829) * 0.50),
            color,
            size: 0.045 + hash_unit(seed ^ 0x0718_293A) * 0.035,
        });
    }

    if particles.len() > 220 {
        let overflow = particles.len() - 220;
        particles.drain(0..overflow);
    }
}

pub(super) fn raycast_block(
    world: &World,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Option<BlockSelection> {
    if direction.length_squared() <= f32::EPSILON {
        return None;
    }

    let direction = direction.normalize();
    let mut block = [
        origin.x.floor() as i32,
        origin.y.floor() as i32,
        origin.z.floor() as i32,
    ];
    let mut previous = block;
    let step = [
        direction.x.signum() as i32,
        direction.y.signum() as i32,
        direction.z.signum() as i32,
    ];
    let mut t_max = [
        ray_axis_t_max(origin.x, direction.x, block[0], step[0]),
        ray_axis_t_max(origin.y, direction.y, block[1], step[1]),
        ray_axis_t_max(origin.z, direction.z, block[2], step[2]),
    ];
    let t_delta = [
        ray_axis_t_delta(direction.x),
        ray_axis_t_delta(direction.y),
        ray_axis_t_delta(direction.z),
    ];
    let mut traveled = 0.0;

    while traveled <= max_distance {
        if world.is_solid_at(block[0], block[1], block[2]) {
            return Some(BlockSelection {
                block,
                place: previous,
                face: [
                    (previous[0] - block[0]).clamp(-1, 1),
                    (previous[1] - block[1]).clamp(-1, 1),
                    (previous[2] - block[2]).clamp(-1, 1),
                ],
            });
        }

        previous = block;
        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        traveled = t_max[axis];
        block[axis] += step[axis];
        t_max[axis] += t_delta[axis];
    }

    None
}

fn ray_axis_t_max(origin: f32, direction: f32, block: i32, step: i32) -> f32 {
    if step == 0 {
        return f32::INFINITY;
    }

    let boundary = if step > 0 {
        block as f32 + 1.0
    } else {
        block as f32
    };
    ((boundary - origin) / direction).max(0.0)
}

fn ray_axis_t_delta(direction: f32) -> f32 {
    if direction.abs() <= f32::EPSILON {
        f32::INFINITY
    } else {
        1.0 / direction.abs()
    }
}

pub(super) fn block_interaction_vertices(
    selection: BlockSelection,
    place_valid: bool,
    selected_block: PlaceBlock,
    mining: bool,
    mining_progress: f32,
) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(96);
    let face_color = if place_valid {
        [1.0, 0.92, 0.18]
    } else {
        [1.0, 0.18, 0.12]
    };
    let block_color = if place_valid {
        [0.72, 0.78, 0.84]
    } else {
        [1.0, 0.14, 0.10]
    };
    let swatch = selected_block.hud_color();
    let ghost_color = if place_valid {
        [swatch[0], swatch[1], swatch[2]]
    } else {
        [1.0, 0.14, 0.10]
    };

    append_block_edges(&mut vertices, selection.block, 0.012, block_color);
    append_face_outline(&mut vertices, selection.block, selection.face, face_color);
    if mining {
        append_crack_overlay(
            &mut vertices,
            selection.block,
            selection.face,
            mining_progress,
            [1.0, 0.96, 0.72],
        );
    }
    append_block_edges(&mut vertices, selection.place, 0.020, ghost_color);
    if !place_valid {
        append_face_cross(&mut vertices, selection.place, [1.0, 0.12, 0.10]);
    }

    vertices
}

fn append_block_edges(vertices: &mut Vec<Vertex>, block: [i32; 3], inflate: f32, color: [f32; 3]) {
    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32) - Vec3::splat(inflate);
    let max = min + Vec3::splat(1.0 + inflate * 2.0);
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    for (start, end) in edges {
        push_highlight_line(vertices, corners[start], corners[end], color);
    }
}

fn append_face_outline(
    vertices: &mut Vec<Vertex>,
    block: [i32; 3],
    face: [i32; 3],
    color: [f32; 3],
) {
    let normal = Vec3::new(face[0] as f32, face[1] as f32, face[2] as f32);
    if normal.length_squared() <= f32::EPSILON {
        return;
    }

    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
    let max = min + Vec3::ONE;
    let offset = normal * 0.030;
    let (a, b, c, d) = if face[0] != 0 {
        let x = if face[0] > 0 { max.x } else { min.x };
        (
            Vec3::new(x, min.y, min.z) + offset,
            Vec3::new(x, max.y, min.z) + offset,
            Vec3::new(x, max.y, max.z) + offset,
            Vec3::new(x, min.y, max.z) + offset,
        )
    } else if face[1] != 0 {
        let y = if face[1] > 0 { max.y } else { min.y };
        (
            Vec3::new(min.x, y, min.z) + offset,
            Vec3::new(max.x, y, min.z) + offset,
            Vec3::new(max.x, y, max.z) + offset,
            Vec3::new(min.x, y, max.z) + offset,
        )
    } else {
        let z = if face[2] > 0 { max.z } else { min.z };
        (
            Vec3::new(min.x, min.y, z) + offset,
            Vec3::new(max.x, min.y, z) + offset,
            Vec3::new(max.x, max.y, z) + offset,
            Vec3::new(min.x, max.y, z) + offset,
        )
    };

    push_highlight_line(vertices, a, b, color);
    push_highlight_line(vertices, b, c, color);
    push_highlight_line(vertices, c, d, color);
    push_highlight_line(vertices, d, a, color);
    push_highlight_line(vertices, a, c, multiply_rgb(color, 0.62));
    push_highlight_line(vertices, b, d, multiply_rgb(color, 0.62));
}

fn append_face_cross(vertices: &mut Vec<Vertex>, block: [i32; 3], color: [f32; 3]) {
    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32) - Vec3::splat(0.025);
    let max = min + Vec3::splat(1.05);
    push_highlight_line(
        vertices,
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, max.y, max.z),
        color,
    );
    push_highlight_line(
        vertices,
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, max.z),
        color,
    );
    push_highlight_line(
        vertices,
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, min.y, max.z),
        color,
    );
}

fn append_crack_overlay(
    vertices: &mut Vec<Vertex>,
    block: [i32; 3],
    face: [i32; 3],
    progress: f32,
    color: [f32; 3],
) {
    let progress = progress.clamp(0.0, 1.0);
    if progress <= 0.02 {
        return;
    }

    let corners = face_corners(block, face, 0.045);
    let Some([a, b, c, d]) = corners else {
        return;
    };
    let center = (a + b + c + d) * 0.25;
    let amount = (progress * 6.0).ceil() as usize;
    let cracks = [
        (center, mix_vec3(a, b, 0.38)),
        (center, mix_vec3(b, c, 0.45)),
        (center, mix_vec3(c, d, 0.52)),
        (center, mix_vec3(d, a, 0.58)),
        (mix_vec3(a, c, 0.28), mix_vec3(a, c, 0.72)),
        (mix_vec3(b, d, 0.32), mix_vec3(b, d, 0.70)),
    ];

    for (index, (start, end)) in cracks.into_iter().enumerate() {
        if index >= amount {
            break;
        }
        push_highlight_line(
            vertices,
            start,
            end,
            multiply_rgb(color, 0.65 + progress * 0.35),
        );
    }
}

fn face_corners(block: [i32; 3], face: [i32; 3], offset: f32) -> Option<[Vec3; 4]> {
    let normal = Vec3::new(face[0] as f32, face[1] as f32, face[2] as f32);
    if normal.length_squared() <= f32::EPSILON {
        return None;
    }

    let min = Vec3::new(block[0] as f32, block[1] as f32, block[2] as f32);
    let max = min + Vec3::ONE;
    let offset = normal * offset;
    Some(if face[0] != 0 {
        let x = if face[0] > 0 { max.x } else { min.x };
        [
            Vec3::new(x, min.y, min.z) + offset,
            Vec3::new(x, max.y, min.z) + offset,
            Vec3::new(x, max.y, max.z) + offset,
            Vec3::new(x, min.y, max.z) + offset,
        ]
    } else if face[1] != 0 {
        let y = if face[1] > 0 { max.y } else { min.y };
        [
            Vec3::new(min.x, y, min.z) + offset,
            Vec3::new(max.x, y, min.z) + offset,
            Vec3::new(max.x, y, max.z) + offset,
            Vec3::new(min.x, y, max.z) + offset,
        ]
    } else {
        let z = if face[2] > 0 { max.z } else { min.z };
        [
            Vec3::new(min.x, min.y, z) + offset,
            Vec3::new(max.x, min.y, z) + offset,
            Vec3::new(max.x, max.y, z) + offset,
            Vec3::new(min.x, max.y, z) + offset,
        ]
    })
}

pub(super) fn build_particle_vertices(particles: &[InteractionParticle]) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(particles.len() * 24);
    for particle in particles {
        let life = (particle.age / particle.lifetime.max(0.001)).clamp(0.0, 1.0);
        let color = multiply_rgb(particle.color, 1.0 - life * 0.55);
        append_particle_cube(
            &mut vertices,
            particle.position,
            particle.size * (1.0 - life * 0.35),
            color,
        );
    }

    vertices
}

fn append_particle_cube(vertices: &mut Vec<Vertex>, center: Vec3, half_size: f32, color: [f32; 3]) {
    let min = center - Vec3::splat(half_size);
    let max = center + Vec3::splat(half_size);
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    for (start, end) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        push_highlight_line(vertices, corners[start], corners[end], color);
    }
}

fn push_highlight_line(vertices: &mut Vec<Vertex>, start: Vec3, end: Vec3, color: [f32; 3]) {
    for point in [start, end] {
        vertices.push(Vertex {
            position: point.to_array(),
            normal: [0.0, 1.0, 0.0],
            color,
            lighting: [1.0, 1.0, 0.0],
            texture: [0.0, 0.0, 15.0],
        });
    }
}

fn multiply_rgb(color: [f32; 3], amount: f32) -> [f32; 3] {
    [
        (color[0] * amount).clamp(0.0, 1.0),
        (color[1] * amount).clamp(0.0, 1.0),
        (color[2] * amount).clamp(0.0, 1.0),
    ]
}

fn mix_vec3(left: Vec3, right: Vec3, amount: f32) -> Vec3 {
    left + (right - left) * amount.clamp(0.0, 1.0)
}

pub(super) fn block_hardness(material: u8) -> f32 {
    match material {
        1 | 5 | 6 => 0.45,
        2 => 0.32,
        3 => 1.15,
        4 => 1.30,
        7 => 0.85,
        8 => 0.28,
        9..=12 => 1.65,
        14 => 0.40,
        _ => 0.65,
    }
}

pub(super) fn block_particle_color(material: u8) -> [f32; 3] {
    match material {
        1 => [0.30, 0.68, 0.26],
        2 => [0.48, 0.34, 0.22],
        3 => [0.56, 0.58, 0.62],
        4 => [0.64, 0.66, 0.70],
        5 => [0.86, 0.78, 0.50],
        6 => [0.88, 0.92, 0.94],
        7 => [0.46, 0.26, 0.12],
        8 => [0.14, 0.48, 0.18],
        9 => [0.08, 0.08, 0.09],
        10 => [0.86, 0.43, 0.22],
        11 => [0.74, 0.63, 0.48],
        12 => [0.98, 0.74, 0.20],
        14 => [1.0, 0.64, 0.16],
        _ => [0.72, 0.68, 0.58],
    }
}

fn block_particle_seed(block: [i32; 3], index: i32) -> u32 {
    (block[0] as u32).wrapping_mul(0x9E37_79B9)
        ^ (block[1] as u32).wrapping_mul(0xC2B2_AE35)
        ^ (block[2] as u32).wrapping_mul(0x85EB_CA6B)
        ^ (index as u32).wrapping_mul(0x27D4_EB2D)
}
