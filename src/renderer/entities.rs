use glam::Vec3;

use crate::voxel::{CHUNK_SIZE, Mesh, World};

use super::Vertex;
use super::constants::{MONSTER_CHASE_DISTANCE, MONSTER_CHASE_SPEED, MONSTER_WALK_SPEED};
use super::math::hash_unit;

pub(super) struct Monster {
    pub(super) position: Vec3,
    pub(super) yaw: f32,
    pub(super) wander_timer: f32,
    pub(super) wander_angle: f32,
    pub(super) seed: u32,
    pub(super) attack_cooldown: f32,
}

pub(super) fn update_monster(
    world: &World,
    monster: &mut Monster,
    player_feet: Vec3,
    dt: f32,
    time: f32,
) {
    monster.attack_cooldown = (monster.attack_cooldown - dt).max(0.0);
    let to_player = Vec3::new(
        player_feet.x - monster.position.x,
        0.0,
        player_feet.z - monster.position.z,
    );
    let player_distance = to_player.length();
    let chasing = player_distance < MONSTER_CHASE_DISTANCE;
    let desired = if chasing && player_distance > 0.15 {
        to_player / player_distance
    } else {
        monster.wander_timer -= dt;
        if monster.wander_timer <= 0.0 {
            let turn_seed = monster.seed
                ^ (time.to_bits()).rotate_left(7)
                ^ ((monster.position.x.floor() as i32 as u32).wrapping_mul(0x85EB_CA6B))
                ^ ((monster.position.z.floor() as i32 as u32).wrapping_mul(0xC2B2_AE35));
            monster.wander_angle = hash_unit(turn_seed) * std::f32::consts::TAU;
            monster.wander_timer = 1.2 + hash_unit(turn_seed ^ 0x51AB_7701) * 2.8;
        }

        Vec3::new(monster.wander_angle.cos(), 0.0, monster.wander_angle.sin())
    };
    let speed = if chasing {
        MONSTER_CHASE_SPEED
    } else {
        MONSTER_WALK_SPEED
    };
    let wobble = 0.82 + (time * 5.5 + monster.seed as f32 * 0.001).sin() * 0.08;
    let delta = desired * speed * wobble * dt;
    monster.yaw = desired.z.atan2(desired.x);
    monster.position = move_monster(world, monster.position, delta);
}

fn move_monster(world: &World, position: Vec3, delta: Vec3) -> Vec3 {
    let mut next = position;
    let x_step = Vec3::new(delta.x, 0.0, 0.0);
    if !monster_collides(world, next + x_step) {
        next += x_step;
    }
    let z_step = Vec3::new(0.0, 0.0, delta.z);
    if !monster_collides(world, next + z_step) {
        next += z_step;
    }

    let world_x = next.x.floor() as i32;
    let world_z = next.z.floor() as i32;
    if let Some(ground_y) = ground_y_at(world, world_x, world_z) {
        let target_y = ground_y as f32 + 1.0;
        if (target_y - next.y).abs() <= 1.6 && !world.is_water_at(world_x, ground_y + 1, world_z) {
            next.y = target_y;
        }
    }

    next
}

fn monster_collides(world: &World, position: Vec3) -> bool {
    let radius = 0.34;
    let min_x = (position.x - radius).floor() as i32;
    let max_x = (position.x + radius).floor() as i32;
    let min_y = position.y.floor() as i32;
    let max_y = (position.y + 1.45).floor() as i32;
    let min_z = (position.z - radius).floor() as i32;
    let max_z = (position.z + radius).floor() as i32;

    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                if world.is_solid_at(x, y, z) || world.is_water_at(x, y, z) {
                    return true;
                }
            }
        }
    }

    false
}

pub(super) fn ground_y_at(world: &World, world_x: i32, world_z: i32) -> Option<i32> {
    if !world.has_chunk_at_world(world_x, world_z) {
        return None;
    }

    for y in (0..CHUNK_SIZE as i32 - 1).rev() {
        if world.is_solid_at(world_x, y, world_z) && !world.is_solid_at(world_x, y + 1, world_z) {
            return Some(y);
        }
    }

    None
}

pub(super) fn build_monster_mesh(monsters: &[Monster], time: f32) -> Mesh {
    let mut vertices = Vec::with_capacity(monsters.len() * 160);
    let mut indices = Vec::with_capacity(monsters.len() * 240);

    for monster in monsters {
        let bob = (time * 5.8 + monster.seed as f32 * 0.007).sin() * 0.045;
        let base = monster.position + Vec3::Y * bob;
        let forward = Vec3::new(monster.yaw.cos(), 0.0, monster.yaw.sin());
        let right = Vec3::new(-forward.z, 0.0, forward.x);

        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(-0.24, 0.18, -0.18),
            base + Vec3::new(-0.06, 0.62, 0.18),
            [0.12, 0.22, 0.16],
            19.0,
        );
        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(0.06, 0.18, -0.18),
            base + Vec3::new(0.24, 0.62, 0.18),
            [0.12, 0.22, 0.16],
            19.0,
        );
        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(-0.34, 0.56, -0.26),
            base + Vec3::new(0.34, 1.18, 0.26),
            [0.22, 0.54, 0.30],
            19.0,
        );
        append_entity_box(
            &mut vertices,
            &mut indices,
            base + Vec3::new(-0.25, 1.10, -0.23),
            base + Vec3::new(0.25, 1.52, 0.23),
            [0.18, 0.42, 0.25],
            19.0,
        );

        for side in [-1.0, 1.0] {
            let eye_center = base + Vec3::Y * 1.34 + forward * 0.245 + right * side * 0.105;
            append_entity_box(
                &mut vertices,
                &mut indices,
                eye_center - Vec3::splat(0.035),
                eye_center + Vec3::splat(0.035),
                [1.0, 0.16, 0.08],
                15.0,
            );
        }
    }

    Mesh { vertices, indices }
}

fn append_entity_box(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    color: [f32; 3],
    tile: f32,
) {
    let faces = [
        (
            [
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(max.x, max.y, min.z),
            ],
            [1.0, 0.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(min.x, max.y, max.z),
            ],
            [-1.0, 0.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(min.x, max.y, max.z),
            ],
            [0.0, 1.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(min.x, min.y, min.z),
            ],
            [0.0, -1.0, 0.0],
        ),
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(min.x, max.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(max.x, min.y, max.z),
            ],
            [0.0, 0.0, 1.0],
        ),
        (
            [
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(min.x, min.y, min.z),
            ],
            [0.0, 0.0, -1.0],
        ),
    ];

    for (corners, normal) in faces {
        let base_index = vertices.len() as u32;
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (corner, uv) in corners.into_iter().zip(uvs) {
            vertices.push(Vertex {
                position: corner.to_array(),
                normal,
                color,
                lighting: [0.82, 1.0, 0.0],
                texture: [uv[0], uv[1], tile],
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
}
