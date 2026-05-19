use glam::{Mat4, Vec3};

use crate::voxel::{CHUNK_SIZE, ChunkCoord};

#[derive(Clone, Copy)]
pub(super) struct Aabb {
    pub(super) min: Vec3,
    pub(super) max: Vec3,
}

impl Aabb {
    pub(super) fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub(super) fn distance_squared_to(self, point: Vec3) -> f32 {
        self.center().distance_squared(point)
    }

    pub(super) fn is_visible(self, view_projection: Mat4) -> bool {
        let corners = [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ];
        let clip_corners = corners.map(|corner| view_projection * corner.extend(1.0));

        !all_outside(&clip_corners, |x, _, _, w| x < -w)
            && !all_outside(&clip_corners, |x, _, _, w| x > w)
            && !all_outside(&clip_corners, |_, y, _, w| y < -w)
            && !all_outside(&clip_corners, |_, y, _, w| y > w)
            && !all_outside(&clip_corners, |_, _, z, w| z < -w)
            && !all_outside(&clip_corners, |_, _, z, w| z > w)
    }
}

pub(super) fn chunk_bounds(coord: ChunkCoord) -> Aabb {
    let horizontal_padding = CHUNK_SIZE as f32 * 2.0;
    let vertical_padding = CHUNK_SIZE as f32;
    let min = Vec3::new(
        (coord.x * CHUNK_SIZE as i32) as f32 - horizontal_padding,
        -vertical_padding,
        (coord.z * CHUNK_SIZE as i32) as f32 - horizontal_padding,
    );

    Aabb {
        min,
        max: Vec3::new(
            ((coord.x + 1) * CHUNK_SIZE as i32) as f32 + horizontal_padding,
            CHUNK_SIZE as f32 + vertical_padding,
            ((coord.z + 1) * CHUNK_SIZE as i32) as f32 + horizontal_padding,
        ),
    }
}

fn all_outside(corners: &[glam::Vec4; 8], outside: impl Fn(f32, f32, f32, f32) -> bool) -> bool {
    corners
        .iter()
        .all(|corner| outside(corner.x, corner.y, corner.z, corner.w))
}
