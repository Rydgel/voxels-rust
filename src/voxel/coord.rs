use super::CHUNK_SIZE;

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

    pub(super) fn neighbors(self) -> [Self; 4] {
        [
            Self::new(self.x + 1, self.z),
            Self::new(self.x - 1, self.z),
            Self::new(self.x, self.z + 1),
            Self::new(self.x, self.z - 1),
        ]
    }
}
