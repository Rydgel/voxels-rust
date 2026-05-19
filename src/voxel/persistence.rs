use std::collections::HashMap;

#[cfg(not(target_arch = "wasm32"))]
use std::fs;

#[cfg(not(target_arch = "wasm32"))]
use super::CHUNK_SIZE;
#[cfg(all(test, not(target_arch = "wasm32")))]
use super::index;
use super::{ChunkCoord, Voxel};

#[cfg(not(target_arch = "wasm32"))]
const EDITS_FILE: &str = "world_edits.bin";
#[cfg(not(target_arch = "wasm32"))]
const EDITS_MAGIC: &[u8; 8] = b"VXEDITS1";

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn load_persisted_edits() -> HashMap<ChunkCoord, HashMap<usize, Voxel>> {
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
pub(super) fn load_persisted_edits() -> HashMap<ChunkCoord, HashMap<usize, Voxel>> {
    HashMap::new()
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn save_persisted_edits(edits: &HashMap<ChunkCoord, HashMap<usize, Voxel>>) {
    let bytes = serialize_persisted_edits(edits);
    if let Err(error) = fs::write(EDITS_FILE, bytes) {
        log::warn!("failed to save {EDITS_FILE}: {error}");
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) fn save_persisted_edits(_edits: &HashMap<ChunkCoord, HashMap<usize, Voxel>>) {}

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
