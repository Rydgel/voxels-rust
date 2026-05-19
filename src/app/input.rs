use std::collections::HashSet;

use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};

use crate::renderer::{EnvironmentPreset, Movement, PlaceBlock};

#[derive(Default)]
pub(super) struct Keys {
    active: HashSet<ControlBinding>,
}

impl Keys {
    pub(super) fn set(
        &mut self,
        physical_key: &PhysicalKey,
        logical_key: &Key,
        text: Option<&str>,
        pressed: bool,
    ) {
        let Some(binding) = control_binding(physical_key, logical_key, text) else {
            return;
        };

        if pressed {
            self.active.insert(binding);
        } else {
            self.active.remove(&binding);
        }
    }

    pub(super) fn movement(&self) -> Movement {
        Movement {
            forward: axis(
                self.active_action(ControlAction::Forward),
                self.active_action(ControlAction::Backward),
            ),
            right: axis(
                self.active_action(ControlAction::Right),
                self.active_action(ControlAction::Left),
            ),
            up: axis(
                self.active_action(ControlAction::Up),
                self.active_action(ControlAction::Down),
            ),
            jump: self.active_action(ControlAction::Jump),
            sprint: self.active_action(ControlAction::Sprint),
        }
    }

    fn active_action(&self, action: ControlAction) -> bool {
        self.active.iter().any(|binding| binding.action() == action)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlAction {
    Forward,
    Left,
    Backward,
    Right,
    Up,
    Down,
    Jump,
    Sprint,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum ControlBinding {
    ForwardZ,
    ForwardW,
    LeftQ,
    LeftA,
    BackwardS,
    RightD,
    UpE,
    JumpSpace,
    UpPage,
    DownC,
    DownControl,
    DownPage,
    SprintShift,
    ArrowForward,
    ArrowLeft,
    ArrowBackward,
    ArrowRight,
}

impl ControlBinding {
    fn action(self) -> ControlAction {
        match self {
            Self::ForwardZ | Self::ForwardW | Self::ArrowForward => ControlAction::Forward,
            Self::LeftQ | Self::LeftA | Self::ArrowLeft => ControlAction::Left,
            Self::BackwardS | Self::ArrowBackward => ControlAction::Backward,
            Self::RightD | Self::ArrowRight => ControlAction::Right,
            Self::UpE | Self::UpPage => ControlAction::Up,
            Self::DownC | Self::DownControl | Self::DownPage => ControlAction::Down,
            Self::JumpSpace => ControlAction::Jump,
            Self::SprintShift => ControlAction::Sprint,
        }
    }
}

fn control_binding(
    physical_key: &PhysicalKey,
    logical_key: &Key,
    text: Option<&str>,
) -> Option<ControlBinding> {
    text.and_then(character_binding)
        .or_else(|| logical_binding(logical_key))
        .or_else(|| physical_binding(physical_key))
}

pub(super) fn is_controller_toggle_key(
    physical_key: &PhysicalKey,
    logical_key: &Key,
    text: Option<&str>,
) -> bool {
    text.is_some_and(|text| text.eq_ignore_ascii_case("f"))
        || matches!(logical_key, Key::Character(character) if character.eq_ignore_ascii_case("f"))
        || matches!(physical_key, PhysicalKey::Code(KeyCode::KeyF))
}

pub(super) fn place_block_shortcut(
    physical_key: &PhysicalKey,
    logical_key: &Key,
    text: Option<&str>,
) -> Option<PlaceBlock> {
    physical_place_block_shortcut(physical_key)
        .or_else(|| text.and_then(character_place_block_shortcut))
        .or_else(|| match logical_key {
            Key::Character(character) => character_place_block_shortcut(character.as_str()),
            _ => None,
        })
}

fn physical_place_block_shortcut(key: &PhysicalKey) -> Option<PlaceBlock> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };

    match code {
        KeyCode::Digit1 => Some(PlaceBlock::Stone),
        KeyCode::Digit2 => Some(PlaceBlock::Dirt),
        KeyCode::Digit3 => Some(PlaceBlock::Grass),
        KeyCode::Digit4 => Some(PlaceBlock::Wood),
        KeyCode::Digit5 => Some(PlaceBlock::Leaves),
        KeyCode::Digit6 => Some(PlaceBlock::Light),
        _ => None,
    }
}

fn character_place_block_shortcut(character: &str) -> Option<PlaceBlock> {
    match character {
        "1" | "&" => Some(PlaceBlock::Stone),
        "2" | "é" => Some(PlaceBlock::Dirt),
        "3" | "\"" => Some(PlaceBlock::Grass),
        "4" | "'" => Some(PlaceBlock::Wood),
        "5" | "(" => Some(PlaceBlock::Leaves),
        "6" | "-" => Some(PlaceBlock::Light),
        _ => None,
    }
}

pub(super) fn environment_preset_shortcut(physical_key: &PhysicalKey) -> Option<EnvironmentPreset> {
    let PhysicalKey::Code(code) = physical_key else {
        return None;
    };

    match code {
        KeyCode::F5 => Some(EnvironmentPreset::ClearDay),
        KeyCode::F6 => Some(EnvironmentPreset::Sunset),
        KeyCode::F7 => Some(EnvironmentPreset::Night),
        KeyCode::F8 => Some(EnvironmentPreset::Storm),
        KeyCode::F9 => Some(EnvironmentPreset::Auto),
        _ => None,
    }
}

fn logical_binding(key: &Key) -> Option<ControlBinding> {
    match key {
        Key::Character(character) => character_binding(character.as_str()),
        Key::Named(NamedKey::ArrowUp) => Some(ControlBinding::ArrowForward),
        Key::Named(NamedKey::ArrowLeft) => Some(ControlBinding::ArrowLeft),
        Key::Named(NamedKey::ArrowDown) => Some(ControlBinding::ArrowBackward),
        Key::Named(NamedKey::ArrowRight) => Some(ControlBinding::ArrowRight),
        Key::Named(NamedKey::Space) => Some(ControlBinding::JumpSpace),
        Key::Named(NamedKey::PageUp) => Some(ControlBinding::UpPage),
        Key::Named(NamedKey::Shift) => Some(ControlBinding::SprintShift),
        Key::Named(NamedKey::Control) => Some(ControlBinding::DownControl),
        Key::Named(NamedKey::PageDown) => Some(ControlBinding::DownPage),
        _ => None,
    }
}

fn character_binding(character: &str) -> Option<ControlBinding> {
    match character.to_lowercase().as_str() {
        "z" => Some(ControlBinding::ForwardZ),
        "w" => Some(ControlBinding::ForwardW),
        "q" => Some(ControlBinding::LeftQ),
        "a" => Some(ControlBinding::LeftA),
        "s" => Some(ControlBinding::BackwardS),
        "d" => Some(ControlBinding::RightD),
        "e" => Some(ControlBinding::UpE),
        " " => Some(ControlBinding::JumpSpace),
        "c" => Some(ControlBinding::DownC),
        _ => None,
    }
}

fn physical_binding(key: &PhysicalKey) -> Option<ControlBinding> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };

    match code {
        KeyCode::KeyZ => Some(ControlBinding::ForwardZ),
        KeyCode::KeyW => Some(ControlBinding::ForwardW),
        KeyCode::KeyQ => Some(ControlBinding::LeftQ),
        KeyCode::KeyA => Some(ControlBinding::LeftA),
        KeyCode::KeyS => Some(ControlBinding::BackwardS),
        KeyCode::KeyD => Some(ControlBinding::RightD),
        KeyCode::KeyE => Some(ControlBinding::UpE),
        KeyCode::Space => Some(ControlBinding::JumpSpace),
        KeyCode::PageUp => Some(ControlBinding::UpPage),
        KeyCode::KeyC => Some(ControlBinding::DownC),
        KeyCode::ShiftLeft | KeyCode::ShiftRight => Some(ControlBinding::SprintShift),
        KeyCode::ControlLeft | KeyCode::ControlRight => Some(ControlBinding::DownControl),
        KeyCode::PageDown => Some(ControlBinding::DownPage),
        KeyCode::ArrowUp => Some(ControlBinding::ArrowForward),
        KeyCode::ArrowLeft => Some(ControlBinding::ArrowLeft),
        KeyCode::ArrowDown => Some(ControlBinding::ArrowBackward),
        KeyCode::ArrowRight => Some(ControlBinding::ArrowRight),
        _ => None,
    }
}

fn axis(positive: bool, negative: bool) -> f32 {
    match (positive, negative) {
        (true, false) => 1.0,
        (false, true) => -1.0,
        _ => 0.0,
    }
}
