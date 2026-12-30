//! Shows light shafts: rays of sunlight streaming between pillars.
//!
//! They're a screen-space effect, so they also work in WebGL 2, where `VolumetricFog` doesn't.

use bevy::{
    camera::Hdr,
    color::palettes::css,
    core_pipeline::tonemapping::Tonemapping,
    light::{NotShadowCaster, NotShadowReceiver},
    math::ops,
    post_process::{bloom::Bloom, light_shafts::LightShafts},
    prelude::*,
};
use std::f32::consts::PI;

/// How far away the sky is. The sun's disc hangs just in front of it.
const SKY_DISTANCE: f32 = 400.0;

fn main() {
    App::new()
        .insert_resource(ClearColor(Color::BLACK))
        .add_plugins(DefaultPlugins)
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                move_sun,
                look_around,
                change_settings,
                aim_shafts,
                update_help,
            )
                .chain(),
        )
        .run();
}

/// The bright disc in the sky. A `DirectionalLight` lights the scene but can't be seen itself, and
/// light shafts come from what's bright in the picture.
#[derive(Component)]
struct SunDisc;

#[derive(Component)]
struct Help;

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        // Shafts are made from the bright part of the picture, which needs HDR.
        Hdr,
        Tonemapping::TonyMcMapface,
        Bloom::NATURAL,
        Transform::from_xyz(0.0, 1.7, 14.0).looking_at(Vec3::new(0.0, 3.0, 0.0), Vec3::Y),
        LightShafts {
            // `aim_shafts` keeps `direction_to_light` pointed at the sun.
            tint: Color::srgb(1.0, 0.85, 0.65),
            ..default()
        },
        AmbientLight {
            color: Color::srgb(0.6, 0.7, 1.0),
            brightness: 1_500.0,
            ..default()
        },
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.8, 0.6),
            illuminance: 8_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default(),
    ));

    // The sky, seen from inside, and the sun. Both are brighter than `LightShafts::threshold`.
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(SKY_DISTANCE))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: LinearRgba::rgb(1.6, 1.0, 0.6).into(),
            unlit: true,
            cull_mode: None,
            ..default()
        })),
        NotShadowCaster,
        NotShadowReceiver,
    ));
    commands.spawn((
        SunDisc,
        Mesh3d(meshes.add(Sphere::new(12.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: LinearRgba::rgb(40.0, 28.0, 16.0).into(),
            unlit: true,
            ..default()
        })),
        Transform::default(),
        NotShadowCaster,
        NotShadowReceiver,
    ));

    let stone = materials.add(StandardMaterial {
        base_color: Color::srgb(0.45, 0.42, 0.4),
        perceptual_roughness: 0.9,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(120.0, 120.0))),
        MeshMaterial3d(stone.clone()),
    ));
    let pillar = meshes.add(Cylinder::new(0.45, 6.0));
    let beam = meshes.add(Cuboid::new(26.0, 0.7, 1.2));
    for row in 0..3 {
        let z = -6.0 * row as f32;
        for column in -4..=4 {
            commands.spawn((
                Mesh3d(pillar.clone()),
                MeshMaterial3d(stone.clone()),
                Transform::from_xyz(3.0 * column as f32, 3.0, z),
            ));
        }
        commands.spawn((
            Mesh3d(beam.clone()),
            MeshMaterial3d(stone.clone()),
            Transform::from_xyz(0.0, 6.35, z),
        ));
    }

    commands.spawn((
        Help,
        Text::default(),
        TextColor(css::WHITE.into()),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            left: px(12),
            ..default()
        },
    ));
}

/// Swings the sun slowly from side to side behind the pillars.
fn move_sun(
    time: Res<Time>,
    mut light: Single<&mut Transform, (With<DirectionalLight>, Without<SunDisc>)>,
    mut disc: Single<&mut Transform, With<SunDisc>>,
) {
    let yaw = 0.35 * ops::sin(time.elapsed_secs() * 0.25);
    let to_sun = Quat::from_euler(EulerRot::YXZ, yaw, 0.16, 0.0) * Vec3::NEG_Z;
    **light = Transform::default().looking_to(-to_sun, Vec3::Y);
    disc.translation = to_sun * (SKY_DISTANCE - 20.0);
}

/// Turns the camera, to see the shafts fade as the sun leaves the view.
fn look_around(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    let turn = keys.pressed(KeyCode::ArrowLeft) as i32 - keys.pressed(KeyCode::ArrowRight) as i32;
    camera.rotate_y(turn as f32 * 0.25 * PI * time.delta_secs());
}

/// The effect takes a direction and not a light, so a sun that moves has to be followed.
fn aim_shafts(
    light: Single<&Transform, With<DirectionalLight>>,
    mut shafts: Single<&mut LightShafts>,
) {
    shafts.direction_to_light = light.back().into();
}

fn change_settings(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut shafts: Single<&mut LightShafts>,
    mut intensity_when_on: Local<f32>,
) {
    if keys.just_pressed(KeyCode::Space) {
        if shafts.intensity > 0.0 {
            *intensity_when_on = shafts.intensity;
            shafts.intensity = 0.0;
        } else {
            shafts.intensity = *intensity_when_on;
        }
    }
    let change = |less, more| {
        (keys.pressed(more) as i32 - keys.pressed(less) as i32) as f32 * 0.5 * time.delta_secs()
    };
    if shafts.intensity > 0.0 {
        shafts.intensity = (shafts.intensity + change(KeyCode::KeyQ, KeyCode::KeyW)).max(0.01);
    }
    shafts.length = (shafts.length + change(KeyCode::KeyA, KeyCode::KeyS)).clamp(0.0, 0.99);
    shafts.threshold = (shafts.threshold + change(KeyCode::KeyZ, KeyCode::KeyX)).max(0.0);
}

fn update_help(shafts: Single<&LightShafts>, mut help: Single<&mut Text, With<Help>>) {
    help.0 = format!(
        "Space: shafts on or off\n\
         Left/Right: turn the camera\n\
         Q/W: intensity {:.2}\n\
         A/S: length {:.2}\n\
         Z/X: threshold {:.2}",
        shafts.intensity, shafts.length, shafts.threshold
    );
}
