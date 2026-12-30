//! Light shafts (also called god rays or sun shafts) from a distant light such as the sun.
//!
//! See [`LightShafts`].

use crate::{bloom::bloom, motion_blur::motion_blur};
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle};
use bevy_camera::{Camera, Hdr};
use bevy_color::{Color, ColorToComponents, LinearRgba};
use bevy_core_pipeline::{
    schedule::{Core3d, Core3dSystems},
    tonemapping::tonemapping,
    FullscreenShader,
};
use bevy_ecs::{prelude::*, query::QueryItem};
use bevy_image::ToExtents;
use bevy_math::{Mat4, UVec2, Vec2, Vec3, Vec4};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    extract_component::{
        ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
        UniformComponentPlugin,
    },
    render_resource::{
        binding_types::{sampler, texture_2d, uniform_buffer},
        *,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    sync_component::SyncComponent,
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, ViewTarget},
    GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::Shader;
use bevy_transform::components::GlobalTransform;
use bevy_utils::default;

const LIGHT_SHAFTS_TEXTURE_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Draws shafts of light streaming from a distant light, usually the sun, past whatever stands in
/// front of it: trees, buildings, clouds.
///
/// Add this to an [`Hdr`] 3d camera and point [`direction_to_light`](Self::direction_to_light) at
/// the light. The bright part of the picture around the light is smeared away from it, and
/// darker things in front of it leave gaps.
///
/// This is a screen-space effect. It costs a few passes at a low resolution whatever is in the
/// scene, needs neither a depth prepass nor shadow maps, and works with MSAA and in WebGL 2. In
/// exchange, only a light that is in the view, or just outside, makes shafts, and there has to be
/// something bright to see there, such as a sky. For light that fills a volume from any side, see
/// `VolumetricFog`, which WebGL 2 doesn't support.
///
/// Cameras with an orthographic projection draw no shafts.
///
/// ```
/// # use bevy_post_process::light_shafts::LightShafts;
/// # use bevy_math::Vec3;
/// let shafts = LightShafts {
///     direction_to_light: Vec3::new(0.5, 0.3, -0.8),
///     intensity: 0.8,
///     ..Default::default()
/// };
/// ```
#[derive(Component, Reflect, Clone, Debug, PartialEq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct LightShafts {
    /// The direction from the camera to the light, in world space. It doesn't need to be
    /// normalized.
    ///
    /// For a `DirectionalLight` that's the opposite of where it shines: `transform.back()`.
    pub direction_to_light: Vec3,
    /// How strong the shafts are. 0.0 turns the effect off, at no cost. The default is 0.5.
    pub intensity: f32,
    /// Multiplies the color of the shafts, which otherwise is that of the light's surroundings in
    /// the picture. The default is white.
    pub tint: Color,
    /// Only what's brighter than this makes shafts, in the units of the HDR picture before
    /// tonemapping. Put it below the sky around the light and above what stands in front of it.
    /// The default is 1.0.
    pub threshold: f32,
    /// The most brightness above the threshold that counts, so that the light's own small disc
    /// doesn't drown out the sky around it. The default is 2.0.
    pub max_brightness: f32,
    /// How far from the light the picture makes shafts, in heights of the view. The default is 0.5.
    pub source_radius: f32,
    /// How far the shafts reach: the part of the way from each pixel to the light that is searched
    /// for brightness, from 0.0 to 0.99. The default is 0.9.
    pub length: f32,
    /// The height in pixels at which shafts are worked out, or the view's if that's smaller.
    /// Lower is faster and softer. The default is 270.
    pub resolution: u32,
}

impl Default for LightShafts {
    fn default() -> Self {
        Self {
            direction_to_light: Vec3::Y,
            intensity: 0.5,
            tint: Color::WHITE,
            threshold: 1.0,
            max_brightness: 2.0,
            source_radius: 0.5,
            length: 0.9,
            resolution: 270,
        }
    }
}

/// What the shader gets from [`LightShafts`].
#[doc(hidden)]
#[derive(Component, ShaderType, Clone)]
pub struct LightShaftsUniforms {
    viewport: Vec4,
    color: Vec4,
    light: Vec2,
    aspect: f32,
    threshold: f32,
    max_brightness: f32,
    source_radius: f32,
    length: f32,
    // Keeps the size a multiple of 16 bytes, for WebGL 2.
    padding: f32,
}

/// Where a light infinitely far away in `direction` appears in the view, in UV: (0, 0) is the top
/// left. `None` if it's behind the camera, or the projection is orthographic.
fn light_uv(clip_from_view: Mat4, view_from_world: Mat4, direction: Vec3) -> Option<Vec2> {
    let direction = direction.try_normalize()?;
    let clip = clip_from_view * view_from_world * direction.extend(0.0);
    // At a grazing angle the light is so far outside the view that no shaft can reach it.
    (clip.w > 1e-3).then(|| Vec2::new(0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w))
}

/// 1.0 while the light is in the view, falling to 0.0 once it's `source_radius` outside, so that
/// turning away never makes the shafts jump.
fn edge_fade(light: Vec2, aspect: f32, source_radius: f32) -> f32 {
    let outside = (light - light.clamp(Vec2::ZERO, Vec2::ONE)) * Vec2::new(aspect, 1.0);
    let fade = (1.0 - outside.length() / source_radius.max(1e-4)).clamp(0.0, 1.0);
    fade * fade * (3.0 - 2.0 * fade)
}

impl SyncComponent<RenderApp> for LightShafts {
    type Target = (
        Self,
        LightShaftsUniforms,
        LightShaftsTextures,
        LightShaftsPipelineIds,
    );
}

impl ExtractComponent<RenderApp> for LightShafts {
    type QueryData = (&'static Self, &'static Camera, &'static GlobalTransform);
    type QueryFilter = With<Hdr>;
    type Out = (Self, LightShaftsUniforms);

    fn extract_component(
        (shafts, camera, transform): QueryItem<'_, '_, Self::QueryData>,
    ) -> Option<Self::Out> {
        if !camera.is_active || shafts.intensity <= 0.0 {
            return None;
        }
        let rect = camera.physical_viewport_rect()?;
        let size = rect.size();
        let target_size = camera.physical_target_size()?;
        if size.x == 0 || size.y == 0 {
            return None;
        }

        let aspect = size.x as f32 / size.y as f32;
        let light = light_uv(
            camera.clip_from_view(),
            transform.to_matrix().inverse(),
            shafts.direction_to_light,
        )?;
        let fade = edge_fade(light, aspect, shafts.source_radius);
        if fade <= 0.0 {
            return None;
        }

        let target_size = target_size.as_vec2();
        let origin = rect.min.as_vec2() / target_size;
        let scale = size.as_vec2() / target_size;
        let color = LinearRgba::from(shafts.tint) * (shafts.intensity * fade);
        let uniforms = LightShaftsUniforms {
            viewport: Vec4::new(origin.x, origin.y, scale.x, scale.y),
            color: color.to_vec4(),
            light,
            aspect,
            threshold: shafts.threshold.max(0.0),
            max_brightness: shafts.max_brightness.max(0.0),
            source_radius: shafts.source_radius.max(1e-4),
            length: shafts.length.clamp(0.0, 0.99),
            padding: 0.0,
        };
        Some((shafts.clone(), uniforms))
    }
}

/// Adds support for [`LightShafts`].
#[derive(Default)]
pub struct LightShaftsPlugin;

impl Plugin for LightShaftsPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "light_shafts.wesl");

        app.add_plugins((
            ExtractComponentPlugin::<LightShafts, RenderApp>::default(),
            UniformComponentPlugin::<LightShaftsUniforms>::default(),
        ));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_gpu_resource::<SpecializedRenderPipelines<LightShaftsPipeline>>()
            .add_systems(RenderStartup, init_light_shafts_pipeline)
            .add_systems(
                Render,
                (
                    prepare_light_shafts_pipelines.in_set(RenderSystems::Prepare),
                    prepare_light_shafts_textures.in_set(RenderSystems::PrepareResources),
                ),
            )
            .add_systems(
                Core3d,
                // Before bloom, whose glow would hide the gaps between the shafts.
                light_shafts
                    .after(motion_blur)
                    .before(bloom)
                    .before(tonemapping)
                    .in_set(Core3dSystems::PostProcess),
            );
    }
}

#[derive(Resource)]
struct LightShaftsPipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    fullscreen_shader: FullscreenShader,
    fragment_shader: Handle<Shader>,
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
enum LightShaftsPipelineKey {
    Mask,
    BlurFine,
    BlurCoarse,
    Composite(TextureFormat),
}

/// The pipelines of a view with [`LightShafts`].
#[doc(hidden)]
#[derive(Component)]
pub struct LightShaftsPipelineIds {
    mask: CachedRenderPipelineId,
    blur_fine: CachedRenderPipelineId,
    blur_coarse: CachedRenderPipelineId,
    composite: CachedRenderPipelineId,
}

/// Two low-resolution textures that the passes write in turn.
#[doc(hidden)]
#[derive(Component)]
pub struct LightShaftsTextures {
    a: CachedTexture,
    b: CachedTexture,
}

fn init_light_shafts_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "light_shafts_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<LightShaftsUniforms>(true),
            ),
        ),
    );
    let sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("light_shafts_sampler"),
        min_filter: FilterMode::Linear,
        mag_filter: FilterMode::Linear,
        ..default()
    });
    commands.insert_resource(LightShaftsPipeline {
        layout,
        sampler,
        fullscreen_shader: fullscreen_shader.clone(),
        fragment_shader: load_embedded_asset!(asset_server.as_ref(), "light_shafts.wesl"),
    });
}

impl SpecializedRenderPipeline for LightShaftsPipeline {
    type Key = LightShaftsPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let (label, entry_point) = match key {
            LightShaftsPipelineKey::Mask => ("light_shafts_mask_pipeline", "mask"),
            LightShaftsPipelineKey::BlurFine => ("light_shafts_blur_fine_pipeline", "blur_fine"),
            LightShaftsPipelineKey::BlurCoarse => {
                ("light_shafts_blur_coarse_pipeline", "blur_coarse")
            }
            LightShaftsPipelineKey::Composite(_) => {
                ("light_shafts_composite_pipeline", "composite")
            }
        };
        let (format, blend) = match key {
            LightShaftsPipelineKey::Composite(format) => {
                let add = |src_factor| BlendComponent {
                    src_factor,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Add,
                };
                // Adds the color and leaves the alpha alone.
                let blend = BlendState {
                    color: add(BlendFactor::One),
                    alpha: add(BlendFactor::Zero),
                };
                (format, Some(blend))
            }
            _ => (LIGHT_SHAFTS_TEXTURE_FORMAT, None),
        };
        RenderPipelineDescriptor {
            label: Some(label.into()),
            layout: vec![self.layout.clone()],
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.fragment_shader.clone(),
                entry_point: Some(entry_point.into()),
                targets: vec![Some(ColorTargetState {
                    format,
                    blend,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        }
    }
}

fn prepare_light_shafts_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<LightShaftsPipeline>>,
    pipeline: Res<LightShaftsPipeline>,
    views: Query<(Entity, &ExtractedView), With<LightShafts>>,
) {
    for (entity, view) in &views {
        let mut id = |key| pipelines.specialize(&pipeline_cache, &pipeline, key);
        let ids = LightShaftsPipelineIds {
            mask: id(LightShaftsPipelineKey::Mask),
            blur_fine: id(LightShaftsPipelineKey::BlurFine),
            blur_coarse: id(LightShaftsPipelineKey::BlurCoarse),
            composite: id(LightShaftsPipelineKey::Composite(view.target_format)),
        };
        commands.entity(entity).insert(ids);
    }
}

/// The size of the low-resolution textures for a view of `viewport` pixels.
fn shafts_size(viewport: UVec2, resolution: u32) -> UVec2 {
    let height = resolution.clamp(1, viewport.y.max(1));
    let width = (viewport.x as f32 * height as f32 / viewport.y.max(1) as f32).round() as u32;
    UVec2::new(width.max(1), height)
}

fn prepare_light_shafts_textures(
    mut commands: Commands,
    mut texture_cache: ResMut<TextureCache>,
    render_device: Res<RenderDevice>,
    views: Query<(Entity, &ExtractedCamera, &LightShafts)>,
) {
    for (entity, camera, shafts) in &views {
        let Some(viewport) = camera.physical_viewport_size else {
            continue;
        };
        let mut texture = |label| {
            texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some(label),
                    size: shafts_size(viewport, shafts.resolution).to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: LIGHT_SHAFTS_TEXTURE_FORMAT,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let textures = LightShaftsTextures {
            a: texture("light_shafts_texture_a"),
            b: texture("light_shafts_texture_b"),
        };
        commands.entity(entity).insert(textures);
    }
}

fn light_shafts(
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewTarget,
        &LightShaftsTextures,
        &LightShaftsPipelineIds,
        &DynamicUniformIndex<LightShaftsUniforms>,
    )>,
    pipeline: Res<LightShaftsPipeline>,
    pipeline_cache: Res<PipelineCache>,
    uniforms: Res<ComponentUniforms<LightShaftsUniforms>>,
    mut ctx: RenderContext,
) {
    let (camera, target, textures, ids, uniform_index) = view.into_inner();

    let (Some(uniforms), Some(mask), Some(blur_fine), Some(blur_coarse), Some(composite)) = (
        uniforms.binding(),
        pipeline_cache.get_render_pipeline(ids.mask),
        pipeline_cache.get_render_pipeline(ids.blur_fine),
        pipeline_cache.get_render_pipeline(ids.blur_coarse),
        pipeline_cache.get_render_pipeline(ids.composite),
    ) else {
        return;
    };

    let layout = pipeline_cache.get_bind_group_layout(&pipeline.layout);
    let bind_group = |device: &RenderDevice, input: &TextureView| {
        device.create_bind_group(
            "light_shafts_bind_group",
            &layout,
            &BindGroupEntries::sequential((input, &pipeline.sampler, uniforms.clone())),
        )
    };
    let from_picture = bind_group(ctx.render_device(), target.main_texture_view());
    let from_a = bind_group(ctx.render_device(), &textures.a.default_view);
    let from_b = bind_group(ctx.render_device(), &textures.b.default_view);

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "light_shafts");
    let command_encoder = ctx.command_encoder();
    command_encoder.push_debug_group("light_shafts");

    for (label, output, pipeline, input) in [
        ("light_shafts_mask", &textures.a, mask, &from_picture),
        ("light_shafts_blur_fine", &textures.b, blur_fine, &from_a),
        (
            "light_shafts_blur_coarse",
            &textures.a,
            blur_coarse,
            &from_b,
        ),
    ] {
        let mut pass = command_encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &output.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, input, &[uniform_index.index()]);
        pass.draw(0..3, 0..1);
    }

    {
        let mut pass = command_encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("light_shafts_composite"),
            color_attachments: &[Some(target.get_unsampled_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(viewport) = camera.viewport.as_ref() {
            pass.set_viewport(
                viewport.physical_position.x as f32,
                viewport.physical_position.y as f32,
                viewport.physical_size.x as f32,
                viewport.physical_size.y as f32,
                viewport.depth.start,
                viewport.depth.end,
            );
        }
        pass.set_pipeline(composite);
        pass.set_bind_group(0, &from_a, &[uniform_index.index()]);
        pass.draw(0..3, 0..1);
    }

    command_encoder.pop_debug_group();
    time_span.end(ctx.command_encoder());
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_PI_2;

    fn uv(camera: GlobalTransform, direction: Vec3) -> Option<Vec2> {
        let projection = Mat4::perspective_infinite_reverse_rh(FRAC_PI_2, 1.0, 0.1);
        light_uv(projection, camera.to_matrix().inverse(), direction)
    }

    #[test]
    fn light_straight_ahead_is_in_the_middle() {
        let light = uv(GlobalTransform::IDENTITY, Vec3::NEG_Z).unwrap();
        assert!(light.distance(Vec2::splat(0.5)) < 1e-5);
    }

    #[test]
    fn moving_the_camera_does_not_move_the_light() {
        let direction = Vec3::new(0.3, 0.2, -1.0);
        let here = uv(GlobalTransform::IDENTITY, direction).unwrap();
        let there = uv(GlobalTransform::from_xyz(500.0, -20.0, 3.0), direction).unwrap();
        assert!(here.distance(there) < 1e-5);
    }

    #[test]
    fn uv_starts_at_the_top_left() {
        // The field of view is 90 degrees, so this is halfway to the top right corner.
        let light = uv(GlobalTransform::IDENTITY, Vec3::new(0.5, 0.5, -1.0)).unwrap();
        assert!(light.distance(Vec2::new(0.75, 0.25)) < 1e-5);
    }

    #[test]
    fn no_shafts_from_behind_or_without_a_direction() {
        assert_eq!(uv(GlobalTransform::IDENTITY, Vec3::Z), None);
        assert_eq!(uv(GlobalTransform::IDENTITY, Vec3::ZERO), None);
    }

    #[test]
    fn no_shafts_in_orthographic_views() {
        let projection = Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0);
        assert_eq!(light_uv(projection, Mat4::IDENTITY, Vec3::NEG_Z), None);
    }

    #[test]
    fn shafts_fade_as_the_light_leaves_the_view() {
        assert_eq!(edge_fade(Vec2::new(0.0, 1.0), 2.0, 0.5), 1.0);
        let near = edge_fade(Vec2::new(1.05, 0.5), 2.0, 0.5);
        let further = edge_fade(Vec2::new(1.2, 0.5), 2.0, 0.5);
        assert!(1.0 > near && near > further && further > 0.0);
        assert_eq!(edge_fade(Vec2::new(1.25, 0.5), 2.0, 0.5), 0.0);
    }

    #[test]
    fn textures_keep_the_shape_of_the_view() {
        assert_eq!(
            shafts_size(UVec2::new(1920, 1080), 270),
            UVec2::new(480, 270)
        );
        assert_eq!(shafts_size(UVec2::new(100, 50), 270), UVec2::new(100, 50));
        assert_eq!(shafts_size(UVec2::new(1, 4000), 0), UVec2::new(1, 1));
    }
}
