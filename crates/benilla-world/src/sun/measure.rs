//! The visible share of each glare body's disc, world included: 12340 draws the disc's quad inside
//! an occlusion query after the world and takes `visible pixels / area` (`0x9abe00`), so whatever
//! wrote depth in front counts. `wgpu`'s queries may answer yes or no only, so the disc is a grid
//! of one-pixel quads at the far plane, a query each, drawn last in the world's own pass: the pass
//! keeps no depth for it, which a tile GPU would pay for in memory writes. It asks about no room:
//! walls cover the disc by themselves.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT;
use bevy::mesh::VertexBufferLayout;
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_phase::TrackedRenderPass;
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy::render::view::{ExtractedView, Msaa, ViewTarget};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

use crate::view::WorldCamera;

const SHADER: &str = "embedded://benilla_world/shaders/glare_query.wgsl";

/// The bodies with a glare, as indices.
pub(super) const SUN: usize = 0;
pub(super) const WHITE_MOON: usize = 1;
const BODIES: usize = 2;

/// Points a side of a disc's grid: 64 steps, which the envelope's slew smooths.
const GRID: usize = 8;
const POINTS: usize = GRID * GRID;

/// A point's half size in pixels: over every sample position of its own pixel, none of the next.
const REACH: f32 = 0.45;

/// A point's quad in NDC, a strip.
type Quad = [[f32; 2]; 4];
type Grid = [Quad; POINTS];

/// One body's answers in the read buffer: a `u64` per query.
const ANSWERS: usize = POINTS * size_of::<u64>();

/// A disc to measure: its unit direction and its quad's half edge at unit distance.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Disc {
    pub dir: Vec3,
    pub half: f32,
}

/// What this frame measures; a body whose glare target is 0 is not asked about (`0x7ef805`).
#[derive(Resource, ExtractResource, Clone, Default, PartialEq, Debug)]
pub(super) struct GlareProbe(pub [Option<Disc>; BODIES]);

/// The latest visible share of each disc, 0 until the first answer, as the query's is (`0x9ac376`).
/// Both worlds hold the same cells.
#[derive(Resource, Clone, Default, Debug)]
pub(super) struct GlareShare(Arc<[AtomicU32; BODIES]>);

impl GlareShare {
    pub fn get(&self, body: usize) -> f32 {
        f32::from_bits(self.0[body].load(Ordering::Relaxed))
    }

    pub fn set(&self, body: usize, share: f32) {
        self.0[body].store(share.to_bits(), Ordering::Relaxed);
    }
}

/// The view the discs are measured in.
#[derive(Component, ExtractComponent, Clone, Copy)]
struct GlareView;

/// The queries and what this frame asks.
#[derive(Resource)]
struct Queries {
    set: wgpu::QuerySet,
    quads: Buffer,
    resolve: Buffer,
    read: Buffer,
    /// By the view's sample count and colour format.
    pipeline: Option<((u32, TextureFormat), CachedRenderPipelineId)>,
    asked: [bool; BODIES],
    /// The pass drew this frame's queries.
    drawn: AtomicBool,
    /// An answer is on its way: 12340 begins a query only once the last one's is in (`0x9abe00`).
    out: Arc<AtomicBool>,
}

pub(super) fn plugin(app: &mut App) {
    let share = GlareShare::default();
    app.init_resource::<GlareProbe>()
        .insert_resource(share.clone())
        .add_plugins((
            ExtractResourcePlugin::<GlareProbe>::default(),
            ExtractComponentPlugin::<GlareView>::default(),
        ))
        .add_observer(mark_world_camera);
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .insert_resource(share)
        .add_systems(RenderStartup, init_queries)
        .add_systems(
            Render,
            (
                prepare.in_set(RenderSystems::PrepareResources),
                read_back.in_set(RenderSystems::Cleanup),
            ),
        );
}

fn mark_world_camera(added: On<Add, WorldCamera>, mut commands: Commands) {
    commands.entity(added.entity).insert(GlareView);
}

fn init_queries(mut commands: Commands, device: Res<RenderDevice>) {
    let buffer = |label, size: usize, usage| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage,
            mapped_at_creation: false,
        })
    };
    commands.insert_resource(Queries {
        set: device
            .wgpu_device()
            .create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("glare"),
                ty: wgpu::QueryType::Occlusion,
                count: (BODIES * POINTS) as u32,
            }),
        quads: buffer(
            "glare points",
            BODIES * size_of::<Grid>(),
            BufferUsages::VERTEX | BufferUsages::COPY_DST,
        ),
        resolve: buffer(
            "glare answers",
            BODIES * ANSWERS,
            BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
        ),
        read: buffer(
            "glare read",
            BODIES * ANSWERS,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        ),
        pipeline: None,
        asked: [false; BODIES],
        drawn: AtomicBool::new(false),
        out: Arc::default(),
    });
}

/// The points of `disc`'s quad as a view of `size` pixels projects them, facing the camera as
/// drawn; `None` with every one off the view. A single one off it has no area and passes no sample,
/// as the query counts no pixel there.
fn grid(disc: &Disc, clip_from_world: Mat4, size: Vec2) -> Option<Grid> {
    let turn = Quat::from_rotation_arc(Vec3::Z, -disc.dir);
    // A body is infinitely far, so the camera's position drops out.
    let clip = |v: Vec3| clip_from_world * v.extend(0.0);
    let centre = clip(disc.dir);
    let right = clip(turn * Vec3::X * disc.half);
    let up = clip(turn * Vec3::Y * disc.half);
    let along = |i: usize| (i as f32 + 0.5) / GRID as f32 * 2.0 - 1.0;
    let mut grid = [Quad::default(); POINTS];
    let mut on_view = false;
    for (point, quad) in grid.iter_mut().enumerate() {
        let at = centre + right * along(point % GRID) + up * along(point / GRID);
        let ndc = at.xy() / at.w;
        if at.w <= 0.0 || ndc.abs().max_element() >= 1.0 {
            continue;
        }
        on_view = true;
        let pixel = ((ndc * 0.5 + 0.5) * size).floor() + 0.5;
        *quad = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
            .map(|(x, y)| ((pixel + Vec2::new(x, y) * REACH) / size * 2.0 - 1.0).to_array());
    }
    on_view.then_some(grid)
}

/// Picks what the frame asks and writes its points.
fn prepare(
    probe: Option<Res<GlareProbe>>,
    queries: Option<ResMut<Queries>>,
    share: Res<GlareShare>,
    views: Query<(&ExtractedView, &Msaa), With<GlareView>>,
    cache: Res<PipelineCache>,
    assets: Res<AssetServer>,
    queue: Res<RenderQueue>,
) {
    let Some(mut queries) = queries else { return };
    queries.asked = [false; BODIES];
    *queries.drawn.get_mut() = false;
    let (Some(probe), Some((view, msaa))) = (probe, views.iter().next()) else {
        return;
    };
    let format = if view.hdr {
        ViewTarget::TEXTURE_FORMAT_HDR
    } else {
        TextureFormat::bevy_default()
    };
    let key = (msaa.samples(), format);
    if queries.pipeline.is_none_or(|(k, _)| k != key) {
        let id = cache.queue_render_pipeline(pipeline(assets.load(SHADER), key));
        queries.pipeline = Some((key, id));
    }
    if queries.out.load(Ordering::Acquire) {
        return;
    }
    let clip_from_world = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
    for (body, disc) in probe.0.iter().enumerate() {
        let Some(disc) = disc else { continue };
        let Some(grid) = grid(disc, clip_from_world, view.viewport.zw().as_vec2()) else {
            share.set(body, 0.0);
            continue;
        };
        let offset = (body * size_of::<Grid>()) as u64;
        queue.write_buffer(&queries.quads, offset, bytemuck::cast_slice(&grid));
        queries.asked[body] = true;
    }
}

/// Writes nothing: it passes where the depth still holds the sky's far pin, reverse-Z 0.0.
fn pipeline(
    shader: Handle<Shader>,
    (samples, format): (u32, TextureFormat),
) -> RenderPipelineDescriptor {
    RenderPipelineDescriptor {
        label: Some("glare_query".into()),
        vertex: VertexState {
            shader: shader.clone(),
            entry_point: Some("vertex".into()),
            buffers: vec![VertexBufferLayout {
                array_stride: size_of::<[f32; 2]>() as u64,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                }],
            }],
            ..default()
        },
        fragment: Some(FragmentState {
            shader,
            entry_point: Some("fragment".into()),
            targets: vec![Some(ColorTargetState {
                format,
                blend: None,
                write_mask: ColorWrites::empty(),
            })],
            ..default()
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleStrip,
            ..default()
        },
        depth_stencil: Some(DepthStencilState {
            format: CORE_3D_DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: CompareFunction::GreaterEqual,
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState {
            count: samples,
            ..default()
        },
        ..default()
    }
}

/// This frame's queries, if `view` asks any and their pipeline is built.
fn ready(world: &World, view: Entity) -> Option<(&Queries, &RenderPipeline)> {
    world.get::<GlareView>(view)?;
    let queries = world.get_resource::<Queries>()?;
    if !queries.asked.contains(&true) {
        return None;
    }
    let (_, id) = queries.pipeline?;
    let pipeline = world.resource::<PipelineCache>().get_render_pipeline(id)?;
    Some((queries, pipeline))
}

/// The occlusion queries of the pass that ends `view`'s world depth; [`draw_glare_queries`] and
/// then [`resolve_glare_queries`] go with it.
pub fn glare_query_set(world: &World, view: Entity) -> Option<&wgpu::QuerySet> {
    ready(world, view).map(|(queries, _)| &queries.set)
}

/// Asks the frame's queries, last in that pass.
pub fn draw_glare_queries(pass: &mut TrackedRenderPass, world: &World, view: Entity) {
    let Some((queries, pipeline)) = ready(world, view) else {
        return;
    };
    let pass = pass.wgpu_pass();
    pass.set_pipeline(pipeline);
    pass.set_vertex_buffer(0, *queries.quads.slice(..));
    for body in (0..BODIES).filter(|&b| queries.asked[b]) {
        ask(pass, body);
    }
    queries.drawn.store(true, Ordering::Release);
}

/// One query per point of `body`'s grid.
fn ask(pass: &mut wgpu::RenderPass, body: usize) {
    for query in (body * POINTS) as u32..((body + 1) * POINTS) as u32 {
        pass.begin_occlusion_query(query);
        pass.draw(query * 4..(query + 1) * 4, 0..1);
        pass.end_occlusion_query();
    }
}

/// Copies the answers out, after that pass.
pub fn resolve_glare_queries(context: &mut RenderContext, world: &World, view: Entity) {
    let Some((queries, _)) = ready(world, view) else {
        return;
    };
    if !queries.drawn.load(Ordering::Acquire) {
        return;
    }
    let encoder = context.command_encoder();
    for body in (0..BODIES).filter(|&b| queries.asked[b]) {
        let range = (body * POINTS) as u32..((body + 1) * POINTS) as u32;
        let offset = (body * ANSWERS) as u64;
        encoder.resolve_query_set(&queries.set, range, &queries.resolve, offset);
        encoder.copy_buffer_to_buffer(
            &queries.resolve,
            offset,
            &queries.read,
            offset,
            ANSWERS as u64,
        );
    }
}

/// The share `answers` say: the part of the points that saw the sky.
fn share_of(answers: &[u8]) -> f32 {
    let open = answers.as_chunks::<8>().0.iter().filter(|a| **a != [0; 8]);
    open.count() as f32 / POINTS as f32
}

/// Maps the answers once the frame is submitted; they land in [`GlareShare`] without a wait, a few
/// frames later, as the reference reads an earlier frame's query.
fn read_back(queries: Option<Res<Queries>>, share: Res<GlareShare>) {
    let Some(queries) = queries else { return };
    if !queries.drawn.load(Ordering::Acquire) {
        return;
    }
    queries.out.store(true, Ordering::Release);
    let (read, out) = (queries.read.clone(), queries.out.clone());
    let (share, asked) = (share.clone(), queries.asked);
    queries
        .read
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |mapped| {
            if mapped.is_ok() {
                let answers = read.slice(..).get_mapped_range();
                for body in (0..BODIES).filter(|&b| asked[b]) {
                    share.set(body, share_of(&answers[body * ANSWERS..][..ANSWERS]));
                }
                drop(answers);
                read.unmap();
            }
            out.store(false, Ordering::Release);
        });
}

#[cfg(test)]
#[path = "measure_tests.rs"]
mod tests;
