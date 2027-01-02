//! The shipped queries in a pass with walls in it, on this machine's GPU; skipped where there is
//! none.

use super::*;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;

/// A wall's rect on the screen, in pixels: `x, y, width, height`.
type Wall = [u32; 4];

/// Writes depth 0.5 over the scissor rect.
const WALL: &str = "
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i % 2u) * 4.0 - 1.0, f32(i / 2u) * 4.0 - 1.0, 0.5, 1.0);
}
@fragment fn fragment() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}";

const COLOUR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter =
        bevy::tasks::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()));
    let Ok(adapter) = adapter else {
        eprintln!("skipped: no GPU adapter");
        return None;
    };
    // An adapter below the default limits has no device.
    let Ok((device, queue)) =
        bevy::tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
    else {
        eprintln!("skipped: no GPU device at the default limits");
        return None;
    };
    Some(Gpu { device, queue })
}

impl Gpu {
    /// The sun's share over `walls` in a pass of `samples`, the camera at the origin looking along
    /// `-z`.
    fn share(&self, sun: Vec3, walls: &[Wall], samples: u32) -> f32 {
        let device = &self.device;
        let projection = Mat4::perspective_infinite_reverse_rh(
            0.9,
            WIDTH as f32 / HEIGHT as f32,
            crate::view::NEAR_CLIP,
        );
        let disc = Disc {
            dir: sun.normalize(),
            half: 0.0417,
        };
        let size = Vec2::new(WIDTH as f32, HEIGHT as f32);
        // Off the view nothing is asked and the share is 0.
        let Some(grid) = grid(&disc, projection, size) else {
            return 0.0;
        };

        let target = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: WIDTH,
                        height: HEIGHT,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let colour = target(COLOUR);
        let depth = target(CORE_3D_DEPTH_FORMAT);
        let wall = self.pipeline(WALL, &[], samples, true);
        let query = self.pipeline(
            include_str!("../shaders/glare_query.wgsl"),
            &[wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2],
            }],
            samples,
            false,
        );

        let buffer = |size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as Use;
        let quads = buffer(size_of::<Grid>(), Use::VERTEX | Use::COPY_DST);
        let resolve = buffer(ANSWERS, Use::QUERY_RESOLVE | Use::COPY_SRC);
        let read = buffer(ANSWERS, Use::MAP_READ | Use::COPY_DST);
        self.queue
            .write_buffer(&quads, 0, bytemuck::cast_slice(&grid));
        let set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Occlusion,
            count: POINTS as u32,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            // The world's pass: it keeps neither its colour nor its depth.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &colour,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: Some(&set),
            });
            pass.set_pipeline(&wall);
            for &[x, y, w, h] in walls {
                pass.set_scissor_rect(x, y, w, h);
                pass.draw(0..3, 0..1);
            }
            pass.set_scissor_rect(0, 0, WIDTH, HEIGHT);
            pass.set_pipeline(&query);
            pass.set_vertex_buffer(0, quads.slice(..));
            ask(&mut pass, 0);
        }
        encoder.resolve_query_set(&set, 0..POINTS as u32, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, ANSWERS as u64);
        self.queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the pass");
        let answers = read.slice(..).get_mapped_range();
        share_of(&answers)
    }

    /// A pipeline over the far plane's depth test, the walls' writing their own depth.
    fn pipeline(
        &self,
        source: &str,
        buffers: &[wgpu::VertexBufferLayout],
        samples: u32,
        wall: bool,
    ) -> wgpu::RenderPipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.to_owned().into()),
            });
        // The shipped pipeline's own depth, blend and topology, so a change there is tested here.
        let shipped = pipeline(Handle::default(), (samples, COLOUR));
        let mut depth = shipped.depth_stencil.expect("a depth test");
        if wall {
            depth.depth_write_enabled = true;
            depth.depth_compare = wgpu::CompareFunction::Always;
        }
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: shipped.primitive,
                depth_stencil: Some(depth),
                multisample: shipped.multisample,
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fragment"),
                    compilation_options: Default::default(),
                    targets: &shipped.fragment.expect("a fragment stage").targets,
                }),
                multiview: None,
                cache: None,
            })
    }
}

/// A sun straight ahead, mid-screen.
const AHEAD: Vec3 = Vec3::NEG_Z;

/// Walls all over the screen but for a hole 100 pixels square in the middle.
const DOORWAY: [Wall; 4] = [
    [0, 0, WIDTH, 130],
    [0, 230, WIDTH, 130],
    [0, 130, 270, 100],
    [370, 130, 270, 100],
];

#[test]
fn the_share_is_what_no_wall_covers() {
    let Some(gpu) = gpu() else { return };
    for samples in [1, 4] {
        let share = |sun, walls: &[Wall]| gpu.share(sun, walls, samples);
        assert_eq!(share(AHEAD, &[]), 1.0, "open sky, {samples}x");
        assert_eq!(
            share(AHEAD, &[[200, 50, 240, 310]]),
            0.0,
            "a building in front, {samples}x"
        );
        assert_eq!(
            share(AHEAD, &DOORWAY),
            1.0,
            "a room with the sun in its doorway, {samples}x"
        );
        assert_eq!(
            share(AHEAD, &[[0, 0, 320, HEIGHT]]),
            0.5,
            "a wall's edge across the disc, {samples}x"
        );
        assert_eq!(share(Vec3::Z, &[]), 0.0, "behind the camera, {samples}x");
        assert_eq!(
            share(Vec3::new(5.0, 0.0, -1.0), &[]),
            0.0,
            "off the screen, {samples}x"
        );
    }
}
