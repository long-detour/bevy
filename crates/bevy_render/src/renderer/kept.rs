//! Bind groups that were made before, to be used again.
//!
//! Much of the engine makes its bind groups anew in every frame, nearly always from the same buffers
//! and views as in the frame before. In a browser each of them costs a call with an object for every
//! entry, and work in the browser's own process on top. So the device remembers them.
//!
//! Nothing can be kept too long: a bind group is only used again for the very same layout, buffers,
//! samplers and views. What was made anew, or grew, is another one.

use super::wgpu_wrapper;
use crate::render_resource::BindGroup;
use bevy_platform::{
    collections::HashMap,
    hash::FixedHasher,
    sync::{Arc, Mutex, PoisonError},
};
use core::hash::{BuildHasher, Hash, Hasher};
use wgpu::{BindGroupEntry, BindGroupLayout, BindingResource, BufferAddress, BufferSize};

/// For how many frames one is kept that nobody asks for. Until then it also keeps its buffers and
/// textures from being freed.
const KEEPS: u32 = 3;

#[derive(Clone, PartialEq)]
enum What {
    Buffer(wgpu::Buffer, BufferAddress, Option<BufferSize>),
    Sampler(wgpu::Sampler),
    View(wgpu::TextureView),
}

struct Made {
    layout: BindGroupLayout,
    entries: Vec<(u32, What)>,
}

wgpu_wrapper! {
    struct WgpuMade(Made);
}

struct Kept {
    made: WgpuMade,
    group: BindGroup,
    /// When it was last asked for.
    used: u32,
}

#[derive(Default)]
struct Inner {
    /// By hash; seldom more than one each.
    groups: HashMap<u64, Vec<Kept>>,
    now: u32,
}

/// Shared by all clones of a device.
#[derive(Clone, Default)]
pub(super) struct KeptBindGroups(Arc<Mutex<Inner>>);

impl KeptBindGroups {
    /// The one that was made from exactly this, or else what `make` makes.
    pub fn get(
        &self,
        layout: &BindGroupLayout,
        entries: &[BindGroupEntry],
        make: impl FnOnce() -> BindGroup,
    ) -> BindGroup {
        // Arrays and the like aren't kept.
        let Some(hash) = hash(layout, entries) else {
            return make();
        };
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let now = inner.now;
        let same_hash = inner.groups.entry(hash).or_default();
        if let Some(kept) = same_hash.iter_mut().find(|k| k.made.is(layout, entries)) {
            kept.used = now;
            return kept.group.clone();
        }
        let group = make();
        same_hash.push(Kept {
            made: WgpuMade::new(Made {
                layout: layout.clone(),
                entries: entries.iter().filter_map(owned).collect(),
            }),
            group: group.clone(),
            used: now,
        });
        group
    }

    /// Once a frame: lets go of what nobody asked for lately.
    pub fn end_frame(&self) {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner.now = inner.now.wrapping_add(1);
        let now = inner.now;
        inner.groups.retain(|_, same_hash| {
            same_hash.retain(|kept| now.wrapping_sub(kept.used) <= KEEPS);
            !same_hash.is_empty()
        });
    }
}

impl Made {
    fn is(&self, layout: &BindGroupLayout, entries: &[BindGroupEntry]) -> bool {
        self.layout == *layout
            && self.entries.len() == entries.len()
            && self
                .entries
                .iter()
                .zip(entries)
                .all(|((binding, what), e)| {
                    *binding == e.binding
                        && match (what, &e.resource) {
                            (What::Buffer(buffer, offset, size), BindingResource::Buffer(b)) => {
                                buffer == b.buffer && *offset == b.offset && *size == b.size
                            }
                            (What::Sampler(a), BindingResource::Sampler(b)) => a == *b,
                            (What::View(a), BindingResource::TextureView(b)) => a == *b,
                            _ => false,
                        }
                })
    }
}

fn owned(entry: &BindGroupEntry) -> Option<(u32, What)> {
    let what = match &entry.resource {
        BindingResource::Buffer(b) => What::Buffer(b.buffer.clone(), b.offset, b.size),
        BindingResource::Sampler(sampler) => What::Sampler((*sampler).clone()),
        BindingResource::TextureView(view) => What::View((*view).clone()),
        _ => return None,
    };
    Some((entry.binding, what))
}

/// None if something is in it that isn't kept.
fn hash(layout: &BindGroupLayout, entries: &[BindGroupEntry]) -> Option<u64> {
    let mut hasher = FixedHasher.build_hasher();
    layout.hash(&mut hasher);
    for entry in entries {
        entry.binding.hash(&mut hasher);
        match &entry.resource {
            BindingResource::Buffer(b) => (b.buffer, b.offset, b.size).hash(&mut hasher),
            BindingResource::Sampler(sampler) => sampler.hash(&mut hasher),
            BindingResource::TextureView(view) => view.hash(&mut hasher),
            _ => return None,
        }
    }
    Some(hasher.finish())
}
