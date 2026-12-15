//! Vulkan 1.3 private data. Each enabled device has an independent table of
//! live handles. An objectHandle supplied as a u64 is a lookup key only.
use super::*;
use std::collections::HashMap;
use vk::{ObjectType as Kind, PrivateDataSlot as Key};

mod owner;
pub(super) use owner::Register;
#[cfg(test)]
mod tests;

#[derive(Default)]
struct Table {
    objects: HashMap<u64, ObjectInfo>,
    slots: HashMap<u64, HashMap<u64, u64>>,
}

struct ObjectInfo {
    kind: Kind,
    // Objects never targeted by a write need no scan of reserved slots
    // during retirement. This includes slots used solely as keys.
    written: bool,
}

impl Table {
    fn add(&mut self, kind: Kind, object: u64) {
        self.objects.insert(
            object,
            ObjectInfo {
                kind,
                written: false,
            },
        );
    }

    fn check(&self, kind: Kind, object: u64) -> Result {
        if self
            .objects
            .get(&object)
            .is_some_and(|info| info.kind == kind)
        {
            Ok(())
        } else {
            Err(INVALID)
        }
    }

    fn remove(&mut self, kind: Kind, object: u64) {
        if let Some(info) = self.objects.remove(&object) {
            debug_assert_eq!(info.kind, kind);
            if kind == Kind::PRIVATE_DATA_SLOT {
                self.slots.remove(&object);
            }
            if info.written {
                for entries in self.slots.values_mut() {
                    entries.remove(&object);
                }
            }
        }
    }
}

#[derive(Default, Clone)]
pub(super) struct State(Option<Arc<Mutex<Table>>>);
impl State {
    pub(super) unsafe fn new(enabled: bool, info: &vk::DeviceCreateInfo<'_>) -> Result<Self> {
        if !enabled {
            return Ok(Self::default());
        }
        let mut hint = 0usize;
        // SAFETY: the device creation chain is live for this call. Multiple
        // VkDevicePrivateDataCreateInfo structures can request storage.
        unsafe {
            chain(info.p_next, |kind, ptr| {
                if kind == vk::StructureType::DEVICE_PRIVATE_DATA_CREATE_INFO {
                    let p = &*ptr.cast::<vk::DevicePrivateDataCreateInfo<'_>>();
                    hint = hint.saturating_add(p.private_data_slot_request_count as usize);
                }
                Ok(())
            })?;
        }
        let mut table = Table::default();
        // A reservation is a performance hint, never a limit on slot count.
        // Bound speculative storage even for a caller requesting u32::MAX.
        let _ = table.slots.try_reserve(hint.min(4096));
        Ok(Self(Some(Arc::new(Mutex::new(table)))))
    }

    fn table(&self) -> Result<std::sync::MutexGuard<'_, Table>> {
        Ok(self.0.as_ref().ok_or(UNSUPPORTED)?.lock().unwrap())
    }
}

pub(super) struct Data(vk::Device);
impl Object for Key {
    type Data = Data;
}

unsafe extern "system" fn make(
    d: vk::Device,
    info: *const vk::PrivateDataSlotCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut Key,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(Key::null());
        if d.get()?.private.0.is_none() {
            return Err(UNSUPPORTED);
        }
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::PRIVATE_DATA_SLOT_CREATE_INFO {
            return Err(INVALID);
        }
        if !info.flags.is_empty() || !info.p_next.is_null() {
            return Err(UNSUPPORTED);
        }
        create(out, alloc, Data(d))
    })
}

unsafe extern "system" fn destroy_slot(d: vk::Device, slot: Key, _: Alloc<'_>) {
    if slot.is_null() {
        return;
    }
    // SAFETY: the caller serializes destruction of the slot. Claim it in
    // the device's own registry before touching the allocator-backed object.
    unsafe {
        if let Ok(logical) = d.get()
            && let Ok(mut table) = logical.private.table()
            && table.check(Kind::PRIVATE_DATA_SLOT, slot.as_raw()).is_ok()
        {
            table.remove(Kind::PRIVATE_DATA_SLOT, slot.as_raw());
            drop(table);
            slot.release();
        }
    }
}

unsafe extern "system" fn set(
    d: vk::Device,
    kind: Kind,
    object: u64,
    slot: Key,
    value: u64,
) -> vk::Result {
    status(|| {
        // SAFETY: only the live dispatch device is dereferenced.
        let mut table = unsafe { d.get()? }.private.table()?;
        table.check(kind, object)?;
        let entries = table.slots.get_mut(&slot.as_raw()).ok_or(INVALID)?;
        if value == 0 {
            entries.remove(&object);
        } else if let Some(old) = entries.get_mut(&object) {
            *old = value;
        } else {
            entries.try_reserve(1).map_err(|_| OOM)?;
            entries.insert(object, value);
            table.objects.get_mut(&object).unwrap().written = true;
        }
        Ok(())
    })
}

unsafe extern "system" fn get(d: vk::Device, kind: Kind, object: u64, slot: Key, out: *mut u64) {
    if out.is_null() || !out.is_aligned() {
        return;
    }
    // SAFETY: the caller provides a live dispatch device and output word.
    let value = (|| {
        let table = unsafe { d.get() }.ok()?.private.table().ok()?;
        table.check(kind, object).ok()?;
        table.slots.get(&slot.as_raw())?.get(&object).copied()
    })();
    unsafe { out.write(value.unwrap_or(0)) };
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreatePrivateDataSlot" => entry!(make, vk::PFN_vkCreatePrivateDataSlot),
        b"vkDestroyPrivateDataSlot" => entry!(destroy_slot, vk::PFN_vkDestroyPrivateDataSlot),
        b"vkSetPrivateData" => entry!(set, vk::PFN_vkSetPrivateData),
        b"vkGetPrivateData" => entry!(get, vk::PFN_vkGetPrivateData),
        _ => None,
    }
}
