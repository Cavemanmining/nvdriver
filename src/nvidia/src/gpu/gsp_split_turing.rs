//! Turing (TU10x / TU11x) values of the kernel side of a GPU run by GSP-RM: what `kernel/ga10x*.rs` (written
//! against an RTX 3090) must do differently on a TU1xx. Everything here mirrors NVIDIA's open 580.178.04 RM; the
//! register interface (NV_VIRTUAL_FUNCTION doorbell / TLB invalidate / interrupt tree, the usermode window at
//! `NV_VIRTUAL_FUNCTION`, `kern_gpu_tu102.c:271-289`; the work-submit token `RUNLIST_ID << 16 | ChID`,
//! `kernel_fifo_tu102.c:115-118`) is the same as Ampere's and is not repeated here.
//!
//!  - classes (`g_gpu_class_list.c`, `gpuGetEngClassDescriptorList_TU116`): `TURING_CHANNEL_GPFIFO_A` 0xc46f
//!    (the largest GPFIFO class, `kfifoGetChannelClassId_IMPL`, `kernel_fifo.c:3449`), `TURING_A` 0xc597,
//!    `TURING_COMPUTE_A` 0xc5c0, `TURING_DMA_COPY_A` 0xc5b5 on CE0..CE4, `TURING_USERMODE_A` 0xc461; no SEC2 class;
//!  - GR context buffer sizes (`kgraphicsGetMainCtxBufferSize_IMPL`, `kernel_graphics.c:1758-1772`;
//!    `kgrctxAllocPatchBuffer_IMPL` / `kgrctxAllocPmBuffer_IMPL`, `kernel_graphics_context.c:1227, 1290`);
//!  - the engines the kernel side exposes (`kceUpdateClassDB_KERNEL`, `kernel_ce.c:618-657`: the copy engines GSP-RM
//!    reports stubbed leave the class DB; `gpuUpdateEngineTable_IMPL`, `gpu.c:4891`: an engine without a class is
//!    not listed);
//!  - the heap numbers of `NV2080_CTRL_CMD_FB_GET_INFO_V2` (`_kmemsysGetFbInfos`, `kern_mem_sys_ctrl.c:451-476,
//!    526-580`: HEAP_SIZE and HEAP_FREE are the kernel side's allocator's, not GSP-RM's).

/// `TURING_CHANNEL_GPFIFO_A`.
pub const CHANNEL_CLASS: u32 = 0xc46f;
/// `TURING_A`: the golden context's object (`kgraphicsCreateGoldenImageChannel_IMPL`, `kernel_graphics.c:2504-2520`:
/// GR_OBJECT_TYPE_3D when graphics is supported).
pub const GR_3D_CLASS: u32 = 0xc597;
/// `TURING_COMPUTE_A`.
pub const COMPUTE_CLASS: u32 = 0xc5c0;
/// `TURING_DMA_COPY_A`.
pub const COPY_CLASS: u32 = 0xc5b5;

/// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT` of a TU1xx (64 VEIDs).
pub const MAX_SUBCONTEXTS: u64 = 64;

/// The first VA of the golden channel's buffers: just past GSP-RM's range in a kernel-managed VA space
/// (`SPLIT_VAS_SERVER_RM_MANAGED_VA_START` + `_SIZE` = 0x1_2000_0000), as NVIDIA's kernel side placed them.
pub const GOLDEN_VA_BASE: u64 = 0x1_2001_0000;

/// `NV2080_ENGINE_TYPE_SEC2`.
const ENGINE_SEC2: u32 = 0x26;
/// `NV2080_ENGINE_TYPE_COPY0` and the copy engines of `NV2080_ENGINE_TYPE_COPY_SIZE`.
const ENGINE_COPY0: u32 = 9;
const ENGINE_COPIES: u32 = 10;

/// `NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE` / `_HEAP_FREE`.
const FB_INFO_HEAP_SIZE: u32 = 0x09;
const FB_INFO_HEAP_FREE: u32 = 0x16;

/// PMC_BOOT_0 of a TU10x / TU11x (architecture 0x16: TU102 0x162, TU104 0x164, TU106 0x166, TU116 0x168, TU117
/// 0x167).
pub const fn is_turing_boot0(boot0: u32) -> bool {
    (boot0 >> 24) & 0x1f == 0x16 && boot0 & 0x100 == 0
}

/// The classes of a Turing GPU that live in GSP-RM and get their kernel-side parts from `ga10x_objects.rs`:
/// channel groups, context shares, channels, 3D / compute and copy objects.
pub const fn is_gsp_object_class(class: u32) -> bool {
    matches!(
        class,
        0xa06c | 0x9067 | CHANNEL_CLASS | GR_3D_CLASS | COMPUTE_CLASS | COPY_CLASS
    )
}

/// The GR context buffers of a channel group (MAIN, PM, PATCH) from GSP-RM's
/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` sizes (engine ids GRAPHICS 0, GRAPHICS_PM 9,
/// GRAPHICS_PATCH 0x10): the main buffer page-aligned plus one page per subcontext header (a TU1xx has per-subcontext
/// context headers), the other two as reported. `None` when GSP-RM reported no main or patch buffer.
pub const fn ctx_sizes(main: u32, pm: u32, patch: u32) -> Option<[u64; 3]> {
    if main == 0 || main == u32::MAX || patch == 0 || patch == u32::MAX {
        return None;
    }
    let pm = if pm == u32::MAX { 0 } else { pm as u64 };
    let main = ((main as u64 + 0xfff) & !0xfff) + 0x1000 * MAX_SUBCONTEXTS;
    Some([main, pm, patch as u64])
}

/// VAs for the golden channel's buffers: each buffer with a size and `mapped` gets the next VA from
/// [`GOLDEN_VA_BASE`] aligned to 64 KiB or to the buffer's own alignment (GSP-RM's context buffer info, rounded up
/// to a power of two) when that is larger; the others 0. (The Ampere path uses the VAs seen on an RTX 3090, which
/// assume its sizes.)
pub fn golden_vas<const N: usize>(
    sizes: &[u64; N],
    aligns: &[u64; N],
    mapped: &[bool; N],
) -> [u64; N] {
    let mut va = [0u64; N];
    let mut next = GOLDEN_VA_BASE;
    for i in 0..N {
        if sizes[i] == 0 || !mapped[i] {
            continue;
        }
        // an alignment GSP-RM did not report (0, or its "none" 0xffffffff) counts as none
        let align = if aligns[i] > 1 << 30 { 0 } else { aligns[i] };
        let align = align.max(0x1_0000).next_power_of_two();
        next = (next + align - 1) & !(align - 1);
        va[i] = next;
        next += sizes[i];
    }
    va
}

/// Whether the kernel side exposes engine `t` (`NV2080_ENGINE_TYPE`) of a TU1xx: in `GspStaticConfigInfo.engineCaps`,
/// not SEC2 (no class on a TU1xx), and not a copy engine in `NV2080_CTRL_CE_UPDATE_CLASS_DB_PARAMS.stubbedCeMask`.
pub const fn engine_exposed(caps: &[u32; 3], stubbed_ce_mask: u32, t: u32) -> bool {
    if t >= 96 || t == ENGINE_SEC2 {
        return false;
    }
    if t >= ENGINE_COPY0
        && t < ENGINE_COPY0 + ENGINE_COPIES
        && stubbed_ce_mask >> (t - ENGINE_COPY0) & 1 != 0
    {
        return false;
    }
    caps[(t / 32) as usize] >> (t % 32) & 1 != 0
}

/// `stubbedCeMask` with the copy engines of `engineCaps` that GSP-RM's device info table gave no runlist added
/// (`runlist_valid`: bit t for `RM_ENGINE_TYPE` t, COPY0..9 = 9..18 as `NV2080_ENGINE_TYPE`): a channel on such an
/// engine has no work-submit token (`kfifoGenerateWorkSubmitToken_TU102`, `kernel_fifo_tu102.c:108-113`: a channel
/// without a runlist is NV_ERR_INVALID_STATE), so the engine is not offered to clients.
pub const fn stubbed_without_runlist(
    stubbed_ce_mask: u32,
    caps: &[u32; 3],
    runlist_valid: u64,
) -> u32 {
    let mut mask = stubbed_ce_mask;
    let mut i = 0;
    while i < ENGINE_COPIES {
        let t = ENGINE_COPY0 + i;
        if caps[0] >> t & 1 != 0 && runlist_valid >> t & 1 == 0 {
            mask |= 1 << i;
        }
        i += 1;
    }
    mask
}

fn word(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

/// `NV2080_CTRL_FB_GET_INFO_V2_PARAMS` (fbInfoListSize, then { index, data } pairs) as GSP-RM answered it, with the
/// kernel side's heap numbers in KiB: HEAP_SIZE and HEAP_FREE. Returns how many entries were replaced.
pub fn fb_info_kernel_heap(params: &mut [u8], heap_kib: u32, free_kib: u32) -> usize {
    let Some(count) = word(params, 0) else {
        return 0;
    };
    let mut replaced = 0;
    for i in 0..(count as usize).min(params.len().saturating_sub(4) / 8) {
        let o = 4 + 8 * i;
        let v = match word(params, o) {
            Some(FB_INFO_HEAP_SIZE) => heap_kib,
            Some(FB_INFO_HEAP_FREE) => free_kib,
            _ => continue,
        };
        params[o + 4..o + 8].copy_from_slice(&v.to_le_bytes());
        replaced += 1;
    }
    replaced
}

/// The kernel side's heap of a GPU run by GSP-RM, in KiB: `(HEAP_SIZE, HEAP_FREE)` of the client heap
/// `[heap_base, heap_limit]` with `allocated` bytes in use (client video memory and the kernel side's own).
pub fn kernel_heap_kib(heap_base: u64, heap_limit: u64, allocated: u64) -> (u32, u32) {
    if heap_limit < heap_base {
        return (0, 0);
    }
    let total = heap_limit - heap_base + 1;
    let free = total.saturating_sub(allocated);
    let clamp = |v: u64| {
        if v >> 10 > u32::MAX as u64 {
            u32::MAX
        } else {
            (v >> 10) as u32
        }
    };
    (clamp(total), clamp(free))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tu116_boot0_is_turing_and_others_are_not() {
        assert!(is_turing_boot0(0x1680_00a1)); // GTX 1660 SUPER
        assert!(is_turing_boot0(0x1620_00a1)); // TU102
        assert!(is_turing_boot0(0x1670_00a1)); // TU117
        assert!(!is_turing_boot0(0x1400_00a1)); // GV100
        assert!(!is_turing_boot0(0x1720_00a1)); // GA102
        assert!(!is_turing_boot0(0x1920_00a1)); // AD102
    }

    #[test]
    fn gsp_object_classes_are_the_tu116_class_list() {
        for class in [0xa06c, 0x9067, 0xc46f, 0xc597, 0xc5c0, 0xc5b5] {
            assert!(is_gsp_object_class(class), "{class:#x}");
        }
        // Ampere's, Volta's, the usermode window (a register window, the kernel side's own)
        for class in [
            0xc56f, 0xc7c0, 0xc6c0, 0xc797, 0xc7b5, 0xc6b5, 0xc36f, 0xc3c0, 0xc461, 0x80, 0x2080,
        ] {
            assert!(!is_gsp_object_class(class), "{class:#x}");
        }
    }

    #[test]
    fn ctx_sizes_of_the_gtx_1660_super() {
        // GSP-RM 580.178.04 on TU116: main 0x90a00, PM 0x7c00, patch 0x4000 (runT3 dmesg)
        assert_eq!(
            ctx_sizes(0x9_0a00, 0x7c00, 0x4000),
            Some([0x9_1000 + 0x4_0000, 0x7c00, 0x4000])
        );
        assert_eq!(ctx_sizes(0x9_1000, 0, 0x4000), Some([0xd_1000, 0, 0x4000]));
        assert_eq!(
            ctx_sizes(0x9_1000, u32::MAX, 0x4000),
            Some([0xd_1000, 0, 0x4000])
        );
        assert_eq!(ctx_sizes(0, 0x7c00, 0x4000), None);
        assert_eq!(ctx_sizes(u32::MAX, 0x7c00, 0x4000), None);
        assert_eq!(ctx_sizes(0x9_0a00, 0x7c00, 0), None);
    }

    #[test]
    fn golden_vas_do_not_overlap_and_stay_past_gsp_rms_range() {
        // main, patch, bundle CB, pagepool, attribute CB, RTV, FECS event, priv access map (not mapped), unrestricted
        let sizes = [
            0xd_1000u64,
            0x4000,
            0x3_3000,
            0x2_0000,
            0x48_0000,
            0x1_0000,
            0x1_0000,
            0x8_0000,
            0x8_0000,
        ];
        let mapped = [true, true, true, true, true, true, true, false, true];
        // the attribute CB wants 2 MiB, one buffer reports none (0xffffffff), one an odd value
        let aligns = [
            0x1000u64,
            0x1000,
            0,
            0x1000,
            0x20_0000,
            0xffff_ffff,
            0x3000,
            0x1000,
            0x1000,
        ];
        let va = golden_vas(&sizes, &aligns, &mapped);
        assert_eq!(va[0], GOLDEN_VA_BASE);
        assert_eq!(va[7], 0);
        assert_eq!(
            va[4] & 0x1f_ffff,
            0,
            "the attribute CB at its 2 MiB alignment"
        );
        assert!(va[4] >= va[3] + sizes[3]);
        let mut spans: [(u64, u64); 9] = [(0, 0); 9];
        for i in 0..9 {
            spans[i] = (va[i], va[i] + sizes[i]);
        }
        for i in 0..9 {
            if va[i] == 0 {
                continue;
            }
            assert!(va[i] >= 0x1_2000_0000 && va[i] & 0xffff == 0);
            for j in 0..i {
                if va[j] != 0 {
                    assert!(
                        spans[i].0 >= spans[j].1 || spans[j].0 >= spans[i].1,
                        "{i} overlaps {j}"
                    );
                }
            }
        }
        // a buffer GSP-RM did not report gets no VA
        let va = golden_vas(&[0x1000, 0, 0x1000], &[0; 3], &[true, true, true]);
        assert_eq!(va, [GOLDEN_VA_BASE, 0, GOLDEN_VA_BASE + 0x1_0000]);
    }

    #[test]
    fn exposed_engines_of_the_gtx_1660_super() {
        // engineCaps[0] of the card (runT3 dmesg): GR0, COPY0..4, NVDEC0, NVENC0
        let caps = [0x0808_3e02u32, 0, 0];
        for t in [1u32, 9, 10, 11, 12, 13, 0x13, 0x1b] {
            assert!(engine_exposed(&caps, 0, t), "{t:#x}");
        }
        for t in [0u32, 2, 14, 0x26, 0x33, 95, 96, 200] {
            assert!(!engine_exposed(&caps, 0, t), "{t:#x}");
        }
        // COPY0, COPY1 and COPY4 stubbed: only COPY2 and COPY3 stay
        let stubbed = 0b1_0011;
        assert!(!engine_exposed(&caps, stubbed, 9));
        assert!(!engine_exposed(&caps, stubbed, 10));
        assert!(engine_exposed(&caps, stubbed, 11));
        assert!(engine_exposed(&caps, stubbed, 12));
        assert!(!engine_exposed(&caps, stubbed, 13));
        assert!(engine_exposed(&caps, stubbed, 1));
        // SEC2 in the caps is still not exposed
        assert!(!engine_exposed(&[0, 1 << 6, 0], 0, 0x26));
    }

    #[test]
    fn copy_engines_without_a_runlist_are_not_exposed() {
        let caps = [0x0808_3e02u32, 0, 0];
        // every copy engine of the caps has a runlist: nothing added
        assert_eq!(stubbed_without_runlist(0, &caps, 0x3e02), 0);
        assert_eq!(stubbed_without_runlist(0b1_0000, &caps, 0x3e02), 0b1_0000);
        // only GR0, COPY2 and COPY3 with a runlist: COPY0, COPY1 and COPY4 go
        let m = stubbed_without_runlist(0, &caps, 1 << 1 | 1 << 11 | 1 << 12);
        assert_eq!(m, 0b1_0011);
        assert!(!engine_exposed(&caps, m, 9));
        assert!(engine_exposed(&caps, m, 11));
        assert!(engine_exposed(&caps, m, 1));
        // an engine that is not in the caps is not marked
        assert_eq!(
            stubbed_without_runlist(0, &[0x0000_0e02, 0, 0], 1 << 1),
            0b111
        );
    }

    #[test]
    fn fb_info_free_leaves_out_the_kernel_side_area() {
        // runT3: heap [0x1aa0000, 0x173e6ffff], clients get [heap base, 0x153dfffff]; the rest (the 512 MiB
        // kernel-side area and the tail above it) counts as used, so HEAP_FREE is what a client can still get
        let (base, limit, client_last) = (0x1aa_0000u64, 0x1_73e6_ffffu64, 0x1_53df_ffffu64);
        let (heap, free) = kernel_heap_kib(base, limit, limit - client_last);
        assert_eq!(u64::from(free) << 10, client_last + 1 - base);
        assert_eq!(u64::from(heap - free) << 10, limit - client_last);
        let (_, free) = kernel_heap_kib(base, limit, (limit - client_last) + (4403 << 20));
        assert_eq!(u64::from(free) << 10, client_last + 1 - base - (4403 << 20));
    }

    #[test]
    fn fb_info_gets_the_kernel_sides_heap() {
        // 6 GiB card: heap [0x1aa0000, 0x173e6ffff], 3 MiB in use
        let (heap, free) = kernel_heap_kib(0x1aa_0000, 0x1_73e6_ffff, 3 << 20);
        assert_eq!(heap, ((0x1_73e7_0000u64 - 0x1aa_0000) >> 10) as u32);
        assert_eq!(heap - free, 3 << 10);
        assert_eq!(kernel_heap_kib(0x1000, 0xfff, 0), (0, 0));
        assert_eq!(kernel_heap_kib(0, 0xf_ffff, 2 << 20), (1024, 0));

        let mut p = [0u8; 4 + 8 * 4];
        p[0] = 4;
        for (i, (index, data)) in [
            (0x08u32, 0x60_0000u32),
            (0x09, 0x5f_0000),
            (0x16, 0x3_3800),
            (0x0a, 7),
        ]
        .into_iter()
        .enumerate()
        {
            p[4 + 8 * i..8 + 8 * i].copy_from_slice(&index.to_le_bytes());
            p[8 + 8 * i..12 + 8 * i].copy_from_slice(&data.to_le_bytes());
        }
        assert_eq!(fb_info_kernel_heap(&mut p, heap, free), 2);
        assert_eq!(word(&p, 8), Some(0x60_0000)); // TOTAL_RAM_SIZE stays GSP-RM's
        assert_eq!(word(&p, 16), Some(heap));
        assert_eq!(word(&p, 24), Some(free));
        assert_eq!(word(&p, 32), Some(7));
        // a count past the buffer is clamped; a short buffer is left alone
        p[0] = 200;
        assert_eq!(fb_info_kernel_heap(&mut p, 1, 2), 2);
        assert_eq!(fb_info_kernel_heap(&mut [0u8; 2], 1, 2), 0);
    }
}
