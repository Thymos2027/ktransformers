"""Patch isolated SGLang tree with KT_DSV4_FAST_GRAPH_META=1 (default 0, opt-in)
to eliminate dead/redundant NPU-CPU syncs and eager metadata ops during MTP2
draft, target_verify, and draft_extend NPUGraph replay on Ascend DeepSeek-V4.

Changes (strictly guarded by KT_DSV4_FAST_GRAPH_META=1):
  1. ascend_dsv4_backend.py:_step_out_cache_loc_dsv4:
     Skip dead c4/c128 step_compress (2x cumsum + 2x aclnnNonzeroV2 full device sync!)
     and step_state on draft backends with _dsv4_has_c4=False / _dsv4_has_c128=False (mtp.0).
  2. ascend_backend.py:_apply_cuda_graph_metadata:
     - Fix 128x over-indexing on block_tables_swa (slice 0:max_len:page_size BEFORE full_to_swa).
     - Skip dead swa_mask computation when use_graph_swa_mask=False (24 dead ops/cycle on DSV4).
     - Skip dead non-SWA block_tables update on DSV4 hybrid-SWA graph replay (18 dead ops/cycle).
     - Skip empty [bs:, :] fills and use per-row high-water-mark tail fills (0 fill ops on steady decode).
  3. ascend_dsv4_backend.py:
     - Fix 128x over-indexing on all 4 compress page tables in _compute_compress_locs.
     - Skip dead compress page table / 1D compress / c4_topk_indices.fill_(-1) on mtp.0 (has_compress=False).
     - Reuse already-translated swa_out_cache_loc_buf[:n] instead of calling translate_loc_from_full_to_swa twice.
     - Cache actual_seq_lengths_q_pa[1:].clone() once at capture time.
     - Use per-row high-water-mark tail fills in _copy_2d_with_tail and dirty-tracking in _fill_verify_positions_cmp_padding_one.
"""
import hashlib
import json
from pathlib import Path
import sys


def once(text: str, old: str, new: str) -> str:
    c = text.count(old)
    if c != 1:
        raise ValueError(f'Anchor count={c} (expected 1): {old[:140]!r}')
    return text.replace(old, new, 1)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patch_ascend_backend(p: Path):
    txt = p.read_text(encoding='utf-8')
    if '_kt_fast_meta_enabled' in txt:
        print('[FAST-META] ascend_backend.py already patched', flush=True)
        return

    old_block = """        # refill the captured SWA write-target buffer in place from the live loc
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            n = out_cache_loc.shape[0]
            self.swa_out_cache_loc_buf[n:].zero_()
            self.swa_out_cache_loc_buf[:n].copy_(
                self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc)
            )
        max_len = seq_lens_cpu[:bs].max().item()
        if forward_mode.is_target_verify() and not _is_dflash_verify(spec_info):
            max_len += self.speculative_num_draft_tokens
        elif forward_mode.is_decode_or_idle() and spec_info is not None:
            max_len += self.speculative_step_id + 1
        max_seq_pages = (max_len + self.page_size - 1) // self.page_size

        if self.is_hybrid_swa:
            metadata.block_tables_swa[:bs, :max_seq_pages].copy_(
                self.full_to_swa_index_mapping[
                    self.req_to_token[req_pool_indices[:bs], :max_len]
                ][:, :: self.page_size]
                // self.page_size
            )
            metadata.block_tables_swa[:bs, max_seq_pages:].fill_(0)
            metadata.block_tables_swa[bs:, :].fill_(0)

            # Update SWA mask: True = masked out (don't attend), False = attend
            seq_lens_int = seq_lens[:bs].int()
            starts = torch.clamp(seq_lens_int - self.sliding_window_size, min=0)
            indices = self.graph_metadata["swa_indices"]
            start_exp = starts.unsqueeze(1)
            seq_exp = seq_lens_int.unsqueeze(1)
            mask = (indices.unsqueeze(0) < start_exp) | (
                indices.unsqueeze(0) >= seq_exp
            )
            metadata.swa_mask[:bs, 0, :].copy_(mask)
            metadata.swa_mask[bs:, :, :].fill_(True)
        metadata.block_tables[:bs, :max_seq_pages].copy_(
            self.req_to_token[req_pool_indices[:bs], 0 : max_len : self.page_size]
            // self.page_size
        )

        metadata.block_tables[:bs, max_seq_pages:].fill_(0)
        metadata.block_tables[bs:, :].fill_(0)"""

    new_block = """        fast_meta = getattr(self, "_kt_fast_meta_enabled", False)
        self._kt_swa_loc_last_n = None
        # refill the captured SWA write-target buffer in place from the live loc
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            n = out_cache_loc.shape[0]
            if fast_meta:
                prev_n = getattr(self, "_kt_swa_loc_prev_n", self.swa_out_cache_loc_buf.shape[0])
                if n < prev_n:
                    self.swa_out_cache_loc_buf[n:prev_n].zero_()
                self._kt_swa_loc_prev_n = n
            else:
                self.swa_out_cache_loc_buf[n:].zero_()
            self.swa_out_cache_loc_buf[:n].copy_(
                self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc)
            )
            self._kt_swa_loc_last_n = n
        max_len = seq_lens_cpu[:bs].max().item()
        if forward_mode.is_target_verify() and not _is_dflash_verify(spec_info):
            max_len += self.speculative_num_draft_tokens
        elif forward_mode.is_decode_or_idle() and spec_info is not None:
            max_len += self.speculative_step_id + 1
        max_seq_pages = (max_len + self.page_size - 1) // self.page_size

        if self.is_hybrid_swa:
            if fast_meta:
                metadata.block_tables_swa[:bs, :max_seq_pages].copy_(
                    self.full_to_swa_index_mapping[
                        self.req_to_token[req_pool_indices[:bs], 0 : max_len : self.page_size]
                    ]
                    // self.page_size
                )
                hwm = getattr(self, "_kt_swa_bt_hwm", None)
                if hwm is None:
                    hwm = [self.graph_metadata["block_tables_swa"].shape[1]] * self.graph_metadata["block_tables_swa"].shape[0]
                    self._kt_swa_bt_hwm = hwm
                prev_c = max(hwm[:bs]) if bs > 0 else 0
                if max_seq_pages < prev_c:
                    metadata.block_tables_swa[:bs, max_seq_pages:prev_c].fill_(0)
                for _ri in range(bs):
                    hwm[_ri] = max_seq_pages
                if bs < metadata.block_tables_swa.shape[0]:
                    metadata.block_tables_swa[bs:, :].fill_(0)
            else:
                metadata.block_tables_swa[:bs, :max_seq_pages].copy_(
                    self.full_to_swa_index_mapping[
                        self.req_to_token[req_pool_indices[:bs], :max_len]
                    ][:, :: self.page_size]
                    // self.page_size
                )
                metadata.block_tables_swa[:bs, max_seq_pages:].fill_(0)
                metadata.block_tables_swa[bs:, :].fill_(0)

            # Update SWA mask: True = masked out (don't attend), False = attend
            if not fast_meta or getattr(self, "use_graph_swa_mask", True):
                seq_lens_int = seq_lens[:bs].int()
                starts = torch.clamp(seq_lens_int - self.sliding_window_size, min=0)
                indices = self.graph_metadata["swa_indices"]
                start_exp = starts.unsqueeze(1)
                seq_exp = seq_lens_int.unsqueeze(1)
                mask = (indices.unsqueeze(0) < start_exp) | (
                    indices.unsqueeze(0) >= seq_exp
                )
                metadata.swa_mask[:bs, 0, :].copy_(mask)
                metadata.swa_mask[bs:, :, :].fill_(True)

        if not (fast_meta and self.is_hybrid_swa and getattr(self, "_dsv4_skip_full_block_tables", False)):
            metadata.block_tables[:bs, :max_seq_pages].copy_(
                self.req_to_token[req_pool_indices[:bs], 0 : max_len : self.page_size]
                // self.page_size
            )
            if fast_meta:
                hwm_f = getattr(self, "_kt_full_bt_hwm", None)
                if hwm_f is None:
                    hwm_f = [self.graph_metadata["block_tables"].shape[1]] * self.graph_metadata["block_tables"].shape[0]
                    self._kt_full_bt_hwm = hwm_f
                prev_f = max(hwm_f[:bs]) if bs > 0 else 0
                if max_seq_pages < prev_f:
                    metadata.block_tables[:bs, max_seq_pages:prev_f].fill_(0)
                for _ri in range(bs):
                    hwm_f[_ri] = max_seq_pages
                if bs < metadata.block_tables.shape[0]:
                    metadata.block_tables[bs:, :].fill_(0)
            else:
                metadata.block_tables[:bs, max_seq_pages:].fill_(0)
                metadata.block_tables[bs:, :].fill_(0)"""

    txt = once(txt, old_block, new_block)
    p.write_text(txt, encoding='utf-8')


def patch_ascend_dsv4_backend(p: Path):
    txt = p.read_text(encoding='utf-8')
    if '_kt_fast_meta_enabled' in txt:
        print('[FAST-META] ascend_dsv4_backend.py already patched', flush=True)
        return

    # 1. Import os + init flags in DeepseekV4AscendAttnBackend.__init__
    txt = once(
        txt,
        'import logging\nimport math\n',
        'import logging\nimport math\nimport os\n',
    )
    txt = once(
        txt,
        '        self.use_graph_swa_mask = False\n',
        '        self.use_graph_swa_mask = False\n'
        '        self._kt_fast_meta_enabled = os.environ.get("KT_DSV4_FAST_GRAPH_META", "0") == "1"\n'
        '        self._dsv4_skip_full_block_tables = self._kt_fast_meta_enabled\n'
        '        self._kt_2d_hwm: dict[int, list[int]] = {}\n'
        '        self._kt_pos_cmp_dirty: set[int] = set()\n',
    )

    # 2. Fix 128x over-indexing in _compute_compress_locs
    txt = once(
        txt,
        """            state_slots_2d = state_table[req_pool_64, : n_pages * self.page_size]
            state_page_2d = (state_slots_2d[:, :: self.page_size] // self.page_size).to(
                torch.int32
            )""",
        """            if self._kt_fast_meta_enabled:
                state_slots_2d = state_table[req_pool_64, 0 : n_pages * self.page_size : self.page_size]
                state_page_2d = (state_slots_2d // self.page_size).to(torch.int32)
            else:
                state_slots_2d = state_table[req_pool_64, : n_pages * self.page_size]
                state_page_2d = (state_slots_2d[:, :: self.page_size] // self.page_size).to(
                    torch.int32
                )""",
    )
    txt = once(
        txt,
        """            slots = c_table[req_pool_64, :n_c_tokens]
            c_page_table = (slots[:, :: self.page_size] // self.page_size).to(
                torch.int32
            )""",
        """            if self._kt_fast_meta_enabled:
                slots = c_table[req_pool_64, 0 : n_c_tokens : self.page_size]
                c_page_table = (slots // self.page_size).to(torch.int32)
            else:
                slots = c_table[req_pool_64, :n_c_tokens]
                c_page_table = (slots[:, :: self.page_size] // self.page_size).to(
                    torch.int32
                )""",
    )

    # 3. Cache _actual_q_pa once in _init_dsv4_graph_metadata
    txt = once(
        txt,
        """        metadata.actual_seq_lengths_q_pa = torch.arange(
            0,
            bs * tokens_per_req + tokens_per_req,
            tokens_per_req,
            dtype=torch.int32,
            device=device,
        )""",
        """        metadata.actual_seq_lengths_q_pa = torch.arange(
            0,
            bs * tokens_per_req + tokens_per_req,
            tokens_per_req,
            dtype=torch.int32,
            device=device,
        )
        metadata._kt_actual_q_pa = metadata.actual_seq_lengths_q_pa[1:].clone()""",
    )

    # 4. Per-row HWM tail fill in _copy_2d_with_tail + fast copy helper
    txt = once(
        txt,
        """    @staticmethod
    def _copy_2d_with_tail(dst: torch.Tensor, src: torch.Tensor, val: int) -> None:
        # Graph replay metadata buffers are sliced to the active bs; only the
        # page-column tail needs the sentinel refresh.
        r, c = src.shape
        dst[:r, :c].copy_(src)
        if c < dst.shape[1]:
            dst[:, c:].fill_(val)""",
        """    def _copy_2d_with_tail(self, dst: torch.Tensor, src: torch.Tensor, val: int) -> None:
        # Graph replay metadata buffers are sliced to the active bs; only the
        # page-column tail needs the sentinel refresh.
        r, c = src.shape
        if c > 0:
            dst[:r, :c].copy_(src)
        if not self._kt_fast_meta_enabled:
            if c < dst.shape[1]:
                dst[:, c:].fill_(val)
            return
        key = dst.data_ptr()
        hwm = self._kt_2d_hwm.get(key)
        if hwm is None or len(hwm) < dst.shape[0]:
            # Backing buffers were pre-initialized with `val` in _init_dsv4_graph_buffers.
            max_rows = max(dst.shape[0], self.graph_metadata["swa_page_table"].shape[0])
            hwm = [0] * max_rows
            self._kt_2d_hwm[key] = hwm
        prev_c = max(hwm[:r]) if r > 0 else 0
        if c < prev_c:
            dst[:r, c:prev_c].fill_(val)
        for _ri in range(r):
            hwm[_ri] = c
        if r < dst.shape[0]:
            rem_prev = max(hwm[r : dst.shape[0]])
            if rem_prev > 0:
                dst[r:, :rem_prev].fill_(val)
                for _ri in range(r, dst.shape[0]):
                    hwm[_ri] = 0""",
    )

    # 5. Reuse translated swa_loc in _refresh_graph_swa_metadata_direct + fast _refresh_graph_kernel_metadata + _apply_dsv4_graph_metadata
    txt = once(
        txt,
        """    def _refresh_graph_swa_metadata_direct(self, ctx) -> None:
        fm = ctx.fm
        swa_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(
            ctx.forward_batch.out_cache_loc
        ).to(torch.int64)
        self._copy_1d_with_zero_tail(fm.swa_loc, swa_loc)""",
        """    def _refresh_graph_swa_metadata_direct(self, ctx) -> None:
        fm = ctx.fm
        if (
            self._kt_fast_meta_enabled
            and self.use_sliding_window_kv_pool
            and hasattr(self, "swa_out_cache_loc_buf")
            and getattr(self, "_kt_swa_loc_last_n", None) == ctx.forward_batch.out_cache_loc.shape[0]
        ):
            n = self._kt_swa_loc_last_n
            if n > 0:
                fm.swa_loc[:n].copy_(self.swa_out_cache_loc_buf[:n])
            if n < fm.swa_loc.shape[0]:
                fm.swa_loc[n:].fill_(0)
        else:
            swa_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                ctx.forward_batch.out_cache_loc
            ).to(torch.int64)
            self._copy_1d_with_zero_tail(fm.swa_loc, swa_loc)""",
    )

    txt = once(
        txt,
        """    def _refresh_graph_kernel_metadata(self, ctx) -> None:
        fm = ctx.fm
        kernel_metadata_new = self._kernel_metadata_from_parts(
            bs=ctx.bs,
            actual_seq_lengths_q_pa=fm.actual_seq_lengths_q_pa,
            actual_seq_lengths_kv=fm.actual_seq_lengths_kv,
            block_tables=fm.block_tables,
            max_seqlen_q=ctx.tokens_per_bs,
            is_nextn=False,
        )
        for key in (
            "c1a_metadata",
            "c4a_metadata",
            "c128a_metadata",
            "li_quant_metadata",
        ):
            if key in kernel_metadata_new:
                fm.kernel_metadata[key].copy_(kernel_metadata_new[key])
        fm.c4_topk_indices.fill_(-1)""",
        """    def _refresh_graph_kernel_metadata(self, ctx) -> None:
        fm = ctx.fm
        kernel_metadata_new = self._kernel_metadata_from_parts(
            bs=ctx.bs,
            actual_seq_lengths_q_pa=fm.actual_seq_lengths_q_pa,
            actual_seq_lengths_kv=fm.actual_seq_lengths_kv,
            block_tables=fm.block_tables,
            max_seqlen_q=ctx.tokens_per_bs,
            is_nextn=False,
            cached_actual_q=getattr(fm, "_kt_actual_q_pa", None) if self._kt_fast_meta_enabled else None,
        )
        for key in (
            "c1a_metadata",
            "c4a_metadata",
            "c128a_metadata",
            "li_quant_metadata",
        ):
            if key in kernel_metadata_new:
                fm.kernel_metadata[key].copy_(kernel_metadata_new[key])
        if not self._kt_fast_meta_enabled or self._dsv4_has_c4:
            fm.c4_topk_indices.fill_(-1)""",
    )

    txt = once(
        txt,
        """    def _apply_dsv4_graph_metadata(self, forward_batch: ForwardBatch) -> None:
        ctx = self._build_dsv4_graph_replay_ctx(forward_batch)

        self._refresh_graph_seq_metadata(ctx)
        self._refresh_graph_compress_page_tables_direct(ctx)

        if ctx.graph_mode.is_decode():
            self._refresh_graph_decode_compress_1d_direct(ctx)
        elif ctx.graph_mode.is_target_verify():
            if ctx.is_idle_replay and ctx.has_compress:
                self._clear_graph_target_verify_metadata(ctx)
            elif ctx.active_target_verify:
                self._refresh_graph_target_verify_compress_1d_direct(ctx)

        self._refresh_graph_swa_metadata_direct(ctx)
        self._refresh_graph_kernel_metadata(ctx)

        self.forward_metadata = ctx.fm""",
        """    def _apply_dsv4_graph_metadata(self, forward_batch: ForwardBatch) -> None:
        ctx = self._build_dsv4_graph_replay_ctx(forward_batch)

        self._refresh_graph_seq_metadata(ctx)
        if not self._kt_fast_meta_enabled or ctx.has_compress:
            self._refresh_graph_compress_page_tables_direct(ctx)

        if ctx.graph_mode.is_decode():
            if not self._kt_fast_meta_enabled or ctx.has_compress:
                self._refresh_graph_decode_compress_1d_direct(ctx)
        elif ctx.graph_mode.is_target_verify():
            if ctx.is_idle_replay and ctx.has_compress:
                self._clear_graph_target_verify_metadata(ctx)
            elif ctx.active_target_verify:
                self._refresh_graph_target_verify_compress_1d_direct(ctx)

        self._refresh_graph_swa_metadata_direct(ctx)
        self._refresh_graph_kernel_metadata(ctx)

        self.forward_metadata = ctx.fm""",
    )

    # 6. Accept cached_actual_q in _kernel_metadata_from_parts
    txt = once(
        txt,
        """        max_seqlen_q: int,
        is_nextn: bool,
    ) -> dict:""",
        """        max_seqlen_q: int,
        is_nextn: bool,
        cached_actual_q: Optional[torch.Tensor] = None,
    ) -> dict:""",
    )
    txt = once(
        txt,
        """            if actual_seq_lengths_q_pa is not None:
                # the indexer metadata op wants a fresh contiguous tensor without the leading 0
                actual_q = actual_seq_lengths_q_pa[1:].clone()
            else:
                actual_q = actual_seq_lengths_kv""",
        """            if cached_actual_q is not None:
                actual_q = cached_actual_q
            elif actual_seq_lengths_q_pa is not None:
                # the indexer metadata op wants a fresh contiguous tensor without the leading 0
                actual_q = actual_seq_lengths_q_pa[1:].clone()
            else:
                actual_q = actual_seq_lengths_kv""",
    )

    # 7. Dirty-tracking in _fill_verify_positions_cmp_padding_one to skip zero_() on clean buffers (97.7% of c128!)
    txt = once(
        txt,
        """    def _fill_verify_positions_cmp_padding_one(
        self,
        positions: torch.Tensor,
        dst: torch.Tensor,
        ratio: int,
        seq_lens_cpu: torch.Tensor,
        n_draft: Optional[int] = None,
    ) -> None:
        dst.zero_()
        if ratio not in self._dsv4_compress_ratios or positions.numel() == 0:
            return

        if n_draft is None:
            n_draft = self.speculative_num_draft_tokens
        n_draft = int(n_draft)
        request_num = positions.shape[0] // n_draft
        if request_num == 0:
            return
        seq_lens_cpu = seq_lens_cpu[:request_num]
        if seq_lens_cpu.device.type != "cpu":
            seq_lens_cpu = seq_lens_cpu.cpu()

        start_positions = seq_lens_cpu - n_draft + 1
        abs_positions = start_positions.view(-1, 1) + torch.arange(
            n_draft, dtype=start_positions.dtype
        ).view(1, -1)
        boundary_mask = abs_positions % ratio == 0
        indices = torch.nonzero(boundary_mask.flatten(), as_tuple=False).flatten()

        if indices.numel() == 0:
            return
        # This tiny H2D copy runs on the verify metadata path. Keep it blocking:
        # on NPU, a non-blocking copy from a short-lived pinned CPU tensor can
        # surface later as an unrelated CopyKernel stream failure.
        indices = indices[: dst.numel()].to(device=positions.device)
        dst[: indices.numel()].copy_(torch.gather(positions, 0, indices))""",
        """    def _fill_verify_positions_cmp_padding_one(
        self,
        positions: torch.Tensor,
        dst: torch.Tensor,
        ratio: int,
        seq_lens_cpu: torch.Tensor,
        n_draft: Optional[int] = None,
    ) -> None:
        if not self._kt_fast_meta_enabled:
            dst.zero_()
        if ratio not in self._dsv4_compress_ratios or positions.numel() == 0:
            if self._kt_fast_meta_enabled and dst.data_ptr() in self._kt_pos_cmp_dirty:
                dst.zero_()
                self._kt_pos_cmp_dirty.discard(dst.data_ptr())
            return

        if n_draft is None:
            n_draft = self.speculative_num_draft_tokens
        n_draft = int(n_draft)
        request_num = positions.shape[0] // n_draft
        if request_num == 0:
            if self._kt_fast_meta_enabled and dst.data_ptr() in self._kt_pos_cmp_dirty:
                dst.zero_()
                self._kt_pos_cmp_dirty.discard(dst.data_ptr())
            return
        seq_lens_cpu = seq_lens_cpu[:request_num]
        if seq_lens_cpu.device.type != "cpu":
            seq_lens_cpu = seq_lens_cpu.cpu()

        start_positions = seq_lens_cpu - n_draft + 1
        abs_positions = start_positions.view(-1, 1) + torch.arange(
            n_draft, dtype=start_positions.dtype
        ).view(1, -1)
        boundary_mask = abs_positions % ratio == 0
        indices = torch.nonzero(boundary_mask.flatten(), as_tuple=False).flatten()

        if indices.numel() == 0:
            if self._kt_fast_meta_enabled and dst.data_ptr() in self._kt_pos_cmp_dirty:
                dst.zero_()
                self._kt_pos_cmp_dirty.discard(dst.data_ptr())
            return
        if self._kt_fast_meta_enabled:
            if dst.data_ptr() in self._kt_pos_cmp_dirty:
                dst.zero_()
            self._kt_pos_cmp_dirty.add(dst.data_ptr())
        # This tiny H2D copy runs on the verify metadata path. Keep it blocking:
        # on NPU, a non-blocking copy from a short-lived pinned CPU tensor can
        # surface later as an unrelated CopyKernel stream failure.
        indices = indices[: dst.numel()].to(device=positions.device)
        dst[: indices.numel()].copy_(torch.gather(positions, 0, indices))""",
    )

    # 8. KILL both dead cumsum + aclnnNonzeroV2 syncs in DeepseekV4AscendMultiStepDraftBackend._step_out_cache_loc_dsv4!
    txt = once(
        txt,
        """        return DSV4OutCacheLoc(
            out_full_loc=full_steps[step_id],
            out_swa_loc=swa_steps[step_id],
            out_c4_loc=step_compress(bundle.out_c4_loc, 4),
            out_c128_loc=step_compress(bundle.out_c128_loc, 128),
            out_c4_state_loc=step_state(bundle.out_c4_state_loc),
            out_c128_state_loc=step_state(bundle.out_c128_state_loc),
        )""",
        """        ab = self.attn_backends[step_id]
        if getattr(ab, "_kt_fast_meta_enabled", False) and not ab._dsv4_has_c4 and not ab._dsv4_has_c128:
            return DSV4OutCacheLoc(
                out_full_loc=full_steps[step_id],
                out_swa_loc=swa_steps[step_id],
                out_c4_loc=None,
                out_c128_loc=None,
                out_c4_state_loc=None,
                out_c128_state_loc=None,
            )
        return DSV4OutCacheLoc(
            out_full_loc=full_steps[step_id],
            out_swa_loc=swa_steps[step_id],
            out_c4_loc=step_compress(bundle.out_c4_loc, 4) if (not getattr(ab, "_kt_fast_meta_enabled", False) or ab._dsv4_has_c4) else None,
            out_c128_loc=step_compress(bundle.out_c128_loc, 128) if (not getattr(ab, "_kt_fast_meta_enabled", False) or ab._dsv4_has_c128) else None,
            out_c4_state_loc=step_state(bundle.out_c4_state_loc) if (not getattr(ab, "_kt_fast_meta_enabled", False) or ab._dsv4_has_c4) else None,
            out_c128_state_loc=step_state(bundle.out_c128_state_loc) if (not getattr(ab, "_kt_fast_meta_enabled", False) or ab._dsv4_has_c128) else None,
        )""",
    )

    p.write_text(txt, encoding='utf-8')


def main():
    sglang_dir = Path(sys.argv[1])
    ab_p = sglang_dir / 'python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py'
    dsv4_p = sglang_dir / 'python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py'
    patch_ascend_backend(ab_p)
    patch_ascend_dsv4_backend(dsv4_p)
    res = {
        'ascend_backend.py': sha256_file(ab_p),
        'ascend_dsv4_backend.py': sha256_file(dsv4_p),
    }
    print(f'[PATCH FAST-META OK] {json.dumps(res)}', flush=True)


if __name__ == '__main__':
    main()
