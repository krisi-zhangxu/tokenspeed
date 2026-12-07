# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Retained serving contract: batched prepare, public verify, gathered endpoints,
batched commit."""

from dataclasses import replace

import pytest
import torch
from kda_retained_reference import (
    make_qkv_ring,
    prepare_history,
    retained_slot_state,
    snapshot,
)
from tokenspeed_kernel.numerics.torch.attention.kda import kda_delta_rule_steps
from tokenspeed_kernel.ops.attention import kda
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile, assert_warmup_covers

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _history(heads=2, capacity=8, dim=128, values=128):
    # Deliberately interleaved views: no slot/record axis is contiguous.
    shape = (3, heads, capacity, dim * 2)
    correction_shape = (3, heads, capacity, values * 2)
    correction = (
        torch.randn(correction_shape, device="cuda", dtype=torch.float32) * 0.03
    )[..., ::2]
    key = (torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03)[..., ::2]
    decay = (torch.rand(shape, device="cuda", dtype=torch.float32) * 0.2 + 0.7)[
        ..., ::2
    ]
    # One strided accepted count per request slot, beside its ring state.
    length = torch.zeros(3, 7, device="cuda", dtype=torch.int32)[:, 2:3]
    live = torch.tensor([3, 4, 5, 0], device="cuda", dtype=torch.int32)
    slots = torch.tensor([2, -1, 0, -1, 1, -1, -1, -1], device="cuda")[::2]
    return kda.KdaRetainedHistory(correction, key, decay, length, live, slots)


def _endpoint(base, history, slot, count):
    state = base.clone()
    for token in range(count):
        state = (
            state * history.decay[slot, :, token, None, :]
            + history.correction[slot, :, token, :, None]
            * history.key[slot, :, token, None, :]
        )
    return state


def _reference_tokens(running, taps, raw, weights, gate, beta, begin, end):
    """Verify tokens [begin, end) of one request from ``running`` and its taps.

    Two heads of dim 128, gate bound -5. Returns the per-token outputs,
    corrections, keys and decays as [tokens, heads, dim] and the final state.
    """
    qs, keys, values, decays, betas = [], [], [], [], []
    for token in range(begin, end):
        window_taps = torch.cat([taps, raw[token, :, None].float()], dim=-1)
        convolved = (
            torch.nn.functional.silu((window_taps * weights.float()).sum(-1))
            .to(raw.dtype)
            .float()
        )
        taps = window_taps[:, 1:]
        q, key, value = (x.reshape(2, 128) for x in convolved.chunk(3))
        qs.append(q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) / (128**0.5))
        keys.append(key / torch.sqrt(key.square().sum(-1, keepdim=True) + 1e-6))
        values.append(value)
        decays.append((-5.0 * torch.sigmoid(gate[token].float().view(2, 128))).exp())
        betas.append(torch.sigmoid(beta[token].float()))
    keys, decays = torch.stack(keys), torch.stack(decays)
    outputs, states, corrections = kda_delta_rule_steps(
        torch.stack(qs), keys, torch.stack(values), decays, torch.stack(betas), running
    )
    return outputs, corrections, keys, decays, states[-1]


def _ring(slots, window, channels, *, dtype=torch.bfloat16):
    """Create a padded [slots, window + 3, channels] ring and a tap-slice helper."""
    rows = window + 3
    ring = torch.randn(slots + 1, rows, channels + 5, device="cuda").to(dtype)[
        1:, :, :channels
    ]

    def taps(slot, state):
        head = state - 1
        return ring[slot, [(head - 3 + i) % rows for i in range(3)]].T

    return ring, taps


@pytest.mark.parametrize("layout", ["v_major", "k_major"])
def test_materialize_shared_source_and_reset_private_lengths(layout):
    history = _history()
    # The shared checkpoint is dense. Only the third request (slot 1) has
    # pending records.
    history.length[1] = 1
    reads = torch.tensor([1, 1, 2, 0], device="cuda", dtype=torch.int32)
    base = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
    gathered = base[reads.long()].clone()
    gathered[-1].zero_()
    expected = gathered.clone()
    expected[2] = _endpoint(gathered[2], history, 1, 1)
    if layout == "k_major":
        gathered = gathered.transpose(-1, -2).contiguous()
        expected = expected.transpose(-1, -2)
    # Rows own slots 2, 0, 1 and -1 and live pages 3, 4, 5 and 0. Slot 2's
    # ring wraps (its next input goes to row 1), slot 0's is not seeded and
    # slot 1's holds the window before row 5: the gather copied each source
    # page's taps into its live page, and a seeded ring's window replaces
    # them; the unseeded slot's and the padding row's pages keep theirs.
    ring, taps = _ring(3, 4, 768)
    conv = torch.randn(8, 768, 3, device="cuda").to(torch.bfloat16)
    expected_conv = conv.clone()
    expected_conv[3] = taps(2, 2)
    expected_conv[5] = taps(1, 6)
    retained_slot_state(history)[:, 1] = torch.tensor([0, 6, 2], device="cuda")
    before = [
        x.clone()
        for x in (
            base,
            history.correction,
            history.key,
            history.decay,
            retained_slot_state(history),
            ring,
        )
    ]
    kda.kda_materialize_retained_state(
        gathered,
        history=history,
        source_indices=reads,
        recurrent_layout=layout,
        conv_pool=conv,
        qkv_ring=ring,
        retained_slot_state=retained_slot_state(history),
    )
    torch.testing.assert_close(gathered, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
    for value, original in zip(
        (
            base,
            history.correction,
            history.key,
            history.decay,
            retained_slot_state(history),
            ring,
        ),
        before,
    ):
        torch.testing.assert_close(value, original, atol=0, rtol=0)
    state = retained_slot_state(history)
    state.copy_(torch.tensor([[5, 2], [6, 3], [7, 4]], device="cuda"))
    # Rows own slots 2, 0, 1 and -1. A nonpositive page keeps slot 0's count
    # and ring state, and a page past the pool keeps slot 1's, as
    # materialization skips both rows; the invalid slot is ignored.
    pages = torch.tensor([3, 0, 5, 4], device="cuda", dtype=torch.int32)
    kda.kda_reset_retained_length(
        state,
        write_indices=pages,
        record_slots=history.record_slots,
        page_count=5,
    )
    assert state.tolist() == [[5, 2], [6, 3], [0, 0]]
    kda.kda_reset_retained_length(
        state,
        write_indices=pages,
        record_slots=history.record_slots,
        page_count=6,
    )
    assert state.tolist() == [[5, 2], [0, 0], [0, 0]]


def _resolve_fold():
    kernel = kda.resolve_kda_batched_retained_materialize(
        torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
    )
    assert kernel is not None
    return kernel


def _fold_descriptor_row(pages, state_ptr, state_strides, *, qkv_ring=None, conv=None):
    """One layer's descriptor row; ring and conv columns stay zero when omitted."""
    row = [0] * kda.KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS
    if qkv_ring is not None and conv is not None:
        row[0] = qkv_ring.data_ptr()
        row[1] = conv.data_ptr()
        row[3] = qkv_ring.stride(1)
        row[4:7] = conv.stride()
        row[12] = qkv_ring.stride(0)
    row[2] = pages
    row[7:12] = state_ptr, *state_strides
    return row


def _fold_descriptors(states, *, qkv_rings=None, convs=None):
    """The descriptor table of a batched fold over v-major states, one per layer."""
    qkv_rings = [None] * len(states) if qkv_rings is None else qkv_rings
    convs = [None] * len(states) if convs is None else convs
    rows = [
        _fold_descriptor_row(x.shape[0], x.data_ptr(), x.stride(), qkv_ring=r, conv=c)
        for x, r, c in zip(states, qkv_rings, convs, strict=True)
    ]
    return torch.tensor(rows, dtype=torch.uint64, device="cuda")


def _fold_records(slots, layers, *, scale, decay=None):
    """FP32 (correction, key, decay) records [slots, layers, 2, 16, 128].

    Decays lie in [0.5, 0.9), or all equal ``decay`` when it is given.
    """
    shape = (slots, layers, 2, 16, 128)
    correction, key = (
        torch.randn(shape, device="cuda", dtype=torch.float32) * scale for _ in range(2)
    )
    if decay is None:
        decays = torch.rand(shape, device="cuda", dtype=torch.float32) * 0.4 + 0.5
    else:
        decays = torch.full(shape, decay, device="cuda", dtype=torch.float32)
    return correction, key, decays


def _launch_fold(
    descriptors,
    groups,
    group_starts,
    pages,
    record_slots,
    records,
    state_rows,
    *,
    draft_token_num=4,
    conv_state_dtype=torch.bfloat16,
    state_dtype=torch.float32,
):
    """Run one batched fold over INT32 CSR routing lists."""
    slots, _, heads, capacity, dim = records[0].shape

    def vector(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    _resolve_fold()(
        descriptors=descriptors,
        group_indices=vector(groups),
        group_starts=vector(group_starts),
        pages=vector(pages),
        record_slots=vector(record_slots),
        max_group_rows=max(b - a for a, b in zip(group_starts, group_starts[1:])),
        record_slot_count=slots,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        retained_slot_state=state_rows,
        draft_token_num=draft_token_num,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_state_dtype=conv_state_dtype,
        recurrent_state_dtype=state_dtype,
    )


def _fold_page_args(
    state, history, pages, *, qkv_ring=None, conv=None, draft_token_num=1
):
    """One-layer batched fold of history's slots into pages of a v-major state."""
    _, heads, capacity, dim = history.key.shape
    return dict(
        descriptors=_fold_descriptors(
            [state],
            qkv_rings=None if qkv_ring is None else [qkv_ring],
            convs=None if conv is None else [conv],
        ),
        group_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
        group_starts=torch.tensor([0, pages.numel()], dtype=torch.int32, device="cuda"),
        pages=pages,
        record_slots=history.record_slots,
        max_group_rows=pages.numel(),
        record_slot_count=history.length.shape[0],
        retained_correction=history.correction.unsqueeze(1),
        retained_key=history.key.unsqueeze(1),
        retained_decay=history.decay.unsqueeze(1),
        retained_slot_state=retained_slot_state(history),
        draft_token_num=draft_token_num,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_state_dtype=torch.bfloat16 if conv is None else conv.dtype,
        recurrent_state_dtype=state.dtype,
    )


def test_materialize_private_pages_uses_request_slots_and_keeps_counts():
    history = _history()
    pages = torch.tensor([3, 4, 5, 6], device="cuda", dtype=torch.int32)
    history = kda.KdaRetainedHistory(
        history.correction,
        history.key,
        history.decay,
        history.length,
        pages,
        history.record_slots,
    )
    # Rows own slots 2, 0, 1 and -1; the invalid slot's row is skipped.
    history.length[:, 0] = torch.tensor([1, 0, 3], device="cuda")
    state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
    expected = state.clone()
    expected[3] = _endpoint(state[3], history, 2, 3)
    expected[4] = _endpoint(state[4], history, 0, 1)
    # Slot 1 (page 5) holds no record but a seeded ring: its window still
    # goes into its page. Slot 0's ring is not seeded, so page 4 keeps its
    # taps while its record folds; slot 2's head is row 3.
    ring, taps = _ring(3, 1, 768, dtype=torch.float16)
    conv = torch.randn(8, 768, 3, device="cuda").to(torch.float16)
    expected_conv = conv.clone()
    expected_conv[3] = taps(2, 4)
    expected_conv[5] = taps(1, 2)
    retained_slot_state(history)[:, 1] = torch.tensor([0, 2, 4], device="cuda")
    _resolve_fold()(
        **_fold_page_args(
            state, history, pages, qkv_ring=ring, conv=conv, draft_token_num=1
        )
    )
    torch.testing.assert_close(state, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
    # Every layer folds from the counts and ring states its request shares,
    # so a fold keeps them; one reset after the last layer clears both.
    assert retained_slot_state(history).tolist() == [[1, 0], [0, 2], [3, 4]]
    kda.kda_reset_retained_length(
        retained_slot_state(history),
        write_indices=pages,
        record_slots=history.record_slots,
        page_count=state.shape[0],
    )
    assert retained_slot_state(history).tolist() == [[0, 0], [0, 0], [0, 0]]


@pytest.mark.parametrize("layout", ["v_major", "k_major"])
def test_materialize_rectangular_rows_use_request_slots_and_keep_counts(layout):
    history = _history(dim=19, values=37)
    sources = torch.tensor([3, 4, 5, 6], device="cuda", dtype=torch.int32)
    # Rows own slots 2, 0, 1 and -1; the invalid slot's row is skipped.
    history.length[:, 0] = torch.tensor([1, 0, 3], device="cuda")
    gathered = torch.randn(4, 2, 37, 19, device="cuda", dtype=torch.float32)
    expected = gathered.clone()
    expected[0] = _endpoint(gathered[0], history, 2, 3)
    expected[1] = _endpoint(gathered[1], history, 0, 1)
    if layout == "k_major":
        gathered = gathered.transpose(-1, -2).contiguous()
        expected = expected.transpose(-1, -2)
    channels = 2 * (19 + 19 + 37)
    conv_pool = torch.zeros(8, channels, 3, device="cuda", dtype=torch.bfloat16)
    qkv_ring = torch.zeros(3, 4, channels, device="cuda", dtype=torch.bfloat16)
    kda.kda_materialize_retained_state(
        gathered,
        history=history,
        source_indices=sources,
        recurrent_layout=layout,
        conv_pool=conv_pool,
        qkv_ring=qkv_ring,
        retained_slot_state=retained_slot_state(history),
    )
    torch.testing.assert_close(gathered, expected, atol=2e-6, rtol=2e-6)
    assert history.length[:, 0].tolist() == [1, 0, 3]
    kda.kda_reset_retained_length(
        retained_slot_state(history),
        write_indices=sources,
        record_slots=history.record_slots,
        page_count=8,
    )
    assert history.length[:, 0].tolist() == [0, 0, 0]


def _fold(base, records, slot, layer, count):
    """Apply a slot's first ``count`` records of one layer to a dense state."""
    correction, key, decay = (field[slot, layer] for field in records)
    state = base.float().clone()
    for token in range(count):
        state = (
            state * decay[:, token, None, :]
            + correction[:, token, :, None] * key[:, token, None, :]
        )
    return state


def _commit_case(
    window,
    *,
    stopped_slots=(),
    state_dtype=torch.float32,
    request_slots=(1, 3, 0, -1),
    request_slot_dtype=torch.int32,
):
    """Build a 3-layer, 2-group retained commit test case with 3 active rows and 1 padding row."""
    heads, dim, channels, layers, capacity = 2, 128, 768, 3, 8
    reads = torch.tensor(
        [[1, 1, 2, 0], [5, 1, 2, -1]], device="cuda", dtype=torch.int32
    )
    writes = torch.tensor(
        [[3, 4, 2, 0], [3, 4, 2, 0]], device="cuda", dtype=torch.int32
    )
    groups = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int32)
    starts = torch.tensor(
        [
            0,
            window,
            window + max(1, window - 1),
            2 * window + max(1, window - 1),
            2 * window + max(1, window - 1),
        ],
        device="cuda",
        dtype=torch.int32,
    )
    accepted = torch.tensor(
        [1, max(1, window - 1), window, 1], device="cuda", dtype=torch.int32
    )
    record_slots = torch.tensor([1, 3, 0, -1], device="cuda", dtype=torch.int64)
    # FP32 records per request slot and layer; no axis is contiguous.
    shape = (4, layers + 1, heads, capacity, dim * 2)
    records = tuple(
        field[:, :layers, ..., ::2]
        for field in (
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.rand(shape, device="cuda", dtype=torch.float32) * 0.2 + 0.7,
        )
    )
    # One more flag than record slots; slot 2 ends without a row here.
    request_stopped = torch.zeros(5, device="cuda", dtype=torch.bool)
    request_stopped[list(stopped_slots)] = True
    # A row's request ended when its request slot's flag is set.
    ended = [0 <= slot < 5 and slot in stopped_slots for slot in request_slots]
    # Strided counts and ring states the layers share; slot 2 has no row.
    replay = torch.full((4, 5), 2, device="cuda", dtype=torch.int32)[:, 1:3]
    replay[:, 1] = 5
    replay[2] = torch.tensor([7, 6])
    qkv_ring_rows = window + 3
    # Each row's verify started its window at this ring row; row 3 is padding.
    qkv_ring_heads = [(window + 3 * row) % qkv_ring_rows for row in range(4)]
    snapshot_rows = torch.tensor(
        [[2, head] for head in qkv_ring_heads], device="cuda", dtype=torch.int32
    )
    expected_replay = replay.clone()
    for row in range(3):
        slot, take = int(record_slots[row]), int(accepted[row])
        expected_replay[slot] = (
            torch.tensor([0, 0])
            if ended[row]
            else torch.tensor(
                [2 + take, (qkv_ring_heads[row] + take) % qkv_ring_rows + 1]
            )
        )
    originals, convs, states, descriptors = [], [], [], []
    expected_convs, expected_states = [], []
    for layer in range(layers):
        pages = 7 + layer
        qkv = torch.randn(
            int(starts[-1]), channels + layer * 4, device="cuda", dtype=torch.bfloat16
        )[:, :channels]
        conv = torch.randn(
            pages, channels + layer * 3, 8, device="cuda", dtype=torch.float32
        )[:, :channels, 1:7:2]
        # The verify read each row's taps from its slot's ring rows
        # (head - 3 + i) mod (window + 3) and wrote its raw candidates to
        # rows (head + t) mod (window + 3), in the convolution state's dtype;
        # the ring rows and slots are padded.
        ring = torch.full(
            (5, qkv_ring_rows + 1, channels + 2 + layer),
            float("nan"),
            device="cuda",
            dtype=torch.float32,
        )[1:, :qkv_ring_rows, :channels]
        group = int(groups[layer])
        for row in range(3):
            slot, start = int(record_slots[row]), int(starts[row])
            source = int(reads[group, row])
            for tap in range(3):
                ring[slot, (qkv_ring_heads[row] - 3 + tap) % qkv_ring_rows] = conv[
                    source, :, tap
                ]
            for token in range(int(starts[row + 1]) - start):
                ring[slot, (qkv_ring_heads[row] + token) % qkv_ring_rows] = qkv[
                    start + token
                ]
        state = (
            torch.randn(pages, heads + 1, dim, dim, device="cuda", dtype=torch.float32)
            * 0.05
        ).to(state_dtype)[:, :heads]
        expected_conv = conv.clone()
        expected_state = state.to(torch.float32, copy=True)
        for row in range(3):
            if not ended[row]:
                continue
            slot = int(record_slots[row])
            source, target = int(reads[group, row]), int(writes[group, row])
            take, start = int(accepted[row]), int(starts[row])
            expected_conv[target] = torch.cat(
                (conv[source], qkv[start : start + take].float().T), dim=-1
            )[:, -3:]
            expected_state[target] = _fold(
                state[target], records, slot, layer, 2 + take
            )
        descriptors.append(
            [
                ring.data_ptr(),
                conv.data_ptr(),
                pages,
                ring.stride(1),
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                state.data_ptr(),
                *state.stride(),
                ring.stride(0),
            ]
        )
        originals.append(ring)
        convs.append(conv)
        states.append(state)
        expected_convs.append(expected_conv)
        expected_states.append(expected_state.to(state_dtype))
    kwargs = dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        group_indices=groups,
        read_indices=reads,
        write_indices=writes,
        accepted_length=accepted,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=4,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        retained_slot_state=replay,
        prepared_round_state=snapshot_rows,
        # Serving passes the rows' request-pool rows, a contiguous INT32 vector.
        request_slots=torch.tensor(
            request_slots, device="cuda", dtype=request_slot_dtype
        ),
        request_stopped=request_stopped,
        draft_token_num=window,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_width=4,
        conv_state_dtype=torch.float32,
        recurrent_state_dtype=state_dtype,
    )
    expected = (expected_convs, expected_replay, expected_states)
    return kwargs, originals, (convs, replay, states), expected


def _resolve_commit():
    commit = kda.resolve_kda_batched_retained_commit(
        torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
    )
    assert commit is not None
    return commit


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("padded", [False, True])
def test_batched_retained_commit_packed_groups_and_padding(window, padded):
    args, keepalive, actual, expected = _commit_case(window)
    if not padded:
        # Trim the trailing padding row when testing an unpadded batch.
        args["read_indices"] = args["read_indices"][:, :3].contiguous()
        args["write_indices"] = args["write_indices"][:, :3].contiguous()
        args["accepted_length"] = args["accepted_length"][:3].contiguous()
        args["query_start_loc"] = args["query_start_loc"][:4].contiguous()
        args["record_slots"] = args["record_slots"][:3].contiguous()
        args["request_slots"] = args["request_slots"][:3].contiguous()
        args["prepared_round_state"] = args["prepared_round_state"][:3].contiguous()
    states_before = [state.clone() for state in actual[2]]
    convs_before = [conv.clone() for conv in actual[0]]
    _resolve_commit()(**args)
    # No request ended, so the rings keep every request's window and no layer
    # writes a page.
    for value, expected_value, before in zip(actual[0], expected[0], convs_before):
        torch.testing.assert_close(value, expected_value, atol=0, rtol=0)
        torch.testing.assert_close(value, before, atol=0, rtol=0)
    # One count per request: the records its verify read plus its acceptance,
    # and the ring state past its accepted candidates. Slot 2 has no row and
    # keeps both.
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    assert actual[1][:, 0].tolist() == [2 + window, 3, 7, 2 + max(1, window - 1)]
    # Without an ended request the commit writes no dense state.
    for state, before in zip(actual[2], states_before):
        torch.testing.assert_close(state, before, atol=0, rtol=0)


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_commit_folds_ended_requests(window, state_dtype):
    """A request that ended in this forward leaves a dense live page.

    Slots 3 and 0 (rows 1 and 2) ended, so their records through this
    round's acceptance fold into their live pages and their count clears.
    Slot 2 ended earlier and has no row.
    """
    args, keepalive, actual, expected = _commit_case(
        window, stopped_slots=(3, 0, 2), state_dtype=state_dtype
    )
    _resolve_commit()(**args)
    convs, length, states = actual
    expected_convs, expected_length, expected_states = expected
    for conv, expected_conv in zip(convs, expected_convs):
        torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
    torch.testing.assert_close(length, expected_length, atol=0, rtol=0)
    tolerance = (
        dict(atol=2e-6, rtol=2e-6)
        if state_dtype == torch.float32
        else dict(atol=1e-5, rtol=8e-3)
    )
    for state, expected_state in zip(states, expected_states):
        torch.testing.assert_close(state, expected_state, **tolerance)


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_batched_retained_commit_reads_stop_flags_by_request_slot(window, dtype):
    """Stop flags follow request slots; records and counts follow record slots.

    Rows 0-2 hold record slots 1, 3 and 0 and request slots 4, 1 and one
    outside the five flags; request slots 0, 1 and 3 ended. Row 1's request
    ended: its record slot 3's records fold into its live page and that count
    clears. Row 0's request did not end, though its record slot 1 is row 1's
    ended request slot, and row 2's out-of-range request slot reads as not
    ended, though its record slot 0 is an ended request slot: both advance
    their counts and fold nothing. Padding row 3's request slot 3 ended, but
    no layer carries the row. The request slots are a strided view.
    """
    far = 2**32 if dtype == torch.int64 else 2**31 - 1
    tolerance = dict(atol=2e-6, rtol=2e-6)
    for outside in (-1, 5, far):
        args, keepalive, actual, expected = _commit_case(
            window,
            stopped_slots=(0, 1, 3),
            request_slots=(4, 1, outside, 3),
            request_slot_dtype=dtype,
        )
        slots = args["request_slots"]
        args["request_slots"] = torch.stack((slots, slots), 1)[:, 0]
        assert args["request_slots"].stride(0) == 2
        states_before = [state.clone() for state in actual[2]]
        _resolve_commit()(**args)
        convs, length, states = actual
        expected_convs, expected_length, expected_states = expected
        for conv, expected_conv in zip(convs, expected_convs):
            torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
        torch.testing.assert_close(length, expected_length, atol=0, rtol=0)
        assert length[:, 0].tolist() == [2 + window, 3, 7, 0]
        for layer, (state, expected_state) in enumerate(zip(states, expected_states)):
            torch.testing.assert_close(state, expected_state, **tolerance)
            group = int(args["group_indices"][layer])
            # Only row 1's live page changed.
            for row in (0, 2):
                target = int(args["write_indices"][group, row])
                torch.testing.assert_close(
                    state[target], states_before[layer][target], atol=0, rtol=0
                )
            target = int(args["write_indices"][group, 1])
            assert not torch.equal(state[target], states_before[layer][target])


def test_batched_retained_commit_validates_request_slots():
    """A request slot vector of the wrong shape, dtype or device launches
    nothing; one per row of any stride is accepted."""
    args, keepalive, actual, _ = _commit_case(4)
    commit = _resolve_commit()
    length_before = actual[1].clone()
    slots = args["request_slots"]
    for bad, match in (
        (slots[:3], "one record and request slot per request"),
        (slots[None], "one record and request slot per request"),
        (slots.float(), "must be integer tensors"),
        (slots.bool(), "must be integer tensors"),
        (slots.cpu(), "must share a device"),
    ):
        with pytest.raises(ValueError, match=match):
            commit(**dict(args, request_slots=bad))
    torch.testing.assert_close(actual[1], length_before, atol=0, rtol=0)


@pytest.mark.parametrize("count", [-1, 8 - 4 + 1, 8, 9])
def test_a_commit_applies_no_record_of_an_overflowing_count(count):
    """Overflowing counts rely on prepare's fold and apply no stale records in commit."""
    for stopped in ((), (3,)):
        args, keepalive, actual, expected = _commit_case(4, stopped_slots=stopped)
        convs, replay, states = actual
        replay[3, 0] = count
        # The prepare's snapshot applies none of an overflowing count.
        args["prepared_round_state"][1, 0] = 0
        before = [state.clone() for state in states]
        _resolve_commit()(**args)
        take = 3
        assert int(replay[3, 0]) == (0 if stopped else take)
        # The ring's window after the acceptance becomes row 1's live page's
        # convolution state only when its request ended.
        for conv, expected_conv in zip(convs, expected[0]):
            torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
        if stopped:
            for layer, state in enumerate(states):
                target = int(
                    args["write_indices"][int(args["group_indices"][layer]), 1]
                )
                expected_state = _fold(
                    before[layer][target],
                    (
                        args["retained_correction"],
                        args["retained_key"],
                        args["retained_decay"],
                    ),
                    3,
                    layer,
                    take,
                )
                torch.testing.assert_close(
                    state[target], expected_state, atol=2e-6, rtol=2e-6
                )


@pytest.mark.parametrize("stopped", [True, False], ids=["masked_stopped", "padding"])
def test_rows_no_layer_carries_keep_their_count(stopped):
    """Row 1 (slot 3) has invalid pages in every group: a masked overlap row
    whose request ended earlier, or graph padding. No layer carries it, so
    it reports nothing new and its slot keeps its count."""
    args, keepalive, actual, _ = _commit_case(4, stopped_slots=(3,) if stopped else ())
    replay = actual[1]
    args["read_indices"][:, 1] = -1
    args["write_indices"][:, 1] = -1
    _resolve_commit()(**args)
    assert replay[3].tolist() == [2, 5]


@pytest.mark.parametrize(
    "window,far_slot", [(1, False), (4, False), pytest.param(4, True, id="far_slot")]
)
def test_public_retained_verify_keeps_shared_source_and_materializes_endpoint(
    window, far_slot
):
    torch.manual_seed(42)
    history = _history()
    qkv_ring = make_qkv_ring(history, 4, 768, width=window)
    if far_slot:
        # Two request strides fit individually in int32. The last slot's
        # element offset exceeds 2**31, in the records and in the ring. Only
        # the three short rows are touched.
        sources = (history.correction, history.key, history.decay)
        slots, heads, capacity, dim = history.correction.shape
        row_size = heads * capacity * dim
        stride = (1 << 30) + 3 * row_size
        ring_size = (window + 3) * 768
        ring_stride = (1 << 30) + 3 * ring_size
        if torch.cuda.mem_get_info()[0] < 16 << 30:
            pytest.skip("large request-slot offsets need 16 GiB free")
        ring = torch.zeros(
            2 * ring_stride + ring_size, device="cuda", dtype=torch.bfloat16
        )
        qkv_ring = kda.KdaQkvRing(
            ring.as_strided((slots, window + 3, 768), (ring_stride, 768, 1)),
            qkv_ring.heads,
        )
        storage = torch.empty(
            2 * stride + 3 * row_size, device="cuda", dtype=torch.float32
        )
        payload = [
            storage.as_strided(
                (slots, heads, capacity, dim),
                (stride, capacity * dim, dim, 1),
                i * row_size,
            ).copy_(source)
            for i, source in enumerate(sources)
        ]
        history = kda.KdaRetainedHistory(
            *payload, history.length, history.live_state_indices, history.record_slots
        )
        history.record_slots.copy_(torch.tensor([1, 0, 2, -1], device="cuda"))
    # Rows 0 and 1 resume from the shared dense page 1. Row 2 continues its
    # own page 2 with two accepted records in its slot.
    history.length[int(history.record_slots[2])] = 2
    reads = torch.tensor([1, 1, 2, 0], device="cuda", dtype=torch.int32)
    total = 2 * window + max(1, window - 1)
    starts = torch.tensor(
        [0, window, window + max(1, window - 1), total, total],
        device="cuda",
        dtype=torch.int32,
    )
    raw = torch.randn(total, 768, device="cuda", dtype=torch.bfloat16) * 0.2
    conv = torch.randn(8, 768, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    weights = torch.randn(768, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(total, 256, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(total, 2, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(2, device="cuda", dtype=torch.float32)
    bias = torch.zeros(256, device="cuda", dtype=torch.float32)
    state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    saved = state[1].clone()
    records = kda.KdaRetainedRecords(
        history=history,
        qkv_ring=qkv_ring,
        query_start_loc=starts,
    )
    expected_out = torch.empty(total, 2, 128, device="cuda", dtype=torch.float32)
    expected_final = []
    expected_u, expected_key, expected_decay = (
        torch.empty_like(expected_out) for _ in range(3)
    )
    for row, (begin, end) in enumerate(zip(starts[:3].tolist(), starts[1:4].tolist())):
        page = int(reads[row])
        slot = int(history.record_slots[row])
        running = _endpoint(state[page], history, slot, int(history.length[slot]))
        (
            expected_out[begin:end],
            expected_u[begin:end],
            expected_key[begin:end],
            expected_decay[begin:end],
            running,
        ) = _reference_tokens(
            running, conv[page].float(), raw, weights, gate, beta, begin, end
        )
        expected_final.append(running)
    # Every row moves to a private live page, so the prepare copies them all;
    # row 2's two records stay valid on top of its copied base. No ring holds
    # rows yet, so the prepare seeds each from its source page's taps.
    counts = history.length[:, 0].tolist()
    source_2 = state[2].clone()
    prepare_history(
        state,
        history,
        reads,
        starts,
        draft_token_num=window,
        conv=conv,
        qkv_ring=qkv_ring,
    )
    assert snapshot(history, 4)[:3].tolist() == [[0, 3], [0, 3], [2, 3]]
    producer = {}
    # The split producer consumes the same packed boundaries as verification.
    if current_platform().is_nvidia:
        producer["conv_qkv"] = kda.kda_verify_conv_update(
            raw,
            weights,
            reads,
            live_indices=history.live_state_indices,
            qkv_ring=qkv_ring,
            record_slots=history.record_slots,
            page_count=state.shape[0],
            num_heads=2,
            head_dim=128,
            query_start_loc=starts,
            draft_token_num=window,
            bias=None,
            recurrent_layout="v_major",
        )
        records = replace(records, qkv_ring=None)
    out = kda.kda_fused_paged_verify(
        raw,
        weights,
        torch.empty(0, device="cuda", dtype=torch.float32),
        torch.empty(0, device="cuda", dtype=torch.float32),
        beta,
        a,
        bias,
        state_pool=state,
        read_indices=reads,
        num_heads=2,
        head_dim=128,
        draft_token_num=window,
        lower_bound=-5.0,
        recurrent_layout="v_major",
        retained_records=records,
        output_norm=None,
        g_raw=gate,
        **producer,
        override=None,
        solution=None,
    )
    assert out is not None
    # Each request's ring holds its source taps before row 3 and its window's
    # raw rows from row 3; the padding row's slot keeps its ring.
    for row in range(3):
        slot = int(history.record_slots[row])
        begin, end = int(starts[row]), int(starts[row + 1])
        torch.testing.assert_close(
            qkv_ring.rows[slot, :3].T, conv[int(reads[row])], atol=0, rtol=0
        )
        torch.testing.assert_close(
            qkv_ring.rows[slot, 3 : 3 + end - begin], raw[begin:end], atol=0, rtol=0
        )
    assert retained_slot_state(history)[:, 1].tolist() == [0, 0, 0]
    torch.testing.assert_close(state[1], saved, atol=0, rtol=0)
    torch.testing.assert_close(state[3], saved, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(state[4], saved, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(state[5], source_2, atol=0, rtol=0)
    assert history.length[:, 0].tolist() == counts
    torch.testing.assert_close(
        out.reshape(total, 2, 128).float(), expected_out, atol=2e-4, rtol=1e-2
    )
    for row in range(3):
        slot = int(history.record_slots[row])
        begin, end = int(starts[row]), int(starts[row + 1])
        # Candidates follow the records the slot already holds.
        first = counts[slot]
        last = first + end - begin
        torch.testing.assert_close(
            history.correction[slot, :, first:last],
            expected_u[begin:end].transpose(0, 1),
            atol=2e-4,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            history.key[slot, :, first:last],
            expected_key[begin:end].transpose(0, 1),
            atol=1e-3,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            history.decay[slot, :, first:last],
            expected_decay[begin:end].transpose(0, 1),
            atol=1e-6,
            rtol=1e-6,
        )
        history.length[slot] = last
    endpoint = state[history.live_state_indices[:3].long()].clone()
    kda.kda_materialize_retained_state(
        endpoint,
        history=history,
        source_indices=history.live_state_indices[:3],
        recurrent_layout="v_major",
        conv_pool=conv,
        qkv_ring=qkv_ring.rows,
        retained_slot_state=retained_slot_state(history),
    )
    torch.testing.assert_close(
        endpoint, torch.stack(expected_final), atol=2e-4, rtol=1e-2
    )


@pytest.mark.parametrize(
    "window,capacity,count", [(8, 24, 20), (16, 16, 5)], ids=["rows16", "rows0"]
)
def test_a_short_window_folds_the_records_verify_cannot_read(window, capacity, count):
    """Short-window requests fold overflowing records identically to full-window requests."""
    torch.manual_seed(11)
    history = _history(capacity=capacity)
    # Row 0 continues its own page 3 with two tokens; rows 1-3 are empty.
    slot = int(history.record_slots[0])
    history.length[slot] = count
    reads = torch.tensor([3, 0, 0, 0], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 2, 2, 2, 2], device="cuda", dtype=torch.int32)
    raw = torch.randn(2, 768, device="cuda", dtype=torch.bfloat16) * 0.2
    qkv_ring = make_qkv_ring(history, 4, 768, width=window)
    conv = torch.randn(8, 768, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    weights = torch.randn(768, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(2, 2, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    endpoint = _endpoint(state[3], history, slot, count)
    expected_out, *_ = _reference_tokens(
        endpoint, conv[3].float(), raw, weights, gate, beta, 0, 2
    )

    prepare_history(
        state,
        history,
        reads,
        starts,
        draft_token_num=window,
        conv=conv,
        qkv_ring=qkv_ring,
    )
    # The count stays; past capacity - window, the verify applies none of it,
    # as the snapshot says.
    assert int(history.length[slot]) == count
    assert snapshot(history, 4)[0].tolist() == [
        count if count <= capacity - window else 0,
        3,
    ]
    torch.testing.assert_close(state[3], endpoint, atol=2e-6, rtol=2e-5)

    producer = {}
    records = kda.KdaRetainedRecords(
        history=history,
        qkv_ring=qkv_ring,
        query_start_loc=starts,
    )
    if current_platform().is_nvidia:
        producer["conv_qkv"] = kda.kda_verify_conv_update(
            raw,
            weights,
            reads,
            live_indices=history.live_state_indices,
            qkv_ring=qkv_ring,
            record_slots=history.record_slots,
            page_count=state.shape[0],
            num_heads=2,
            head_dim=128,
            query_start_loc=starts,
            draft_token_num=window,
            bias=None,
            recurrent_layout="v_major",
        )
        records = replace(records, qkv_ring=None)
    out = kda.kda_fused_paged_verify(
        raw,
        weights,
        torch.empty(0, device="cuda", dtype=torch.float32),
        torch.empty(0, device="cuda", dtype=torch.float32),
        beta,
        torch.zeros(2, device="cuda", dtype=torch.float32),
        torch.zeros(256, device="cuda", dtype=torch.float32),
        state_pool=state,
        read_indices=reads,
        num_heads=2,
        head_dim=128,
        draft_token_num=window,
        lower_bound=-5.0,
        recurrent_layout="v_major",
        retained_records=records,
        output_norm=None,
        g_raw=gate,
        **producer,
        override=None,
        solution=None,
    )
    assert out is not None
    torch.testing.assert_close(
        out.reshape(2, 2, 128).float(), expected_out, atol=2e-4, rtol=1e-2
    )


def test_packed_verify_convolution_uses_request_boundaries():
    """Split conv producer wraps ring indices per request and honors query_start_loc boundaries."""
    if not current_platform().is_nvidia:
        pytest.skip("NVIDIA split producer; AMD verifies packed convolution in fusion")
    torch.manual_seed(7)
    window, rows = 4, 7
    raw = torch.randn(7, 768, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(768, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    taps = torch.randn(4, 768, 3, device="cuda", dtype=torch.bfloat16)
    reads = torch.tensor([1, 2, 3, 0], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 4, 5, 7, 7], device="cuda", dtype=torch.int32)
    slots = torch.tensor([3, 2, 1, 0], device="cuda", dtype=torch.int64)
    heads = torch.tensor([5, 3, 1, 6], device="cuda", dtype=torch.int32)
    ring = torch.full((4, rows, 768), 9.0, device="cuda", dtype=torch.bfloat16)
    for row in range(3):
        for i in range(3):
            ring[int(slots[row]), (int(heads[row]) - 3 + i) % rows] = taps[row, :, i]
    before = ring.clone()
    expected = torch.empty_like(raw)
    for row, (begin, end) in enumerate(zip(starts[:-1].tolist(), starts[1:].tolist())):
        history = taps[row].float()
        for token in range(begin, end):
            joined = torch.cat([history, raw[token, :, None].float()], dim=-1)
            expected[token] = torch.nn.functional.silu(
                (joined * weights.float()).sum(-1)
            )
            history = joined[:, 1:]
    output = kda.kda_verify_conv_update(
        raw,
        weights,
        reads,
        live_indices=reads,
        qkv_ring=kda.KdaQkvRing(ring, heads),
        record_slots=slots,
        page_count=6,
        num_heads=2,
        head_dim=128,
        draft_token_num=window,
        query_start_loc=starts,
        recurrent_layout="v_major",
        bias=None,
    )
    torch.testing.assert_close(output, expected, atol=0.003, rtol=0.005)
    # Each window's raw rows follow the head, wrapping; nothing else changes.
    for row, (begin, end) in enumerate(zip(starts[:-1].tolist(), starts[1:].tolist())):
        for token in range(begin, end):
            before[int(slots[row]), (int(heads[row]) + token - begin) % rows] = raw[
                token
            ]
    torch.testing.assert_close(ring, before, atol=0, rtol=0)


def test_retained_commit_graph_refresh_and_layer_subset():
    """Captured commit over a layer subset materializes only ended rows in those layers."""
    args, keepalive, (convs, length, states), _ = _commit_case(4, stopped_slots=(3,))
    commit = _resolve_commit()
    # Noncontiguous record layer views must retain their parent strides;
    # record layers follow the descriptor rows. The layers a commit lists
    # are the request's: their counts advance together.
    subset = dict(
        args,
        descriptors=args["descriptors"][::2].contiguous(),
        group_indices=args["group_indices"][::2].contiguous(),
        retained_correction=args["retained_correction"][:, ::2],
        retained_key=args["retained_key"][:, ::2],
        retained_decay=args["retained_decay"][:, ::2],
    )
    before = [[x.clone() for x in values] for values in (convs, states)]
    before_length = length.clone()

    def restore():
        for values, saved in zip((convs, states), before):
            for actual, initial in zip(values, saved):
                actual.copy_(initial)
        length.copy_(before_length)

    commit(**subset)
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit(**subset)
    restore()
    subset["accepted_length"].fill_(1)
    graph.replay()
    before_conv = before[0]
    qkv_ring_rows = args["draft_token_num"] + 3
    for layer in (0, 2):
        group = int(subset["group_indices"][layer // 2])
        ring = keepalive[layer]
        for row in range(3):
            slot = int(args["record_slots"][row])
            target = int(args["write_indices"][group, row])
            head = int(args["prepared_round_state"][row, 1]) + 1
            expected_conv = (
                ring[slot, [(head - 3 + i) % qkv_ring_rows for i in range(3)]].T
                if row == 1
                else before_conv[layer][target]
            )
            torch.testing.assert_close(
                convs[layer][target], expected_conv, atol=0, rtol=0
            )
    torch.testing.assert_close(convs[1], before_conv[1], atol=0, rtol=0)
    torch.testing.assert_close(states[1], before[1][1], atol=0, rtol=0)
    # The replay accepted one token per carried decoding row; the ended row's
    # slot clears and slot 2 has no row and keeps its count.
    assert length[:, 0].tolist() == [3, 3, 7, 0]

    # Rows paged only in group 0, which no launched layer lists, are carried
    # by no layer: their counts stay, whether the request continues (row 1,
    # slot 3) or ended in this forward (row 0, slot 1). Row 2 (slot 0) is
    # paged in group 1 and advances.
    args, keepalive, (convs, length, _), _ = _commit_case(4, stopped_slots=(1,))
    args["read_indices"][1, 0] = 0
    args["write_indices"][1, 1] = 0
    subset = dict(
        args,
        descriptors=args["descriptors"][::2].contiguous(),
        group_indices=args["group_indices"][::2].contiguous(),
        retained_correction=args["retained_correction"][:, ::2],
        retained_key=args["retained_key"][:, ::2],
        retained_decay=args["retained_decay"][:, ::2],
    )
    assert subset["group_indices"].tolist() == [1, 1]
    before_conv = [x.clone() for x in convs]
    commit(**subset)
    assert length[:, 0].tolist() == [2 + int(args["accepted_length"][2]), 2, 7, 2]
    for layer in (0, 2):
        for row in (0, 1):
            target = int(args["write_indices"][1, row])
            torch.testing.assert_close(
                convs[layer][target], before_conv[layer][target], atol=0, rtol=0
            )
    torch.testing.assert_close(convs[1], before_conv[1], atol=0, rtol=0)


def test_retained_commit_does_not_specialize_dynamic_metadata():
    from tokenspeed_kernel.ops.attention.kda._retained import _kernels

    args, keepalive, _, _ = _commit_case(4)
    commit = _resolve_commit()
    args["accepted_length"].fill_(1)
    commit(**args)
    kernels, _ = _kernels()
    # A mixed forward's decode rows follow its extend rows in both request_slots
    # and accepted_length: their contiguous views start one INT32 past a 16-byte
    # boundary.
    rows = torch.zeros(5, device="cuda", dtype=torch.int32)[1:]
    rows.copy_(args["request_slots"])
    assert rows.data_ptr() % 16 != 0
    accepted_offset = torch.ones(5, device="cuda", dtype=torch.int32)[1:]
    accepted_offset.copy_(args["accepted_length"])
    assert accepted_offset.data_ptr() % 16 != 0
    offset_slots = dict(args, request_slots=rows)
    offset_accepted = dict(args, accepted_length=accepted_offset)
    offset_both = dict(args, accepted_length=accepted_offset, request_slots=rows)
    slots = args["request_slots"]
    strided = dict(args, request_slots=torch.stack((slots, slots), 1)[:, 0])
    shorter = dict(
        args,
        read_indices=args["read_indices"][:, :2],
        write_indices=args["write_indices"][:, :2],
        accepted_length=args["accepted_length"][:2],
        query_start_loc=args["query_start_loc"][:3],
        record_slots=args["record_slots"][:2],
        request_slots=args["request_slots"][:2],
        prepared_round_state=args["prepared_round_state"][:2],
    )
    with assert_no_triton_compile(kernels.retained_batched_commit_kernel):
        commit(**offset_slots)
        commit(**offset_accepted)
        commit(**offset_both)
        commit(**strided)
        commit(**shorter)
        # The stop flags' element stride is a runtime scalar too.
        for step in (2, 3):
            flags = torch.zeros(5 * step, device="cuda", dtype=torch.bool)[::step]
            commit(**dict(args, request_stopped=flags))
        # Serving packs each [groups, batch] page table contiguously at the
        # start of its buffer, so its row stride is the batch size: 1,
        # multiples of 16 and the rest.
        for batch in (1, 2, 16, 17, 33):
            reads, writes = (
                torch.full((2, batch), -1, device="cuda", dtype=torch.int32)
                for _ in range(2)
            )
            commit(
                **dict(
                    args,
                    read_indices=reads,
                    write_indices=writes,
                    accepted_length=torch.ones(batch, device="cuda", dtype=torch.int32),
                    query_start_loc=torch.arange(
                        batch + 1, device="cuda", dtype=torch.int32
                    ),
                    record_slots=torch.zeros(batch, device="cuda", dtype=torch.int64),
                    request_slots=torch.zeros(batch, device="cuda", dtype=torch.int32),
                    prepared_round_state=torch.zeros(
                        batch, 2, device="cuda", dtype=torch.int32
                    ),
                )
            )


def _single_layer_commit(batch, ended_rows, *, window=4, ring_pitch=None):
    """Build a single-layer commit case with specified ended rows and optional far ring slots."""
    heads, dim, channels, capacity = 2, 128, 768, 8
    rows = window + 3
    pages = 2 * batch + 2
    reads = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    writes = reads + batch
    slots = torch.arange(batch - 1, -1, -1, device="cuda", dtype=torch.int64)
    starts = torch.arange(0, batch + 1, device="cuda", dtype=torch.int32) * window
    accepted = 1 + torch.arange(batch, device="cuda", dtype=torch.int32) % window
    heads_at = [(5 * row) % rows for row in range(batch)]
    old = [row % 3 for row in range(batch)]
    snapshot_rows = torch.tensor(
        [[o, h] for o, h in zip(old, heads_at)], device="cuda", dtype=torch.int32
    )
    conv = torch.randn(pages, channels, 3, device="cuda").to(torch.bfloat16)
    state = torch.randn(pages, heads, dim, dim, device="cuda") * 0.05
    if ring_pitch is None:
        ring = torch.randn(batch, rows, channels, device="cuda").to(torch.bfloat16)
    else:
        storage = torch.empty(
            (batch - 1) * ring_pitch + rows * channels,
            device="cuda",
            dtype=torch.bfloat16,
        )
        ring = storage.as_strided((batch, rows, channels), (ring_pitch, channels, 1))
        for slot in range(batch):
            ring[slot] = torch.randn(rows, channels, device="cuda").to(torch.bfloat16)
    windows = []
    for row in range(batch):
        slot, head = batch - 1 - row, heads_at[row]
        last = head + int(accepted[row])
        windows.append(ring[slot, [(last - 3 + i) % rows for i in range(3)]].T.clone())
    shape = (batch, 1, heads, capacity, dim)
    records = (
        torch.randn(shape, device="cuda") * 0.03,
        torch.randn(shape, device="cuda") * 0.03,
        torch.rand(shape, device="cuda") * 0.2 + 0.7,
    )
    request_stopped = torch.zeros(batch, device="cuda", dtype=torch.bool)
    request_stopped[[batch - 1 - row for row in ended_rows]] = True
    args = dict(
        descriptors=torch.tensor(
            [
                [
                    ring.data_ptr(),
                    conv.data_ptr(),
                    pages,
                    ring.stride(1),
                    conv.stride(0),
                    conv.stride(1),
                    conv.stride(2),
                    state.data_ptr(),
                    *state.stride(),
                    ring.stride(0),
                ]
            ],
            device="cuda",
            dtype=torch.uint64,
        ),
        group_indices=torch.zeros(1, device="cuda", dtype=torch.int32),
        read_indices=reads[None],
        write_indices=writes[None],
        accepted_length=accepted,
        query_start_loc=starts,
        record_slots=slots,
        record_slot_count=batch,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        retained_slot_state=torch.zeros(batch, 2, device="cuda", dtype=torch.int32),
        prepared_round_state=snapshot_rows,
        request_slots=slots.to(torch.int32),
        request_stopped=request_stopped,
        draft_token_num=window,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_width=4,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=torch.float32,
    )
    return args, (conv, state, ring), windows


def _check_single_layer_commit(args, pages, windows, ended_rows, before):
    conv, state, _ = pages
    conv_before, state_before = before
    batch = args["accepted_length"].numel()
    window = args["draft_token_num"]
    records = (
        args["retained_correction"],
        args["retained_key"],
        args["retained_decay"],
    )
    expected_conv, expected_state = conv_before.clone(), state_before.clone()
    expected_replay = torch.zeros(batch, 2, dtype=torch.int32)
    for row in range(batch):
        slot, target = batch - 1 - row, int(args["write_indices"][0, row])
        old, head = args["prepared_round_state"][row].tolist()
        take = int(args["accepted_length"][row])
        if row in ended_rows:
            expected_conv[target] = windows[row]
            expected_state[target] = _fold(
                state_before[target], records, slot, 0, old + take
            )
        else:
            expected_replay[slot] = torch.tensor(
                [old + take, (head + take) % (window + 3) + 1]
            )
    torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        args["retained_slot_state"].cpu(), expected_replay, atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "batch,ended_rows",
    [(1, ()), (1, (0,)), (5, (0, 3, 4)), (260, (1, 255, 256, 259))],
    ids=["one_decoding", "one_ended", "five", "two_row_blocks"],
)
def test_one_commit_launch_publishes_and_materializes_only_ended_rows(
    batch, ended_rows
):
    """Commit executes in one kernel launch and writes pages only for ended rows."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    args, pages, windows = _single_layer_commit(batch, ended_rows)
    before = (pages[0].clone(), pages[1].clone())
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        _resolve_commit()(**args)
        torch.cuda.synchronize()
    launched = [
        event.name for event in trace.events() if event.device_type == DeviceType.CUDA
    ]
    assert len(launched) == 1 and "retained_batched_commit" in launched[0]
    _check_single_layer_commit(args, pages, windows, ended_rows, before)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 << 30,
    reason="ring slots past 2**31 elements need 10 GiB free",
)
def test_an_ended_request_on_a_far_ring_slot_materializes_like_a_near_one():
    """Ended requests on ring slots past 2**31 elements materialize identically to near slots."""
    args, pages, windows = _single_layer_commit(2, (0,), ring_pitch=1 << 31)
    assert pages[2].stride(0) >= 2**31
    before = (pages[0].clone(), pages[1].clone())
    _resolve_commit()(**args)
    _check_single_layer_commit(args, pages, windows, (0,), before)


def _prepare_case(window, *, state_dtype=torch.float32):
    """Build a 3-layer, 2-group retained prepare case with strided arenas and ring seeding."""
    heads, dim, layers, capacity, slots, pages, rows = 2, 128, 3, 8, 8, 10, 9
    channels, qkv_ring_rows = 3 * heads * dim, window + 3
    groups = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int32)
    # [groups, rows] views of 16-row tables, like serving's padded per-batch
    # tables: every row starts on a 16-byte boundary.
    tables = torch.full((2, 2, 16), -1, device="cuda", dtype=torch.int32)
    sources, lives = tables[0, :, :rows], tables[1, :, :rows]
    # Each group names its own pages; live pages are private within a group.
    sources.copy_(
        torch.tensor([[1, 2, 3, 4, pages, 1, 0, 4, 7], [2, 6, 7, 4, pages, 2, 0, 4, 3]])
    )
    lives.copy_(
        torch.tensor([[5, 2, 3, 6, 7, 8, 9, 4, 8], [9, 6, 7, 5, 8, 1, 3, 4, 3]])
    )
    sizes = [window, window, window, 0, window, window, window, max(1, window - 3)]
    sizes.append(window)
    starts = torch.tensor(
        [0] + torch.tensor(sizes).cumsum(0).tolist(), device="cuda", dtype=torch.int32
    )
    record_slots = torch.tensor([2, 4, 0, 1, 3, slots, 5, 6, 7], device="cuda")
    counts = {
        0: capacity - window,
        1: 5,
        2: 3,
        3: 6,
        4: capacity - window + 1,
        5: 7,
        6: capacity - window + 1,
        7: 2,
    }
    shape = (slots, layers + 1, heads, capacity, dim * 2)
    records = tuple(
        field[:, :layers, ..., ::2]
        for field in (
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.rand(shape, device="cuda", dtype=torch.float32) * 0.2 + 0.7,
        )
    )
    # Strided counts and ring states the layers share.
    replay = torch.zeros(slots, 5, device="cuda", dtype=torch.int32)[:, 1:3]
    for slot, count in counts.items():
        replay[slot] = torch.tensor(
            [count, 0 if slot % 2 == 0 else slot % qkv_ring_rows + 1]
        )
    expected_snapshot = torch.zeros(rows, 2, device="cuda", dtype=torch.int32)
    for row in range(rows):
        slot = int(record_slots[row])
        count, qkv_ring_state = replay[slot].tolist() if slot < slots else (0, 0)
        expected_snapshot[row, 0] = count if 0 <= count <= capacity - window else 0
        expected_snapshot[row, 1] = qkv_ring_state - 1 if qkv_ring_state else 3
    states, descriptors, expected_states = [], [], []
    convs, rings, expected_rings = [], [], []
    for layer in range(layers):
        state = (
            torch.randn(
                pages,
                heads + 1 + layer,
                dim,
                dim,
                device="cuda",
                dtype=torch.float32,
            )
            * 0.05
        ).to(state_dtype)[:, :heads]
        expected_state = state.clone()
        conv = torch.randn(
            pages, channels + 2 * layer, 3, device="cuda", dtype=torch.bfloat16
        )[:, :channels]
        ring = torch.full(
            (slots, qkv_ring_rows + 1, channels + 3), -3.0, device="cuda"
        ).bfloat16()[:, 1:, :channels]
        expected_ring = ring.clone()
        group = int(groups[layer])
        for row in range(rows):
            source, live = int(sources[group, row]), int(lives[group, row])
            slot, tokens = int(record_slots[row]), sizes[row]
            if not (
                0 < source < pages and 0 < live < pages and tokens and slot < slots
            ):
                continue
            if slot % 2 == 0:
                expected_ring[slot, :3] = conv[source].T
            if counts[slot] > capacity - window:
                expected_state[live] = _fold(
                    state[source], records, slot, layer, counts[slot]
                ).to(state_dtype)
            elif source != live:
                expected_state[live] = state[source]
        descriptors.append(
            [
                ring.data_ptr(),
                conv.data_ptr(),
                pages,
                ring.stride(1),
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                state.data_ptr(),
                *state.stride(),
                ring.stride(0),
            ]
        )
        states.append(state)
        convs.append(conv)
        expected_states.append(expected_state)
        rings.append(ring)
        expected_rings.append(expected_ring)
    args = dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        group_indices=groups,
        source_indices=sources,
        live_indices=lives,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=slots,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        retained_slot_state=replay,
        prepared_round_state=torch.full(
            (rows, 2), -9, device="cuda", dtype=torch.int32
        ),
        history_capacity=capacity,
        draft_token_num=window,
        num_heads=heads,
        head_dim=dim,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )
    # The descriptors address the convolution pools and rings: keep them alive.
    seeding = (rings, expected_rings, expected_snapshot, convs)
    return args, states, expected_states, seeding


def _resolve_prepare():
    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
    )
    assert prepare is not None
    return prepare


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("captured", [False, True])
def test_batched_retained_prepare_folds_private_and_overflowing_rows(
    window, state_dtype, captured
):
    args, states, expected_states, seeding = _prepare_case(
        window, state_dtype=state_dtype
    )
    rings, expected_rings, expected_snapshot, _ = seeding
    fields = ("retained_correction", "retained_key", "retained_decay")
    records = [args[name].clone() for name in fields]
    replay = args["retained_slot_state"].clone()
    initial = [x.clone() for x in states]
    prepare = _resolve_prepare()
    prepare(**args)
    if captured:
        for value, before in zip(states, initial):
            value.copy_(before)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare(**args)
        for value, before in zip(states, initial):
            value.copy_(before)
        graph.replay()
    tolerance = (
        dict(atol=2e-6, rtol=2e-5)
        if state_dtype == torch.float32
        else dict(atol=2e-3, rtol=4e-3)
    )
    for state, expected, before in zip(states, expected_states, initial):
        changed = (expected != before).flatten(1).any(1)
        torch.testing.assert_close(state[changed], expected[changed], **tolerance)
        torch.testing.assert_close(state[~changed], before[~changed], atol=0, rtol=0)
    # A move that fits copies the dense base and applies no record: row 0's
    # live pages and row 8's group-0 live page hold their sources exactly.
    torch.testing.assert_close(states[1][5], initial[1][1], atol=0, rtol=0)
    torch.testing.assert_close(states[1][8], initial[1][7], atol=0, rtol=0)
    for layer in (0, 2):
        torch.testing.assert_close(states[layer][9], initial[layer][2], atol=0, rtol=0)
        # Row 8 did not move in group 1, so its layers leave its page.
        torch.testing.assert_close(states[layer][3], initial[layer][3], atol=0, rtol=0)
    # The commit writes the counts and ring states; a prepare only reads them.
    torch.testing.assert_close(args["retained_slot_state"], replay, atol=0, rtol=0)
    for name, before in zip(fields, records):
        torch.testing.assert_close(args[name], before, atol=0, rtol=0)
    # Unseeded rings of carried rows hold their source taps; others are kept.
    for ring, expected_ring in zip(rings, expected_rings):
        torch.testing.assert_close(ring, expected_ring, atol=0, rtol=0)
    torch.testing.assert_close(
        args["prepared_round_state"], expected_snapshot, atol=0, rtol=0
    )


def test_batched_retained_prepare_does_not_specialize_dynamic_metadata():
    from tokenspeed_kernel.ops.attention.kda._triton.retained import (
        retained_batched_prepare_kernel,
    )

    args, _, _, keepalive = _prepare_case(4)
    prepare = _resolve_prepare()
    prepare(**args)
    with assert_no_triton_compile(retained_batched_prepare_kernel):
        for batch, padded in ((1, 1), (2, 5), (5, 16), (17, 17), (33, 48)):
            # Padding rows only: the launches still run with these strides. As
            # in serving, each row of the padded tables starts on 128 bytes.
            pitch = -(-padded // 32) * 32
            tables = torch.full((2, 2, pitch), -1, device="cuda", dtype=torch.int32)
            prepare(
                **dict(
                    args,
                    source_indices=tables[0, :, :batch],
                    live_indices=tables[1, :, :batch],
                    query_start_loc=torch.arange(
                        batch + 1, device="cuda", dtype=torch.int32
                    ),
                    record_slots=torch.zeros(batch, device="cuda", dtype=torch.int64),
                    prepared_round_state=torch.zeros(
                        batch, 2, device="cuda", dtype=torch.int32
                    ),
                )
            )


@pytest.mark.parametrize("count", [-1, 9])
def test_a_count_outside_the_history_applies_no_record(count):
    """A count below 0 or past the capacity overflows, so the verify applies
    no record, but the prepare has no records to fold: a row that keeps its
    page leaves it as it is, and a row that moves gets its source copied."""
    args, states, _, keepalive = _prepare_case(4)
    # Row 2 (slot 0) keeps its pages; row 0 (slot 2) moves in both groups.
    args["retained_slot_state"][[0, 2], 0] = count
    before = [state.clone() for state in states]
    _resolve_prepare()(**args)
    assert args["retained_slot_state"][[0, 2], 0].tolist() == [count, count]
    # Their verifies apply none of the count.
    assert args["prepared_round_state"][[0, 2], 0].tolist() == [0, 0]
    for layer, state in enumerate(states):
        kept = 3 if layer == 1 else 7
        torch.testing.assert_close(state[kept], before[layer][kept], atol=0, rtol=0)
        source, live = (1, 5) if layer == 1 else (2, 9)
        torch.testing.assert_close(state[live], before[layer][source], atol=0, rtol=0)


def test_far_pages_of_a_pool_past_int32_prepare_like_near_ones():
    """A page whose element offset passes 2**31 folds like a near one."""
    heads, dim, capacity = 2, 128, 8
    page_stride = (1 << 30) + heads * dim * dim
    if torch.cuda.mem_get_info()[0] < 6 << 30:
        pytest.skip("a pool past 2**31 elements needs 6 GiB free")
    storage = torch.empty(
        2 * page_stride + heads * dim * dim, device="cuda", dtype=torch.bfloat16
    )
    state = storage.as_strided((3, heads, dim, dim), (page_stride, dim * dim, dim, 1))
    state[1:].normal_(std=0.05)
    history = _history(heads=heads, capacity=capacity)
    # Past capacity - window, so the prepare folds the records.
    history.length.fill_(5)
    reads = torch.tensor([1, 0, 0, 0], device="cuda", dtype=torch.int32)
    history.live_state_indices.copy_(
        torch.tensor([2, 0, 0, 0], device="cuda", dtype=torch.int32)
    )
    starts = torch.tensor([0, 4, 4, 4, 4], device="cuda", dtype=torch.int32)
    slot = int(history.record_slots[0])
    expected = _endpoint(state[1].float(), history, slot, 5).to(torch.bfloat16)
    source = state[1].clone()
    prepare_history(state, history, reads, starts, draft_token_num=4)
    torch.testing.assert_close(state[2], expected, atol=2e-3, rtol=4e-3)
    torch.testing.assert_close(state[1], source, atol=0, rtol=0)
    assert int(history.length[slot]) == 5


def test_retained_capability_requires_every_explicit_contract():
    assert kda.kda_retained_supported(
        torch.bfloat16,
        recurrent_layout="v_major",
        num_heads=2,
        head_dim=128,
        conv_kernel_size=4,
    )
    for resolve in (
        kda.resolve_kda_batched_retained_prepare,
        kda.resolve_kda_batched_retained_commit,
    ):
        assert resolve(
            torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
        )
        assert not resolve(
            torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="k_major"
        )
    for dtype, layout, heads, dim, width in [
        (torch.float32, "v_major", 2, 128, 4),
        (torch.bfloat16, "k_major", 2, 128, 4),
        (torch.bfloat16, "v_major", 2, 128, 3),
        (torch.bfloat16, "v_major", 0, 128, 4),
    ]:
        assert not kda.kda_retained_supported(
            dtype,
            recurrent_layout=layout,
            num_heads=heads,
            head_dim=dim,
            conv_kernel_size=width,
        )
    assert (
        kda.kda_fused_paged_verify_uses_split_producers(
            torch.bfloat16,
            recurrent_layout="v_major",
            num_heads=2,
            head_dim=128,
        )
        == current_platform().is_nvidia
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_materialize_multi_group_varied_victims_matches_reference(state_dtype):
    """Batched retraction fold handles unequal group victim lists, empty groups, padding and seeded rings."""
    torch.manual_seed(31)
    states = [
        torch.randn(10, 2, 128, 128, device="cuda", dtype=state_dtype) for _ in range(4)
    ]
    rings_and_taps = [_ring(5, 4, 768, dtype=torch.bfloat16) for _ in range(4)]
    rings = [r for r, _ in rings_and_taps]
    convs = [
        torch.randn(10, 768, 3, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    ]
    records = _fold_records(5, 4, scale=0.2)
    # Slot 0: count=0, seeded ring=3 (conv-only); slot 2: count=9, seeded ring=5;
    # slot 3: count=16, unseeded ring=0 (state-only).
    replay = torch.tensor(
        [[0, 3], [3, 0], [9, 5], [16, 0], [5, 0]], dtype=torch.int32, device="cuda"
    )
    expected = [s.clone() for s in states]
    expected_convs = [c.clone() for c in convs]
    for layer in (0, 2):
        expected[layer][2] = _fold(states[layer][2], records, 2, layer, 9).to(
            state_dtype
        )
        expected_convs[layer][2] = rings_and_taps[layer][1](2, 5)
        expected_convs[layer][4] = rings_and_taps[layer][1](0, 3)
    expected[3][5] = _fold(states[3][5], records, 3, 3, 16).to(state_dtype)

    # Layer -> group: group 0 (layers 0, 2), group 1 (layer 1), group 2 (layer 3).
    # Group 0: 3 entries (including a padding page=0 and a count=0 seeded slot=0);
    # Group 1: empty; Group 2: 2 entries (including an out-of-range slot=-1).
    _launch_fold(
        _fold_descriptors(states, qkv_rings=rings, convs=convs),
        [0, 1, 0, 2],
        [0, 3, 3, 5],
        [2, 0, 4, 5, 6],
        [2, 1, 0, 3, -1],
        records,
        replay,
        draft_token_num=4,
        conv_state_dtype=torch.bfloat16,
        state_dtype=state_dtype,
    )

    tol = 2e-6 if state_dtype == torch.float32 else 1e-2
    for actual, ref in zip(states, expected):
        torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
    for actual_c, ref_c in zip(convs, expected_convs):
        torch.testing.assert_close(actual_c, ref_c, atol=0, rtol=0)


@pytest.mark.parametrize("bad_count", [-1, 17])
def test_materialize_invalid_count_leaves_state_untouched(bad_count):
    """Out-of-range retained_slot_state count leaves dense state untouched without failing."""
    capacity = 16
    history = _history(capacity=capacity)
    history.length[:, 0] = torch.tensor(
        [0, bad_count, 2], dtype=torch.int32, device="cuda"
    )

    # 1. Single-layer gathered materialize skips out-of-range counts cleanly.
    reads = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    history_sub = kda.KdaRetainedHistory(
        history.correction,
        history.key,
        history.decay,
        history.length,
        reads,
        torch.tensor([1, 0], device="cuda", dtype=torch.int64),
    )
    gathered = torch.randn(2, 2, 128, 128, device="cuda", dtype=torch.float32)
    before = gathered.clone()
    conv_pool = torch.zeros(6, 768, 3, device="cuda", dtype=torch.bfloat16)
    qkv_ring = torch.zeros(3, 4, 768, device="cuda", dtype=torch.bfloat16)
    kda.kda_materialize_retained_state(
        gathered,
        history=history_sub,
        source_indices=reads,
        recurrent_layout="v_major",
        conv_pool=conv_pool,
        qkv_ring=qkv_ring,
        retained_slot_state=retained_slot_state(history_sub),
    )
    torch.testing.assert_close(gathered[0], before[0], atol=0, rtol=0)

    # 2. Batched materialize skips out-of-range counts cleanly.
    state = torch.randn(6, 2, 128, 128, device="cuda", dtype=torch.float32)
    state_before = state.clone()
    records = tuple(
        x.unsqueeze(1).contiguous()
        for x in (history.correction, history.key, history.decay)
    )

    def fold():
        _launch_fold(
            _fold_descriptors([state]),
            [0],
            [0, 1],
            [2],
            [1],
            records,
            retained_slot_state(history),
        )

    fold()
    torch.testing.assert_close(state, state_before, atol=0, rtol=0)

    # A valid count folds normally afterward.
    history.length[1] = 2
    expected = _fold(state[2], records, 1, 0, 2)
    fold()
    torch.testing.assert_close(state[2], expected, atol=2e-6, rtol=2e-6)


def test_batched_materialize_reuses_compilation_across_group_sizes():
    """Varying group counts, victim counts and packed-slice alignments reuse one compile."""
    from tokenspeed_kernel.ops.attention.kda import _retained

    kernels, _ = _retained._kernels()
    fold = _resolve_fold()
    states = [
        torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
        for _ in range(3)
    ]
    descriptors = _fold_descriptors(states)
    records = _fold_records(6, 3, scale=0.1, decay=0.9)
    slots_n, _, heads, capacity, dim = records[0].shape
    replay = torch.tensor(
        [[1, 0], [2, 0], [3, 0], [4, 0], [0, 0], [2, 0]],
        dtype=torch.int32,
        device="cuda",
    )

    # Warm once with freshly allocated, 16-byte-aligned tensors (as startup
    # warmup does) for both batched materialize and length reset.
    _launch_fold(descriptors, [0, 1, 0], [0, 1, 2], [1, 2], [0, 1], records, replay)
    kda.kda_reset_retained_length(
        replay,
        write_indices=torch.tensor([0], dtype=torch.int32, device="cuda"),
        record_slots=torch.tensor([0], dtype=torch.int32, device="cuda"),
        page_count=states[0].shape[0],
    )

    # Re-run with varied group counts, victim counts, and the packed CSR buffer
    # slices fold_deferred_state produces (where pages and record_slots start
    # at 4-byte offsets that shift with group count and victim count).
    packed_cases = [
        ([0, 0, 0], [0, 1], [1], [0]),
        ([0, 1, 0], [0, 1, 3], [1, 2, 3], [0, 1, 2]),
        ([0, 1, 2], [0, 3, 3, 5], [3, 4, 5, 6, 7], [2, 3, 4, 5, 0]),
    ]
    saw_unaligned_pages = False
    saw_unaligned_slots = False
    with assert_no_triton_compile(
        kernels.retained_batched_materialize_kernel,
        kernels.retained_reset_length_kernel,
    ):
        for groups, group_starts, pages_list, slots_list in packed_cases:
            num_starts = len(group_starts)
            total_rows = len(pages_list)
            packed = torch.tensor(
                [*group_starts, *pages_list, *slots_list],
                dtype=torch.int32,
                device="cuda",
            )
            starts_t = packed[:num_starts]
            pages_t = packed[num_starts : num_starts + total_rows]
            slots_t = packed[num_starts + total_rows :]
            saw_unaligned_pages |= pages_t.data_ptr() % 16 != 0
            saw_unaligned_slots |= slots_t.data_ptr() % 16 != 0
            fold(
                descriptors=descriptors,
                group_indices=torch.tensor(groups, dtype=torch.int32, device="cuda"),
                group_starts=starts_t,
                pages=pages_t,
                record_slots=slots_t,
                max_group_rows=max(
                    b - a for a, b in zip(group_starts, group_starts[1:])
                ),
                record_slot_count=slots_n,
                retained_correction=records[0],
                retained_key=records[1],
                retained_decay=records[2],
                retained_slot_state=replay,
                draft_token_num=4,
                history_capacity=capacity,
                num_heads=heads,
                head_dim=dim,
                conv_state_dtype=torch.bfloat16,
                recurrent_state_dtype=torch.float32,
            )
            kda.kda_reset_retained_length(
                replay,
                write_indices=pages_t,
                record_slots=slots_t,
                page_count=states[0].shape[0],
            )
    assert saw_unaligned_pages and saw_unaligned_slots


def test_batched_materialize_handles_large_64bit_state_offsets():
    """64-bit page-stride addressing works when page * state_page_stride exceeds 2**31 elements."""
    torch.manual_seed(41)
    # Allocate one valid state page and synthesize a virtual descriptor base whose
    # page=1 offset exceeds 2**31 elements while landing back on state[0].
    state = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float32)
    large_page_stride = (1 << 31) + 16384
    byte_offset = large_page_stride * state.element_size()
    assert state.data_ptr() > byte_offset
    descriptors = torch.tensor(
        [
            _fold_descriptor_row(
                3,
                state.data_ptr() - byte_offset,
                (large_page_stride, *state.stride()[1:]),
            )
        ],
        dtype=torch.uint64,
        device="cuda",
    )
    records = _fold_records(2, 1, scale=0.2, decay=0.85)
    replay = torch.tensor([[0, 0], [5, 0]], dtype=torch.int32, device="cuda")
    expected = _fold(state[0], records, 1, 0, 5)

    _launch_fold(descriptors, [0], [0, 1], [1], [1], records, replay)
    torch.testing.assert_close(state[0], expected, atol=2e-6, rtol=2e-6)


def _build_fold_boundary_fixture(
    *,
    layers: int,
    groups: int,
    heads: int,
    dim: int,
    capacity: int,
    window: int,
    batch: int,
    state_dtype: torch.dtype,
    conv_dtype: torch.dtype = torch.bfloat16,
    seed: int = 101,
):
    """Allocate per-layer pools, descriptors, and FP32 retained records for fold boundary tests."""
    torch.manual_seed(seed)
    channels = 3 * heads * dim
    ring_rows = window + 3
    slots = batch + 3  # extra sentinel slot for padding-row isolation checks
    pages = 2 * batch + 8
    group_indices = torch.tensor(
        [layer % groups for layer in range(layers)], device="cuda", dtype=torch.int32
    )
    records = (
        torch.randn(
            slots, layers, heads, capacity, dim, device="cuda", dtype=torch.float32
        )
        * 0.03,
        torch.randn(
            slots, layers, heads, capacity, dim, device="cuda", dtype=torch.float32
        )
        * 0.03,
        torch.rand(
            slots, layers, heads, capacity, dim, device="cuda", dtype=torch.float32
        )
        * 0.2
        + 0.7,
    )
    states, convs, rings, descriptors = [], [], [], []
    for _ in range(layers):
        state = (
            torch.randn(pages, heads, dim, dim, device="cuda", dtype=torch.float32)
            * 0.05
        ).to(state_dtype)
        conv = (
            torch.randn(pages, channels, 3, device="cuda", dtype=torch.float32) * 0.1
        ).to(conv_dtype)
        ring = (
            torch.randn(slots, ring_rows, channels, device="cuda", dtype=torch.float32)
            * 0.1
        ).to(conv_dtype)
        descriptors.append(
            [
                ring.data_ptr(),
                conv.data_ptr(),
                pages,
                ring.stride(1),
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                state.data_ptr(),
                *state.stride(),
                ring.stride(0),
            ]
        )
        states.append(state)
        convs.append(conv)
        rings.append(ring)
    return dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        group_indices=group_indices,
        states=states,
        convs=convs,
        rings=rings,
        records=records,
        slots=slots,
        pages=pages,
        ring_rows=ring_rows,
        channels=channels,
    )


@pytest.mark.parametrize("end_mode", ["none", "single", "partial_25pct", "all"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_commit_end_ratio_and_count_boundaries(end_mode, state_dtype):
    """Exercise 0% / 1-req / 25% / 100% ended rows across count boundaries, ring states, and padding."""
    layers, groups, heads, dim, capacity, window = 3, 2, 12, 128, 16, 4
    live_batch = 8
    batch = (
        live_batch + 1
    )  # 8 live rows + 1 trailing padding row with valid sentinel slot
    fix = _build_fold_boundary_fixture(
        layers=layers,
        groups=groups,
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        batch=batch,
        state_dtype=state_dtype,
        seed=201,
    )
    ring_rows = fix["ring_rows"]
    # Effective fold lengths (old + take) across live rows span 1, 4, C-T (12), C-T+1 (13), and C (16).
    old_counts = [0, 0, 8, 10, 12, 12, 3, 6, 4]
    takes = [1, 4, 4, 3, 1, 4, 2, 1, 2]
    snap_heads = [3, 0, 2, 5, 6, 1, 4, 3, 2]
    pad_slot = (
        live_batch + 1
    )  # valid in-range sentinel slot to test page-validity guard
    record_slots = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8, pad_slot], device="cuda", dtype=torch.int32
    )
    request_slots = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8, pad_slot], device="cuda", dtype=torch.int32
    )
    reads = torch.empty((groups, batch), device="cuda", dtype=torch.int32)
    writes = torch.empty((groups, batch), device="cuda", dtype=torch.int32)
    for g in range(groups):
        for r in range(batch):
            if r == live_batch:  # padding row: invalid page 0, valid sentinel slot
                reads[g, r] = 0
                writes[g, r] = 0
            else:
                reads[g, r] = 1 + r
                writes[g, r] = 1 + r
    starts = torch.arange(
        0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
    )
    accepted = torch.tensor(takes, device="cuda", dtype=torch.int32)
    replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
    # Row 0 starts with unseeded ring state (0); remaining live rows + sentinel are seeded.
    for r in range(live_batch):
        replay[r + 1, 0] = old_counts[r]
        replay[r + 1, 1] = 0 if r == 0 else (snap_heads[r] + 1)
    replay[pad_slot, 0] = 7
    replay[pad_slot, 1] = 5
    snapshot = torch.tensor(
        [[o, h] for o, h in zip(old_counts, snap_heads)],
        device="cuda",
        dtype=torch.int32,
    )
    stopped = torch.zeros((fix["slots"] + 4,), device="cuda", dtype=torch.bool)
    if end_mode == "single":
        ended_rows = {5}
    elif end_mode == "partial_25pct":
        ended_rows = {0, 5, live_batch}  # exact 2/8 (25%) live rows + padding row
    elif end_mode == "all":
        ended_rows = set(range(batch))
    else:
        ended_rows = set()
    for r in ended_rows:
        stopped[request_slots[r]] = True

    states_before = [s.clone() for s in fix["states"]]
    convs_before = [c.clone() for c in fix["convs"]]
    rings_before = [rg.clone() for rg in fix["rings"]]
    replay_before = replay.clone()
    commit = kda.resolve_kda_batched_retained_commit(
        torch.bfloat16, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
    )
    assert commit is not None
    commit(
        descriptors=fix["descriptors"],
        group_indices=fix["group_indices"],
        read_indices=reads,
        write_indices=writes,
        accepted_length=accepted,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=fix["slots"],
        retained_correction=fix["records"][0],
        retained_key=fix["records"][1],
        retained_decay=fix["records"][2],
        retained_slot_state=replay,
        prepared_round_state=snapshot,
        request_slots=request_slots,
        request_stopped=stopped,
        draft_token_num=window,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_width=4,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )

    tolerance = (
        dict(atol=2e-6, rtol=2e-6)
        if state_dtype == torch.float32
        else dict(atol=1e-5, rtol=8e-3)
    )
    for r in range(live_batch):
        slot = int(record_slots[r])
        if r in ended_rows:
            assert replay[slot].tolist() == [0, 0]
        else:
            next_head = (snap_heads[r] + takes[r]) % ring_rows
            assert replay[slot].tolist() == [old_counts[r] + takes[r], next_head + 1]
    # Padding row's valid sentinel slot must remain untouched even when marked stopped.
    torch.testing.assert_close(
        replay[pad_slot], replay_before[pad_slot], atol=0, rtol=0
    )

    for layer in range(layers):
        group = int(fix["group_indices"][layer])
        # Page 0 and all read-only rings must remain untouched.
        torch.testing.assert_close(
            fix["states"][layer][0], states_before[layer][0], atol=0, rtol=0
        )
        torch.testing.assert_close(
            fix["convs"][layer][0], convs_before[layer][0], atol=0, rtol=0
        )
        torch.testing.assert_close(
            fix["rings"][layer], rings_before[layer], atol=0, rtol=0
        )
        for r in range(live_batch):
            target = int(writes[group, r])
            slot = int(record_slots[r])
            if r in ended_rows:
                expected_state = _fold(
                    states_before[layer][target],
                    fix["records"],
                    slot,
                    layer,
                    old_counts[r] + takes[r],
                ).to(state_dtype)
                torch.testing.assert_close(
                    fix["states"][layer][target], expected_state, **tolerance
                )
                last = snap_heads[r] + takes[r]
                expected_conv = torch.stack(
                    [
                        rings_before[layer][slot, (last - 3 + tap) % ring_rows]
                        for tap in range(3)
                    ],
                    dim=-1,
                )
                torch.testing.assert_close(
                    fix["convs"][layer][target], expected_conv, atol=0, rtol=0
                )
            else:
                torch.testing.assert_close(
                    fix["states"][layer][target],
                    states_before[layer][target],
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    fix["convs"][layer][target],
                    convs_before[layer][target],
                    atol=0,
                    rtol=0,
                )


@pytest.mark.parametrize(
    "num_heads,head_dim",
    [(4, 64), (12, 128), (16, 96)],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_commit_varied_head_geometries(
    num_heads, head_dim, state_dtype
):
    """Commit end-path matches reference across non-128 / non-pow2 head_dim and varied head counts."""
    from tokenspeed_kernel.platform import current_platform

    if current_platform().is_amd and head_dim != 128:
        pytest.skip("AMD Gluon retained commit registers head_dim=128 only")

    layers, groups, capacity, window, batch = 2, 2, 16, 4, 16
    fix = _build_fold_boundary_fixture(
        layers=layers,
        groups=groups,
        heads=num_heads,
        dim=head_dim,
        capacity=capacity,
        window=window,
        batch=batch,
        state_dtype=state_dtype,
        seed=301 + num_heads * 10 + head_dim,
    )
    pages = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    reads = pages.unsqueeze(0).expand(groups, batch).contiguous()
    writes = reads.clone()
    starts = torch.arange(
        0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
    )
    record_slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    request_slots = record_slots.clone()
    old_counts = [(r * 3) % (capacity - window + 1) for r in range(batch)]
    takes = [1 + (r % window) for r in range(batch)]
    snap_heads = [(r * 2) % fix["ring_rows"] for r in range(batch)]
    replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
    for r in range(batch):
        replay[r + 1, 0] = old_counts[r]
        replay[r + 1, 1] = snap_heads[r] + 1
    snapshot = torch.tensor(
        [[o, h] for o, h in zip(old_counts, snap_heads)],
        device="cuda",
        dtype=torch.int32,
    )
    accepted = torch.tensor(takes, device="cuda", dtype=torch.int32)
    stopped = torch.zeros((fix["slots"] + 2,), device="cuda", dtype=torch.bool)
    ended_rows = {0, 4, 8, 12}  # exact 25% of batch=16
    for r in ended_rows:
        stopped[request_slots[r]] = True

    states_before = [s.clone() for s in fix["states"]]
    commit = kda.resolve_kda_batched_retained_commit(
        torch.bfloat16,
        num_heads=num_heads,
        head_dim=head_dim,
        recurrent_layout="v_major",
    )
    assert commit is not None
    commit(
        descriptors=fix["descriptors"],
        group_indices=fix["group_indices"],
        read_indices=reads,
        write_indices=writes,
        accepted_length=accepted,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=fix["slots"],
        retained_correction=fix["records"][0],
        retained_key=fix["records"][1],
        retained_decay=fix["records"][2],
        retained_slot_state=replay,
        prepared_round_state=snapshot,
        request_slots=request_slots,
        request_stopped=stopped,
        draft_token_num=window,
        history_capacity=capacity,
        num_heads=num_heads,
        head_dim=head_dim,
        conv_width=4,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )

    tolerance = (
        dict(atol=2e-6, rtol=2e-6)
        if state_dtype == torch.float32
        else dict(atol=1e-5, rtol=8e-3)
    )
    for layer in range(layers):
        for r in range(batch):
            target = r + 1
            slot = r + 1
            if r in ended_rows:
                expected = _fold(
                    states_before[layer][target],
                    fix["records"],
                    slot,
                    layer,
                    old_counts[r] + takes[r],
                ).to(state_dtype)
                torch.testing.assert_close(
                    fix["states"][layer][target], expected, **tolerance
                )
            else:
                torch.testing.assert_close(
                    fix["states"][layer][target],
                    states_before[layer][target],
                    atol=0,
                    rtol=0,
                )


@pytest.mark.parametrize("ovf_mode", ["none", "partial_25pct", "all"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_prepare_overflow_ratios(ovf_mode, state_dtype):
    """Verify prepare numerical accuracy at 0%, 25%, and 100% overflow ratios plus padding isolation."""
    layers, groups, heads, dim, capacity, window = 3, 2, 12, 128, 16, 4
    live_batch = 8
    batch = live_batch + 1
    fix = _build_fold_boundary_fixture(
        layers=layers,
        groups=groups,
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        batch=batch,
        state_dtype=state_dtype,
        seed=351,
    )
    pad_slot = live_batch + 1
    if ovf_mode == "none":
        counts = [0, 1, 4, 8, 12, 3, 7, 12, 16]
    elif ovf_mode == "partial_25pct":
        # Exactly 2/8 live rows overflow (rows 2 and 6)
        counts = [0, 4, capacity - window + 1, 8, 12, 1, capacity, 3, 16]
    else:
        counts = [
            capacity - window + 1,
            capacity,
            capacity - window + 2,
            capacity,
            capacity - window + 1,
            capacity,
            capacity - window + 3,
            capacity,
            16,
        ]
    ring_states = [0, 4, 5, 6, 0, 3, 2, 4, 0]
    sources = torch.empty((groups, batch), device="cuda", dtype=torch.int32)
    lives = torch.empty((groups, batch), device="cuda", dtype=torch.int32)
    for g in range(groups):
        for r in range(batch):
            if r == live_batch:
                sources[g, r] = 0
                lives[g, r] = 0
            else:
                sources[g, r] = 1 + r
                lives[g, r] = 1 + r
    starts = torch.arange(
        0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
    )
    record_slots = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8, pad_slot], device="cuda", dtype=torch.int32
    )
    replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
    for r in range(batch):
        replay[int(record_slots[r]), 0] = counts[r]
        replay[int(record_slots[r]), 1] = ring_states[r]
    snapshot = torch.full((batch, 2), -99, device="cuda", dtype=torch.int32)

    states_before = [s.clone() for s in fix["states"]]
    convs_before = [c.clone() for c in fix["convs"]]
    rings_before = [rg.clone() for rg in fix["rings"]]
    replay_before = replay.clone()

    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
    )
    assert prepare is not None
    prepare(
        descriptors=fix["descriptors"],
        group_indices=fix["group_indices"],
        source_indices=sources,
        live_indices=lives,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=fix["slots"],
        retained_correction=fix["records"][0],
        retained_key=fix["records"][1],
        retained_decay=fix["records"][2],
        retained_slot_state=replay,
        prepared_round_state=snapshot,
        history_capacity=capacity,
        draft_token_num=window,
        num_heads=heads,
        head_dim=dim,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )

    tolerance = (
        dict(atol=2e-6, rtol=2e-5)
        if state_dtype == torch.float32
        else dict(atol=2e-3, rtol=4e-3)
    )
    # Prepare never modifies replay state or conv pools.
    torch.testing.assert_close(replay, replay_before, atol=0, rtol=0)
    for r in range(batch):
        c = counts[r]
        overflow = c < 0 or c > capacity - window
        expected_eff = 0 if overflow else c
        expected_head = ring_states[r] - 1 if ring_states[r] > 0 else 3
        assert snapshot[r].tolist() == [expected_eff, expected_head]

    for layer in range(layers):
        group = int(fix["group_indices"][layer])
        torch.testing.assert_close(
            fix["convs"][layer], convs_before[layer], atol=0, rtol=0
        )
        # Padding row must not touch page 0 or its sentinel ring.
        torch.testing.assert_close(
            fix["states"][layer][0], states_before[layer][0], atol=0, rtol=0
        )
        torch.testing.assert_close(
            fix["rings"][layer][pad_slot], rings_before[layer][pad_slot], atol=0, rtol=0
        )
        for r in range(live_batch):
            src_page = int(sources[group, r])
            live_page = int(lives[group, r])
            slot = int(record_slots[r])
            c = counts[r]
            overflow = c < 0 or c > capacity - window
            if overflow:
                expected = _fold(
                    states_before[layer][src_page], fix["records"], slot, layer, c
                ).to(state_dtype)
                torch.testing.assert_close(
                    fix["states"][layer][live_page], expected, **tolerance
                )
            else:
                torch.testing.assert_close(
                    fix["states"][layer][live_page],
                    states_before[layer][live_page],
                    atol=0,
                    rtol=0,
                )
            expected_ring = rings_before[layer][slot].clone()
            if ring_states[r] == 0:
                for tap in range(3):
                    expected_ring[tap] = convs_before[layer][src_page, :, tap]
            torch.testing.assert_close(
                fix["rings"][layer][slot], expected_ring, atol=0, rtol=0
            )


@pytest.mark.parametrize(
    "num_heads,head_dim",
    [(4, 64), (12, 128), (16, 96)],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_prepare_ratio_move_and_geometries(
    num_heads, head_dim, state_dtype
):
    """Prepare matches reference across invalid counts, unseeded page moves, and varied geometries."""

    layers, groups, capacity, window = 3, 2, 16, 4
    live_batch = 10
    batch = live_batch + 1  # +1 padding row with valid sentinel slot
    fix = _build_fold_boundary_fixture(
        layers=layers,
        groups=groups,
        heads=num_heads,
        dim=head_dim,
        capacity=capacity,
        window=window,
        batch=batch,
        state_dtype=state_dtype,
        seed=401 + num_heads * 10 + head_dim,
    )
    # Rows cover:
    # 0: count=0 unseeded same page
    # 1: count=1 seeded same page
    # 2: count=C-T (12) seeded same page (no fold)
    # 3: count=C-T+1 (13) seeded same page (overflow fold)
    # 4: count=C (16) unseeded same page (seed + overflow fold)
    # 5: count=-1 invalid same page
    # 6: count=C+1 (17) invalid moved page (pure copy, no fold)
    # 7: count=0 seeded moved page (pure copy)
    # 8: count=C (16) seeded moved page (source->live move + overflow fold)
    # 9: count=4 UNSEEDED moved page (source != live with distinct conv taps -> verifies seed reads source!)
    # 10: padding row (page=0, valid sentinel slot, count=C, unseeded)
    counts = [
        0,
        1,
        capacity - window,
        capacity - window + 1,
        capacity,
        -1,
        capacity + 1,
        0,
        capacity,
        4,
        capacity,
    ]
    ring_states = [0, 4, 5, 6, 0, 3, 2, 4, 5, 0, 0]
    move_rows = {6, 7, 8, 9}
    pad_slot = live_batch + 1
    sources = torch.empty((groups, batch), device="cuda", dtype=torch.int32)
    lives = torch.empty((groups, batch), device="cuda", dtype=torch.int32)
    for g in range(groups):
        for r in range(batch):
            if r == live_batch:
                sources[g, r] = 0
                lives[g, r] = 0
            else:
                sources[g, r] = 1 + r
                lives[g, r] = (1 + r + live_batch) if r in move_rows else (1 + r)
    # Guarantee distinct conv taps between source and live for unseeded move row 9.
    for layer in range(layers):
        fix["convs"][layer][1 + 9 + live_batch].neg_()
    starts = torch.arange(
        0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
    )
    record_slots = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, pad_slot], device="cuda", dtype=torch.int32
    )
    replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
    for r in range(batch):
        replay[int(record_slots[r]), 0] = counts[r]
        replay[int(record_slots[r]), 1] = ring_states[r]
    snapshot = torch.full((batch, 2), -99, device="cuda", dtype=torch.int32)

    states_before = [s.clone() for s in fix["states"]]
    convs_before = [c.clone() for c in fix["convs"]]
    rings_before = [rg.clone() for rg in fix["rings"]]
    records_before = tuple(rec.clone() for rec in fix["records"])
    replay_before = replay.clone()
    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16,
        num_heads=num_heads,
        head_dim=head_dim,
        recurrent_layout="v_major",
    )
    assert prepare is not None
    prepare(
        descriptors=fix["descriptors"],
        group_indices=fix["group_indices"],
        source_indices=sources,
        live_indices=lives,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=fix["slots"],
        retained_correction=fix["records"][0],
        retained_key=fix["records"][1],
        retained_decay=fix["records"][2],
        retained_slot_state=replay,
        prepared_round_state=snapshot,
        history_capacity=capacity,
        draft_token_num=window,
        num_heads=num_heads,
        head_dim=head_dim,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )

    tolerance = (
        dict(atol=2e-6, rtol=2e-5)
        if state_dtype == torch.float32
        else dict(atol=2e-3, rtol=4e-3)
    )
    torch.testing.assert_close(replay, replay_before, atol=0, rtol=0)
    for rec_after, rec_before in zip(fix["records"], records_before):
        torch.testing.assert_close(rec_after, rec_before, atol=0, rtol=0)
    for r in range(batch):
        c = counts[r]
        overflow = c < 0 or c > capacity - window
        expected_eff = 0 if overflow else c
        expected_head = ring_states[r] - 1 if ring_states[r] > 0 else 3
        assert snapshot[r].tolist() == [expected_eff, expected_head]

    for layer in range(layers):
        group = int(fix["group_indices"][layer])
        torch.testing.assert_close(
            fix["convs"][layer], convs_before[layer], atol=0, rtol=0
        )
        torch.testing.assert_close(
            fix["states"][layer][0], states_before[layer][0], atol=0, rtol=0
        )
        torch.testing.assert_close(
            fix["rings"][layer][pad_slot], rings_before[layer][pad_slot], atol=0, rtol=0
        )
        for r in range(live_batch):
            src_page = int(sources[group, r])
            live_page = int(lives[group, r])
            slot = int(record_slots[r])
            c = counts[r]
            overflow = c < 0 or c > capacity - window
            fold_n = c if (overflow and 0 < c <= capacity) else 0
            if src_page != live_page:
                torch.testing.assert_close(
                    fix["states"][layer][src_page],
                    states_before[layer][src_page],
                    atol=0,
                    rtol=0,
                )
            if overflow or src_page != live_page:
                if fold_n > 0:
                    expected = _fold(
                        states_before[layer][src_page],
                        records_before,
                        slot,
                        layer,
                        fold_n,
                    ).to(state_dtype)
                    torch.testing.assert_close(
                        fix["states"][layer][live_page], expected, **tolerance
                    )
                else:
                    torch.testing.assert_close(
                        fix["states"][layer][live_page],
                        states_before[layer][src_page],
                        atol=0,
                        rtol=0,
                    )
            else:
                torch.testing.assert_close(
                    fix["states"][layer][live_page],
                    states_before[layer][live_page],
                    atol=0,
                    rtol=0,
                )
            expected_ring = rings_before[layer][slot].clone()
            if ring_states[r] == 0:
                for tap in range(3):
                    expected_ring[tap] = convs_before[layer][src_page, :, tap]
            torch.testing.assert_close(
                fix["rings"][layer][slot], expected_ring, atol=0, rtol=0
            )


def test_batched_retained_fold_kernels_reuse_compilation_across_ratios_and_batches():
    """Varying batch size, active ratio, fold count, and page-move must not recompile commit or prepare."""
    from tokenspeed_kernel.ops.attention.kda._retained import _kernels
    from tokenspeed_kernel.ops.attention.kda._triton.retained import (
        retained_batched_prepare_kernel,
    )

    layers, groups, heads, dim, capacity, window = 3, 2, 12, 128, 16, 4
    max_bs = 64
    fix = _build_fold_boundary_fixture(
        layers=layers,
        groups=groups,
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        batch=max_bs,
        state_dtype=torch.bfloat16,
        seed=501,
    )
    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
    )
    commit = kda.resolve_kda_batched_retained_commit(
        torch.bfloat16, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
    )
    assert prepare is not None and commit is not None
    kernels, _ = _kernels()

    def _run_prepare(batch: int, ovf_count: int, rec_count: int, move: bool):
        base_pages = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        src = base_pages.unsqueeze(0).expand(groups, batch).contiguous()
        live = (
            (base_pages + batch if move else base_pages)
            .unsqueeze(0)
            .expand(groups, batch)
            .contiguous()
        )
        starts = torch.arange(
            0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
        )
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
        replay[1 : batch + 1, 0] = 4
        replay[1 : batch + 1, 1] = 4
        if ovf_count > 0:
            replay[1 : ovf_count + 1, 0] = rec_count
        snapshot = torch.zeros((batch, 2), device="cuda", dtype=torch.int32)
        prepare(
            descriptors=fix["descriptors"],
            group_indices=fix["group_indices"],
            source_indices=src,
            live_indices=live,
            query_start_loc=starts,
            record_slots=slots,
            record_slot_count=fix["slots"],
            retained_correction=fix["records"][0],
            retained_key=fix["records"][1],
            retained_decay=fix["records"][2],
            retained_slot_state=replay,
            prepared_round_state=snapshot,
            history_capacity=capacity,
            draft_token_num=window,
            num_heads=heads,
            head_dim=dim,
            conv_state_dtype=torch.bfloat16,
            recurrent_state_dtype=torch.bfloat16,
        )

    def _run_commit(batch: int, end_count: int, old_count: int, take: int):
        base_pages = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        src = base_pages.unsqueeze(0).expand(groups, batch).contiguous()
        live = src.clone()
        starts = torch.arange(
            0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
        )
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
        replay[1 : batch + 1, 0] = old_count
        replay[1 : batch + 1, 1] = 4
        # Decoupled valid snapshot so ended rows actually fold old_count + take records (1..16).
        snapshot = torch.zeros((batch, 2), device="cuda", dtype=torch.int32)
        snapshot[:, 0] = old_count
        snapshot[:, 1] = 3
        stopped = torch.zeros((fix["slots"] + 2,), device="cuda", dtype=torch.bool)
        if end_count > 0:
            stopped[1 : end_count + 1] = True
        accepted = torch.full((batch,), take, device="cuda", dtype=torch.int32)
        commit(
            descriptors=fix["descriptors"],
            group_indices=fix["group_indices"],
            read_indices=src,
            write_indices=live,
            accepted_length=accepted,
            query_start_loc=starts,
            record_slots=slots,
            record_slot_count=fix["slots"],
            retained_correction=fix["records"][0],
            retained_key=fix["records"][1],
            retained_decay=fix["records"][2],
            retained_slot_state=replay,
            prepared_round_state=snapshot,
            request_slots=slots,
            request_stopped=stopped,
            draft_token_num=window,
            history_capacity=capacity,
            num_heads=heads,
            head_dim=dim,
            conv_width=4,
            conv_state_dtype=torch.bfloat16,
            recurrent_state_dtype=torch.bfloat16,
        )

    def _warm():
        _run_prepare(4, 1, 16, False)
        _run_commit(4, 1, 8, 4)

    sweep = [
        ("prepare", 1, 0, 4, False),
        ("prepare", 1, 1, 16, False),
        ("prepare", 4, 0, 4, False),
        ("prepare", 4, 4, 13, True),
        ("prepare", 16, 4, 13, False),
        ("prepare", 16, 16, 16, True),
        ("prepare", 64, 0, 4, False),
        ("prepare", 64, 16, 16, False),
        ("prepare", 64, 64, 16, True),
        ("commit", 1, 0, 0, 1),
        ("commit", 1, 1, 0, 1),
        ("commit", 4, 1, 4, 4),
        ("commit", 16, 0, 8, 2),
        ("commit", 16, 1, 12, 4),
        ("commit", 16, 4, 8, 4),
        ("commit", 16, 16, 12, 4),
        ("commit", 64, 0, 4, 1),
        ("commit", 64, 16, 8, 4),
        ("commit", 64, 64, 12, 4),
    ]

    def _run(case):
        kind, *params = case
        if kind == "prepare":
            _run_prepare(*params)
        else:
            _run_commit(*params)

    assert_warmup_covers(
        (retained_batched_prepare_kernel, kernels.retained_batched_commit_kernel),
        _warm,
        _run,
        sweep,
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_prepare_sanitizes_invalid_counts_before_ended_commit(
    state_dtype,
):
    """Invalid replay counts (-1 and C+1) are cleared by prepare and cleanly folded by ended commit."""
    layers, groups, heads, dim, capacity, window = 3, 2, 12, 128, 16, 4
    batch = 4
    fix = _build_fold_boundary_fixture(
        layers=layers,
        groups=groups,
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        batch=batch,
        state_dtype=state_dtype,
        seed=451,
    )
    ring_rows = fix["ring_rows"]
    # Row 0: -1 (invalid, seeded); Row 1: C+1 (invalid, unseeded); Row 2: C (overflow, seeded); Row 3: 4 (normal)
    counts = [-1, capacity + 1, capacity, 4]
    ring_states = [5, 0, 4, 2]
    takes = [3, 2, 4, 1]
    pages = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    sources = pages.unsqueeze(0).expand(groups, batch).contiguous()
    lives = sources.clone()
    starts = torch.arange(
        0, (batch + 1) * window, window, device="cuda", dtype=torch.int32
    )
    record_slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    request_slots = record_slots.clone()
    replay = torch.zeros((fix["slots"], 2), device="cuda", dtype=torch.int32)
    for r in range(batch):
        replay[r + 1, 0] = counts[r]
        replay[r + 1, 1] = ring_states[r]
    snapshot = torch.full((batch, 2), -99, device="cuda", dtype=torch.int32)

    states_before = [s.clone() for s in fix["states"]]
    records_before = tuple(rec.clone() for rec in fix["records"])
    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
    )
    commit = kda.resolve_kda_batched_retained_commit(
        torch.bfloat16, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
    )
    assert prepare is not None and commit is not None

    prepare(
        descriptors=fix["descriptors"],
        group_indices=fix["group_indices"],
        source_indices=sources,
        live_indices=lives,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=fix["slots"],
        retained_correction=fix["records"][0],
        retained_key=fix["records"][1],
        retained_decay=fix["records"][2],
        retained_slot_state=replay,
        prepared_round_state=snapshot,
        history_capacity=capacity,
        draft_token_num=window,
        num_heads=heads,
        head_dim=dim,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )
    # Invalid counts (-1, C+1) and overflow (C) all become effective count 0 in snapshot.
    assert snapshot[:, 0].tolist() == [0, 0, 0, 4]
    expected_heads = [rs - 1 if rs > 0 else 3 for rs in ring_states]
    assert snapshot[:, 1].tolist() == expected_heads

    states_after_prepare = [s.clone() for s in fix["states"]]
    rings_after_prepare = [rg.clone() for rg in fix["rings"]]
    stopped = torch.zeros((fix["slots"] + 2,), device="cuda", dtype=torch.bool)
    for r in range(batch):
        stopped[request_slots[r]] = True
    accepted = torch.tensor(takes, device="cuda", dtype=torch.int32)

    commit(
        descriptors=fix["descriptors"],
        group_indices=fix["group_indices"],
        read_indices=sources,
        write_indices=lives,
        accepted_length=accepted,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=fix["slots"],
        retained_correction=fix["records"][0],
        retained_key=fix["records"][1],
        retained_decay=fix["records"][2],
        retained_slot_state=replay,
        prepared_round_state=snapshot,
        request_slots=request_slots,
        request_stopped=stopped,
        draft_token_num=window,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_width=4,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )

    tolerance = (
        dict(atol=2e-6, rtol=2e-6)
        if state_dtype == torch.float32
        else dict(atol=1e-5, rtol=8e-3)
    )
    for r in range(batch):
        assert replay[r + 1].tolist() == [0, 0]
    for rec_after, rec_before in zip(fix["records"], records_before):
        torch.testing.assert_close(rec_after, rec_before, atol=0, rtol=0)
    for layer in range(layers):
        for r in range(batch):
            target = r + 1
            slot = r + 1
            eff_old = (
                0 if (counts[r] < 0 or counts[r] > capacity - window) else counts[r]
            )
            if counts[r] < 0 or counts[r] > capacity:
                # Prepare must have left state untouched for invalid counts (-1 and C+1).
                torch.testing.assert_close(
                    states_after_prepare[layer][target],
                    states_before[layer][target],
                    atol=0,
                    rtol=0,
                )
            expected_state = _fold(
                states_after_prepare[layer][target],
                records_before,
                slot,
                layer,
                eff_old + takes[r],
            ).to(state_dtype)
            torch.testing.assert_close(
                fix["states"][layer][target], expected_state, **tolerance
            )
            last = expected_heads[r] + takes[r]
            expected_conv = torch.stack(
                [
                    rings_after_prepare[layer][slot, (last - 3 + tap) % ring_rows]
                    for tap in range(3)
                ],
                dim=-1,
            )
            torch.testing.assert_close(
                fix["convs"][layer][target], expected_conv, atol=0, rtol=0
            )
