"""Bounded priority queue tests: control traffic is never silently dropped."""

from __future__ import annotations

import pytest

from pip_core.ipc.envelope import MessagePriority, MessageType, make_envelope
from pip_core.ipc.errors import BackpressureError
from pip_core.ipc.queues import (
    ARTIFACT_QUEUE_MAX_BYTES,
    ARTIFACT_QUEUE_MAX_ITEMS,
    CONTROL_QUEUE_MAX_BYTES,
    CONTROL_QUEUE_MAX_ITEMS,
    BoundedQueue,
    QueuePolicy,
    make_artifact_queue,
    make_control_queue,
    message_size,
)


def envelope(priority: MessagePriority = MessagePriority.NORMAL, *, tag: str = "a") -> object:
    return make_envelope(
        MessageType.EVENTS,
        request_id=f"req_{tag}",
        boot_id="boot_fixture",
        seq=0,
        generation=0,
        sent_at_monotonic_ms=100,
        payload={"tag": tag},
        priority=priority,
    )


def test_bounds_must_be_positive() -> None:
    with pytest.raises(ValueError):
        BoundedQueue(name="bad", max_items=0, max_bytes=10)
    with pytest.raises(ValueError):
        BoundedQueue(name="bad", max_items=10, max_bytes=0)


def test_control_queue_rejects_overflow() -> None:
    queue = make_control_queue(max_items=1, max_bytes=4096)
    queue.put(envelope(), 10)
    with pytest.raises(BackpressureError) as caught:
        queue.put(envelope(), 10)
    assert caught.value.queue == "control"
    assert queue.stats.rejected == 1
    assert len(queue) == 1


def test_artifact_queue_sheds_its_lowest_priority_item() -> None:
    queue = make_artifact_queue(max_items=2, max_bytes=4096)
    low = envelope(MessagePriority.LOW, tag="low")
    queue.put(low, 10)
    high = envelope(MessagePriority.HIGH, tag="high")
    queue.put(high, 10)
    control = envelope(MessagePriority.CONTROL, tag="control")
    stored = queue.put(control, 10)
    assert stored is not None
    assert queue.stats.dropped == 1
    delivered = queue.get()
    assert delivered.envelope.priority is MessagePriority.CONTROL
    assert queue.get().envelope.priority is MessagePriority.HIGH
    assert queue.try_get() is None


def test_artifact_queue_drops_an_incoming_item_worse_than_everything_queued() -> None:
    queue = make_artifact_queue(max_items=1, max_bytes=4096)
    queue.put(envelope(MessagePriority.HIGH, tag="high"), 10)
    dropped = queue.put(envelope(MessagePriority.LOW, tag="low"), 10)
    assert dropped is None
    assert queue.stats.dropped == 1
    assert queue.get().envelope.priority is MessagePriority.HIGH


def test_artifact_queue_drops_an_item_larger_than_the_byte_cap() -> None:
    queue = make_artifact_queue(max_items=8, max_bytes=64)
    assert queue.put(envelope(), 65) is None
    assert queue.stats.dropped == 1


def test_queue_orders_control_then_high_then_normal_then_low() -> None:
    queue = make_control_queue(max_items=8, max_bytes=64 * 1024)
    order = [
        MessagePriority.LOW,
        MessagePriority.NORMAL,
        MessagePriority.HIGH,
        MessagePriority.CONTROL,
    ]
    for priority in order:
        queue.put(envelope(priority), 10)
    got = [queue.get().envelope.priority for _ in range(4)]
    assert got == [
        MessagePriority.CONTROL,
        MessagePriority.HIGH,
        MessagePriority.NORMAL,
        MessagePriority.LOW,
    ]


def test_same_priority_is_fifo() -> None:
    queue = make_control_queue(max_items=8, max_bytes=64 * 1024)
    for tag in ("a", "b", "c"):
        queue.put(envelope(tag=tag), 10)
    tags = [queue.get().envelope.payload["tag"] for _ in range(3)]
    assert tags == ["a", "b", "c"]


def test_byte_accounting_tracks_consumption() -> None:
    queue = make_control_queue(max_items=8, max_bytes=64 * 1024)
    queue.put(envelope(), 120)
    queue.put(envelope(), 80)
    assert queue.byte_count == 200
    assert queue.stats.max_bytes_seen == 200
    queue.get()
    assert queue.byte_count == 80


def test_clear_discards_everything_and_reports_the_count() -> None:
    queue = make_control_queue(max_items=8, max_bytes=64 * 1024)
    queue.put(envelope(), 10)
    queue.put(envelope(), 10)
    assert queue.clear() == 2
    assert queue.byte_count == 0
    assert queue.try_get() is None


def test_stats_are_a_copy_not_a_live_view() -> None:
    queue = make_control_queue(max_items=8, max_bytes=64 * 1024)
    queue.put(envelope(), 10)
    stats = queue.stats
    queue.get()
    assert stats.accepted == 1
    assert stats.delivered == 0
    assert queue.stats.delivered == 1


def test_negative_size_is_rejected() -> None:
    queue = make_control_queue()
    with pytest.raises(ValueError):
        queue.put(envelope(), -1)


def test_default_policies_are_asymmetric_by_design() -> None:
    control = make_control_queue()
    artifact = make_artifact_queue()
    assert control.policy is QueuePolicy.REJECT
    assert artifact.policy is QueuePolicy.DROP_LOWEST
    assert control.max_items == CONTROL_QUEUE_MAX_ITEMS
    assert control.max_bytes == CONTROL_QUEUE_MAX_BYTES
    assert artifact.max_items == ARTIFACT_QUEUE_MAX_ITEMS
    assert artifact.max_bytes == ARTIFACT_QUEUE_MAX_BYTES
    assert artifact.max_bytes > control.max_bytes


def test_message_size_matches_the_encoded_frame() -> None:
    from pip_core.ipc.framing import encode_frame

    item = envelope()
    expected = len(encode_frame(item.model_dump(mode="json")))
    assert message_size(item) == expected
    assert message_size(item) > 0
