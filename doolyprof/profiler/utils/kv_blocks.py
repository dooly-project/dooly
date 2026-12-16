"""Physical KV allocations for independent synthetic requests."""


def allocate_block_rows(rng, capacity, batch_size, blocks_per_sequence):
    """Randomize placement without aliasing writable blocks across positions/requests."""
    needed = batch_size * blocks_per_sequence
    if min(batch_size, blocks_per_sequence) < 1 or needed > capacity:
        raise ValueError('Synthetic KV allocation exceeds physical cache capacity')
    return rng.choice(capacity, size=needed, replace=False).reshape(
        batch_size, blocks_per_sequence).tolist()
