"""Just-in-time space allocation for atomic checkpoints on a shared filesystem.

The existing reserve is never opened with O_TRUNC. Only ENOSPC while allocating
the actual checkpoint can consume it. Local flock cannot exclude other users.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import errno
import fcntl
import json
import os
from pathlib import Path
import stat
import uuid
import warnings


def _allocated(path):
    return path.stat().st_blocks * 512


def _available(path):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize


def reserve_status(reserve_path):
    path = Path(reserve_path).absolute()
    s = path.stat()
    capacity_file = path.with_suffix(path.suffix + '.capacity.json')
    return dict(reserve_path=str(path), size_bytes=s.st_size,
                allocated_bytes=s.st_blocks * 512, available_bytes=_available(path.parent),
                capacity_bytes=json.loads(capacity_file.read_text())['capacity_bytes']
                if capacity_file.exists() else s.st_size)


class _BoundedWriter:
    def __init__(self, file, limit):
        self.file, self.limit, self.high_water = file, limit, 0

    def write(self, data):
        size = memoryview(data).nbytes
        end = self.tell() + size
        if end > self.limit:
            raise OSError(errno.EFBIG, 'Checkpoint exceeded its preallocated budget; increase budget_bytes.')
        view = memoryview(data).cast('B')
        count = 0
        while count < size:
            written = self.file.write(view[count:])
            if not written:
                raise OSError(errno.EIO, 'Checkpoint writer made no progress.')
            count += written
        self.high_water = max(self.high_water, self.tell())
        return count

    def seek(self, offset, whence=os.SEEK_SET):
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END):
            raise ValueError('Invalid seek whence.')
        base = 0 if whence == os.SEEK_SET else self.tell() if whence == os.SEEK_CUR else self.high_water
        position = base + offset
        if not 0 <= position <= self.limit:
            raise OSError(errno.EFBIG, 'Seek exceeds checkpoint allocation.')
        return self.file.seek(position)

    def tell(self):
        return self.file.tell()

    def flush(self):
        return self.file.flush()


class DiskReserve:
    """Use only with a real disposable, preallocated reserve file, never a model."""
    def __init__(self, reserve_path, *, max_attempts=4, release_chunk_bytes=16 * 2**20):
        self.path = Path(reserve_path).absolute()
        self.max_attempts, self.release_chunk_bytes = max_attempts, release_chunk_bytes
        if max_attempts < 1 or release_chunk_bytes < 1:
            raise ValueError('Allocation attempts and release chunk must be positive.')

    def _event(self, event, *, required=True, **fields):
        row = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), event=event,
                   reserve_size_bytes=self.path.stat().st_size, **fields)
        try:
            with self.path.with_suffix(self.path.suffix+'.events.jsonl').open('a') as file:
                file.write(json.dumps(row)+'\n')
                file.flush()
                os.fsync(file.fileno())
        except OSError:
            if required:
                raise
            warnings.warn(f'Could not journal disk reserve event: {event}', RuntimeWarning)

    def _capacity(self, initial_size):
        path = self.path.with_suffix(self.path.suffix+'.capacity.json')
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            capacity = json.loads(path.read_text())['capacity_bytes']
            if not isinstance(capacity, int) or capacity < initial_size:
                raise ValueError('Invalid reserve capacity record.')
            return capacity
        with os.fdopen(fd, 'w') as file:
            json.dump(dict(capacity_bytes=initial_size), file)
            file.flush()
            os.fsync(file.fileno())
        return initial_size

    def _refill(self, reserve, capacity, amount):
        current = os.fstat(reserve.fileno()).st_size
        amount = max(0, min(amount, capacity-current, _available(self.path.parent)))
        if not amount:
            return 0
        try:
            os.posix_fallocate(reserve.fileno(), current, amount)
            os.fsync(reserve.fileno())
            return amount
        except OSError:
            # fallocate may have allocated a prefix before failing. Avoid sparse
            # logical regrowth masquerading as recovered reserve capacity.
            os.ftruncate(reserve.fileno(), current)
            os.fsync(reserve.fileno())
            return 0

    def _allocate(self, file, reserve, budget):
        released = 0
        for attempt in range(self.max_attempts):
            try:
                os.posix_fallocate(file.fileno(), 0, budget)
                return released
            except OSError as exc:
                if exc.errno != errno.ENOSPC or attempt == self.max_attempts-1:
                    raise
                current = os.fstat(reserve.fileno()).st_size
                allocated = min(budget, os.fstat(file.fileno()).st_blocks*512)
                remaining = budget-allocated
                shortage = max(0, remaining-_available(self.path.parent))
                amount = max(shortage, min(remaining, self.release_chunk_bytes))
                # Even if another user takes released space, never spend more
                # than one checkpoint's budget during this transaction.
                amount = min(amount, current, budget-released)
                if amount <= 0:
                    raise
                self._event('release_intent', bytes=amount, budget_bytes=budget)
                os.ftruncate(reserve.fileno(), current-amount)
                os.fsync(reserve.fileno())
                released += amount
                self._event('released_for_immediate_allocation', bytes=amount)
        raise AssertionError('Allocation loop did not terminate')

    @contextmanager
    def checkpoint_file(self, destination, *, budget_bytes):
        """Yield a bounded file-like object; fsync and publish only on success.

        budget_bytes is a hard upper limit, including serialization overhead and
        optimizer state. An existing destination remains intact on writer errors.
        Never call this at training startup just to free disk space.
        """
        if not isinstance(budget_bytes, int) or isinstance(budget_bytes, bool) or budget_bytes <= 0:
            raise ValueError('budget_bytes must be a positive integer.')
        destination = Path(destination).absolute()
        if self.path.is_symlink() or destination.is_symlink() or self.path == destination:
            raise ValueError('Reserve and checkpoint must be distinct regular files, without symlinks.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix+'.lock')
        with lock_path.open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            flags = os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
            with os.fdopen(os.open(self.path, flags), 'r+b', buffering=0) as reserve:
                s = os.fstat(reserve.fileno())
                if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
                    raise ValueError('Reserve must be a regular file with one hard link.')
                if s.st_blocks*512 < s.st_size:
                    raise ValueError('Reserve is sparse; logical size is not reserved capacity.')
                if s.st_dev != destination.parent.stat().st_dev:
                    raise ValueError('Reserve and checkpoint must be on the same filesystem.')
                if destination.exists() and os.path.samefile(destination, self.path):
                    raise ValueError('Checkpoint aliases the reserve file.')
                initial_size = s.st_size
                capacity = self._capacity(initial_size)
                old_blocks = _allocated(destination) if destination.exists() else 0
                temp = destination.with_name(f'.{destination.name}.{uuid.uuid4().hex}.partial')
                published = False
                released = 0
                self._event('checkpoint_begin', destination=str(destination), temporary=str(temp),
                            budget_bytes=budget_bytes)
                try:
                    with temp.open('x+b', buffering=0) as file:
                        self._allocate(file, reserve, budget_bytes)
                        # Also recover the actual amount if allocation raised
                        # after reserve truncation: finally uses fstat, not a return.
                        writer = _BoundedWriter(file, budget_bytes)
                        yield writer
                        if writer.high_water == 0:
                            raise ValueError('Refusing to publish an empty checkpoint.')
                        file.flush()
                        os.ftruncate(file.fileno(), writer.high_water)
                        os.fsync(file.fileno())
                    released = initial_size-os.fstat(reserve.fileno()).st_size
                    unused = max(0, budget_bytes-writer.high_water)
                    refill = self._refill(reserve, capacity, min(released, unused))
                    os.replace(temp, destination)
                    published = True
                    directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                    # Reclaim space from an overwritten checkpoint immediately.
                    refill += self._refill(reserve, capacity, old_blocks)
                    self._event('checkpoint_committed', required=False,
                                destination=str(destination), bytes=writer.high_water,
                                reserve_released_bytes=released, reserve_refilled_bytes=refill)
                except BaseException:
                    if not published:
                        temp.unlink(missing_ok=True)
                        released = max(0, initial_size-os.fstat(reserve.fileno()).st_size)
                        refill = self._refill(reserve, capacity, released)
                        self._event('checkpoint_aborted', required=False,
                                    destination=str(destination), reserve_released_bytes=released,
                                    reserve_refilled_bytes=refill,
                                    reserve_unreclaimed_bytes=released-refill)
                    raise

    def save_torch(self, checkpoint, destination, *, budget_bytes):
        """Import torch only inside the caller's training process."""
        import torch
        with self.checkpoint_file(destination, budget_bytes=budget_bytes) as file:
            torch.save(checkpoint, file)


def main():
    parser = argparse.ArgumentParser(description='Read live reserve status; never releases space.')
    parser.add_argument('--reserve', default='disk_reserve/future_runs_reserve.bin')
    args = parser.parse_args()
    print(json.dumps(reserve_status(args.reserve), indent=2))


if __name__ == '__main__':
    main()
