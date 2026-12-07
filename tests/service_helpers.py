"""An in-memory Kafka stand-in for the service tests (a log per topic, offsets per group)."""

import threading
import time

from dardcollect.service.kit import Record


class InMemoryCluster:
    def __init__(self):
        self._log = {}
        self._committed = {}
        self._cond = threading.Condition()

    def append(self, topic, value, key):
        with self._cond:
            log = self._log.setdefault(topic, [])
            rec = Record(topic=topic, value=value, key=key, offset=len(log))
            log.append(rec)
            self._cond.notify_all()

    def producer(self):
        return _Producer(self)

    def consumer(self, group, topics):
        return _Consumer(self, group, topics)

    def records(self, topic):
        with self._cond:
            return list(self._log.get(topic, []))

    def committed(self, group, topic):
        with self._cond:
            return self._committed.get((group, topic), 0)

    def commit(self, group, topic, next_offset):
        with self._cond:
            key = (group, topic)
            self._committed[key] = max(self._committed.get(key, 0), next_offset)


class _Producer:
    def __init__(self, cluster):
        self._c = cluster

    def publish(self, topic, value, key=None):
        self._c.append(topic, value, key)

    def flush(self, timeout=10.0):
        return None


class _Consumer:
    def __init__(self, cluster, group, topics):
        self._c, self._group, self._topics = cluster, group, list(topics)
        self._pos = {t: cluster.committed(group, t) for t in self._topics}

    def poll(self, timeout=1.0):
        end = time.monotonic() + timeout
        with self._c._cond:
            while True:
                for t in self._topics:
                    log = self._c._log.get(t, [])
                    if self._pos[t] < len(log):
                        self._pos[t] += 1
                        return log[self._pos[t] - 1]
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._c._cond.wait(left)

    def commit(self, record):
        self._c.commit(self._group, record.topic, record.offset + 1)

    def close(self):
        return None
