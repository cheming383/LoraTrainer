"""Keep Windows awake while work is active; never synthesize keyboard input."""
import argparse
import ctypes
import os
import threading
import time
from pathlib import Path


class PowerKeeper:
    def __init__(self, interval=600):
        self.interval = interval
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.thread = None
        self.state = 'idle'
        self.error = ''

    def start(self):
        if self.thread and self.thread.is_alive():
            return self
        self._stop.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self._ready.wait(timeout=3)
        return self

    def _run(self):
        if os.name != 'nt':
            self.state = 'unsupported'
            self._ready.set()
            return
        api = ctypes.windll.kernel32.SetThreadExecutionState
        api.argtypes = [ctypes.c_uint]
        api.restype = ctypes.c_uint
        try:
            while not self._stop.is_set():
                if not api(0x80000001):
                    raise OSError('Windows 拒绝防休眠请求')
                self.state = 'active'
                self._ready.set()
                if self._stop.wait(self.interval):
                    break
        except Exception as exc:
            self.error, self.state = str(exc), 'failed'
            self._ready.set()
        finally:
            api(0x80000000)
            if self.state != 'failed':
                self.state = 'idle'

    def close(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=4)

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()


def watch(pid, status_file, interval=600):
    if os.name != 'nt':
        return 0
    from ctypes import wintypes
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.OpenProcess(0x00100000, False, pid)
    if not handle:
        return 1
    def report(keeper):
        if status_file:
            from dataset_store import atomic_json
            atomic_json(Path(status_file), {'state': keeper.state, 'error': keeper.error,
                                           'pid': pid, 'checked_at': time.time()})
    try:
        with PowerKeeper(interval) as keeper:
            report(keeper)
            while api.WaitForSingleObject(handle, 1000) == 0x102:
                if keeper.state == 'failed':
                    report(keeper)
                    return 2
            report(keeper)
        report(keeper)
    finally:
        api.CloseHandle(handle)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--status-file', default='')
    parser.add_argument('--interval', type=float, default=600)
    args = parser.parse_args()
    raise SystemExit(watch(args.pid, args.status_file, args.interval))
