"""Client-area capture. One GDI surface per trading worker, no background polling."""
import ctypes as ct
import logging
import struct
import sys
import threading
from contextlib import ExitStack, contextmanager

from PIL import Image, ImageGrab


CLIENT_SIZE = (1920, 1080)
_worker = threading.local()


def _bind(lib, name, result, *args):
    func = getattr(lib, name)
    func.restype, func.argtypes = result, args
    return func


def _bitblt(stack):
    """Allocate a top-down 32-bit DIB and unwind partial allocations on failure."""
    user = ct.WinDLL("user32", use_last_error=True)
    gdi = ct.WinDLL("gdi32", use_last_error=True)
    handle, integer = ct.c_void_p, ct.c_int
    get_dc = _bind(user, "GetDC", handle, handle)
    release_dc = _bind(user, "ReleaseDC", integer, handle, handle)
    create_dc = _bind(gdi, "CreateCompatibleDC", handle, handle)
    delete_dc = _bind(gdi, "DeleteDC", integer, handle)
    create_dib = _bind(gdi, "CreateDIBSection", handle, handle, handle, ct.c_uint,
                       ct.POINTER(handle), handle, ct.c_uint32)
    select = _bind(gdi, "SelectObject", handle, handle, handle)
    delete_object = _bind(gdi, "DeleteObject", integer, handle)
    copy = _bind(gdi, "BitBlt", integer, handle, integer, integer, integer, integer,
                 handle, integer, integer, ct.c_uint32)
    flush = _bind(gdi, "GdiFlush", integer)

    screen = get_dc(None)
    if not screen:
        raise ct.WinError(ct.get_last_error())
    stack.callback(release_dc, None, screen)
    memory = create_dc(screen)
    if not memory:
        raise ct.WinError(ct.get_last_error())
    stack.callback(delete_dc, memory)

    width, height = CLIENT_SIZE
    # BITMAPINFOHEADER, BI_RGB. Negative height puts the first row at the top.
    header = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    bits = handle()
    bitmap = create_dib(screen, header, 0, ct.byref(bits), None, 0)
    if not bitmap:
        raise ct.WinError(ct.get_last_error())
    stack.callback(delete_object, bitmap)
    old = select(memory, bitmap)
    if not old:
        raise ct.WinError(ct.get_last_error())
    stack.callback(select, memory, old)
    if not bits.value:
        raise OSError("CreateDIBSection returned an empty buffer")
    stride = width * 4
    buffer = (ct.c_ubyte * (height * stride)).from_address(bits.value)

    def grab(rect):
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        if not (0 < w <= width and 0 < h <= height):
            raise ValueError("Invalid capture size")
        if not copy(memory, 0, 0, w, h, screen, left, top, 0x00CC0020) or not flush():
            raise ct.WinError(ct.get_last_error())
        # frombytes copies only the requested rectangle. Older frames remain
        # independent for inventory comparisons and asynchronous PNG encoding.
        return Image.frombytes("RGB", (w, h), buffer, "raw", "BGRX", stride, 1)

    return grab


def _pillow(rect):
    return ImageGrab.grab(rect, all_screens=True)


@contextmanager
def capture_session():
    """Open lazily on the first frame and release GDI on the creating thread."""
    if hasattr(_worker, "stack"):
        yield
        return
    with ExitStack() as stack:
        _worker.stack = stack
        _worker.backend = None if sys.platform == "win32" else _pillow
        try:
            yield
        finally:
            del _worker.backend, _worker.stack


def grab(rect):
    if not hasattr(_worker, "stack"):
        # Standalone diagnostics do not own a trading worker.
        with capture_session():
            return grab(rect)
    if _worker.backend is _pillow:
        return _pillow(rect)
    try:
        if _worker.backend is None:
            _worker.backend = _bitblt(_worker.stack)
        return _worker.backend(rect)
    except OSError as exc:
        _worker.stack.close()
        _worker.backend = _pillow
        logging.getLogger("autotrader").warning(
            "BitBlt недоступен (%s). До конца запуска использую Pillow", exc)
        return _pillow(rect)
