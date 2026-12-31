"""Exercise the capture boundary without reading the desktop or sending input."""
import ctypes as ct
from threading import Thread
from unittest import TestCase
from unittest.mock import Mock, call, patch

from PIL import Image

from autotrader import screen
from autotrader.play import Stop, capture


class CaptureTests(TestCase):
    def setUp(self):
        platform = patch.object(screen, "sys", platform="win32")
        platform.start()
        self.addCleanup(platform.stop)

    def test_relative_coordinates_and_focus_guard(self):
        with (patch("autotrader.play.window", return_value=(-1920, 10)) as window,
              patch("autotrader.play.grab", return_value=Image.new("RGB", (114,520))) as grab):
            capture((306,326,420,846))
            grab.assert_called_once_with((-1614,336,-1500,856))
            self.assertEqual(window.call_count, 2)
            window.side_effect = [(0,0), (1,0)]
            with self.assertRaises(Stop):
                capture((306,326,420,846))
            window.side_effect = [(0,0), Stop("focus lost")]
            with self.assertRaisesRegex(Stop, "focus lost"):
                capture((306,326,420,846))

    def test_reject_outside_box_or_wrong_image_size(self):
        with (patch("autotrader.play.window", return_value=(0,0)),
              patch("autotrader.play.grab", return_value=Image.new("RGB", (10,10))) as grab):
            for rect in [(-1,0,10,10), (10,10,10,20), (0,0,1921,100), (0,0,100,1081)]:
                with self.assertRaises(Stop):
                    capture(rect)
            grab.assert_not_called()
            with self.assertRaises(Stop):
                capture()

    def test_native_stride_channels_snapshot_and_cleanup(self):
        width, height = screen.CLIENT_SIZE
        bits = (ct.c_ubyte * (width*height*4))()
        api = Mock()
        api.GetDC.return_value = 11
        api.CreateCompatibleDC.return_value = 12
        api.SelectObject.return_value = 14
        api.GdiFlush.return_value = 1

        def create(dc, header, mode, address, section, offset):
            ct.cast(address, ct.POINTER(ct.c_void_p))[0] = ct.addressof(bits)
            return 13

        def copy(dst, x, y, w, h, src, left, top, op):
            bits[:4] = (3,2,left,0)
            bits[4*width:4*width+4] = (top,5,4,0)
            return 1

        api.CreateDIBSection.side_effect = create
        api.BitBlt.side_effect = copy
        with (patch.object(ct, "WinDLL", create=True),
              patch.object(screen, "_bind", side_effect=lambda lib, name, *args: getattr(api, name)),
              screen.capture_session()):
            first = screen.grab((1,6,4,8))
            second = screen.grab((10,7,12,9))
            self.assertEqual(first.size, (3,2))
            self.assertEqual(first.getpixel((0,0)), (1,2,3))
            self.assertEqual(first.getpixel((0,1)), (4,5,6))
            self.assertEqual(second.getpixel((0,0)), (10,2,3))
            api.CreateDIBSection.assert_called_once()
            self.assertEqual(api.BitBlt.call_args_list, [
                call(12,0,0,3,2,11,1,6,0x00CC0020), call(12,0,0,2,2,11,10,7,0x00CC0020)])
            self.assertEqual(api.GdiFlush.call_count, 2)
        self.assertEqual(api.mock_calls[-4:], [
            call.SelectObject(12,14), call.DeleteObject(13), call.DeleteDC(12), call.ReleaseDC(None,11)])

    def test_error_releases_handles_and_falls_back_until_next_run(self):
        rect = (0,0,16,16)
        cleanup = Mock()
        def open_native(stack):
            stack.callback(cleanup)
            return Mock(side_effect=OSError("BitBlt failed"))

        with (patch.object(screen, "_bitblt", side_effect=open_native) as native,
              patch("PIL.ImageGrab.grab", return_value=Image.new("RGB",(16,16))) as pillow,
              self.assertLogs("autotrader", level="WARNING") as log):
            for i in (1,2):
                with screen.capture_session():
                    screen.grab(rect)
                    self.assertEqual(cleanup.call_count, i)
                    screen.grab(rect)
                    self.assertEqual(native.call_count, i)
            self.assertEqual(len(log.output), 2)
            self.assertEqual(pillow.call_args_list, [call(rect,all_screens=True)]*4)

    def test_worker_isolation_and_early_stop(self):
        def backend(stack):
            result = object()
            stack.callback(closed.append, result)
            return lambda rect: result
        rect = (0,0,16,16)
        closed, other = [], []
        with patch.object(screen, "_bitblt", side_effect=backend):
            with self.assertRaises(Stop), screen.capture_session():
                first = screen.grab(rect)
                worker = Thread(target=lambda: other.append(screen.grab(rect)))
                worker.start()
                worker.join()
                self.assertIsNot(first, other[0])
                self.assertIs(first, screen.grab(rect))
                raise Stop("F8")
        self.assertEqual(closed, [other[0],first])
