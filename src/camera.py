from pathlib import Path
import cv2

from config import EXPOSURE_US, GAIN_DB

try:
    from ids_peak import ids_peak
    from ids_peak_ipl import ids_peak_ipl
    from ids_peak import ids_peak_ipl_extension
    HAS_IDS_PEAK = True
except ImportError:
    HAS_IDS_PEAK = False


class IDSCamera:
    def __init__(self, preferred_uvc_index=None, source=None):
        self.mode = None
        self.device = None
        self.nodemap = None
        self.datastream = None
        self.converter = None
        self.cap = None
        self.image_files = []
        self.img_idx = 0
        self.model_name = "unknown"
        self.serial_number = "N/A"

        if source is not None:
            self._init_source(Path(source))
        elif HAS_IDS_PEAK and self._init_ids_peak():
            self.mode = "ids_peak"
        else:
            if not HAS_IDS_PEAK:
                print("[Camera] 'ids_peak' not installed; using UVC fallback.")
            self._init_uvc(preferred_uvc_index)
            self.mode = "uvc"

    def _init_source(self, path):
        if path.is_dir():
            exts = {".png", ".jpg", ".jpeg", ".bmp"}
            self.image_files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
            if not self.image_files:
                raise RuntimeError(f"No images found in {path}")
            self.mode = "folder"
            self.model_name = f"Folder_{path.name}"
        elif path.is_file():
            self.cap = cv2.VideoCapture(str(path))
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open video: {path}")
            self.mode = "video"
            self.model_name = f"Video_{path.name}"
        else:
            raise RuntimeError(f"Source not found: {path}")

    def _init_ids_peak(self):
        ids_peak.Library.Initialize()
        manager = ids_peak.DeviceManager.Instance()
        manager.Update()

        if manager.Devices().empty():
            ids_peak.Library.Close()
            return False

        self.device = manager.Devices()[0].OpenDevice(ids_peak.DeviceAccessType_Control)
        self.nodemap = self.device.RemoteDevice().NodeMaps()[0]
        self._lock_settings()

        self.datastream = self.device.DataStreams()[0].OpenDataStream()
        payload_size = self.nodemap.FindNode("PayloadSize").Value()

        for _ in range(self.datastream.NumBuffersAnnouncedMinRequired()):
            buf = self.datastream.AllocAndAnnounceBuffer(payload_size)
            self.datastream.QueueBuffer(buf)

        self.converter = ids_peak_ipl.ImageConverter()
        self.datastream.StartAcquisition()
        self.nodemap.FindNode("TLParamsLocked").SetValue(1)
        self.nodemap.FindNode("AcquisitionStart").Execute()

        self.model_name = self.device.ModelName()
        self.serial_number = self.device.SerialNumber()
        print(f"[Camera] Connected: {self.model_name} (SN: {self.serial_number})")
        return True

    def _init_uvc(self, preferred_index=None):
        indices = [preferred_index] if preferred_index is not None else [0, 1, 2, 3]
        devices = []

        for idx in indices:
            cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
            if not cap.isOpened():
                cap.release()
                continue

            # request max resolution so external USB camera ranks above built-in webcam
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                devices.append((w * h, idx, w, h, cap))
            else:
                cap.release()

        if not devices:
            raise RuntimeError("No camera detected. Check cable or pass --source <folder>.")

        devices.sort(key=lambda item: item[0], reverse=True)
        _, best_idx, best_w, best_h, best_cap = devices[0]
        for _, _, _, _, cap in devices[1:]:
            cap.release()

        self.cap = best_cap
        self.model_name = f"UVC_idx_{best_idx}"
        print(f"[Camera] Connected via UVC (index {best_idx}): {best_w}x{best_h}")

    def _lock_settings(self):
        for node in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
            try:
                self.nodemap.FindNode(node).SetCurrentEntry("Off")
            except Exception:
                pass
        if EXPOSURE_US is not None:
            self.nodemap.FindNode("ExposureTime").SetValue(float(EXPOSURE_US))
        if GAIN_DB is not None:
            self.nodemap.FindNode("Gain").SetValue(float(GAIN_DB))

    def read(self):
        if self.mode == "ids_peak":
            buffer = self.datastream.WaitForFinishedBuffer(5000)
            ipl_img = ids_peak_ipl_extension.BufferToImage(buffer)
            bgr_img = self.converter.Convert(ipl_img, ids_peak_ipl.PixelFormatName_BGR8)
            frame = bgr_img.get_numpy_3D().copy()
            self.datastream.QueueBuffer(buffer)
            return frame

        if self.mode == "folder":
            img_path = self.image_files[self.img_idx]
            self.img_idx = (self.img_idx + 1) % len(self.image_files)
            return cv2.imread(str(img_path))

        ok, frame = self.cap.read()
        if not ok and self.mode == "video":
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        if self.mode == "ids_peak":
            try:
                self.nodemap.FindNode("AcquisitionStop").Execute()
                self.nodemap.FindNode("TLParamsLocked").SetValue(0)
                self.datastream.StopAcquisition(ids_peak.AcquisitionStopMode_Default)
                self.datastream.Flush(ids_peak.DataStreamFlushMode_DiscardAll)
                for buf in self.datastream.AnnouncedBuffers():
                    self.datastream.RevokeBuffer(buf)
            except Exception:
                pass
            ids_peak.Library.Close()
        elif self.cap is not None:
            self.cap.release()