"""Backend deteksi manusia YOLOv8n teroptimasi untuk NVIDIA Jetson Xavier NX.

Prioritas eksekusi otomatis:
  1. TensorRT FP16 (.engine) via GPU Volta 384-core (~8-15 ms @ 416x416)
  2. ONNX Runtime CUDAExecutionProvider
  3. ONNX Runtime CPUExecutionProvider (fallback aman di laptop/tanpa GPU)
"""
import os
import cv2
import numpy as np


class YOLOv8PersonBackend:
    def __init__(
        self,
        onnx_path: str,
        engine_path: str = '',
        input_size: int = 416,
        conf_thresh: float = 0.38,
        nms_thresh: float = 0.45,
        use_tensorrt: bool = True,
        use_cuda: bool = True,
        num_threads: int = 4,
    ):
        self.input_size = int(input_size)
        self.conf_thresh = float(conf_thresh)
        self.nms_thresh = float(nms_thresh)
        self.backend_name = 'UNINITIALIZED'
        self._trt_ctx = None
        self._ort_sess = None

        if use_tensorrt and engine_path and os.path.exists(engine_path):
            if self._init_tensorrt(engine_path):
                return

        self._init_onnx(onnx_path, use_cuda=use_cuda, num_threads=num_threads)

    def _init_tensorrt(self, engine_path: str) -> bool:
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401

            self._cuda = cuda
            logger = trt.Logger(trt.Logger.WARNING)
            with open(engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
                self._trt_engine = runtime.deserialize_cuda_engine(f.read())
            if self._trt_engine is None:
                return False

            self._trt_ctx = self._trt_engine.create_execution_context()
            self._trt_stream = cuda.Stream()
            self._trt_inputs = []
            self._trt_outputs = []
            self._trt_bindings = []

            for i in range(self._trt_engine.num_bindings):
                shape = tuple(self._trt_engine.get_binding_shape(i))
                dtype = trt.nptype(self._trt_engine.get_binding_dtype(i))
                size = int(np.prod(shape))
                host_mem = cuda.pagelocked_empty(size, dtype)
                dev_mem = cuda.mem_alloc(host_mem.nbytes)
                self._trt_bindings.append(int(dev_mem))
                entry = {'host': host_mem, 'dev': dev_mem, 'shape': shape, 'dtype': dtype}
                if self._trt_engine.binding_is_input(i):
                    self._trt_inputs.append(entry)
                else:
                    self._trt_outputs.append(entry)

            self.backend_name = 'TensorRT_FP16'
            return True
        except Exception:
            self._trt_ctx = None
            return False

    def _init_onnx(self, onnx_path: str, use_cuda: bool, num_threads: int):
        import onnxruntime as ort

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f'Model ONNX tidak ditemukan: {onnx_path}')

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = ort.get_available_providers()
        providers = ['CPUExecutionProvider']
        if use_cuda and 'CUDAExecutionProvider' in avail:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        self._ort_sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
        in_meta = self._ort_sess.get_inputs()[0]
        self._ort_in = in_meta.name
        if len(in_meta.shape) == 4 and isinstance(in_meta.shape[2], int) and in_meta.shape[2] > 0:
            self.input_size = int(in_meta.shape[2])
        self.backend_name = f"ORT_{self._ort_sess.get_providers()[0]}"

    def _preprocess(self, frame: np.ndarray):
        h0, w0 = frame.shape[:2]
        scale = min(self.input_size / float(w0), self.input_size / float(h0))
        nw, nh = int(w0 * scale), int(h0 * scale)
        px = (self.input_size - nw) // 2
        py = (self.input_size - nh) // 2

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False
        )
        return blob, scale, px, py, w0, h0

    def detect_persons(self, frame: np.ndarray) -> list:
        blob, scale, px, py, w0, h0 = self._preprocess(frame)

        if self._trt_ctx is not None:
            inp = self._trt_inputs[0]
            out = self._trt_outputs[0]
            np.copyto(inp['host'], blob.ravel())
            self._cuda.memcpy_htod_async(inp['dev'], inp['host'], self._trt_stream)
            self._trt_ctx.execute_async_v2(bindings=self._trt_bindings, stream_handle=self._trt_stream.handle)
            self._cuda.memcpy_dtoh_async(out['host'], out['dev'], self._trt_stream)
            self._trt_stream.synchronize()
            raw = out['host'].reshape(out['shape'])
        else:
            raw = self._ort_sess.run(None, {self._ort_in: blob})[0]

        preds = np.squeeze(raw, axis=0).T  # (N, 84)
        scores = preds[:, 4]  # kelas 0 COCO = person
        keep = scores >= self.conf_thresh
        if not np.any(keep):
            return []

        preds = preds[keep]
        scores = scores[keep]

        # Vektorisasi konversi xywh -> xywh piksel citra asli
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip(((cx - 0.5 * w) - px) / scale, 0, w0 - 1).astype(np.int32)
        y1 = np.clip(((cy - 0.5 * h) - py) / scale, 0, h0 - 1).astype(np.int32)
        bw = np.clip(w / scale, 1, w0 - x1).astype(np.int32)
        bh = np.clip(h / scale, 1, h0 - y1).astype(np.int32)

        # Toleransi okulasi parsial tubuh atas (bh >= 0.55 * bw & tinggi minimal 28 px)
        valid_geom = (bh >= (0.55 * bw)) & (bh >= 28) & (bw >= 14)
        if not np.any(valid_geom):
            return []

        boxes = np.stack([x1[valid_geom], y1[valid_geom], bw[valid_geom], bh[valid_geom]], axis=1).tolist()
        confs = scores[valid_geom].astype(float).tolist()

        idxs = cv2.dnn.NMSBoxes(boxes, confs, self.conf_thresh, self.nms_thresh)
        if len(idxs) == 0:
            return []

        return [
            {'box': tuple(boxes[int(i)]), 'conf': float(confs[int(i)])}
            for i in np.array(idxs).flatten()
        ]
