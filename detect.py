import argparse
import time
from pathlib import Path

import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import random
import numpy as np

from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, check_requirements, check_imshow, non_max_suppression, apply_classifier, \
    scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path
from utils.plots import plot_one_box
from utils.torch_utils import select_device, load_classifier, time_synchronized, TracedModel

# PYNQ DPU (Kria)
from pynq_dpu import DpuOverlay
from pynq import allocate


class KriaXModelWrapper(torch.nn.Module):
    """
    PYNQ-DPU wrapper so a YOLOv7 .xmodel on KV260 behaves like the PyTorch model in detect.py.
    Uses DpuOverlay(bitfile) and overlay.load_model(xmodel).
    """
    def __init__(self, xmodel_path: str, device: torch.device, bitfile: str = "dpu.bit"):
        super().__init__()
        self.is_kria = True
        self.device = device

        print(f"[DPU] Loading overlay: {bitfile}")
        self.overlay = DpuOverlay(bitfile)
        print(f"[DPU] Loading xmodel: {xmodel_path}")
        self.overlay.load_model(xmodel_path)

        # DPU runner
        self.dpu = self.overlay.runner

        # Tensor info
        input_tensors = self.dpu.get_input_tensors()
        output_tensors = self.dpu.get_output_tensors()
        self.in_tensor = input_tensors[0]
        self.out_tensor = output_tensors[0]

        self.input_shape = tuple(self.in_tensor.dims)   # e.g. (1, 640, 640, 3)
        self.output_shape = tuple(self.out_tensor.dims) # e.g. (1, 80, 80, 18)

        # Allocate input/output buffers using pynq.allocate
        self.input_data = [allocate(shape=self.input_shape, dtype=np.float32)]
        self.output_data = [allocate(shape=self.output_shape, dtype=np.float32)]

        # A reasonable default stride (not actually used by DPU itself, but by letterboxing)
        self.stride = torch.tensor([32.0])

        # Provide dummy class names so detect.py can label boxes
        self.names = ['obj']  # you can replace this with your actual class list

        print(f"[DPU] input_shape={self.input_shape}, output_shape={self.output_shape}")

    #def _run_one(self, inp: np.ndarray) -> np.ndarray:
    #    """Run a single [1, H, W, 3] sample through the DPU."""
    #    if inp.shape != self.input_shape:
    #        raise ValueError(f"Input shape mismatch: got {inp.shape}, expected {self.input_shape}")
    #    inp = np.ascontiguousarray(inp, dtype=np.float32)

        # Copy into DMA-backed input buffer
    #    self.input_data[0][...] = inp

    #    job_id = self.dpu.execute_async(self.input_data, self.output_data)
    #    self.dpu.wait(job_id)

        # Copy result out as a plain numpy array
    #    out_np = np.array(self.output_data[0])  # detach from DMA buffer
    #    return out_np
    def _run_one(self, inp: np.ndarray) -> np.ndarray:
        """Run a single [1, H, W, 3] sample through the DPU."""
        # If size doesn't match, resize to DPU expected input_shape
        if inp.shape != self.input_shape:
            # inp: [1, h, w, 3]
            _, h_in, w_in, c_in = inp.shape
            _, H, W, C = self.input_shape
            if c_in != C:
                raise ValueError(f"Channel mismatch: got {c_in}, expected {C}")
            # cv2.resize expects (width, height)
            resized = cv2.resize(inp[0], (W, H))  # [H, W, 3]
            inp = resized.reshape(self.input_shape)

        inp = np.ascontiguousarray(inp, dtype=np.float32)

        # Copy into DMA-backed input buffer
        self.input_data[0][...] = inp

        job_id = self.dpu.execute_async(self.input_data, self.output_data)
        self.dpu.wait(job_id)

        # Copy result out as a plain numpy array
        out_np = np.array(self.output_data[0])  # detach from DMA buffer
        return out_np


    def forward(self, img, augment: bool = False):
        """
        img: torch tensor [B, 3, H, W], float in [0,1].
        Returns: (out, None), where out is still raw [B, 80, 80, 18] tensor from DPU.
        """
        img_np = img.detach().cpu().numpy()  # [B, 3, H, W]
        b = img_np.shape[0]
        outs = []

        for i in range(b):
            sample = img_np[i:i+1]              # [1, 3, H, W]
            sample = np.transpose(sample, (0, 2, 3, 1))  # NCHW -> NHWC [1, H, W, 3]
            sample = np.ascontiguousarray(sample, dtype=np.float32)
            raw_out = self._run_one(sample)
            outs.append(raw_out)

        outs = np.concatenate(outs, axis=0)  # [B, 80, 80, 18]
        out_t = torch.from_numpy(outs).to(self.device)

        # NOTE: out_t is still [B, 80, 80, 18].
        # non_max_suppression will treat this as [B, N, 18] with N=80 and nc=13 (18-5),
        # so boxes may not be meaningful until you implement proper decoding.
        return out_t, None


def detect(save_img=False):
    source, weights, view_img, save_txt, imgsz, trace = opt.source, opt.weights, opt.view_img, opt.save_txt, opt.img_size, not opt.no_trace
    save_img = not opt.nosave and not source.endswith('.txt')  # save inference images
    webcam = source.isnumeric() or source.endswith('.txt') or source.lower().startswith(
        ('rtsp://', 'rtmp://', 'http://', 'https://'))

    xmodel = opt.xmodel
    use_dpu = bool(xmodel)

    # Directories
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))  # increment run
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

    # Initialize
    set_logging()
    device = select_device(opt.device)
    half = device.type != 'cpu'  # half precision only supported on CUDA

    # Load model
    if use_dpu:
        # DPU / xmodel path
        print(f"[DPU] Using xmodel: {xmodel}")
        model = KriaXModelWrapper(xmodel, device, bitfile=opt.dpu_bit or "dpu.bit")
        stride = int(model.stride.max()) if hasattr(model, 'stride') else 32
        imgsz = check_img_size(imgsz, s=stride)
        trace = False   # don't trace DPU
        half = False    # no half precision for DPU
    else:
        # Standard PyTorch model
        model = attempt_load(weights, map_location=device)  # load FP32 model
        stride = int(model.stride.max())  # model stride
        imgsz = check_img_size(imgsz, s=stride)  # check img_size

        if trace:
            model = TracedModel(model, device, opt.img_size)

        if half:
            model.half()  # to FP16

    # Second-stage classifier
    classify = False
    if classify:
        modelc = load_classifier(name='resnet101', n=2)  # initialize
        modelc.load_state_dict(torch.load('weights/resnet101.pt', map_location=device)['model']).to(device).eval()

    # Set Dataloader
    vid_path, vid_writer = None, None
    if webcam:
        view_img = check_imshow()
        cudnn.benchmark = True  # set True to speed up constant image size inference
        dataset = LoadStreams(source, img_size=imgsz, stride=stride)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride)

    # Get names and colors
    if hasattr(model, 'module') and hasattr(model.module, 'names'):
        names = model.module.names
    elif hasattr(model, 'names'):
        names = model.names
    else:
        names = ['obj']
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]

    # Run inference
    if device.type != 'cpu' and not getattr(model, "is_kria", False):
        # Warmup for CUDA PyTorch model only
        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))
    old_img_w = old_img_h = imgsz
    old_img_b = 1

    t0 = time.time()
    for path, img, im0s, vid_cap in dataset:
        img = torch.from_numpy(img).to(device)
        if getattr(model, "is_kria", False):
            # DPU: always fp32 on CPU
            img = img.float()
        else:
            img = img.half() if half else img.float()  # uint8 to fp16/32

        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Warmup (CUDA only)
        if (not getattr(model, "is_kria", False)) and device.type != 'cpu' and (
                old_img_b != img.shape[0] or old_img_h != img.shape[2] or old_img_w != img.shape[3]):
            old_img_b = img.shape[0]
            old_img_h = img.shape[2]
            old_img_w = img.shape[3]
            for i in range(3):
                model(img, augment=opt.augment)[0]

        # Inference
        t1 = time_synchronized()
        with torch.no_grad():   # Calculating gradients would cause a GPU memory leak
            if getattr(model, "is_kria", False):
                pred, _ = model(img, augment=False)  # DPU wrapper returns (out, None)
            else:
                pred = model(img, augment=opt.augment)[0]
        t2 = time_synchronized()

        # Apply NMS
        pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres,
                                   classes=opt.classes, agnostic=opt.agnostic_nms)
        t3 = time_synchronized()

        # Apply Classifier
        if classify:
            pred = apply_classifier(pred, modelc, img, im0s)

        # Process detections
        for i, det in enumerate(pred):  # detections per image
            if webcam:  # batch_size >= 1
                p, s, im0, frame = path[i], '%g: ' % i, im0s[i].copy(), dataset.count
            else:
                p, s, im0, frame = path, '', im0s, getattr(dataset, 'frame', 0)

            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # img.jpg
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')  # img.txt
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()  # detections per class
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    if save_txt:  # Write to file
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                        line = (cls, *xywh, conf) if opt.save_conf else (cls, *xywh)  # label format
                        with open(txt_path + '.txt', 'a') as f:
                            f.write(('%g ' * len(line)).rstrip() % line + '\n')

                    if save_img or view_img:  # Add bbox to image
                        label = f'{names[int(cls)]} {conf:.2f}'
                        plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=1)

            # Print time (inference + NMS)
            print(f'{s}Done. ({(1E3 * (t2 - t1)):.1f}ms) Inference, ({(1E3 * (t3 - t2)):.1f}ms) NMS')

            # Stream results
            if view_img:
                cv2.imshow(str(p), im0)
                cv2.waitKey(1)  # 1 millisecond

            # Save results (image with detections)
            if save_img:
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                    print(f" The image with the result is saved in: {save_path}")
                else:  # 'video' or 'stream'
                    if vid_path != save_path:  # new video
                        vid_path = save_path
                        if isinstance(vid_writer, cv2.VideoWriter):
                            vid_writer.release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path += '.mp4'
                        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    vid_writer.write(im0)

    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ''
        # print(f"Results saved to {save_dir}{s}")

    print(f'Done. ({time.time() - t0:.3f}s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov7.pt', help='model.pt path(s)')
    parser.add_argument('--source', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--no-trace', action='store_true', help='don`t trace model')
    parser.add_argument('--xmodel', type=str, default='', help='Kria/Vitis-AI .xmodel path (DPU inference)')
    parser.add_argument('--dpu-bit', type=str, default='dpu.bit', help='DPU bitstream file (dpu.bit)')
    opt = parser.parse_args()
    print(opt)
    # check_requirements(exclude=('pycocotools', 'thop'))

    with torch.no_grad():
        if opt.update:  # update all models (to fix SourceChangeWarning)
            for opt.weights in ['yolov7.pt']:
                detect()
                strip_optimizer(opt.weights)
        else:
            detect()
