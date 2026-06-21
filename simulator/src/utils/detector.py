import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from motpy import Detection, MultiObjectTracker
from PIL import Image, ImageDraw, ImageFile
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Owlv2ForObjectDetection, Owlv2Processor

ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.set_float32_matmul_precision('high')


class Detector:
    def __init__(
            self, output_dir: str, threshold=None, use_owlv2=True,
            no_save=False
        ):
        # set device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"using device: {device}")

        self.tracker = MultiObjectTracker(dt=0.1)
        self.trackid2color = defaultdict(lambda: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
        self.trackid2idx = defaultdict(lambda: len(self.trackid2idx))
        self.id2frames: Dict[str, Set[int]] = defaultdict(set)

        self.no_save = no_save

        self.output_dir = output_dir
        os.makedirs(f"{self.output_dir}/tracker", exist_ok=True)

        print("loading owlvit...")
        self.threshold = threshold
        self.use_owlv2 = use_owlv2
        if use_owlv2:
            self.processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
            self.model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble")
            if self.threshold is None:
                self.threshold = 0.1
        else:
            checkpoint = "google/owlvit-base-patch32"
            self.processor = AutoProcessor.from_pretrained(checkpoint)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint)
            if self.threshold is None:
                self.threshold = 0.03

        self.model.to(device)
        self.model.to(torch.float16)
        self.model.eval()
        # self.model = torch.compile(self.model, mode="max-autotune")
        print("owlvit loaded")


    def detect(self, image: Image.Image, labels: List[str], threshold: float = None) -> Dict[str, List]:
        """
        Detects objects in the given image and returns a list of detected labels

        Args:
            image (Image.Image): image to detect objects in PIL format
            labels (List[str]): list of labels to detect; e.g., ["door", "room number", "doorknob", "chair"]

        Returns:
            Dict[str, List]: dictionary of detected objects with keys "scores", "labels", and "boxes"
        """
        time.time()
        inputs = self.processor(text=labels, images=image, return_tensors="pt")

        if threshold is not None:
            self.threshold = threshold

        with torch.no_grad():
            inputs = {name: tensor.to(self.model.device) for name, tensor in inputs.items()}
            outputs = self.model(**inputs)
            if self.use_owlv2:
                longest_side = max(image.size)
                target_sizes = torch.tensor([[longest_side, longest_side]]).to(self.model.device)
            else:
                target_sizes = torch.tensor([image.size[::-1]]).to(self.model.device)

        results = self.processor.post_process_object_detection(outputs, threshold=self.threshold, target_sizes=target_sizes)[0]

        return {
            "scores": results["scores"].tolist(),
            "labels": results["labels"].tolist(),
            "boxes": results["boxes"].tolist(),
        }


    def multi_frame_detect(self, images: List[Image.Image], labels: List[str], threshold: float = None) -> List[Dict[str, List]]:
        """
        Detects objects in the given multiple images and returns a list of detected labels

        Args:
            images (List[Image.Image]): images to detect objects in PIL format
            labels (List[str]): list of labels to detect; e.g., ["door", "room number", "doorknob", "chair"]

        Returns:
            Dict[str, List]: dictionary of detected objects with keys "scores", "labels", and "boxes"
        """
        time.time()
        num_images = len(images)
        batch_labels = [labels] * num_images
        assert len(batch_labels) == len(images), f"{len(batch_labels)=} != {len(images)=}"
        inputs = self.processor(text=batch_labels, images=images, return_tensors="pt")

        if threshold is not None:
            self.threshold = threshold

        with torch.no_grad():
            inputs = {name: tensor.to(self.model.device) for name, tensor in inputs.items()}
            outputs = self.model(**inputs)
            if self.use_owlv2:
                longest_sizes = [max(images[i].size) for i in range(num_images)]
                target_sizes = torch.tensor([[longest_side, longest_side] for longest_side in longest_sizes]).to(self.model.device)
            else:
                raise NotImplementedError("multi-frame detection not implemented for owlvit-base-patch32")

        results = self.processor.post_process_object_detection(outputs, threshold=self.threshold, target_sizes=target_sizes)
        outputs = [{"scores": result["scores"].tolist(), "labels": result["labels"].tolist(), "boxes": result["boxes"].tolist()} for result in results]

        return outputs

    def multi_frame_track(self, images: List[Image.Image], depth_images: Optional[List[np.ndarray]], labels: List[str], threshold: float = None, frames: Optional[List[int]] = None) -> List[Dict[str, List]]:
        """
        Tracks objects in the given multiple images and returns a list of detected labels

        Args:
            images (List[Image.Image]): images to detect objects in PIL format
            depth_images (List[np.ndarray]): depth images in numpy format (width, height)
            labels (List[str]): list of labels to detect; e.g., ["door", "room number", "doorknob", "chair"]

        Returns:
            Dict[str, List]: dictionary of detected objects with keys "scores", "labels", and "boxes"
        """
        detection_results = self.multi_frame_detect(images, labels, threshold=threshold)
        detected_objects = []
        label2id = {label: i for i, label in enumerate(labels)}
        for each_results in detection_results:
            detected_objects.append([
                {
                    "label": labels[label],
                    "score": score,
                    "box": box
                } for label, score, box in
                zip(each_results["labels"], each_results["scores"], each_results["boxes"])
            ])

        entire_outputs = []
        for i, frame in enumerate(detected_objects):
            detections = []
            object_bboxes_scores = defaultdict(list)
            far_count = 0

            for det in frame:
                # remove far away objects (i.e., distance > 4m)
                if depth_images is not None and len(depth_images) > i:
                    depth_image = depth_images[i]
                    x1, y1, x2, y2 = det["box"]
                    
                    # distance is measured by the region around the center of the bounding box
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    region_size = 5
                    region = depth_image[center_y - region_size: center_y + region_size, center_x - region_size: center_x + region_size]

                    if np.mean(region) > 4:
                        far_count += 1
                        continue
                # apply nms
                object_bboxes_scores[det["label"]].append([det["box"], det["score"]])

            object_bboxes_scores = dict(object_bboxes_scores)
            for label, bboxes_scores in object_bboxes_scores.items():
                bboxes = np.array([bbox for bbox, score in bboxes_scores])
                scores = np.array([score for bbox, score in bboxes_scores])

                keep = nms(torch.tensor(bboxes), torch.tensor(scores), iou_threshold=0.4)
                for j in keep:
                    x1, y1, x2, y2 = bboxes[j]
                    detections.append(Detection(
                        box=(x1, y1, x2, y2),
                        score=scores[j],
                        class_id=label2id[label]
                    ))
            self.tracker.step(detections)

            outputs = []
            for track in self.tracker.active_tracks(max_staleness=1):
                outputs.append({
                    "label": labels[track.class_id],
                    "score": track.score,
                    "box": track.box,  # x1, y1, x2, y2
                    "id": track.id,
                })

            # remove objects appearing less then 5 frames
            for output in outputs:
                self.id2frames[output["id"]].add(frames[i])
            outputs = [output for output in outputs if len(self.id2frames[output["id"]]) > 3]
            # draw bounding boxes on the image and save it
            image = images[i].copy()
            draw = ImageDraw.Draw(image)
            for output in outputs:
                x1, y1, x2, y2 = output["box"]
                draw.rectangle([x1, y1, x2, y2], outline=self.trackid2color[output["id"]], width=2)
                draw.text((x1, y1), f"{output['label']}_{self.trackid2idx[output['id']]}", fill=self.trackid2color[output["id"]])
            if frames is not None:
                filename = f"{frames[i]:06d}_track.png"
            else:
                filename = f"{i:06d}_track.png"
            
            if not self.no_save:
                image.save(f"{self.output_dir}/tracker/{filename}")

            entire_outputs.append(outputs)

        return entire_outputs
