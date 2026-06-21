import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from motpy import Detection, MultiObjectTracker
from PIL import Image, ImageDraw, ImageFile
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Owlv2ForObjectDetection, Owlv2Processor
from torchvision.ops import box_convert
from more_itertools import split_when

# Grounding DINO
from huggingface_hub import hf_hub_download
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict
from groundingdino.models import build_model
from groundingdino.util.inference import annotate, predict
from segment_anything import build_sam, SamPredictor
import groundingdino.datasets.transforms as T
from groundingdino.util.utils import get_phrases_from_posmap
from transformers import AutoTokenizer


ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.set_float32_matmul_precision('high')


def load_model_hf(repo_id, filename, ckpt_config_filename, device='cpu'):
    cache_config_file = hf_hub_download(repo_id=repo_id, filename=ckpt_config_filename)

    args = SLConfig.fromfile(cache_config_file) 
    model = build_model(args)
    args.device = device

    cache_file = hf_hub_download(repo_id=repo_id, filename=filename)
    checkpoint = torch.load(cache_file, map_location='cpu')
    log = model.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)
    print("Model loaded from {} \n => {}".format(cache_file, log))
    _ = model.eval()
    return model


def _get_phrases_from_posmap(
    posmap: torch.BoolTensor, tokenized: Dict, tokenizer: AutoTokenizer, logit: torch.Tensor, left_idx: int = 0, right_idx: int = 255
):
    assert isinstance(posmap, torch.Tensor), "posmap must be torch.Tensor"
    if posmap.dim() == 1:
        posmap[0: left_idx + 1] = False
        posmap[right_idx:] = False
        non_zero_idx = posmap.nonzero(as_tuple=True)[0].tolist()

        # get sequence of non-zero elements and calculate the average logit score for each
        sequential_batches = list(split_when(non_zero_idx, lambda x, y: y - x > 1))
        sequential_scores = [logit[batch].mean().item() for batch in sequential_batches]
        # get the index of the batch with the highest average logit score
        max_idx = sequential_scores.index(max(sequential_scores))
        non_zero_idx = sequential_batches[max_idx]
        
        token_ids = [tokenized["input_ids"][i] for i in non_zero_idx]
        output_phrase = tokenizer.decode(token_ids)
        return output_phrase
    else:
        raise NotImplementedError("posmap must be 1-dim")


class DinoDetector:
    def __init__(
            self, output_dir: str, threshold=None, use_owlv2=True,
            no_save=False
        ):
        # set device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"using device: {self.device}")

        self.no_save = no_save

        self.tracker = MultiObjectTracker(dt=0.1)
        self.trackid2color = defaultdict(lambda: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
        self.trackid2idx = defaultdict(lambda: len(self.trackid2idx))
        self.id2frames: Dict[str, Set[int]] = defaultdict(set)

        self.output_dir = output_dir
        os.makedirs(f"{self.output_dir}/tracker", exist_ok=True)

        print("loading Grounding DINO...")
        ckpt_repo_id = "ShilongLiu/GroundingDINO"
        ckpt_filenmae = "groundingdino_swinb_cogcoor.pth"
        ckpt_config_filename = "GroundingDINO_SwinB.cfg.py"
        self.threshold = threshold
    
        self.model = load_model_hf(ckpt_repo_id, ckpt_filenmae, ckpt_config_filename, device=self.device)
        print("Grounding DINO loaded!")

        # # load SAM
        # print("loading SAM...")
        # # sam_checkpoint = 'sam_vit_h_4b8939.pth'
        # sam_checkpoint = "/home/uehara/git_download/Grounded-Segment-Anything/sam_vit_h_4b8939.pth"
        # sam = build_sam(checkpoint=sam_checkpoint)
        # sam.to(device=device)
        # sam_predictor = SamPredictor(sam)

        self.model.to(self.device)
        # self.model.to(torch.float16)
        self.model.eval()
        # self.model = torch.compile(self.model, mode="max-autotune")
        print("Grouding DINO loaded")
    
    @staticmethod
    def load_image(image: Image.Image) -> Tuple[np.array, torch.Tensor]:
        transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        image_transformed, _ = transform(image, None)
        image = np.asarray(image)
        return image, image_transformed

    def detect(*args, **kwargs):
        raise NotImplementedError("detect not implemented for detector_dino.py")

    def multi_frame_detect(
            self, 
            images: List[Image.Image], 
            labels: List[str], 
            threshold: float = None,  # not used by DINO
            box_threshold: float = 0.3,
            text_threshold: float = 0.25
        ) -> List[Dict[str, List]]:
        """
        Detects objects in the given image and returns a list of detected labels

        Args:
            image (Image.Image): image to detect objects in PIL format
            labels (List[str]): list of labels to detect; e.g., ["door", "room number", "doorknob", "chair"]

        Returns:
            Dict[str, List]: dictionary of detected objects with keys "scores", "labels", and "boxes"
        """
        def preprocess_caption(caption: str) -> str:
            result = caption.lower().strip()
            if result.endswith("."):
                return result
            return result + "."
        
        time.time()
        batch_size = len(images)
        # text_prompts: ["door. room number. doorknob. chair.", ...]
        label2id = {label: i for i, label in enumerate(labels)}
        text_prompts = [". ".join(labels)] * batch_size
        captions = [preprocess_caption(caption) for caption in text_prompts]

        w, h = images[0].size
        images = [self.load_image(image)[1] for image in images]

        images = torch.stack(images)
        images = images.to(self.device)

        with torch.no_grad():
            outputs = self.model(images, captions=captions)

        prediction_logits = outputs["pred_logits"].cpu().sigmoid()  # prediction_logits.shape = (bsz，nq, 256)
        prediction_boxes = outputs["pred_boxes"].cpu()  # prediction_boxes.shape = (bsz, nq, 4)

        logits_res = []
        boxs_res = []
        phrases_list = []
        tokenizer = self.model.tokenizer
        for ub_logits, ub_boxes, ub_captions in zip(prediction_logits, prediction_boxes, captions):
            mask = ub_logits.max(dim=1)[0] > box_threshold
            logits = ub_logits[mask]  # logits.shape = (n, 256)
            
            boxes: torch.Tensor = ub_boxes[mask]  # boxes.shape = (n, 4), device = cpu
            boxes = boxes * torch.tensor([w, h, w, h], dtype=torch.float32)
            boxes = box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")   # boxes.shape = (n, 4)

            logits_res.append(logits.max(dim=1)[0])
            boxs_res.append(boxes)

            tokenized = tokenizer(ub_captions)
            phrases = [
                # get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer, logit).replace('.', '')
                get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer).replace('.', '')
                for logit
                in logits
            ]
            phrases = ["-".join(phrase.split(" - ")) for phrase in phrases]
            phrases_list.append(phrases)

        phase_ids = []
        for phrases in phrases_list:
            each_phrase_ids = [label2id.get(phrase, None) for phrase in phrases]
            each_phrase_ids = [phrase_id for phrase_id in each_phrase_ids if phrase_id is not None]
            phase_ids.append(each_phrase_ids)

        outputs = [{"scores": logits.tolist(), "labels": phrases, "boxes": boxes.tolist()} for logits, phrases, boxes in zip(logits_res, phase_ids, boxs_res)]

        return outputs


    # def multi_frame_detect(self, images: List[Image.Image], labels: List[str], threshold: float = None) -> List[Dict[str, List]]:
    #     """
    #     Detects objects in the given multiple images and returns a list of detected labels

    #     Args:
    #         images (List[Image.Image]): images to detect objects in PIL format
    #         labels (List[str]): list of labels to detect; e.g., ["door", "room number", "doorknob", "chair"]

    #     Returns:
    #         Dict[str, List]: dictionary of detected objects with keys "scores", "labels", and "boxes"
    #     """
    #     time.time()
    #     num_images = len(images)
    #     batch_labels = [labels] * num_images
    #     assert len(batch_labels) == len(images), f"{len(batch_labels)=} != {len(images)=}"
    #     inputs = self.processor(text=batch_labels, images=images, return_tensors="pt")

    #     if threshold is not None:
    #         self.threshold = threshold

    #     with torch.no_grad():
    #         inputs = {name: tensor.to(self.model.device) for name, tensor in inputs.items()}
    #         outputs = self.model(**inputs)
    #         if self.use_owlv2:
    #             longest_sizes = [max(images[i].size) for i in range(num_images)]
    #             target_sizes = torch.tensor([[longest_side, longest_side] for longest_side in longest_sizes]).to(self.model.device)
    #         else:
    #             raise NotImplementedError("multi-frame detection not implemented for owlvit-base-patch32")

    #     results = self.processor.post_process_object_detection(outputs, threshold=self.threshold, target_sizes=target_sizes)
    #     outputs = [{"scores": result["scores"].tolist(), "labels": result["labels"].tolist(), "boxes": result["boxes"].tolist()} for result in results]

    #     return outputs

    def multi_frame_track(
            self, 
            images: List[Image.Image], 
            depth_images: Optional[List[np.ndarray]], 
            labels: List[str], 
            threshold: float = None, 
            frames: Optional[List[int]] = None, 
            dist: str = "min"
        ) -> List[Dict[str, List]]:
        """
        Tracks objects in the given multiple images and returns a list of detected labels

        Args:
            images (List[Image.Image]): images to detect objects in PIL format
            depth_images (List[np.ndarray]): depth images in numpy format (width, height)
            labels (List[str]): list of labels to detect; e.g., ["door", "room number", "doorknob", "chair"]
            threshold (float): threshold for object detection
            frames (List[int]): list of frame numbers
            dist (str): distance metric for tracking; "min" or "mean"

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
                    # print(f"{x1=}, {y1=}, {x2=}, {y2=}")
                    # print(f"{depth_image.shape=}")
                    
                    if dist == "mean":
                        # distance is measured by the region around the center of the bounding box
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        region_size = 5
                        # region = depth_image[center_y - region_size: center_y + region_size, center_x - region_size: center_x + region_size]
                        region = depth_image[center_x - region_size: center_x + region_size, center_y - region_size: center_y + region_size]
                        distance = np.mean(region)
                    elif dist == "min":
                        # distance is measured by the minimum distance in the bounding box
                        # region = depth_image[int(y1): int(y2), int(x1): int(x2)]
                        region = depth_image[int(x1): int(x2), int(y1): int(y2)]
                        distance = np.min(region)
                    else:
                        raise ValueError(f"invalid distance metric: {dist}")

                    if distance > 4:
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
                draw.rectangle([x1, y1, x2, y2], outline=self.trackid2color[output["id"]], width=5)
                draw.text((x1, y1), f"{output['label']}_{self.trackid2idx[output['id']]}", fill=self.trackid2color[output["id"]])
            if frames is not None:
                filename = f"{frames[i]:06d}_track.png"
            else:
                filename = f"{i:06d}_track.png"

            if not self.no_save:
                image.save(f"{self.output_dir}/tracker/{filename}")

            entire_outputs.append(outputs)

        return entire_outputs
