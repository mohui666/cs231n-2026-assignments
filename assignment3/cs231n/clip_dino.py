import torch
import torch.nn as nn
import numpy as np
import clip
from PIL import Image
from .datasets.prepare_davis import ensure_davis
from torchvision import transforms as T
import cv2
from tqdm.auto import tqdm


def get_similarity_no_loop(text_features, image_features):
    """
    Computes the pairwise cosine similarity between text and image feature vectors.

    Args:
        text_features (torch.Tensor): A tensor of shape (N, D).
        image_features (torch.Tensor): A tensor of shape (M, D).

    Returns:
        torch.Tensor: A similarity matrix of shape (N, M), where each entry (i, j)
        is the cosine similarity between text_features[i] and image_features[j].
    """
    if text_features.dtype in (torch.float16, torch.bfloat16):
        text_features = text_features.float()
        image_features = image_features.float()
    text_norms = text_features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    image_norms = image_features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (text_features @ image_features.T) / (text_norms * image_norms.T)


@torch.no_grad()
def clip_zero_shot_classifier(clip_model, clip_preprocess, images,
                              class_texts, device):
    """Performs zero-shot image classification using a CLIP model.

    Args:
        clip_model (torch.nn.Module): The pre-trained CLIP model for encoding
            images and text.
        clip_preprocess (Callable): A preprocessing function to apply to each
            image before encoding.
        images (List[np.ndarray]): A list of input images as NumPy arrays
            (H x W x C) uint8.
        class_texts (List[str]): A list of class label strings for zero-shot
            classification.
        device (torch.device): The device on which computation should be
            performed. Pass text_tokens to this device before passing it to
            clip_model.

    Returns:
        List[str]: Predicted class label for each image, selected from the
            given class_texts.
    """
    pixels = torch.stack([clip_preprocess(Image.fromarray(image)) for image in images]).to(device)
    labels = clip.tokenize(class_texts).to(device)
    image_features = clip_model.encode_image(pixels).float()
    text_features = clip_model.encode_text(labels).float()
    indices = get_similarity_no_loop(text_features, image_features).argmax(dim=0)
    return [class_texts[i] for i in indices.tolist()]
  

class CLIPImageRetriever:
    """
    A simple image retrieval system using CLIP.
    """
    
    @torch.no_grad()
    def __init__(self, clip_model, clip_preprocess, images, device):
        """
        Args:
          clip_model (torch.nn.Module): The pre-trained CLIP model.
          clip_preprocess (Callable): Function to preprocess images.
          images (List[np.ndarray]): List of images as NumPy arrays (H x W x C).
          device (torch.device): The device for model execution.
        """
        self.clip_model = clip_model
        self.device = device
        pixels = torch.stack([clip_preprocess(Image.fromarray(image)) for image in images]).to(device)
        self.image_features = nn.functional.normalize(clip_model.encode_image(pixels).float(), dim=1)
    
    @torch.no_grad()
    def retrieve(self, query: str, k: int = 2):
        """
        Retrieves the indices of the top-k images most similar to the input text.
        You may find torch.Tensor.topk method useful.

        Args:
            query (str): The text query.
            k (int): Return top k images.

        Returns:
            List[int]: Indices of the top-k most similar images.
        """
        if not 0 <= k <= len(self.image_features):
            raise ValueError('k must be between zero and the number of images')
        tokens = clip.tokenize([query]).to(self.device)
        text = nn.functional.normalize(self.clip_model.encode_text(tokens).float(), dim=1)
        similarity = (text @ self.image_features.T).squeeze(0)
        return similarity.topk(k).indices.tolist()

  
class DavisDataset:
    def __init__(self):
        self.img_tsfm = T.Compose([
            T.Resize((480, 480)), T.ToTensor(),
            T.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225)),
        ])
        
      
    def get_sample(self, index):
        root, name = ensure_davis(index)
        image_dir = root / 'JPEGImages' / '480p' / name
        image_paths = sorted(path for path in image_dir.glob('*.jpg') if path.stem.isdecimal())
        labels = root / 'Annotations' / '480p' / name
        frames, masks = [], []
        for path in image_paths:
            with Image.open(path) as rgb, Image.open(labels / (path.stem + '.png')) as mask:
                frames.append(np.array(rgb.convert('RGB')))
                masks.append(np.array(mask))
        print(f'DAVIS validation index {index}: {name}, {len(frames)} frames')
        return np.stack(frames), np.stack(masks)

    def process_frames(self, frames, dino_model, device):
        res = []
        kind = torch.device(device).type
        mixed = kind == 'cuda' and torch.cuda.is_bf16_supported()
        for index, frame in enumerate(frames):
            pixels = self.img_tsfm(Image.fromarray(frame))[None].to(device)
            with torch.inference_mode(), torch.autocast(kind, dtype=torch.bfloat16, enabled=mixed):
                tokens = dino_model.get_intermediate_layers(pixels, n=1)[0]
            res.append(tokens[0, 1:].float())
            if index % 20 == 0 or index + 1 == len(frames):
                print(f'DINO features: {index + 1}/{len(frames)} frames', flush=True)
        return torch.stack(res)

    def process_masks(self, masks, device):
        res = []
        for m in masks:
            m = cv2.resize(m, (60,60), cv2.INTER_NEAREST)
            res.append(torch.from_numpy(m).long().flatten(-2, -1))
        res = torch.stack(res).to(device)
        return res
    
    def mask_frame_overlay(self, processed_mask, frame):
        H, W = frame.shape[:2]
        mask = processed_mask.detach().cpu().numpy()
        mask = mask.reshape((60, 60))
        mask = cv2.resize(
            mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        overlay = create_segmentation_overlay(mask, frame.copy())
        return overlay
        


def create_segmentation_overlay(segmentation_mask, image, alpha=0.5):
    """
    Generate a colored segmentation overlay on top of an RGB image.

    Parameters:
        segmentation_mask (np.ndarray): 2D array of shape (H, W), with class indices.
        image (np.ndarray): 3D array of shape (H, W, 3), RGB image.
        alpha (float): Transparency factor for overlay (0 = only image, 1 = only mask).

    Returns:
        np.ndarray: Image with segmentation overlay (shape: (H, W, 3), dtype: uint8).
    """
    assert segmentation_mask.shape[:2] == image.shape[:2], "Segmentation and image size mismatch"
    assert image.dtype == np.uint8, "Image must be of type uint8"

    # Generate deterministic colors for each class using a fixed colormap
    def generate_colormap(n):
        colormap = np.random.default_rng(42).integers(0, 256, size=(n, 3), dtype=np.uint8)
        return colormap

    colormap = generate_colormap(10)

    # Create a color image for the segmentation mask
    seg_color = colormap[segmentation_mask]  # shape: (H, W, 3)

    # Blend with original image
    overlay = cv2.addWeighted(image, 1 - alpha, seg_color, alpha, 0)

    return overlay


def compute_iou(pred, gt, num_classes):
    """Compute the mean Intersection over Union (IoU)."""
    iou = 0
    for ci in range(num_classes):
        p = pred == ci
        g = gt == ci
        iou += (p & g).sum() / ((p | g).sum() + 1e-8)
    return iou / num_classes


class DINOSegmentation:
    def __init__(self, device, num_classes: int, inp_dim : int = 384):
        """
        Initialize the DINOSegmentation model.

        This defines a simple neural network designed to  classify DINO feature
        vectors into segmentation classes. It includes model initialization,
        optimizer, and loss function setup.

        Args:
            device (torch.device): Device to run the model on (CPU or CUDA).
            num_classes (int): Number of segmentation classes.
            inp_dim (int, optional): Dimensionality of the input DINO features.
        """
        self.device = torch.device(device)
        self.num_classes = int(num_classes)
        self.model = nn.Sequential(
            nn.LayerNorm(inp_dim), nn.Linear(inp_dim, 128), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(128, self.num_classes),
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-3, weight_decay=0.03)

    def train(self, X_train, Y_train, num_iters=500):
        """Train the segmentation model using the provided training data.

        Args:
            X_train (torch.Tensor): Input feature vectors of shape (N, D).
            Y_train (torch.Tensor): Ground truth labels of shape (N,).
            num_iters (int, optional): Number of optimization steps.
        """
        X_train = X_train.to(device=self.device, dtype=torch.float32)
        Y_train = Y_train.to(device=self.device, dtype=torch.long)
        counts = torch.bincount(Y_train, minlength=self.num_classes).float()
        weight = (counts.sum() / counts.clamp_min(1)).sqrt()
        weight /= weight.mean()
        self.model.train()
        for i in range(num_iters):
            batch = torch.randint(len(X_train), (512,), device=self.device)
            logits = self.model(X_train[batch])
            loss = nn.functional.cross_entropy(logits, Y_train[batch], weight=weight)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            if (i + 1) % 100 == 0 or i + 1 == num_iters:
                print(f'DINO head step {i + 1}/{num_iters}: loss={loss.item():.4f}')
    
    @torch.no_grad()
    def inference(self, X_test):
        """Perform inference on the given test DINO feature vectors.

        Args:
            X_test (torch.Tensor): Input feature vectors of shape (N, D).

        Returns:
            torch.Tensor of shape (N,): Predicted class indices.
        """
        self.model.eval()
        return self.model(X_test.to(device=self.device, dtype=torch.float32)).argmax(dim=1)
