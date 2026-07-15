import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
from pathlib import Path

# Mapping protocol codes to FAS_AUG on-disk domain folder names.
# FAS_AUG layout: <rotation_root>/<Domain>/real/<file>.png
#                 <rotation_root>/<Domain>/rotation/<angle>/<file>.png
FAS_AUG_DOMAIN_MAP = {
    'O': 'Oulu',
    'C': 'Casia',
    'I': 'Idiap',
    'M': 'Msu',
    'partial': 'partial',
    'D': 'D',
    'H': 'H',
    'U': 'U',
}
FAS_AUG_ROTATION_ANGLES = ['90', '180', '270']


class FASDataset(Dataset):
    """
    Custom PyTorch Dataset for Face Anti-Spoofing, designed for testing on
    the Oulu-NPU, CASIA-FASD, Idiap Replay-Attack, and MSU-MFSD datasets.

    It loads data from paths like:
    - root_dir/
      - domain-generalization/
        - Oulu_images_live.npy
        - Oulu_images_spoof.npy
        - casia_images_live.npy
        - etc.
    
    Returns a tuple:
    (image_tensor, labels_tensor)
    where label_tensor contains the binary label.
    """

    def __init__(self, root_dir, protocol, transform=None, live_only=False,
                 unseen=None, use_rotation_aug=False, rotation_root=None):
        """
        Args:
            root_dir (string): Root directory containing the 'domain-generalization' folder.
            protocol (list of strings): List of datasets to use, e.g., ['O', 'Ca', 'I', 'M'].
            transform (callable, optional): Transform to be applied on a sample.
            live_only (bool): If True, load only live samples.
            use_rotation_aug (bool): If True (and live_only=True), switch to FAS_AUG-based
                training where each item yields a (live_png, rotated_png) pair. The rotation
                angle is sampled uniformly from {90, 180, 270} so that the live:rotated ratio
                stays at 1:1.
            rotation_root (str|Path): Root of the FAS_AUG layout
                (e.g. /shared/shared/FAS_AUG). Required when use_rotation_aug is True.
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.live_only = live_only
        self.unseen = unseen
        self.photo_intensity = 0.0
        self.use_rotation_aug = use_rotation_aug and live_only
        self.rotation_root = Path(rotation_root) if rotation_root is not None else None
        self.protocol_map = {
            'O': 'Oulu',
            'C': 'casia',
            'I': 'replay',
            'M': 'MSU',
            'D': '3DMAD',
            'H': 'HKBUv1+',
            'U': 'casia_3d',
            'partial': 'partial',
            'paper_glasses' : 'paper_glasses_RGB',
            'mask_silicone' : 'mask_silicone_RGB',
            'funny_eyes' : 'funny_eyes_RGB',
        }

        # `protocol` is normally a list of codes, but train.py/config.py pass it
        # through as a single string (e.g. "OCMI" or "paper_glasses"). A string
        # that already names one protocol is kept whole; otherwise fall back to
        # splitting into single-letter codes for backward compatibility.
        if isinstance(protocol, str):
            protocol = [protocol] if protocol in self.protocol_map else list(protocol)

        # ---- Rotation-augmented training mode -------------------------------
        # When enabled, training data is read as PNG files from FAS_AUG. Each
        # item is a paired (real_image, rotated_image) where the rotated image
        # is the same source file under rotation/<angle>/. This yields a 1:1
        # live:rotated ratio per __getitem__ call.
        if self.use_rotation_aug:
            if self.rotation_root is None:
                raise ValueError("use_rotation_aug=True requires `rotation_root`.")
            self.real_paths = []
            for p in protocol:
                if p not in FAS_AUG_DOMAIN_MAP:
                    print(f"Warning: Protocol '{p}' has no FAS_AUG mapping. Skipping.")
                    continue
                domain = FAS_AUG_DOMAIN_MAP[p]
                real_dir = self.rotation_root / domain / 'real'
                rot_base = self.rotation_root / domain / 'rotation'
                if not real_dir.exists():
                    print(f"Warning: real dir not found: {real_dir}")
                    continue
                # Only keep files that exist in every rotation subdir.
                for fname in sorted(os.listdir(real_dir)):
                    if not fname.lower().endswith('.png'):
                        continue
                    real_p = real_dir / fname
                    if all((rot_base / a / fname).exists() for a in FAS_AUG_ROTATION_ANGLES):
                        self.real_paths.append((domain, fname, real_p, rot_base))
            if not self.real_paths:
                raise RuntimeError(
                    f"No FAS_AUG samples loaded from {self.rotation_root} for protocol {protocol}."
                )
            self.total_labels = np.zeros(len(self.real_paths), dtype=np.int64)
            self.total_images = self.real_paths  # placeholder; __getitem__ loads on demand
            return

        all_live_images = []
        all_spoof_images = []

        # data_path = self.root_dir / 'domain-generalization'

        for p in protocol:
            if p not in self.protocol_map:
                print(f"Warning: Protocol '{p}' is not recognized. Skipping.")
                continue
            
            base_name = self.protocol_map[p]
            if p == 'D' or p == 'H' or p == 'U':
                data_path = self.root_dir / "3Dmask"
                live_path = data_path / f"{base_name}_images_live.npy"
                spoof_path = data_path / f"{base_name}_images_spoof.npy"
            elif p == 'partial':
                data_path = self.root_dir / "padisi" / "partial" / "train"
                live_path = data_path / "live_RGB.npy"
                spoof_path = data_path / "entire_spoof_RGB.npy"
            elif p in ['paper_glasses', 'mask_silicone', 'funny_eyes']:
                data_path = self.root_dir / "padisi" / "partial" / "test"
                live_path = data_path / "live_RGB.npy"
                spoof_path = data_path / f"{base_name}.npy"
            else:
                data_path = self.root_dir / "domain-generalization"
                live_path = data_path / f"{base_name}_images_live.npy"
                spoof_path = data_path / f"{base_name}_images_spoof.npy"

                if self.unseen == 'print' and not self.live_only:
                    print(f"Loading print images from {base_name} for unseen print attack protocol testing")
                    spoof_path = data_path / f"{base_name}_print_images.npy"
                elif self.unseen == 'replay' and not self.live_only:
                    print(f"Loading replay images from {base_name} for unseen replay attack protocol testing")
                    spoof_path = data_path / f"{base_name}_replay_images.npy"

            if live_path.exists():
                live_data = np.load(live_path)
                all_live_images.append(live_data)
            else:
                print(f"Warning: File not found at {live_path}")

            if spoof_path.exists():
                spoof_data = np.load(spoof_path)
                all_spoof_images.append(spoof_data)
            else:
                print(f"Warning: File not found at {spoof_path}")

        if not all_live_images and not all_spoof_images:
            raise RuntimeError("No data loaded. Check root_dir and protocol.")

        # Concatenate all loaded images from the specified protocols
        live_images = np.concatenate(all_live_images, axis=0) if all_live_images else np.array([])
        spoof_images = np.concatenate(all_spoof_images, axis=0) if all_spoof_images else np.array([])
        
        # Create labels: 0 for real/live, 1 for fake/spoof (to match HierarchicalDataLoader)
        # This is the reverse of the original FAS_Dataset for consistency.
        live_labels = np.zeros(len(live_images), dtype=np.int64)
        spoof_labels = np.ones(len(spoof_images), dtype=np.int64)
        
        if self.live_only:
            self.total_images = live_images
            self.total_labels = live_labels
        elif len(live_images) > 0 and len(spoof_images) > 0:
            # Combine live and spoof data
            self.total_images = np.concatenate((live_images, spoof_images), axis=0)
            self.total_labels = np.concatenate((live_labels, spoof_labels), axis=0)
        elif len(live_images) > 0:
            self.total_images = live_images
            self.total_labels = live_labels
        else:
            self.total_images = spoof_images
            self.total_labels = spoof_labels


    def __len__(self):
        return len(self.total_images)

    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

    def _apply_photometric_aug(self, img):
        t = self.photo_intensity
        if t <= 0:
            return img

        img = TF.adjust_brightness(img, 1.0 + random.uniform(-0.4 * t, 0.4 * t))
        img = TF.adjust_contrast(img, 1.0 + random.uniform(-0.4 * t, 0.4 * t))
        img = TF.adjust_saturation(img, 1.0 + random.uniform(-0.4 * t, 0.4 * t))
        img = TF.adjust_hue(img, random.uniform(-0.1 * t, 0.1 * t))

        if random.random() < 0.5 * t:
            sigma = random.uniform(0.1, max(0.11, 2.0 * t))
            img = TF.gaussian_blur(img, kernel_size=5, sigma=sigma)

        arr = np.array(img, dtype=np.float32)
        arr += np.random.normal(0, max(15.0 * t, 1e-6), arr.shape).astype(np.float32)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        return img

    def __getitem__(self, idx):
        """
        Fetches a sample from the dataset.

        Returns:
            - If use_rotation_aug=True:
                (live_image_tensor, rotated_image_tensor, label_tensor)
              The rotation angle is sampled uniformly from {90, 180, 270}.
            - Otherwise:
                (image_tensor, label_tensor)
        """
        if self.use_rotation_aug:
            _, fname, real_p, rot_base = self.real_paths[idx]
            angle = random.choice(FAS_AUG_ROTATION_ANGLES)
            rot_p = rot_base / angle / fname
            try:
                live_img = Image.open(real_p).convert('RGB')
                rot_img = Image.open(rot_p).convert('RGB')
            except Exception as e:
                print(f"Error loading FAS_AUG pair at {real_p} / {rot_p}: {e}")
                return self.__getitem__((idx + 1) % len(self))

            live_img = self._apply_photometric_aug(live_img)
            rot_img = self._apply_photometric_aug(rot_img)

            tfm = self.transform if self.transform is not None else self._default_transform()
            live_tensor = tfm(live_img)
            rot_tensor = tfm(rot_img)
            label_tensor = torch.tensor(int(self.total_labels[idx]), dtype=torch.long)
            return live_tensor, rot_tensor, label_tensor

        img_data = self.total_images[idx]
        binary_label = self.total_labels[idx]

        # Convert numpy array to PIL Image with proper preprocessing
        try:
            # Handle problematic array shapes and data types
            processed_img = img_data.copy()
            
            # Remove singleton dimensions (e.g., (1,1,3) -> (1,3) -> (3,))
            processed_img = np.squeeze(processed_img)
            # print(processed_img)
                        
            # Convert data type to uint8 if it's float
            if processed_img.dtype == np.float32 or processed_img.dtype == np.float64:
                if processed_img.max() < 0.1:
                    processed_img *= 255.0  # Scale to [0, 1] if in [0, 0.0039]. For visualization only!!! Impact performance
                # Assume values are in range [0,1] and scale to [0,255]
                if processed_img.max() <= 1.0:
                    processed_img = (processed_img * 255).astype(np.uint8)
                else:
                    # Values might already be in [0,255] range but stored as float
                    processed_img = np.clip(processed_img, 0, 255).astype(np.uint8)
                    # processed_img = (processed_img / 255).astype(np.uint8) # Performance improvement for DHU
            elif processed_img.dtype != np.uint8:
                # Convert other integer types to uint8
                processed_img = processed_img.astype(np.uint8)
            
            primary_image = Image.fromarray(processed_img)
            primary_image = self._apply_photometric_aug(primary_image)

        except Exception as e:
            print(f"Error converting numpy array to image at index {idx}. Error: {e}")
            print(f"Original shape: {img_data.shape}, dtype: {img_data.dtype}")
            print(f"Value range: [{img_data.min():.4f}, {img_data.max():.4f}]")
            # Fallback to the next item in the dataset
            return self.__getitem__((idx + 1) % len(self))

        # Apply transformations to the image
        if self.transform:
            primary_image_tensor = self.transform(primary_image)
        else:
            # Apply a default transformation if none is provided - resize to 224x224
            default_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
            ])
            primary_image_tensor = default_transform(primary_image)
                    
        label = binary_label
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return primary_image_tensor, label_tensor
