import os
from torch.utils.data import DataLoader
from torchvision import transforms
import lightning as L
from .imagefolder import ImageFolderCustom

class MVTecDataModule(L.LightningDataModule):
    def __init__(self, root, batch_size, num_workers, img_size):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size

        # Transformación básica 
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])

        # Clases del dataset
        self.classes = ["cable", "capsule", "screw", "transistor"]

    def setup(self, stage=None):
        train_files = []
        val_files = []
        test_files = []

        for clase in self.classes:
            base = f"{self.root}/{clase}"

            # En el entrenamiento solo se usan imágenes buenas
            train_dir = f"{base}/train/good"
            if os.path.exists(train_dir):
                train_files.extend([
                    os.path.join(train_dir, f)
                    for f in os.listdir(train_dir)
                    if f.lower().endswith((".png",".jpg",".jpeg",".bmp"))
                ])

            # En la validación solo se usan imágenes buenas
            val_dir = f"{base}/val/good"
            if os.path.exists(val_dir):
                val_files.extend([
                    os.path.join(val_dir, f)
                    for f in os.listdir(val_dir)
                    if f.lower().endswith((".png",".jpg",".jpeg",".bmp"))
                ])
                
            # En el testing se usan todas las imágenes (good y defectos)
            test_root = f"{base}/test"
            if os.path.exists(test_root):
                for subfolder in os.listdir(test_root):
                    subpath = os.path.join(test_root, subfolder)

                    # solo carpetas
                    if not os.path.isdir(subpath):
                        continue

                    # good y defectos
                    test_files.extend([
                        os.path.join(subpath, f)
                        for f in os.listdir(subpath)
                        if f.lower().endswith((".png",".jpg",".jpeg",".bmp"))
                    ])

        # Crear datasets
        self.train_ds = ImageFolderCustom(train_files, transform=self.transform)
        self.val_ds   = ImageFolderCustom(val_files, transform=self.transform)
        self.test_ds  = ImageFolderCustom(test_files, transform=self.transform)

        print(f"[INFO] Train: {len(self.train_ds)} imgs, Val: {len(self.val_ds)} imgs, Test: {len(self.test_ds)} imgs")

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )
