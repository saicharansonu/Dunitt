import os
import cv2
import torch
import numpy as np
from torchreid.utils import FeatureExtractor

gallery_path = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working\gallery"

extractor = FeatureExtractor(
    model_name='osnet_ibn_x1_0',
    model_path=r"F:\log\osnet_bin_x1_0_cctv_optimized\model\model.pth.tar-20",
    device='cuda'
)

for id_folder in os.listdir(gallery_path):
    full_id_path = os.path.join(gallery_path, id_folder)
    if not os.path.isdir(full_id_path): continue

    for cam_folder in os.listdir(full_id_path):
        cam_path = os.path.join(full_id_path, cam_folder)
        if not os.path.isdir(cam_path): continue

        for file in os.listdir(cam_path):
            if file.lower().endswith(('.jpg', '.png')):
                img_path = os.path.join(cam_path, file)
                emb_path = os.path.splitext(img_path)[0] + '.npy'

                if not os.path.exists(emb_path):
                    img = cv2.imread(img_path)
                    feat = extractor(img).cpu().numpy()[0]
                    np.save(emb_path, feat)
                    print(f"✅ Saved embedding: {emb_path}")
