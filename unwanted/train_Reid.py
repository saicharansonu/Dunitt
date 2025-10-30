import torch
import torchreid

def train_model():
    """Main training function"""
    
    # 1. Set your dataset root
    datamanager = torchreid.data.ImageDataManager(
        root=r'C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\dataset\custom_gym',
        sources='custom_gym',   # Folder where train/query/gallery are present
        targets='custom_gym',
        height=256,
        width=128,
        batch_size_train=32,
        batch_size_test=100,
        transforms=['random_flip', 'random_crop', 'color_jitter', 'random_erase'],
        combineall=False,
        workers=4,  # This requires proper main guard on Windows
        use_gpu=torch.cuda.is_available()
    )

    # 2. Build your model
    model = torchreid.models.build_model(
        name='osnet_ibn_x1_0',  # Better than standard OSNet
        num_classes=datamanager.num_train_pids,
        loss='softmax',
        pretrained=True
    )

    # 3. Move model to GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # 4. Optimizer
    optimizer = torchreid.optim.build_optimizer(
        model, optim='adam', lr=0.00035
    )

    # 5. LR Scheduler with warmup + step decay
    scheduler = torchreid.optim.build_lr_scheduler(
        optimizer, lr_scheduler='multi_step', stepsize=[30, 60], gamma=0.1
    )

    # 6. Training engine with both softmax + triplet loss
    engine = torchreid.engine.ImageSoftmaxEngine(
        datamanager, model, optimizer, scheduler=scheduler, label_smooth=True
    )

    # 7. Run training with re-ranking at evaluation
    engine.run(
        save_dir='log/osnet_ibn_x1_0_custom',
        max_epoch=80,
        eval_freq=5,
        print_freq=20,
        visrank_topk=5,
        rerank=True,
    )

# THIS IS CRITICAL FOR WINDOWS!
if __name__ == '__main__':
    train_model()