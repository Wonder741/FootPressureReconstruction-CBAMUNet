import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image
import torch.nn.functional as F
import numpy as np
import glob
import cv2
import random
import math
import torchvision.utils as vutils

# Directories

FOLD_LIST = ["1", "2", "3", "4", "5"]
# ["1", "2", "3", "4", "5"]
sensor_number = "2"
save_step = 20
DIR_ROOT = "Data"
DIR_A = "SCAN"
DIR_B = fr"F{sensor_number}"
DIR_C = "FP"
DIR_TRAIN = "Training"
DIR_VALID = "Validation"

# Hyperparameters
BATCH_SIZE = 64
LR_GEN = 2e-4
EPOCHS = 100
L2_LAMBDA = 0.01
SUM_LAMBDA = 6e-7
DECAY = 1e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EDGE = 4
mask = torch.ones(1,1,64,64, device=DEVICE)
mask[:,:,:EDGE,:] = 0
mask[:,:,-EDGE:,:] = 0
mask[:,:,:,:EDGE] = 0
mask[:,:,:,-EDGE:] = 0

def tv_loss(x):
    return torch.mean(torch.abs(x[:,:,:,1:] - x[:,:,:,:-1])) + torch.mean(torch.abs(x[:,:,1:,:] - x[:,:,:-1,:]))

# Data loading
def load_dataset(a_dir, b_dir, c_dir, shuffle=True):
    dataset = CustomDataset(a_dir, b_dir, c_dir)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle), dataset

class CustomDataset(Dataset):
    def __init__(self, a_dir, b_dir, c_dir, transform=None):
        self.a_files = sorted(glob.glob(os.path.join(a_dir, "*.png")))
        self.b_files = sorted(glob.glob(os.path.join(b_dir, "*.png")))
        self.c_files = sorted(glob.glob(os.path.join(c_dir, "*.png")))
        self.transform = transform

    def __len__(self):
        return len(self.a_files)

    def __getitem__(self, idx):
        img_A = cv2.imread(self.a_files[idx], cv2.IMREAD_GRAYSCALE)
        img_B = cv2.imread(self.b_files[idx], cv2.IMREAD_GRAYSCALE)
        img_C = cv2.imread(self.c_files[idx], cv2.IMREAD_GRAYSCALE)

        img_A = cv2.resize(img_A, (64, 64))
        img_B = cv2.resize(img_B, (64, 64))
        img_C = cv2.resize(img_C, (64, 64))

        img_A = torch.tensor(img_A, dtype=torch.float32).unsqueeze(0) / 127.5 - 1.0
        img_B = torch.tensor(img_B, dtype=torch.float32).unsqueeze(0) / 127.5 - 1.0
        img_C = torch.tensor(img_C, dtype=torch.float32).unsqueeze(0) / 127.5 - 1.0

        return torch.cat([img_A, img_B], dim=0), img_C  # Input: (A, B), Target: C

# ---------------------------
# Channel Attention Module
# ---------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

# ---------------------------
# Spatial Attention Module
# ---------------------------
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Apply average and max pooling along channel dimensions
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))

# ---------------------------
# CBAM Module: Sequential Channel & Spatial Attention
# ---------------------------
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
        
    def forward(self, x):
        x_out = x * self.channel_attention(x)
        x_out = x_out * self.spatial_attention(x_out)
        return x_out

# ---------------------------
# U-Net Generator with CBAM
# ---------------------------
class UNetGenerator(nn.Module):
    def __init__(self):
        super(UNetGenerator, self).__init__()
        
        def down(in_channels, out_channels, normalize=True):
            layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2))
            return nn.Sequential(*layers)

        def up(in_channels, out_channels):
            layers = [
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ]
            return nn.Sequential(*layers)

        # Encoder layers
        self.down1 = down(2, 64, normalize=False)
        self.down2 = down(64, 128)
        self.down3 = down(128, 256)
        self.down4 = down(256, 512)
        self.down5 = down(512, 512)
        self.down6 = down(512, 512)
        
        # Decoder layers
        self.up1 = up(512, 512)
        self.up2 = up(1024, 512)
        self.up3 = up(1024, 256)
        self.up4 = up(512, 128)
        self.up5 = up(256, 64)
        
        # Apply CBAM before final layer.
        self.cbam = CBAM(in_channels=128, reduction=8, kernel_size=7)
        self.final = nn.ConvTranspose2d(128, 1, kernel_size=3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        d1 = self.down1(x)  # 64 channels
        d2 = self.down2(d1) # 128 channels
        d3 = self.down3(d2) # 256 channels
        d4 = self.down4(d3) # 512 channels
        d5 = self.down5(d4) # 512 channels
        d6 = self.down6(d5) # 512 channels

        u1 = self.up1(d6)   # 512 channels
        u2 = self.up2(torch.cat([u1, d5], 1))  # 1024 channels -> 512 channels
        u3 = self.up3(torch.cat([u2, d4], 1))  # 1024 channels -> 256 channels
        u4 = self.up4(torch.cat([u3, d3], 1))  # 512 channels  -> 128 channels
        u5 = self.up5(torch.cat([u4, d2], 1))  # 256 channels  -> 64 channels
        
        # Concatenate skip connection from the first down layer (64 channels) with u5 (64 channels)
        cat = torch.cat([u5, d1], 1)  # 128 channels
        att = self.cbam(cat)
        return torch.tanh(self.final(att))

for folder_number in FOLD_LIST:

    print(f"\n==============================")
    print(f" Running Fold {folder_number}")
    print(f"==============================")

    # ---------------------------
    # Directories (per fold)
    # ---------------------------
    DIR_FOLDER = f"Folder{folder_number}"

    DATA_DIR_A = os.path.join(DIR_ROOT, DIR_A, DIR_FOLDER, DIR_TRAIN)
    DATA_DIR_B = os.path.join(DIR_ROOT, DIR_B, DIR_FOLDER, DIR_TRAIN)
    DATA_DIR_C = os.path.join(DIR_ROOT, DIR_C, DIR_FOLDER, DIR_TRAIN)

    VALID_DIR_A = os.path.join(DIR_ROOT, DIR_A, DIR_FOLDER, DIR_VALID)
    VALID_DIR_B = os.path.join(DIR_ROOT, DIR_B, DIR_FOLDER, DIR_VALID)
    VALID_DIR_C = os.path.join(DIR_ROOT, DIR_C, DIR_FOLDER, DIR_VALID)

    RESULTS_DIR = os.path.join(
        f"Result_{sensor_number}{DIR_A}",
        f"UC{sensor_number}_E13_folder{folder_number}"
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    LOG_FILE = os.path.join(RESULTS_DIR, f"log_{sensor_number}_{folder_number}.csv")

    # ---------------------------
    # Initialize model and optimizer
    # ---------------------------
    generator = UNetGenerator().to(DEVICE)
    optim_G = optim.Adam(generator.parameters(), lr=LR_GEN, betas=(0.5, 0.999), weight_decay=DECAY)
    # Schaduled LR
    scheduler_G = lr_scheduler.StepLR(optim_G, step_size=save_step, gamma=0.5)


    # Define loss functions: L1 and L2 (MSE)
    criterion_L1 = nn.L1Loss()
    criterion_L2 = nn.MSELoss()
    scaler = torch.amp.GradScaler()
    print("Model and optimizer are set up.")

    # Data loading
    #transform = transforms.Compose([transforms.ToTensor()])
    dataloader, train_dataset = load_dataset(DATA_DIR_A, DATA_DIR_B, DATA_DIR_C, shuffle=True)
    valid_dataloader, valid_dataset = load_dataset(VALID_DIR_A, VALID_DIR_B, VALID_DIR_C, shuffle=False)
    print("Data is set up.")

    # Open CSV and write header (only once)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "L1_Loss", "L1_Valid", "L2_Loss", "L2_Valid",  "SUM_loss", "Sum_Valid"])
    print("Log file initialized.")

    # Training loop (only L1 loss is used)
    for epoch in range(EPOCHS):
        total_loss_L1 = 0
        total_loss_L2 = 0
        total_loss_SUM = 0
        num_batches = len(dataloader)

        # Training
        generator.train()
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

            with torch.amp.autocast(DEVICE):
                fake = generator(inputs)
                fake = fake * mask + (-1.0)*(1.0-mask)
                loss_L1 = criterion_L1(fake, targets)
                loss_L2 = torch.sqrt(criterion_L2(fake, targets))
                loss_SUM = torch.mean(torch.abs(fake.sum(dim=[2, 3]) - targets.sum(dim=[2, 3]))) 
                loss_TV = tv_loss(fake)
                loss = loss_L1 + (loss_SUM * SUM_LAMBDA)

            optim_G.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optim_G)
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            scaler.step(optim_G)
            scaler.update()

            total_loss_L1 += loss_L1.item()
            total_loss_L2 += loss_L2.item()
            total_loss_SUM += loss_SUM.item()

        avg_loss_L1 = total_loss_L1 / num_batches
        avg_loss_L2 = total_loss_L2 / num_batches
        avg_loss_SUM = total_loss_SUM / num_batches * SUM_LAMBDA
        
        # Validation
        generator.eval()
        total_val_rmse = 0
        total_val_sum = 0
        total_val_mae = 0
        with torch.no_grad():
            for val_inputs, val_targets in valid_dataloader:
                val_inputs, val_targets = val_inputs.to(DEVICE), val_targets.to(DEVICE)
                val_pred = generator(val_inputs) * mask + (-1.0)*(1.0-mask)
                mae_batch = torch.mean(torch.abs(val_pred - val_targets), dim=[1, 2, 3])
                rmse_batch = torch.sqrt(torch.mean((val_pred - val_targets) ** 2, dim=[1, 2, 3]))
                sum_batch = torch.abs((val_pred.sum() - val_targets.sum()))
                total_val_mae += mae_batch.sum().item()
                total_val_rmse += rmse_batch.sum().item()
                total_val_sum += sum_batch.item()
        avg_val_mae = total_val_mae / len(valid_dataset)
        avg_val_rmse = total_val_rmse / len(valid_dataset)
        avg_val_sum = total_val_sum / len(valid_dataset) * SUM_LAMBDA
        # adjust the LR
        scheduler_G.step()

        # Log and print
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, avg_loss_L1, avg_val_mae, avg_loss_L2, avg_val_rmse, avg_loss_SUM, avg_val_sum])
        print(f"Epoch [{epoch+1}/{EPOCHS}] - L1: {(avg_loss_L1*127.5):.2f}, V1: {(avg_val_mae*127.5):.2f}, L2: {(avg_loss_L2*127.5):.2f}, V2: {avg_val_rmse*127.5:.2f}, TS: {(avg_loss_SUM*127.5):.1f}, VS: {(avg_val_sum*127.5):.1f}")

    # Final save
    torch.save(generator.state_dict(), os.path.join(RESULTS_DIR, "generator_final.pth"))
    print("Final trained generator saved!")

    # ---------------------------
    # Inference on validation set + save predictions
    # ---------------------------
    result_dir = os.path.join(RESULTS_DIR, "result")
    os.makedirs(result_dir, exist_ok=True)

    generator.eval()
    with torch.no_grad():
        for i in range(len(valid_dataset)):
            # valid_dataset[i] returns: (inputs, targets)
            inputs, _ = valid_dataset[i]  # inputs: (2, 64, 64)
            inputs = inputs.unsqueeze(0).to(DEVICE)  # -> (1, 2, 64, 64)

            pred = generator(inputs)  # -> (1, 1, 64, 64), range [-1, 1] due to tanh
            pred = pred * mask + (-1.0)*(1.0-mask)

            # Convert to uint8 image [0,255] for saving as PNG
            pred_img = pred.squeeze(0).squeeze(0).detach().cpu().numpy()  # (64, 64)
            pred_img = (((pred_img + 1.0) * 127.5).clip(0, 255).astype(np.uint8))

            # Use the same filename as the validation ground-truth FP image (C)
            filename = os.path.basename(valid_dataset.c_files[i])
            save_path = os.path.join(result_dir, filename)

            cv2.imwrite(save_path, pred_img)

    print(f"Validation predictions saved to: {result_dir}")