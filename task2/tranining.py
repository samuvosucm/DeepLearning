import os
import cv2
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import make_grid
from torchvision import transforms
from albumentations import Compose, RandomSunFlare, GridDistortion, Spatter
from scipy.stats import ttest_ind

class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.flatten = nn.Flatten()
        self.encoder_fc = nn.Sequential(
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 16 * 16),
            nn.ReLU()
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder_conv(x)
        x = self.flatten(x)
        x = self.encoder_fc(x)
        x = self.decoder_fc(x)
        x = x.view(-1, 64, 16, 16)
        x = self.decoder_conv(x)
        return x
    
class TextureDataset(Dataset):
    def __init__(self, image_list):
        self.image_list = image_list

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_list[idx], cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return torch.tensor(img, dtype=torch.float32)

def load_image_paths(train_dir, test_dir):
    train_list = [os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    test_list = [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    return train_list, test_list

def distort_image(img_tensor):
    img = (img_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    img = np.stack([img]*3, axis=-1) 
    aug = Compose([
        random.choice([
            RandomSunFlare(src_radius=30, p=1),
            GridDistortion(distort_limit=0.4, p=1),
            Spatter(p=1)
        ])
    ])
    augmented = aug(image=img)['image']
    gray = cv2.cvtColor(augmented, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return torch.tensor(gray).unsqueeze(0).unsqueeze(0)

def train(model, dataloader, optimizer, criterion, device, epochs=20):
    model.train()
    train_losses = []
    for epoch in range(epochs):
        epoch_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)
        print(f"Avg Loss: {avg_loss:.6f}")
    return train_losses

def visualize_reconstruction(model, dataset, device, n=6):
    model.eval()
    indices = random.sample(range(len(dataset)), n)
    imgs = torch.stack([dataset[i] for i in indices]).to(device)
    with torch.no_grad():
        recons = model(imgs)
    imgs, recons = imgs.cpu(), recons.cpu()
    grid = torch.cat([imgs, recons], dim=0)
    grid = make_grid(grid, nrow=n, normalize=True)
    plt.figure(figsize=(15, 4))
    plt.title("Top: Original | Bottom: Reconstructed")
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.show()

def analyze_loss(model, test_dataset, device, criterion, num_samples=50):
    model.eval()
    original_losses = []
    distorted_losses = []
    for _ in range(num_samples):
        idx = random.randint(0, len(test_dataset) - 1)
        img = test_dataset[idx].unsqueeze(0).to(device)
        with torch.no_grad():
            recon = model(img)
            orig_loss = criterion(recon, img).item()
        distorted = distort_image(img.squeeze()).to(device)
        with torch.no_grad():
            recon_dist = model(distorted)
            dist_loss = criterion(recon_dist, distorted).item()
        original_losses.append(orig_loss)
        distorted_losses.append(dist_loss)
    return original_losses, distorted_losses

def plot_loss_analysis(orig, dist):
    sns.kdeplot(orig, label="Undistorted", fill=True)
    sns.kdeplot(dist, label="Distorted", fill=True)
    plt.title("Reconstruction Error Distribution")
    plt.xlabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    t_stat, p_val = ttest_ind(dist, orig)

if __name__ == "__main__":
    train_dir = r"C:\Users\Usuario\Desktop\Deep Learning\task2\dataset\train"
    test_dir = r"C:\Users\Usuario\Desktop\Deep Learning\task2\dataset\test"
    
    train_list, test_list = load_image_paths(train_dir, test_dir)
    train_dataset = TextureDataset(train_list)
    test_dataset = TextureDataset(test_list)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    losses = train(model, dataloader, optimizer, criterion, device, epochs=20)

    plt.plot(losses)
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True)
    plt.show()

    visualize_reconstruction(model, test_dataset, device)
    orig_loss, dist_loss = analyze_loss(model, test_dataset, device, criterion)
    plot_loss_analysis(orig_loss, dist_loss)