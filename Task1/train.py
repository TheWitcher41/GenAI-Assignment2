"""
CycleGAN Training Script - OPTIMIZED VERSION
Fast training with early stopping, mixed precision, and reduced dataset
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from torchvision.utils import save_image, make_grid
from pathlib import Path
import argparse
from tqdm import tqdm
import itertools

from model import Generator, Discriminator, ImagePool, weights_init_normal
from data_loader import get_dataloaders, denormalize


class CycleGANTrainer:
    """
    CycleGAN Trainer - Optimized for Speed
    """
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create directories
        Path('checkpoints').mkdir(exist_ok=True)
        Path('samples').mkdir(exist_ok=True)
        
        # Use fewer residual blocks for faster training (6 instead of 9)
        n_blocks = 6 if args.fast_mode else 9
        print(f"Using {n_blocks} residual blocks")
        
        # Initialize models
        self.G_A2B = Generator(3, 3, n_residual_blocks=n_blocks).to(self.device)
        self.G_B2A = Generator(3, 3, n_residual_blocks=n_blocks).to(self.device)
        self.D_A = Discriminator(3).to(self.device)
        self.D_B = Discriminator(3).to(self.device)
        
        # Initialize weights
        self.G_A2B.apply(weights_init_normal)
        self.G_B2A.apply(weights_init_normal)
        self.D_A.apply(weights_init_normal)
        self.D_B.apply(weights_init_normal)
        
        # Enable cudnn optimizations
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Mixed precision scaler
        self.scaler = GradScaler() if args.mixed_precision else None
        
        # Optimizers with higher learning rate for faster convergence
        lr = args.lr * 2 if args.fast_mode else args.lr
        self.opt_G = optim.Adam(
            itertools.chain(self.G_A2B.parameters(), self.G_B2A.parameters()),
            lr=lr, betas=(0.5, 0.999)
        )
        self.opt_D_A = optim.Adam(self.D_A.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D_B = optim.Adam(self.D_B.parameters(), lr=lr, betas=(0.5, 0.999))
        
        # Learning rate schedulers
        def lambda_lr(epoch):
            return 1.0 - max(0, epoch - args.decay_epoch) / (args.epochs - args.decay_epoch + 1)
        
        self.scheduler_G = optim.lr_scheduler.LambdaLR(self.opt_G, lr_lambda=lambda_lr)
        self.scheduler_D_A = optim.lr_scheduler.LambdaLR(self.opt_D_A, lr_lambda=lambda_lr)
        self.scheduler_D_B = optim.lr_scheduler.LambdaLR(self.opt_D_B, lr_lambda=lambda_lr)
        
        # Losses
        self.criterion_GAN = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_identity = nn.L1Loss()
        
        # Image pools
        self.fake_A_pool = ImagePool(50)
        self.fake_B_pool = ImagePool(50)
        
        # Load data
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            img_size=args.img_size,
            num_workers=args.num_workers
        )
        
        # Limit dataset size for faster training
        if args.max_samples > 0:
            self.max_batches = args.max_samples // args.batch_size
            print(f"Limiting to {args.max_samples} samples ({self.max_batches} batches)")
        else:
            self.max_batches = len(self.train_loader)
        
        # TensorBoard
        self.writer = SummaryWriter('runs/cyclegan')
        self.global_step = 0
        self.start_epoch = 0
        
        # Early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # Resume from checkpoint if specified
        if args.resume:
            self.load_checkpoint(args.resume)

    def load_checkpoint(self, checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        
        self.G_A2B.load_state_dict(checkpoint['G_A2B'])
        self.G_B2A.load_state_dict(checkpoint['G_B2A'])
        self.D_A.load_state_dict(checkpoint['D_A'])
        self.D_B.load_state_dict(checkpoint['D_B'])
        
        if 'opt_G' in checkpoint:
            self.opt_G.load_state_dict(checkpoint['opt_G'])
            self.opt_D_A.load_state_dict(checkpoint['opt_D_A'])
            self.opt_D_B.load_state_dict(checkpoint['opt_D_B'])
        
        self.start_epoch = checkpoint.get('epoch', 0) + 1
        self.global_step = checkpoint.get('global_step', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        print(f"Resumed from epoch {self.start_epoch}")

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'best_loss': self.best_loss,
            'G_A2B': self.G_A2B.state_dict(),
            'G_B2A': self.G_B2A.state_dict(),
            'D_A': self.D_A.state_dict(),
            'D_B': self.D_B.state_dict(),
            'opt_G': self.opt_G.state_dict(),
            'opt_D_A': self.opt_D_A.state_dict(),
            'opt_D_B': self.opt_D_B.state_dict(),
        }
        torch.save(checkpoint, 'checkpoints/latest.pth')
        
        if is_best:
            torch.save(checkpoint, 'checkpoints/best_model.pth')
            print(f'✓ Best model saved!')
        
        if epoch % self.args.save_freq == 0:
            torch.save(checkpoint, f'checkpoints/epoch_{epoch:03d}.pth')
            print(f'✓ Checkpoint saved: epoch_{epoch:03d}.pth')

    def train_epoch(self, epoch):
        self.G_A2B.train()
        self.G_B2A.train()
        self.D_A.train()
        self.D_B.train()
        
        epoch_loss_G = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}', total=self.max_batches)
        
        for batch_idx, batch in enumerate(pbar):
            if batch_idx >= self.max_batches:
                break
                
            real_A = batch['photo'].to(self.device, non_blocking=True)
            real_B = batch['sketch'].to(self.device, non_blocking=True)
            
            batch_size = real_A.size(0)
            valid = torch.ones((batch_size, 1, 30, 30), device=self.device)
            fake = torch.zeros((batch_size, 1, 30, 30), device=self.device)
            
            # =================== Train Generators ===================
            self.opt_G.zero_grad(set_to_none=True)
            
            if self.scaler:
                with autocast():
                    loss_G, fake_A, fake_B = self._generator_step(real_A, real_B, valid)
                self.scaler.scale(loss_G).backward()
                self.scaler.step(self.opt_G)
                self.scaler.update()
            else:
                loss_G, fake_A, fake_B = self._generator_step(real_A, real_B, valid)
                loss_G.backward()
                self.opt_G.step()
            
            # Train D every 2 steps for speed
            if batch_idx % 2 == 0:
                self.opt_D_A.zero_grad(set_to_none=True)
                self.opt_D_B.zero_grad(set_to_none=True)
                
                if self.scaler:
                    with autocast():
                        loss_D_A, loss_D_B = self._discriminator_step(real_A, real_B, fake_A, fake_B, valid, fake)
                    self.scaler.scale(loss_D_A).backward()
                    self.scaler.step(self.opt_D_A)
                    self.scaler.update()
                    
                    self.scaler.scale(loss_D_B).backward()
                    self.scaler.step(self.opt_D_B)
                    self.scaler.update()
                else:
                    loss_D_A, loss_D_B = self._discriminator_step(real_A, real_B, fake_A, fake_B, valid, fake)
                    loss_D_A.backward()
                    loss_D_B.backward()
                    self.opt_D_A.step()
                    self.opt_D_B.step()
            
            epoch_loss_G += loss_G.item()
            num_batches += 1
            
            if self.global_step % 50 == 0:
                self.writer.add_scalar('Loss/G_total', loss_G.item(), self.global_step)
            
            self.global_step += 1
            
            pbar.set_postfix({
                'G': f'{loss_G.item():.3f}',
                'D': f'{(loss_D_A.item() + loss_D_B.item()):.3f}' if batch_idx % 2 == 0 else '-'
            })
        
        self.scheduler_G.step()
        self.scheduler_D_A.step()
        self.scheduler_D_B.step()
        
        return epoch_loss_G / max(num_batches, 1)

    def _generator_step(self, real_A, real_B, valid):
        """Generator forward pass"""
        if self.args.lambda_identity > 0:
            idt_A = self.G_B2A(real_A)
            idt_B = self.G_A2B(real_B)
            loss_idt_A = self.criterion_identity(idt_A, real_A) * self.args.lambda_identity
            loss_idt_B = self.criterion_identity(idt_B, real_B) * self.args.lambda_identity
        else:
            loss_idt_A = 0
            loss_idt_B = 0
        
        fake_B = self.G_A2B(real_A)
        pred_fake_B = self.D_B(fake_B)
        loss_GAN_A2B = self.criterion_GAN(pred_fake_B, valid[:pred_fake_B.size(0)])
        
        fake_A = self.G_B2A(real_B)
        pred_fake_A = self.D_A(fake_A)
        loss_GAN_B2A = self.criterion_GAN(pred_fake_A, valid[:pred_fake_A.size(0)])
        
        cycle_A = self.G_B2A(fake_B)
        cycle_B = self.G_A2B(fake_A)
        loss_cycle_A = self.criterion_cycle(cycle_A, real_A) * self.args.lambda_cycle
        loss_cycle_B = self.criterion_cycle(cycle_B, real_B) * self.args.lambda_cycle
        
        loss_G = (loss_GAN_A2B + loss_GAN_B2A + 
                 loss_cycle_A + loss_cycle_B + 
                 loss_idt_A + loss_idt_B)
        
        return loss_G, fake_A.detach(), fake_B.detach()

    def _discriminator_step(self, real_A, real_B, fake_A, fake_B, valid, fake):
        """Discriminator forward pass"""
        pred_real = self.D_A(real_A)
        loss_D_real_A = self.criterion_GAN(pred_real, valid[:pred_real.size(0)])
        
        fake_A_pooled = self.fake_A_pool.query(fake_A)
        pred_fake = self.D_A(fake_A_pooled)
        loss_D_fake_A = self.criterion_GAN(pred_fake, fake[:pred_fake.size(0)])
        loss_D_A = (loss_D_real_A + loss_D_fake_A) * 0.5
        
        pred_real = self.D_B(real_B)
        loss_D_real_B = self.criterion_GAN(pred_real, valid[:pred_real.size(0)])
        
        fake_B_pooled = self.fake_B_pool.query(fake_B)
        pred_fake = self.D_B(fake_B_pooled)
        loss_D_fake_B = self.criterion_GAN(pred_fake, fake[:pred_fake.size(0)])
        loss_D_B = (loss_D_real_B + loss_D_fake_B) * 0.5
        
        return loss_D_A, loss_D_B

    @torch.no_grad()
    def save_samples(self, epoch):
        self.G_A2B.eval()
        self.G_B2A.eval()
        
        batch = next(iter(self.val_loader))
        real_A = batch['photo'].to(self.device)[:4]
        real_B = batch['sketch'].to(self.device)[:4]
        
        fake_B = self.G_A2B(real_A)
        fake_A = self.G_B2A(real_B)
        
        real_A = denormalize(real_A)
        real_B = denormalize(real_B)
        fake_A = denormalize(fake_A)
        fake_B = denormalize(fake_B)
        
        images = torch.cat([real_A, fake_B, real_B, fake_A], dim=0)
        grid = make_grid(images, nrow=4, normalize=False)
        save_image(grid, f'samples/epoch_{epoch:03d}.png')
        self.writer.add_image('Samples', grid, epoch)

    def check_early_stopping(self, avg_loss, epoch):
        if avg_loss < self.best_loss:
            self.best_loss = avg_loss
            self.patience_counter = 0
            self.save_checkpoint(epoch, is_best=True)
            return False
        else:
            self.patience_counter += 1
            print(f"No improvement for {self.patience_counter}/{self.args.patience} epochs")
            if self.patience_counter >= self.args.patience:
                print("Early stopping triggered!")
                return True
        return False

    def train(self):
        print(f"\n{'='*60}")
        print(f"Starting FAST training for {self.args.epochs} epochs")
        print(f"{'='*60}")
        print(f"Train batches per epoch: {self.max_batches}")
        print(f"Mixed precision: {self.args.mixed_precision}")
        print(f"Fast mode: {self.args.fast_mode}")
        print(f"Early stopping patience: {self.args.patience}")
        print(f"{'='*60}\n")
        
        for epoch in range(self.start_epoch, self.args.epochs):
            avg_loss = self.train_epoch(epoch + 1)
            
            print(f"Epoch {epoch + 1} | Avg Loss: {avg_loss:.4f} | Best: {self.best_loss:.4f}")
            
            if (epoch + 1) % self.args.sample_freq == 0:
                self.save_samples(epoch + 1)
            
            if self.args.early_stopping:
                if self.check_early_stopping(avg_loss, epoch + 1):
                    break
            else:
                if (epoch + 1) % self.args.save_freq == 0:
                    self.save_checkpoint(epoch + 1)
        
        self.save_checkpoint(epoch + 1)
        print("\n" + "="*60)
        print("Training complete!")
        print(f"Best loss: {self.best_loss:.4f}")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description='CycleGAN Training - Fast Mode')
    
    # Data
    parser.add_argument('--data_dir', type=str, default='Data')
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Training
    parser.add_argument('--epochs', type=int, default=50, help='Reduced default epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Larger batch size')
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--decay_epoch', type=int, default=25)
    
    # Loss weights
    parser.add_argument('--lambda_cycle', type=float, default=10.0)
    parser.add_argument('--lambda_identity', type=float, default=5.0)
    
    # Speed optimizations
    parser.add_argument('--fast_mode', action='store_true', default=False, help='Use fewer res blocks (6 instead of 9)')
    parser.add_argument('--mixed_precision', action='store_true', default=True, help='Use FP16')
    parser.add_argument('--max_samples', type=int, default=0, help='Max samples per epoch (0=all)')
    
    # Early stopping
    parser.add_argument('--early_stopping', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    
    # Checkpoints
    parser.add_argument('--save_freq', type=int, default=5)
    parser.add_argument('--sample_freq', type=int, default=2)
    parser.add_argument('--resume', type=str, default=None)
    
    args = parser.parse_args()
    
    trainer = CycleGANTrainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
