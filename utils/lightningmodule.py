import os
import wandb
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import hydra
import torch
import lightning as L

#Lightning Module
class LitAutoencoder(L.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()
        self.model = hydra.utils.instantiate(cfg.model)
        self.loss_fn = hydra.utils.instantiate(cfg.loss)
        self.lr = cfg.trainer.learning_rate

        # Para visualizaciones
        self.class_samples = {}
        self.classes = ["cable", "capsule", "screw", "transistor"]
        self.train_loss_history = []
        self.val_loss_history = []
        self.current_train_losses = []
        self.current_val_losses = []

        # Para análisis
        self.latent_vectors = []
        self.latent_labels = []

    def training_step(self, batch, batch_idx):
        x, _ = batch
        x_rec, _ = self.model(x)
        loss = self.loss_fn(x_rec, x)
        self.current_train_losses.append(loss.detach().cpu().item())
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        if self.current_train_losses:
            avg_loss = sum(self.current_train_losses) / len(self.current_train_losses)
            self.train_loss_history.append(avg_loss)
            self.current_train_losses = []

    def validation_step(self, batch, batch_idx):
        x, paths = batch
        x_rec, z = self.model(x)
        loss = self.loss_fn(x_rec, x)
        self.current_val_losses.append(loss.detach().cpu().item())

        # Guardar para t-SNE
        for i, path in enumerate(paths):
            # Normalizar para Windows/Linux
            normalized_path = path.replace("\\", "/")
            class_name = next((c for c in self.classes if f"/{c}/" in normalized_path), "unknown")

            self.latent_vectors.append(z[i].detach().cpu())
            self.latent_labels.append(class_name)

        # Guardar muestras por clase
        for i, p in enumerate(paths):
            normalized_p = p.replace("\\", "/")
            clase = next((c for c in self.classes if f"/{c}/" in normalized_p), "unknown")

            if clase in self.classes:
                if clase not in self.class_samples:
                    self.class_samples[clase] = []
                if len(self.class_samples[clase]) < 2:
                    self.class_samples[clase].append((
                        x[i].detach().cpu(),
                        x_rec[i].detach().cpu()
                    ))

        self.log("val_loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        if len(self.current_val_losses) > 0:
            avg_val = sum(self.current_val_losses) / len(self.current_val_losses)
            self.val_loss_history.append(avg_val)
            self.current_val_losses = []  # reset
        else:
            print(f"[Epoch {self.current_epoch}] No hubo current_val_losses para esta época.")
        if (
            self.current_epoch % 10 == 0
            or self.current_epoch == self.trainer.max_epochs - 1
        ):
            self._log_reconstructions()
            self._plot_train_vs_val()

        if (
            self.current_epoch % 20 == 0
            and len(self.latent_vectors) > 0
        ):
            self._log_tsne_analysis()
        self.class_samples = {}
        self.latent_vectors = []
        self.latent_labels = []

    def test_step(self, batch, batch_idx):
        x, paths = batch
        x_rec, _ = self.model(x)
        loss = self.loss_fn(x_rec, x)

        # Guardar para análisis de test
        if not hasattr(self, 'test_samples'):
            self.test_samples = []

        for i in range(min(4, len(x))):
            is_anomaly = "good" not in paths[i]
            self.test_samples.append({
                'original': x[i].cpu(),
                'reconstructed': x_rec[i].cpu(),
                'is_anomaly': is_anomaly,
                'path': paths[i]
            })

        self.log("test_loss", loss)
        return loss

    def on_test_epoch_end(self):
        if hasattr(self, 'test_samples'):
            self._log_test_reconstructions()
            self._log_error_histograms()

    def _log_reconstructions(self):
        """Log reconstrucciones de validación a WandB y plotear en notebook (2 imágenes por clase, horizontal, compacto)."""

        imgs = []

        fig_rows = len(self.classes)
        fig_cols = 4  # orig1, rec1, orig2, rec2

        # Figura más pequeña (antes era 4 * cols, 3 * rows)
        fig, axes = plt.subplots(
            fig_rows,
            fig_cols,
            figsize=(fig_cols * 2.0, fig_rows * 1.6)  # <<< tamaño reducido
        )

        if fig_rows == 1:
            axes = [axes]

        for row, clase in enumerate(self.classes):

            if clase not in self.class_samples or len(self.class_samples[clase]) < 2:
                for col in range(fig_cols):
                    axes[row][col].axis("off")
                continue

            # tomar exactamente DOS pares (orig, rec)
            (orig1, rec1), (orig2, rec2) = self.class_samples[clase][:2]

            # === W&B LOG ===
            imgs.append(wandb.Image(orig1.permute(1,2,0).numpy(), caption=f"{clase}_orig1"))
            imgs.append(wandb.Image(rec1.permute(1,2,0).numpy(), caption=f"{clase}_rec1"))
            imgs.append(wandb.Image(orig2.permute(1,2,0).numpy(), caption=f"{clase}_orig2"))
            imgs.append(wandb.Image(rec2.permute(1,2,0).numpy(), caption=f"{clase}_rec2"))

            # === NOTEBOOK PLOTS ===
            axes[row][0].imshow(orig1.permute(1, 2, 0))
            axes[row][0].set_title(f"{clase} — orig 1", fontsize=8)
            axes[row][0].axis("off")

            axes[row][1].imshow(rec1.permute(1, 2, 0))
            axes[row][1].set_title(f"{clase} — rec 1", fontsize=8)
            axes[row][1].axis("off")

            axes[row][2].imshow(orig2.permute(1, 2, 0))
            axes[row][2].set_title(f"{clase} — orig 2", fontsize=8)
            axes[row][2].axis("off")

            axes[row][3].imshow(rec2.permute(1, 2, 0))
            axes[row][3].set_title(f"{clase} — rec 2", fontsize=8)
            axes[row][3].axis("off")

        plt.suptitle(f"Reconstructions (Notebook) — Epoch {self.current_epoch}", fontsize=12)
        plt.tight_layout()
        plt.show()

        # === W&B LOG ===
        if imgs:
            self.logger.experiment.log({
                "val_reconstructions": imgs,
                "epoch": self.current_epoch
            })




    def _log_tsne_analysis(self):
        """Análisis t-SNE del espacio latente (compacto para notebook)."""

        if len(self.latent_vectors) < 10:
            return

        vectors = torch.stack(self.latent_vectors)
        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=min(30, len(vectors) - 1)
        )
        vectors_2d = tsne.fit_transform(vectors.numpy())

        # === FIGURA MÁS PEQUEÑA ===
        plt.figure(figsize=(6, 5))  # <<< reducido

        for class_name in set(self.latent_labels):
            indices = [i for i, label in enumerate(self.latent_labels) if label == class_name]
            plt.scatter(
                vectors_2d[indices, 0],
                vectors_2d[indices, 1],
                label=class_name,
                alpha=0.6,
                s=18  # <<< puntos más pequeños
            )

        plt.legend(fontsize=8)  # <<< leyenda más pequeña
        plt.title(f"t-SNE Latent Space — Epoch {self.current_epoch}", fontsize=10)
        plt.tight_layout()

        # === Log a WandB ===
        self.logger.experiment.log({
            "latent_space_tsne": wandb.Image(plt),
            "epoch": self.current_epoch
        })

        plt.show()
        plt.close()
    
    def on_fit_end(self):
        """Al final del entrenamiento: plot train vs val loss"""
        self._plot_train_vs_val()

    def _plot_train_vs_val(self):
        """Plot del training loss vs validation loss al final del entrenamiento."""

        if len(self.train_loss_history) == 0 or len(self.val_loss_history) == 0:
            print("No hay datos suficientes para plotear train/val loss.")
            return

        epochs_train = list(range(1, len(self.train_loss_history) + 1))
        epochs_val = list(range(1, len(self.val_loss_history) + 1))

        plt.figure(figsize=(6, 4))
        plt.plot(epochs_train, self.train_loss_history, label="Train Loss", marker='o')
        plt.plot(epochs_val, self.val_loss_history, label="Val Loss", marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        

        # Log a WandB
        self.logger.experiment.log({
            "train_vs_val_loss": wandb.Image(plt),
            "epoch": self.current_epoch
        })

        
        plt.show()
        plt.close()

    def _log_test_reconstructions(self):
        """Reconstrucciones de test con anomalías"""

        n = min(16, len(self.test_samples))

        # 4 filas, 8 columnas (orig y rec para cada una de las 4 columnas)
        fig, axes = plt.subplots(4, 8, figsize=(20, 10))

        for idx in range(n):
            sample = self.test_samples[idx]

            row = idx // 4      # 0 a 3
            col = idx % 4       # 0 a 3

            orig_col = col * 2      # 0, 2, 4, 6
            rec_col = col * 2 + 1   # 1, 3, 5, 7

            # ------ Original ------
            axes[row, orig_col].imshow(sample["original"].permute(1, 2, 0).numpy())
            status = "ANOMALY" if sample["is_anomaly"] else "GOOD"
            axes[row, orig_col].set_title(f"Original: {status}", fontsize=8)
            axes[row, orig_col].axis("off")

            # ------ Reconstrucción ------
            axes[row, rec_col].imshow(sample["reconstructed"].permute(1, 2, 0).numpy())
            axes[row, rec_col].set_title("Reconstructed", fontsize=8)
            axes[row, rec_col].axis("off")

        plt.tight_layout()

        self.logger.experiment.log({
            "test_reconstructions": wandb.Image(plt)
        })
        plt.show()
        plt.close()


    def _log_error_histograms(self):
        """Histogramas de error para normales vs anomalías"""
        normal_errors = []
        anomaly_errors = []

        for sample in self.test_samples:
            error = torch.mean(torch.abs(sample['reconstructed'] - sample['original'])).item()
            if sample['is_anomaly']:
                anomaly_errors.append(error)
            else:
                normal_errors.append(error)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.hist(normal_errors, bins=30, alpha=0.7, label="Normales", color='green')
        plt.hist(anomaly_errors, bins=30, alpha=0.7, label="Anomalías", color='red')
        plt.xlabel("Error de Reconstrucción")
        plt.ylabel("Frecuencia")
        plt.legend()
        plt.title("Distribución de Errores")

        plt.subplot(1, 2, 2)
        plt.boxplot([normal_errors, anomaly_errors], labels=["Normales", "Anomalías"])
        plt.title("Comparación de Errores")

        plt.tight_layout()
        self.logger.experiment.log({"error_analysis": wandb.Image(plt)})
        plt.show()
        plt.close()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

print("Lightning Module definido")